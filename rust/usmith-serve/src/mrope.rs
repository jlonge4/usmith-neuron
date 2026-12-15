//! M-RoPE for image prompts (Qwen4 vision), the same functions as `engines/qwen4_35b_a3b/mrope.py`.
//!
//! * [`rope_index`]: transformers' `get_rope_index` for images. Text tokens get one position on all three
//!   axes (T, H, W) and count up; image `i`'s run of placeholder tokens gets (start, start + row,
//!   start + col) on its merged grid, and the text after it continues from the run's max + 1.
//!   `delta = max + 1 - len`: a later token at cache position p has rope position p + delta on every axis.
//! * [`freq_axis`]: the text rotary's interleaved layout (frequency j from H when j % 3 == 1 and
//!   j < 3 * section[1], from W when j % 3 == 2 and j < 3 * section[2], else from T).
//! * [`rope_rows`]: a step's cos or sin rows from the exported 1-D table at the M-RoPE positions. A text row
//!   (three equal positions) gets exactly the table row the text programs gather.

use anyhow::{Result, bail};

/// `[start, end)` of every maximal run of `image_token` in `ids`.
pub fn image_runs(ids: &[i32], image_token: i32) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    let mut i = 0;
    while i < ids.len() {
        if ids[i] == image_token {
            let s = i;
            while i < ids.len() && ids[i] == image_token {
                i += 1;
            }
            runs.push((s, i));
        } else {
            i += 1;
        }
    }
    runs
}

/// M-RoPE positions of a prompt, axis-major `[3 * T]` (T row, H row, W row), and `delta`.
/// `grids`: the (t, h, w) patch grid of each image in prompt order.
pub fn rope_index(
    ids: &[i32],
    grids: &[(usize, usize, usize)],
    image_token: i32,
    merge: usize,
) -> Result<(Vec<i32>, i32)> {
    let runs = image_runs(ids, image_token);
    if runs.len() != grids.len() {
        bail!("{} image placeholder runs but {} image grids", runs.len(), grids.len());
    }
    let n = ids.len();
    let mut out = vec![0i32; 3 * n];
    let (mut cur, mut prev) = (0i32, 0usize);
    let text = |out: &mut [i32], a: usize, b: usize, cur: i32| {
        for k in a..b {
            let p = cur + (k - a) as i32;
            for ax in 0..3 {
                out[ax * n + k] = p;
            }
        }
    };
    for (&(s, e), &(t, h, w)) in runs.iter().zip(grids) {
        let (gh, gw) = (h / merge, w / merge);
        if e - s != t * gh * gw {
            bail!(
                "image run of {} tokens at {s}, grid ({t}, {h}, {w}) needs {}",
                e - s,
                t * gh * gw
            );
        }
        text(&mut out, prev, s, cur);
        cur += (s - prev) as i32;
        let mut mx = cur;
        for k in 0..e - s {
            let (ti, r) = (k / (gh * gw), k % (gh * gw));
            let v = [cur + ti as i32, cur + (r / gw) as i32, cur + (r % gw) as i32];
            for ax in 0..3 {
                out[ax * n + s + k] = v[ax];
                mx = mx.max(v[ax]);
            }
        }
        cur = mx + 1;
        prev = e;
    }
    text(&mut out, prev, n, cur);
    let delta = if n == 0 {
        0
    } else {
        out.iter().copied().max().unwrap() + 1 - n as i32
    };
    Ok((out, delta))
}

/// Axis (0 T, 1 H, 2 W) of each of the `n_freq` rotary frequencies.
pub fn freq_axis(n_freq: usize, section: &[usize]) -> Result<Vec<usize>> {
    if section.len() != 3 || section.iter().sum::<usize>() != n_freq {
        bail!("mrope_section {section:?} does not split {n_freq} frequencies over 3 axes");
    }
    let mut ax = vec![0usize; n_freq];
    for (dim, &sec) in section.iter().enumerate().skip(1) {
        let mut j = dim;
        while j < sec * 3 && j < n_freq {
            ax[j] = dim;
            j += 3;
        }
    }
    Ok(ax)
}

/// Rows `[rows, n_freq]` of `table` (`[max_pos, n_freq]` row-major) at positions `pos3` (axis-major
/// `[3 * rows]`): row r, column j is `table[pos3[axis[j] * rows + r], j]`. Positions are clamped to the table.
pub fn rope_rows(table: &[f32], n_freq: usize, axis: &[usize], pos3: &[i32], rows: usize) -> Vec<f32> {
    let max_pos = table.len() / n_freq;
    let mut out = vec![0f32; rows * n_freq];
    for r in 0..rows {
        for j in 0..n_freq {
            let p = (pos3[axis[j] * rows + r].max(0) as usize).min(max_pos - 1);
            out[r * n_freq + j] = table[p * n_freq + j];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const IMG: i32 = 9;

    #[test]
    fn text_only_is_arange_with_zero_delta() {
        let (p, d) = rope_index(&[1, 2, 3, 4], &[], IMG, 2).unwrap();
        assert_eq!(p, vec![0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3]);
        assert_eq!(d, 0);
    }

    #[test]
    fn one_image_matches_get_rope_index() {
        // 2 text, image grid (1, 4, 6) -> 2 x 3 merged = 6 tokens, 2 text
        let ids = [1, 2, IMG, IMG, IMG, IMG, IMG, IMG, 3, 4];
        let (p, d) = rope_index(&ids, &[(1, 4, 6)], IMG, 2).unwrap();
        let n = ids.len();
        assert_eq!(&p[..n], &[0, 1, 2, 2, 2, 2, 2, 2, 5, 6]); // T
        assert_eq!(&p[n..2 * n], &[0, 1, 2, 2, 2, 3, 3, 3, 5, 6]); // H
        assert_eq!(&p[2 * n..], &[0, 1, 2, 3, 4, 2, 3, 4, 5, 6]); // W
        assert_eq!(d, 7 - 10);
    }

    #[test]
    fn a_448_image_spans_14_positions() {
        let mut ids = vec![1, 2, 3];
        ids.extend(std::iter::repeat_n(IMG, 196));
        ids.extend([4, 5]);
        let (p, d) = rope_index(&ids, &[(1, 28, 28)], IMG, 2).unwrap();
        let n = ids.len();
        assert_eq!(p[n - 2], 3 + 14); // text after the image continues at start + 14
        assert_eq!(d, (3 + 14 + 2) - n as i32);
    }

    #[test]
    fn mismatched_runs_and_grids_fail() {
        assert!(rope_index(&[IMG, IMG], &[], IMG, 2).is_err());
        assert!(rope_index(&[IMG, IMG], &[(1, 4, 4)], IMG, 2).is_err()); // needs 4 tokens
    }

    #[test]
    fn freq_axis_is_interleaved() {
        let ax = freq_axis(32, &[11, 11, 10]).unwrap();
        assert_eq!(&ax[..7], &[0, 1, 2, 0, 1, 2, 0]);
        assert_eq!(ax.iter().filter(|&&a| a == 1).count(), 11);
        assert_eq!(ax.iter().filter(|&&a| a == 2).count(), 10);
        assert_eq!(ax[30], 0);
        assert_eq!(ax[31], 1);
        assert!(freq_axis(32, &[11, 11, 11]).is_err());
    }

    #[test]
    fn rope_rows_pick_columns_by_axis_and_text_rows_equal_the_table() {
        let nf = 4;
        let table: Vec<f32> = (0..10 * nf).map(|x| x as f32).collect();
        let ax = freq_axis(nf, &[2, 1, 1]).unwrap(); // [T, H, W, T]
        let pos3 = [3, 5, /*H*/ 3, 7, /*W*/ 3, 9];
        let r = rope_rows(&table, nf, &ax, &pos3, 2);
        assert_eq!(&r[..4], &table[12..16]); // text row: table row 3
        assert_eq!(&r[4..], &[20.0, 29.0, 38.0, 23.0]); // row 5 col 0, row 7 col 1, row 9 col 2, row 5 col 3
    }
}
