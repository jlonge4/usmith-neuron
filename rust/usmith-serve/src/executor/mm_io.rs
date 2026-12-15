//! Host bytes for image-capable programs (manifest `mm` and `vision`), kept apart from the libnrt code so
//! they are tested on any host.
//!
//! * Text step programs built with `vision=True` take rotary rows instead of positions: `rope_cos` and
//!   `rope_sin` `[rows, n_freq]` fp32, row r column j = `cos_table[pos[axis(j)][r], j]` (the exported 1-D
//!   tables gathered at each row's M-RoPE position, `crate::mrope::rope_rows`), and `image_slots`
//!   `[rows]` int32 (prefill and mixed). Mixed programs take the chunk rows and the decode rows
//!   separately: `rope_cos_c` / `rope_sin_c` / `image_slots_c` (first `rows - bucket` rows) and
//!   `rope_cos_d` / `rope_sin_d` (last `bucket` rows).
//! * The vision encoder program takes `pixels` (bf16), `pos_idx` (int32), `pos_w` (fp32), `cos` and `sin`
//!   (bf16 in the NEFF, fp32 in the reference program; the NEFF tensor size picks the dtype).

use anyhow::{Result, bail};

use super::Phase;
use crate::mm::EncoderInputs;
use crate::mrope;
use crate::vision::to_bf16_bits;

/// Step inputs of image-capable programs (always written by the host, never derived on the device).
pub const MM_INPUTS: [&str; 8] = [
    "rope_cos",
    "rope_sin",
    "image_slots",
    "rope_cos_c",
    "rope_sin_c",
    "image_slots_c",
    "rope_cos_d",
    "rope_sin_d",
];

/// The 1-D rotary tables `[max_pos, n_freq]` and each frequency's M-RoPE axis.
pub struct RopeTables {
    pub n_freq: usize,
    pub axis: Vec<usize>,
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
}

impl RopeTables {
    pub fn new(cos: Vec<f32>, sin: Vec<f32>, n_freq: usize, section: &[usize]) -> Result<Self> {
        if n_freq == 0 || cos.len() != sin.len() || cos.is_empty() || !cos.len().is_multiple_of(n_freq) {
            bail!(
                "rope tables: {} cos and {} sin values do not form [max_pos, {n_freq}] tables",
                cos.len(),
                sin.len()
            );
        }
        Ok(RopeTables {
            n_freq,
            axis: mrope::freq_axis(n_freq, section)?,
            cos,
            sin,
        })
    }

    pub fn max_pos(&self) -> usize {
        self.cos.len() / self.n_freq
    }
}

/// Little-endian fp32 values of a resident file.
pub fn f32_values(bytes: &[u8]) -> Result<Vec<f32>> {
    if !bytes.len().is_multiple_of(4) {
        bail!("{} bytes is not a whole number of fp32 values", bytes.len());
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

fn le<T: Copy, const N: usize>(v: &[T], f: impl Fn(T) -> [u8; N]) -> Vec<u8> {
    v.iter().flat_map(|&x| f(x)).collect()
}

/// Host bytes of the image inputs of one step (`rope_pos` axis-major `[3 * rows]`, `rows` = the step's
/// token rows; `bucket` = decode rows of a mixed step).
pub fn step_bytes(
    phase: Phase,
    bucket: usize,
    rope_pos: &[i32],
    image_slots: Option<&[i32]>,
    t: &RopeTables,
) -> Result<Vec<(&'static str, Vec<u8>)>> {
    if rope_pos.is_empty() || !rope_pos.len().is_multiple_of(3) {
        bail!("rope_pos has {} values, not 3 x rows", rope_pos.len());
    }
    let rows = rope_pos.len() / 3;
    if let Some(s) = image_slots
        && s.len() != rows
    {
        bail!("image_slots has {} rows, rope_pos {rows}", s.len());
    }
    let nf = t.n_freq;
    let cos = mrope::rope_rows(&t.cos, nf, &t.axis, rope_pos, rows);
    let sin = mrope::rope_rows(&t.sin, nf, &t.axis, rope_pos, rows);
    let f = |v: &[f32]| le(v, f32::to_le_bytes);
    let i = |v: &[i32]| le(v, i32::to_le_bytes);
    let mut out = Vec::new();
    if phase == Phase::Mixed {
        if bucket > rows {
            bail!("mixed step: {bucket} decode rows of {rows}");
        }
        let c = rows - bucket;
        out.push(("rope_cos_c", f(&cos[..c * nf])));
        out.push(("rope_sin_c", f(&sin[..c * nf])));
        out.push(("rope_cos_d", f(&cos[c * nf..])));
        out.push(("rope_sin_d", f(&sin[c * nf..])));
        if let Some(s) = image_slots {
            out.push(("image_slots_c", i(&s[..c])));
        }
    } else {
        out.push(("rope_cos", f(&cos)));
        out.push(("rope_sin", f(&sin)));
        if let Some(s) = image_slots {
            out.push(("image_slots", i(s)));
        }
    }
    Ok(out)
}

/// Encoder input `name` laid out for a NEFF tensor of `size` bytes.
pub fn encoder_input(enc: &EncoderInputs, name: &str, size: usize) -> Result<Vec<u8>> {
    let b = match name {
        "pixels" => le(&enc.pixels, u16::to_le_bytes),
        "pos_idx" => le(&enc.pos_idx, i32::to_le_bytes),
        "pos_w" => le(&enc.pos_w, f32::to_le_bytes),
        "cos" | "sin" => {
            let v = if name == "cos" { &enc.cos } else { &enc.sin };
            if size == v.len() * 2 {
                le(&to_bf16_bits(v), u16::to_le_bytes)
            } else {
                le(v, f32::to_le_bytes)
            }
        }
        n => bail!("vision encoder input {n:?} is not one of pixels, pos_idx, pos_w, cos, sin"),
    };
    if b.len() != size {
        bail!("vision encoder input {name}: {} bytes, NEFF expects {size}", b.len());
    }
    Ok(b)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// table[p, j] = p + j / 100
    fn tables(max_pos: usize, nf: usize) -> RopeTables {
        let t: Vec<f32> = (0..max_pos * nf)
            .map(|k| (k / nf) as f32 + (k % nf) as f32 / 100.0)
            .collect();
        let neg = t.iter().map(|x| -x).collect();
        RopeTables::new(t, neg, nf, &[2, 1, 1]).unwrap()
    }

    fn f32s(b: &[u8]) -> Vec<f32> {
        f32_values(b).unwrap()
    }

    #[test]
    fn text_rows_are_table_rows_at_their_position() {
        let t = tables(16, 4);
        let pos = [3usize, 4, 5];
        let p32 = pos.map(|p| p as i32);
        let rope: Vec<i32> = [p32, p32, p32].concat();
        let out = step_bytes(Phase::Prefill, 3, &rope, Some(&[9, 9, 9]), &t).unwrap();
        let names: Vec<_> = out.iter().map(|x| x.0).collect();
        assert_eq!(names, ["rope_cos", "rope_sin", "image_slots"]);
        let cos = f32s(&out[0].1);
        for (r, &p) in pos.iter().enumerate() {
            assert_eq!(&cos[r * 4..r * 4 + 4], &t.cos[p * 4..p * 4 + 4]);
        }
        assert_eq!(f32s(&out[1].1)[0], -t.cos[12]);
        assert_eq!(out[2].1, le(&[9i32, 9, 9], i32::to_le_bytes));
    }

    #[test]
    fn image_rows_take_each_frequency_from_its_axis() {
        // section [2, 1, 1] over 4 frequencies: axis [T, H, W, T]
        let t = tables(16, 4);
        assert_eq!(t.axis, [0, 1, 2, 0]);
        let rope = [5, 6, 7]; // one row: T 5, H 6, W 7
        let out = step_bytes(Phase::Decode, 1, &rope, None, &t).unwrap();
        assert_eq!(out.len(), 2);
        assert_eq!(f32s(&out[0].1), [5.0, 6.01, 7.02, 5.03]);
    }

    #[test]
    fn mixed_steps_split_chunk_and_decode_rows() {
        let t = tables(16, 4);
        // 3 chunk rows (positions 0..3) and 2 decode rows (10, 11)
        let p = [0, 1, 2, 10, 11];
        let rope: Vec<i32> = [p, p, p].concat();
        let out = step_bytes(Phase::Mixed, 2, &rope, Some(&[1, 2, 3, 8, 8]), &t).unwrap();
        let get = |n: &str| out.iter().find(|x| x.0 == n).unwrap().1.clone();
        assert_eq!(f32s(&get("rope_cos_c")), t.cos[..12]);
        assert_eq!(f32s(&get("rope_cos_d")), t.cos[40..48]);
        assert_eq!(f32s(&get("rope_sin_d")).len(), 8);
        assert_eq!(get("image_slots_c"), le(&[1i32, 2, 3], i32::to_le_bytes));
        assert!(out.iter().all(|x| x.0 != "rope_cos" && x.0 != "image_slots"));
        assert!(step_bytes(Phase::Mixed, 6, &rope, None, &t).is_err());
        assert!(step_bytes(Phase::Prefill, 5, &rope, Some(&[0]), &t).is_err());
    }

    #[test]
    fn encoder_inputs_follow_the_neff_dtype() {
        let enc = EncoderInputs {
            patches: 2,
            grid: (1, 1, 2),
            pixels: vec![1, 2],
            pos_idx: vec![3; 8],
            pos_w: vec![0.25; 8],
            cos: vec![1.0, 0.5],
            sin: vec![0.0, -1.0],
        };
        assert_eq!(encoder_input(&enc, "pixels", 4).unwrap(), [1, 0, 2, 0]);
        assert_eq!(encoder_input(&enc, "pos_idx", 32).unwrap().len(), 32);
        // bf16 1.0 = 0x3f80, 0.5 = 0x3f00
        assert_eq!(encoder_input(&enc, "cos", 4).unwrap(), [0x80, 0x3f, 0x00, 0x3f]);
        assert_eq!(encoder_input(&enc, "cos", 8).unwrap(), le(&enc.cos, f32::to_le_bytes));
        assert!(encoder_input(&enc, "pos_w", 16).is_err());
        assert!(encoder_input(&enc, "patch_w", 4).is_err());
    }
}
