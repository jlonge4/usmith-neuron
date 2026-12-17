//! Host half of the DeepSeek-V4.1 engram layers: hash each token's n-grams to table rows.
//!
//! Same semantics as the model repo's `inference/model.py` `NgramHashState` (golden copy:
//! `engines/deepseek_v4_1_flash/golden/engram.py`; NumPy spec: `engram_tables.hash_ids`). A token maps
//! to its compressed id (`token_map`). For position `p`, lookback `s` (`0 .. max_ngram`) is the
//! compressed token at `p - s`, or `pad_id` when `p - s` is before the sequence start. Per engram layer
//! the lookbacks are multiplied by that layer's odd multipliers and XORed one at a time; after lookback
//! `i` (`1 .. max_ngram`) the running value hashes the `(i+1)`-gram, and it is reduced modulo each of the
//! `n_heads` primes of that n-gram size, plus the column's row offset. A position's ids are
//! `[layers, (max_ngram - 1) * n_heads]`, n-gram-major. The multipliers are bounded so the products
//! never overflow int64 (no wrapping).
//!
//! The fixed tables (compressed token map from the tokenizer, multipliers from numpy's PCG64, primes,
//! offsets) are written once by `engines/deepseek_v4_1_flash/engram_tables.py` and loaded here.

use std::collections::VecDeque;
use std::path::Path;

use anyhow::{Context, Result, bail};
use serde::Deserialize;

/// The step program inputs holding each row's engram ids: `[rows, layers, cols]` int32.
pub const ENGRAM_IDS: &str = "engram_ids";

#[derive(Clone, Debug, Deserialize)]
pub struct EngramHash {
    pub layer_ids: Vec<usize>,
    pub max_ngram: usize,
    pub n_heads: usize,
    pub pad_id: i64,
    pub token_map: Vec<i64>,
    /// `[layers][max_ngram]`
    pub multipliers: Vec<Vec<i64>>,
    /// `[layers][(max_ngram - 1) * n_heads]`
    pub primes: Vec<Vec<i64>>,
    /// `[layers][(max_ngram - 1) * n_heads]`
    pub offsets: Vec<Vec<i64>>,
}

impl EngramHash {
    pub fn from_json(s: &str) -> Result<Self> {
        let h: EngramHash = serde_json::from_str(s).context("parsing engram hash tables")?;
        h.check()?;
        Ok(h)
    }

    pub fn from_file(path: &Path) -> Result<Self> {
        let s = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        Self::from_json(&s).with_context(|| path.display().to_string())
    }

    fn check(&self) -> Result<()> {
        let (l, c) = (self.layer_ids.len(), self.cols());
        if self.max_ngram < 2 || self.n_heads == 0 || l == 0 {
            bail!(
                "engram tables: max_ngram {} n_heads {} layers {l}",
                self.max_ngram,
                self.n_heads
            );
        }
        if self.multipliers.len() != l || self.multipliers.iter().any(|m| m.len() != self.max_ngram) {
            bail!("engram tables: multipliers are not [{l}][{}]", self.max_ngram);
        }
        for (what, v) in [("primes", &self.primes), ("offsets", &self.offsets)] {
            if v.len() != l || v.iter().any(|m| m.len() != c) {
                bail!("engram tables: {what} are not [{l}][{c}]");
            }
        }
        if self.primes.iter().flatten().any(|&p| p <= 0) {
            bail!("engram tables: a prime is not positive");
        }
        let (vmax, mmax) = (
            *self.token_map.iter().max().unwrap_or(&0) as i128 + 1,
            *self.multipliers.iter().flatten().max().unwrap_or(&0) as i128,
        );
        if self.token_map.iter().any(|&t| t < 0) || vmax.max(self.pad_id as i128 + 1) * mmax > i64::MAX as i128 {
            bail!("engram tables: token * multiplier can overflow int64");
        }
        Ok(())
    }

    pub fn layers(&self) -> usize {
        self.layer_ids.len()
    }

    /// Hash columns per layer: `(max_ngram - 1) * n_heads`.
    pub fn cols(&self) -> usize {
        (self.max_ngram - 1) * self.n_heads
    }

    /// int32 ids per row: `layers * cols`.
    pub fn row_len(&self) -> usize {
        self.layers() * self.cols()
    }

    pub fn compress(&self, tok: i32) -> Result<i64> {
        self.token_map
            .get(usize::try_from(tok).ok().context("negative token id")?)
            .copied()
            .with_context(|| format!("token {tok} outside the engram token map ({})", self.token_map.len()))
    }

    /// The ids of one position from its compressed lookbacks (`c[s]` = token at `p - s`, `None` before the
    /// sequence start), into `out` (`row_len`).
    pub fn ids(&self, c: &[Option<i64>], out: &mut [i32]) {
        let (h, cols) = (self.n_heads, self.cols());
        for (li, mult) in self.multipliers.iter().enumerate() {
            let tok = |s: usize| c[s].unwrap_or(self.pad_id);
            let mut rolling = tok(0) * mult[0];
            for (i, &m) in mult.iter().enumerate().skip(1) {
                rolling ^= tok(i) * m;
                for k in (i - 1) * h..i * h {
                    let id = rolling.rem_euclid(self.primes[li][k]) + self.offsets[li][k];
                    out[li * cols + k] = id as i32;
                }
            }
        }
    }

    /// One whole sequence from position 0: `[tokens.len() * row_len]`.
    pub fn sequence(&self, tokens: &[i32]) -> Result<Vec<i32>> {
        let mut hist = EngramHistory::new(self);
        let mut out = vec![0i32; tokens.len() * self.row_len()];
        for (p, (&t, o)) in tokens.iter().zip(out.chunks_mut(self.row_len())).enumerate() {
            hist.push(self, p as i32, t, o)?;
        }
        Ok(out)
    }
}

/// The last `max_ngram - 1` compressed tokens of one sequence, by position: the streaming form of the
/// hash (prefill chunks, then one decode token per step).
#[derive(Clone, Debug, Default)]
pub struct EngramHistory {
    keep: usize,
    recent: VecDeque<(i32, i64)>,
}

impl EngramHistory {
    pub fn new(h: &EngramHash) -> Self {
        EngramHistory {
            keep: h.max_ngram - 1,
            recent: VecDeque::with_capacity(h.max_ngram),
        }
    }

    pub fn clear(&mut self) {
        self.recent.clear();
    }

    /// Hash token `tok` at position `pos` into `out` and remember it. The sequence's previous
    /// `max_ngram - 1` positions must have been pushed (a gap is an error, not a silent restart), except
    /// that position 0 starts the sequence over.
    pub fn push(&mut self, h: &EngramHash, pos: i32, tok: i32, out: &mut [i32]) -> Result<()> {
        if pos < 0 {
            bail!("engram: position {pos}");
        }
        if pos == 0 {
            self.recent.clear();
        }
        let mut c = vec![None; h.max_ngram];
        c[0] = Some(h.compress(tok)?);
        for (s, slot) in c.iter_mut().enumerate().skip(1) {
            let q = pos - s as i32;
            if q < 0 {
                break;
            }
            let found = self.recent.iter().rev().find(|e| e.0 == q).map(|e| e.1);
            *slot = Some(found.with_context(|| {
                format!("engram: position {pos} needs the token at {q}, which this sequence has not seen")
            })?);
        }
        h.ids(&c, out);
        if self.recent.back().is_some_and(|e| e.0 >= pos) {
            // the same position again (a recomputed step): drop it and anything after it
            self.recent.retain(|e| e.0 < pos);
        }
        self.recent.push_back((pos, c[0].unwrap()));
        while self.recent.len() > self.keep {
            self.recent.pop_front();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny() -> EngramHash {
        EngramHash {
            layer_ids: vec![1],
            max_ngram: 3,
            n_heads: 2,
            pad_id: 1,
            token_map: vec![0, 1, 2, 3, 2],
            multipliers: vec![vec![3, 5, 7]],
            primes: vec![vec![11, 13, 17, 19]],
            offsets: vec![vec![0, 11, 24, 41]],
        }
    }

    #[test]
    fn hand_computed_ids() {
        let h = tiny();
        h.check().unwrap();
        // tokens 4, 3 -> compressed 2, 3. Position 0: lookbacks (2, pad 1, pad 1).
        // 2-gram: 2*3 ^ 1*5 = 6 ^ 5 = 3; 3-gram: 3 ^ 1*7 = 3 ^ 7 = 4
        // position 1: (3, 2, pad): 9 ^ 10 = 3; 3 ^ 7 = 4
        let ids = h.sequence(&[4, 3]).unwrap();
        assert_eq!(ids, vec![3, 3 + 11, 4 + 24, 4 + 41, 3, 3 + 11, 4 + 24, 4 + 41]);
    }

    #[test]
    fn history_gap_and_restart() {
        let h = tiny();
        let mut hist = EngramHistory::new(&h);
        let mut o = vec![0; h.row_len()];
        hist.push(&h, 0, 2, &mut o).unwrap();
        assert!(hist.push(&h, 2, 2, &mut o).is_err(), "position 1 was never pushed");
        hist.push(&h, 1, 3, &mut o).unwrap();
        hist.push(&h, 0, 3, &mut o).unwrap(); // a new sequence in the same slot
        assert_eq!(hist.recent.len(), 1);
        assert!(h.compress(9).is_err() && h.compress(-1).is_err());
    }

    #[test]
    fn rejects_overflowing_tables() {
        let mut h = tiny();
        h.multipliers[0][1] = i64::MAX / 2;
        assert!(h.check().is_err());
    }
}
