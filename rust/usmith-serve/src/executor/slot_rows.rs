//! Step inputs of state-slot programs (manifest `slot_rows`, DeepSeek-V4.1): every row names its
//! sequence's state slot, and the KV lives in per-slot state, not in pages.
//!
//! The engine's [`StepInputs`] carry the paged-KV view (`slots` = KV slot mapping, block tables,
//! `seq_lens`) plus the per-sequence state slots. These programs read instead:
//!
//! * `tokens`, `positions` as given;
//! * `slots` `[rows]`: the state slot of each row (decode: `state_slots`; prefill: `state_slot` on every
//!   row, pad rows included; they are inert past `nvalid`);
//! * `nvalid` `[1]`: decode, the rows up to the last real one (padded rows use scratch slot 0, so an
//!   inner padded row is harmless); prefill, the chunk's real rows (`seq_lens[0] - positions[0]`, the
//!   engine back-pads);
//! * `engram_ids` `[rows, layers, cols]` (only with manifest `slot_rows.engram`): each real row's n-gram
//!   hash ids (`crate::engram`), from a per-state-slot history of the sequence's last tokens; zero on pad rows;
//! * mixed programs: the same with suffix `_chunk` for the chunk rows (the first `rows - bucket` rows)
//!   and `_dec` for the `bucket` decode rows; the program writes `next_tokens` (the chunk's token) and
//!   `next_tokens_dec`.
//!
//! The per-rank `engram_row0` inputs are resident weights (manifest), not step inputs.

use anyhow::{Context, Result, bail};

use super::{Phase, StepInputs};
use crate::engram::{ENGRAM_IDS, EngramHash, EngramHistory};

/// Step inputs these programs read (the engine-named `tokens` / `positions` / `slots` aside).
pub const SLOT_ROW_INPUTS: [&str; 12] = [
    "nvalid",
    ENGRAM_IDS,
    "tokens_dec",
    "positions_dec",
    "slots_dec",
    "nvalid_dec",
    "engram_ids_dec",
    "tokens_chunk",
    "positions_chunk",
    "slots_chunk",
    "nvalid_chunk",
    "engram_ids_chunk",
];

/// The decode-row tokens of a mixed program (the chunk's token is `next_tokens`).
pub const NEXT_TOKENS_DEC: &str = "next_tokens_dec";

pub struct SlotRows {
    engram: Option<EngramHash>,
    hist: Vec<EngramHistory>,
}

fn i32_bytes(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

impl SlotRows {
    pub fn new(engram: Option<EngramHash>, state_slots: usize) -> Self {
        let hist = match &engram {
            Some(h) => (0..state_slots).map(|_| EngramHistory::new(h)).collect(),
            None => Vec::new(),
        };
        SlotRows { engram, hist }
    }

    pub fn has_engram(&self) -> bool {
        self.engram.is_some()
    }

    /// A new sequence was admitted to `slot`.
    pub fn reset(&mut self, slot: i32) {
        if let Some(h) = self.hist.get_mut(slot as usize) {
            h.clear();
        }
    }

    /// Ids of `n` real rows of one or more sequences (`slot_of(k)`) into `out` (`rows * row_len`, zeroed).
    fn engram_rows(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
        real: impl Fn(usize) -> Option<i32>,
        out: &mut [i32],
    ) -> Result<()> {
        let Some(h) = &self.engram else { return Ok(()) };
        let (w, n_slots) = (h.row_len(), self.hist.len());
        for k in 0..tokens.len() {
            let Some(slot) = real(k) else { continue };
            let hist = self
                .hist
                .get_mut(slot as usize)
                .with_context(|| format!("state slot {slot} out of range ({n_slots})"))?;
            hist.push(h, positions[k], tokens[k], &mut out[k * w..(k + 1) * w])
                .with_context(|| format!("engram ids of row {k} (state slot {slot})"))?;
        }
        Ok(())
    }

    /// One row set's inputs, names suffixed by `sfx`.
    #[allow(clippy::too_many_arguments)]
    fn rows(
        &mut self,
        sfx: &str,
        tokens: &[i32],
        positions: &[i32],
        slots: Vec<i32>,
        nvalid: i32,
        real: impl Fn(usize) -> Option<i32>,
        out: &mut Vec<(String, Vec<u8>)>,
    ) -> Result<()> {
        if let Some(w) = self.engram.as_ref().map(EngramHash::row_len) {
            let mut ids = vec![0i32; tokens.len() * w];
            self.engram_rows(tokens, positions, real, &mut ids)?;
            out.push((format!("{ENGRAM_IDS}{sfx}"), i32_bytes(&ids)));
        }
        out.push((format!("tokens{sfx}"), i32_bytes(tokens)));
        out.push((format!("positions{sfx}"), i32_bytes(positions)));
        out.push((format!("slots{sfx}"), i32_bytes(&slots)));
        out.push((format!("nvalid{sfx}"), i32_bytes(&[nvalid])));
        Ok(())
    }

    /// Host bytes of every step input of a `bucket`-row step (mixed: `bucket` decode rows).
    pub fn step_bytes(&mut self, phase: Phase, bucket: usize, i: &StepInputs) -> Result<Vec<(String, Vec<u8>)>> {
        let rows = i.tokens.len();
        if i.positions.len() != rows {
            bail!("slot_rows: {rows} tokens, {} positions", i.positions.len());
        }
        let mut out = Vec::new();
        let decode = |s: &[i32]| -> i32 { s.iter().rposition(|&x| x != 0).map_or(0, |k| k as i32 + 1) };
        let chunk_real = |c: usize| -> Result<i32> {
            let end = i
                .seq_lens
                .and_then(|l| l.first().copied())
                .context("slot_rows: chunk without seq_lens")?;
            let n = end - i.positions[0];
            if n < 1 || n as usize > c {
                bail!("slot_rows: chunk [{}, {end}) does not fit {c} rows", i.positions[0]);
            }
            Ok(n)
        };
        match phase {
            Phase::Decode => {
                let ss = i.state_slots.context("slot_rows: decode step without state_slots")?;
                if ss.len() != rows || rows != bucket {
                    bail!(
                        "slot_rows: decode:{bucket} with {rows} rows and {} state slots",
                        ss.len()
                    );
                }
                let nv = decode(ss);
                self.rows(
                    "",
                    i.tokens,
                    i.positions,
                    ss.to_vec(),
                    nv,
                    |k| (ss[k] != 0).then_some(ss[k]),
                    &mut out,
                )?;
            }
            Phase::Prefill => {
                let s = *i
                    .state_slot
                    .and_then(|s| s.first())
                    .context("slot_rows: prefill step without state_slot")?;
                let n = chunk_real(rows)?;
                self.rows(
                    "",
                    i.tokens,
                    i.positions,
                    vec![s; rows],
                    n,
                    |k| ((k as i32) < n).then_some(s),
                    &mut out,
                )?;
            }
            Phase::Mixed => {
                let ss = i.state_slots.context("slot_rows: mixed step without state_slots")?;
                let s = *i
                    .state_slot
                    .and_then(|s| s.first())
                    .context("slot_rows: mixed step without state_slot")?;
                if rows <= bucket || ss.len() != bucket {
                    bail!(
                        "slot_rows: mixed:{bucket} with {rows} rows and {} state slots",
                        ss.len()
                    );
                }
                let c = rows - bucket;
                let n = chunk_real(c)?;
                let (tc, td) = i.tokens.split_at(c);
                let (pc, pd) = i.positions.split_at(c);
                self.rows(
                    "_chunk",
                    tc,
                    pc,
                    vec![s; c],
                    n,
                    |k| ((k as i32) < n).then_some(s),
                    &mut out,
                )?;
                let nv = decode(ss);
                self.rows(
                    "_dec",
                    td,
                    pd,
                    ss.to_vec(),
                    nv,
                    |k| (ss[k] != 0).then_some(ss[k]),
                    &mut out,
                )?;
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inputs<'a>(
        tokens: &'a [i32],
        positions: &'a [i32],
        seq_lens: Option<&'a [i32]>,
        state_slots: Option<&'a [i32]>,
        state_slot: Option<&'a [i32]>,
    ) -> StepInputs<'a> {
        StepInputs {
            tokens,
            positions,
            slots: positions,
            block_tables: &[],
            seq_lens,
            chunk_table: None,
            state_slots,
            state_slot,
            ple_rows: None,
            rope_pos: None,
            image_slots: None,
        }
    }

    fn get(v: &[(String, Vec<u8>)], n: &str) -> Vec<i32> {
        let b = &v.iter().find(|x| x.0 == n).unwrap_or_else(|| panic!("no {n}")).1;
        b.chunks(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect()
    }

    #[test]
    fn decode_prefill_and_mixed_inputs() {
        let mut s = SlotRows::new(None, 4);
        let d = s
            .step_bytes(
                Phase::Decode,
                4,
                &inputs(&[5, 6, 0, 0], &[9, 3, 0, 0], None, Some(&[2, 1, 0, 0]), None),
            )
            .unwrap();
        assert_eq!(get(&d, "slots"), vec![2, 1, 0, 0]);
        assert_eq!(get(&d, "nvalid"), vec![2]);
        assert!(!d.iter().any(|x| x.0 == ENGRAM_IDS));
        let p = s
            .step_bytes(
                Phase::Prefill,
                4,
                &inputs(&[1, 2, 3, 0], &[8, 9, 10, 11], Some(&[11]), None, Some(&[3])),
            )
            .unwrap();
        assert_eq!(get(&p, "slots"), vec![3; 4]);
        assert_eq!(get(&p, "nvalid"), vec![3]);
        assert_eq!(get(&p, "positions"), vec![8, 9, 10, 11]);
        let m = s
            .step_bytes(
                Phase::Mixed,
                2,
                &inputs(
                    &[1, 2, 3, 7, 8],
                    &[0, 1, 2, 40, 0],
                    Some(&[2]),
                    Some(&[1, 0]),
                    Some(&[2]),
                ),
            )
            .unwrap();
        assert_eq!(get(&m, "tokens_chunk"), vec![1, 2, 3]);
        assert_eq!(get(&m, "nvalid_chunk"), vec![2]);
        assert_eq!(get(&m, "slots_chunk"), vec![2; 3]);
        assert_eq!(get(&m, "tokens_dec"), vec![7, 8]);
        assert_eq!(get(&m, "positions_dec"), vec![40, 0]);
        assert_eq!(get(&m, "slots_dec"), vec![1, 0]);
        assert_eq!(get(&m, "nvalid_dec"), vec![1]);
        // chunk past its rows, missing state slots
        assert!(
            s.step_bytes(
                Phase::Prefill,
                4,
                &inputs(&[1; 4], &[0, 1, 2, 3], Some(&[5]), None, Some(&[3]))
            )
            .is_err()
        );
        assert!(
            s.step_bytes(Phase::Decode, 2, &inputs(&[1, 2], &[0, 0], None, None, None))
                .is_err()
        );
    }
}
