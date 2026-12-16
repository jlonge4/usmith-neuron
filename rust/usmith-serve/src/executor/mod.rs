//! Step executors: run one bucket's step program and return its next tokens.

pub mod mm_io;
#[cfg(feature = "neuron")]
pub mod nrt;
pub mod pool;
pub mod pyref;
pub mod slot_rows;
pub mod staged;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Phase {
    Prefill,
    Decode,
    /// One prefill chunk plus the decode rows in one step (continuous batching).
    Mixed,
}

impl Phase {
    pub fn as_str(self) -> &'static str {
        match self {
            Phase::Prefill => "prefill",
            Phase::Decode => "decode",
            Phase::Mixed => "mixed",
        }
    }
}

/// Inputs of one step, named as in `usmith.models.qwen3.build_decode/build_prefill`.
///
/// Prefill: `tokens, positions, slots` have `bucket` rows and `block_tables`
/// is the one sequence's block table (`block_table`, length max_pages_per_seq).
/// Decode: `block_tables` is `bucket x max_pages_per_seq` row-major and
/// `seq_lens` is set.
/// Mixed (`bucket` = decode rows B): `tokens, positions, slots` have chunk + B rows (the back-padded
/// chunk first), `block_tables` is the decode rows' tables (B x max_pages_per_seq), `chunk_table` the
/// chunk sequence's table and `seq_lens` = [chunk start + real chunk rows].
///
/// Models with per-sequence state (`ModelInfo::state_slots`, e.g. Gated DeltaNet conv and recurrent
/// state) also get the state slot of every sequence in the step: `state_slots` (one per decode row,
/// scratch slot 0 for padded rows) and `state_slot` (`[1]`, the prefill chunk's sequence). Decode
/// steps carry only `state_slots`, prefill steps only `state_slot`, mixed steps both.
///
/// Models with PLE (`ModelInfo::ple`, Qwen4) also get `ple_rows`: `[rows, ple_embed_dim]` bf16 (raw
/// bits), one row per row of `tokens` (prefill: bucket rows; decode: bucket; mixed: chunk + B),
/// padded rows zero. It is the only non-int32 input, so it is not in [`StepInputs::named`].
pub struct StepInputs<'a> {
    pub tokens: &'a [i32],
    pub positions: &'a [i32],
    pub slots: &'a [i32],
    pub block_tables: &'a [i32],
    pub seq_lens: Option<&'a [i32]>,
    /// Mixed steps: the chunk sequence's block table.
    pub chunk_table: Option<&'a [i32]>,
    /// Per-sequence state: the decode rows' state slots.
    pub state_slots: Option<&'a [i32]>,
    /// Per-sequence state: the prefill chunk's state slot (`[1]`).
    pub state_slot: Option<&'a [i32]>,
    /// PLE: each row's n-gram embedding rows, bf16 bits (`crate::ple::PLE_ROWS`).
    pub ple_rows: Option<&'a [u16]>,
    /// Image-capable models (`ModelInfo::mm`): every row's M-RoPE position, axis-major `[3 * rows]` (T, H,
    /// W rows; rows = `tokens.len()`). Text and decode rows have the same value on the three axes (their
    /// cache position plus the request's delta). The executor turns them into the programs' rotary rows.
    pub rope_pos: Option<&'a [i32]>,
    /// Image-capable models, prefill and mixed steps: each row's encoder-cache row (image placeholder
    /// positions), `enc_cache_rows` (out of range) for every other row. `[rows]`.
    pub image_slots: Option<&'a [i32]>,
}

impl StepInputs<'_> {
    /// (name, data) pairs in the program's input names.
    pub fn named(&self, phase: Phase) -> Vec<(&'static str, &[i32])> {
        let mut v = vec![
            ("tokens", self.tokens),
            ("positions", self.positions),
            ("slots", self.slots),
        ];
        match phase {
            Phase::Prefill => {
                v.push(("block_table", self.block_tables));
                // chunked prefill: [chunk start + real rows] (see staged::DERIVED_INPUTS)
                if let Some(l) = self.seq_lens {
                    v.push(("seq_lens", l));
                }
            }
            Phase::Decode => {
                v.push(("block_tables", self.block_tables));
                v.push(("seq_lens", self.seq_lens.expect("decode step without seq_lens")));
            }
            Phase::Mixed => {
                v.push(("block_tables", self.block_tables));
                v.push(("block_table", self.chunk_table.expect("mixed step without chunk_table")));
                v.push(("seq_lens", self.seq_lens.expect("mixed step without seq_lens")));
            }
        }
        if let Some(s) = self.state_slots {
            v.push(("state_slots", s));
        }
        if let Some(s) = self.state_slot {
            v.push(("state_slot", s));
        }
        v
    }
}

pub trait Executor: Send {
    /// Run the `(phase, bucket)` program. Returns `next_tokens` (one per row).
    fn run(&mut self, phase: Phase, bucket: usize, inputs: &StepInputs) -> anyhow::Result<Vec<i32>>;

    /// Zero every per-sequence state tensor at these state slots (a new request was admitted to
    /// them). Called only for models that declare per-sequence state (`ModelInfo::state_slots`).
    fn reset_state(&mut self, slots: &[i32]) -> anyhow::Result<()> {
        anyhow::bail!("this executor has no per-sequence state (asked to reset slots {slots:?})")
    }

    /// Run the vision encoder on one image and write its merged rows into encoder-cache rows
    /// `[cache_row, cache_row + patches / merge^2)` on every rank. Called before the prefill chunk that
    /// first needs them.
    fn encode(&mut self, image: &crate::mm::EncoderInputs, cache_row: usize) -> anyhow::Result<()> {
        let _ = (image, cache_row);
        anyhow::bail!("this executor has no vision encoder")
    }
}
