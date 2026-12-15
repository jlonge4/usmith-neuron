//! Shapes shared with the Python side (`usmith.models.qwen3.Layout`).

use serde::Deserialize;

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Layout {
    pub page_size: usize,
    pub num_pages: usize,
    pub max_pages_per_seq: usize,
}

impl Layout {
    pub fn max_model_len(&self) -> usize {
        self.page_size * self.max_pages_per_seq
    }
}

/// What the engine needs to know about a model, from the step worker's header
/// or the export manifest.
#[derive(Clone, Debug, Deserialize)]
pub struct ModelInfo {
    pub layout: Layout,
    pub decode_buckets: Vec<usize>,
    pub prefill_buckets: Vec<usize>,
    pub vocab: Option<usize>,
    /// End-of-sequence token ids: null, one id, or a list (Qwen3 ends a turn with <|im_end|> and may
    /// also emit <|endoftext|>; generation stops on any of them).
    #[serde(default, deserialize_with = "eos_ids")]
    pub eos_id: Vec<i32>,
    /// Prefill programs take back-padded chunks that attend to the cached prefix (chunked prefill).
    #[serde(default)]
    pub prefill_back_pad: bool,
    /// Chunk rows of the mixed:B program (continuous batching), if the manifest has one.
    #[serde(default)]
    pub mixed_chunk: Option<usize>,
    /// Chunked prefill buckets -> the largest cached prefix (prior positions) any variant of that bucket
    /// can attend to. A bucket that is absent attends to no prefix: it only runs chunks that start at 0.
    #[serde(default)]
    pub prefill_prior: std::collections::HashMap<usize, usize>,
    /// Largest cached prefix any mixed program variant can attend to (None: no mixed program).
    #[serde(default)]
    pub mixed_prior: Option<usize>,
    /// Per-sequence state (Gated DeltaNet conv and recurrent state): the number of state slots, the
    /// leading axis of every `seq_state` resident tensor. Slot 0 is scratch (padded rows); a request
    /// holds one of slots 1.. from its first prefill chunk until it finishes or is aborted. None: the
    /// model has no per-sequence state (Qwen3), and steps carry no state slot inputs.
    #[serde(default)]
    pub state_slots: Option<usize>,
    /// PLE (Qwen4 per-layer n-gram embedding): where the host reads the n-gram table. Every step then
    /// carries `ple_rows` (see `StepInputs::ple_rows`). None: no PLE.
    #[serde(default)]
    pub ple: Option<PleSpec>,
}

/// Manifest `ple`: `{"model_path": <HF checkpoint dir>, "ple_layer_index": 0}`. The table, hash
/// config and PLE layer come from that checkpoint (`config.json`, safetensors); a relative
/// `model_path` is relative to the manifest.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct PleSpec {
    pub model_path: std::path::PathBuf,
    #[serde(default)]
    pub ple_layer_index: usize,
}

pub fn eos_ids<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<i32>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum OneOrMany {
        One(i32),
        Many(Vec<i32>),
    }
    Ok(match Option::<OneOrMany>::deserialize(d)? {
        None => vec![],
        Some(OneOrMany::One(i)) => vec![i],
        Some(OneOrMany::Many(v)) => v,
    })
}

#[cfg(test)]
mod eos_tests {
    #[derive(serde::Deserialize)]
    struct T {
        #[serde(default, deserialize_with = "super::eos_ids")]
        eos_id: Vec<i32>,
    }

    #[test]
    fn eos_id_accepts_null_one_or_many() {
        let p = |s: &str| serde_json::from_str::<T>(s).unwrap().eos_id;
        assert_eq!(p(r#"{"eos_id": null}"#), Vec::<i32>::new());
        assert_eq!(p(r#"{}"#), Vec::<i32>::new());
        assert_eq!(p(r#"{"eos_id": 151645}"#), vec![151645]);
        assert_eq!(p(r#"{"eos_id": [151645, 151643]}"#), vec![151645, 151643]);
    }
}
