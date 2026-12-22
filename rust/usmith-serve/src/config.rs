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
    /// The manifest's mixed programs, one per `mixed:<b>` key (sorted by `b`). Empty: the single mixed
    /// program of `mixed_chunk` / `mixed_prior`, at the largest decode bucket.
    #[serde(default)]
    pub mixed_programs: Vec<MixedProgram>,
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
    /// Image prompts (manifest `mm`, Qwen4 vision): token ids, M-RoPE layout, encoder cache and the
    /// image processor settings. None: text only.
    #[serde(default)]
    pub mm: Option<MmSpec>,
    /// Chat format of `/v1/chat/completions` (`"qwen4"`: `crate::mm::render_chat`). None: no chat route.
    #[serde(default)]
    pub chat_format: Option<String>,
}

/// One mixed program `mixed:<b>`: `chunk` prefill rows plus `b` decode rows in one step.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
pub struct MixedProgram {
    pub b: usize,
    pub chunk: usize,
    /// Largest cached prefix any variant of it can attend to (None: any).
    #[serde(default)]
    pub prior: Option<usize>,
}

impl MixedProgram {
    /// Whether it can run a chunk that starts at `start` (cached prefix).
    pub fn admits(&self, start: usize) -> bool {
        self.prior.is_none_or(|p| start <= p)
    }
}

/// The chat format of a manifest's `model`: Qwen4 manifests (`qwen4_moe`, with or without `mm`) render
/// chats with the Qwen4 format.
pub fn chat_format(model: Option<&str>, has_mm: bool) -> Option<String> {
    (model == Some("qwen4_moe") || has_mm).then(|| "qwen4".to_string())
}

/// Manifest `mm` (written by `engines/qwen4_35b_a3b/export.py` `mm_spec`).
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct MmSpec {
    pub image_token_id: i32,
    pub vision_start_token_id: i32,
    pub vision_end_token_id: i32,
    /// Rotary frequencies per axis (T, H, W), interleaved (`crate::mrope::freq_axis`).
    pub mrope_section: Vec<usize>,
    /// Resident names of the 1-D rotary tables `[max_pos, n_freq]` fp32 (cos, sin).
    #[serde(default = "rope_tables")]
    pub rope_tables: Vec<String>,
    /// Resident name and rows of the encoder cache `[rows, hidden]` bf16.
    #[serde(default = "enc_cache")]
    pub enc_cache: String,
    pub enc_cache_rows: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub merge_size: usize,
    pub min_pixels: usize,
    pub max_pixels: usize,
    pub image_mean: Vec<f32>,
    pub image_std: Vec<f32>,
    pub num_position_embeddings: usize,
    pub head_dim: usize,
    pub rope_theta: f64,
    /// Patch counts the loaded encoder programs take (filled in by the executor; an image of another
    /// size is rejected).
    #[serde(default)]
    pub encoder_patches: Vec<usize>,
}

fn rope_tables() -> Vec<String> {
    vec!["cos_table".into(), "sin_table".into()]
}
fn enc_cache() -> String {
    "enc_cache".into()
}

impl MmSpec {
    pub fn vision_cfg(&self) -> crate::vision::VisionCfg {
        let three = |v: &[f32]| [v[0], v[1], v[2]];
        crate::vision::VisionCfg {
            patch: self.patch_size,
            temporal: self.temporal_patch_size,
            merge: self.merge_size,
            in_channels: 3,
            min_pixels: self.min_pixels,
            max_pixels: self.max_pixels,
            mean: three(&self.image_mean),
            std: three(&self.image_std),
            grid_side: (self.num_position_embeddings as f64).sqrt().round() as usize,
            head_dim: self.head_dim,
            rope_theta: self.rope_theta,
        }
    }

    /// The Qwen4-35B-A3B values (tests).
    pub fn qwen4(enc_cache_rows: usize) -> Self {
        MmSpec {
            image_token_id: 248056,
            vision_start_token_id: 248053,
            vision_end_token_id: 248054,
            mrope_section: vec![11, 11, 10],
            rope_tables: rope_tables(),
            enc_cache: enc_cache(),
            enc_cache_rows,
            patch_size: 16,
            temporal_patch_size: 2,
            merge_size: 2,
            min_pixels: 65536,
            max_pixels: 16777216,
            image_mean: vec![0.5; 3],
            image_std: vec![0.5; 3],
            num_position_embeddings: 2304,
            head_dim: 72,
            rope_theta: 10000.0,
            encoder_patches: vec![784],
        }
    }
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
