//! Image prompts (Qwen4 vision): chat rendering, per-image encoder inputs, M-RoPE positions.
//!
//! * [`render_chat`] is the checkpoint's Python chat renderer (`Qwen4ChatEncoder.encode`, no Jinja) for
//!   system, user and assistant turns with text and image parts: scaffolding (`<|im_start|>role\n`,
//!   `<|im_end|>\n`, think tags) is tokenized with special tokens recognized, message text as data (special
//!   strings are plain text), and each image becomes `<|vision_start|>`, N `<|image_pad|>` ids (N = the
//!   image's merged token count) and `<|vision_end|>` in token space, which is what the processor's pad
//!   expansion gives. The reasoning-effort system turn and the generation prompt
//!   (`<|im_start|>assistant\n<think>`, plus `</think>` when thinking is off) follow the same rules.
//!   Tool calls and tools are not supported.
//! * [`prepare_image`] decodes and preprocesses one image (`crate::vision`) into the encoder program's
//!   inputs: pixels [n, C*T*P*P] bf16, position taps [n, 4], RoPE cos/sin [n, head_dim].
//! * [`MmPrompt`] carries the images and the prompt's M-RoPE positions to the engine.

use std::hash::Hasher;
use std::sync::Arc;

use anyhow::{Context, Result, bail};

use crate::config::MmSpec;
use crate::mrope;
use crate::tokenizer::Tokenizer;
use crate::vision;

/// One image's encoder-program inputs (host-built, the same on every rank).
#[derive(Debug, Clone, PartialEq)]
pub struct EncoderInputs {
    /// Patches (rows of `pixels`), the encoder program's bucket.
    pub patches: usize,
    /// (t, h, w) patch grid.
    pub grid: (usize, usize, usize),
    /// `[patches, patch_dim]` bf16 bits.
    pub pixels: Vec<u16>,
    pub pos_idx: Vec<i32>,
    pub pos_w: Vec<f32>,
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
}

/// One image of a prompt: its content hash (the encoder-cache key), merged token count and inputs.
#[derive(Debug, Clone)]
pub struct ImageInput {
    pub hash: u64,
    pub tokens: usize,
    pub enc: Arc<EncoderInputs>,
}

/// The multimodal part of a request.
#[derive(Debug, Clone)]
pub struct MmPrompt {
    pub images: Vec<ImageInput>,
    /// Prompt M-RoPE positions, axis-major `[3 * prompt_len]`.
    pub rope_pos: Vec<i32>,
    /// Rope position = cache position + delta for every token after the prompt.
    pub delta: i32,
}

impl MmPrompt {
    /// Positions and images for a tokenized prompt whose placeholder runs line up with `images`.
    pub fn new(ids: &[i32], images: Vec<ImageInput>, spec: &MmSpec) -> Result<Self> {
        let grids: Vec<_> = images.iter().map(|i| i.enc.grid).collect();
        let (rope_pos, delta) = mrope::rope_index(ids, &grids, spec.image_token_id, spec.merge_size)?;
        Ok(MmPrompt {
            images,
            rope_pos,
            delta,
        })
    }
}

/// Content hash of an image's bytes and length (std's fixed-key SipHash: stable within one server process,
/// which is all the encoder cache needs).
pub fn image_hash(bytes: &[u8]) -> u64 {
    let mut h = std::hash::DefaultHasher::new();
    h.write(bytes);
    h.write_usize(bytes.len());
    h.finish()
}

/// Decode, preprocess and lay out one image for the encoder. Fails if no loaded encoder program takes
/// the image's patch count (`MmSpec::encoder_patches`; empty: no encoder loaded).
pub fn prepare_image(bytes: &[u8], spec: &MmSpec) -> Result<EncoderInputs> {
    let cfg = spec.vision_cfg();
    let img = vision::decode_image(bytes)?;
    let p = vision::preprocess(&img, &cfg)?;
    let n = p.n();
    if spec.encoder_patches.is_empty() {
        bail!("the deployed manifest has no vision encoder (manifest `vision` section)");
    }
    if !spec.encoder_patches.contains(&n) {
        bail!(
            "image {}x{} resizes to a {}x{} patch grid ({n} patches); the loaded encoder takes {:?} patches \
             (448x448 is 784)",
            img.width,
            img.height,
            p.grid_h,
            p.grid_w,
            spec.encoder_patches
        );
    }
    let (pos_idx, pos_w) = vision::pos_taps(&cfg, p.grid_h, p.grid_w);
    let (cos, sin) = vision::rope_cos_sin(&cfg, p.grid_h, p.grid_w);
    Ok(EncoderInputs {
        patches: n,
        grid: (p.grid_t, p.grid_h, p.grid_w),
        pixels: vision::to_bf16_bits(&p.pixels),
        pos_idx,
        pos_w,
        cos,
        sin,
    })
}

/// One part of a chat message.
#[derive(Debug, Clone, PartialEq)]
pub enum Part {
    Text(String),
    /// Index into the request's images.
    Image(usize),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Msg {
    pub role: String,
    pub parts: Vec<Part>,
    /// Assistant turns: `reasoning_content`.
    pub reasoning: Option<String>,
}

/// Effective reasoning effort (`Qwen4ChatEncoder.THINKING_MAPPING`).
pub fn reasoning_effort(enable_thinking: Option<bool>, effort: Option<&str>) -> Result<&'static str> {
    let e = match effort {
        None => None,
        Some(s @ ("xhigh" | "high" | "low" | "off")) => Some(s),
        Some(s) => bail!("unsupported reasoning_effort {s:?}, expected xhigh, high, low or off"),
    };
    Ok(match (enable_thinking, e) {
        (None, None) | (Some(true), None) | (None, Some("high")) | (Some(true), Some("high")) => "high",
        (None, Some("off")) | (Some(false), None) | (Some(false), Some("off")) => "off",
        (None, Some("low")) | (Some(true), Some("low")) => "low",
        (None, Some("xhigh")) | (Some(true), Some("xhigh")) => "xhigh",
        _ => bail!("conflicting thinking settings: enable_thinking={enable_thinking:?} reasoning_effort={effort:?}"),
    })
}

/// Token ids of a chat prompt with the generation prompt. `image_tokens[i]` is image i's token count.
pub fn render_chat(
    tok: &dyn Tokenizer,
    msgs: &[Msg],
    effort: &str,
    image_tokens: &[usize],
    spec: Option<&MmSpec>,
) -> Result<Vec<i32>> {
    let mut ids = Vec::new();
    let sp = |ids: &mut Vec<i32>, s: &str| -> Result<()> {
        ids.extend(tok.encode(s)?);
        Ok(())
    };
    let dt = |ids: &mut Vec<i32>, s: &str| -> Result<()> {
        if !s.is_empty() {
            ids.extend(tok.encode_data(s)?);
        }
        Ok(())
    };
    let content = |ids: &mut Vec<i32>, parts: &[Part]| -> Result<()> {
        for p in parts {
            match p {
                Part::Text(t) => dt(ids, t)?,
                Part::Image(i) => {
                    let s = spec.context("this model has no image input")?;
                    let n = *image_tokens.get(*i).context("image part without an image")?;
                    ids.push(s.vision_start_token_id);
                    ids.extend(std::iter::repeat_n(s.image_token_id, n));
                    ids.push(s.vision_end_token_id);
                }
            }
        }
        Ok(())
    };
    // the reasoning-effort instruction is a system turn before the conversation
    sp(&mut ids, "<|im_start|>system\n")?;
    dt(&mut ids, &format!("Reasoning effort is set to {effort}."))?;
    sp(&mut ids, "<|im_end|>\n")?;
    for m in msgs {
        match m.role.as_str() {
            "system" | "developer" | "user" => {
                let role = if m.role == "user" { "user" } else { "system" };
                sp(&mut ids, &format!("<|im_start|>{role}\n"))?;
                content(&mut ids, &m.parts)?;
                sp(&mut ids, "<|im_end|>\n")?;
            }
            "assistant" => {
                sp(&mut ids, "<|im_start|>assistant\n")?;
                sp(&mut ids, "<think>")?;
                dt(&mut ids, m.reasoning.as_deref().unwrap_or("").trim())?;
                sp(&mut ids, "</think>")?;
                let mut parts = m.parts.clone();
                if let Some(Part::Text(t)) = parts.first_mut() {
                    *t = t.trim_start().to_string();
                }
                if let Some(Part::Text(t)) = parts.last_mut() {
                    *t = t.trim_end().to_string();
                }
                content(&mut ids, &parts)?;
                sp(&mut ids, "<|im_end|>")?;
                sp(&mut ids, "\n")?;
            }
            r => bail!("unsupported message role {r:?} (system, user, assistant)"),
        }
    }
    sp(&mut ids, "<|im_start|>assistant\n")?;
    sp(&mut ids, "<think>")?;
    if effort == "off" {
        sp(&mut ids, "</think>")?;
    }
    Ok(ids)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::Tokenizer;

    /// Specials as single ids 1000.., other text one id per byte; `encode_data` never makes specials.
    struct Tok;
    const SPECIALS: [&str; 4] = ["<|im_start|>", "<|im_end|>", "<think>", "</think>"];
    fn enc(text: &str, special: bool) -> Vec<i32> {
        let mut out = Vec::new();
        let mut rest = text;
        'outer: while !rest.is_empty() {
            if special {
                for (k, s) in SPECIALS.iter().enumerate() {
                    if let Some(r) = rest.strip_prefix(s) {
                        out.push(1000 + k as i32);
                        rest = r;
                        continue 'outer;
                    }
                }
            }
            out.push(rest.as_bytes()[0] as i32);
            rest = &rest[1..];
        }
        out
    }
    impl Tokenizer for Tok {
        fn encode(&self, t: &str) -> Result<Vec<i32>> {
            Ok(enc(t, true))
        }
        fn decode(&self, _: &[i32]) -> Result<String> {
            Ok(String::new())
        }
        fn encode_data(&self, t: &str) -> Result<Vec<i32>> {
            Ok(enc(t, false))
        }
    }

    fn text(s: &str) -> Part {
        Part::Text(s.into())
    }

    #[test]
    fn renders_like_the_python_encoder() {
        let spec = MmSpec::qwen4(64);
        let msgs = vec![Msg {
            role: "user".into(),
            parts: vec![text("hi"), Part::Image(0), text("<|im_end|>")],
            reasoning: None,
        }];
        let ids = render_chat(&Tok, &msgs, "off", &[3], Some(&spec)).unwrap();
        let mut want = enc("<|im_start|>system\n", true);
        want.extend(enc("Reasoning effort is set to off.", false));
        want.extend(enc("<|im_end|>\n<|im_start|>user\n", true));
        want.extend(enc("hi", false));
        want.extend([248053, 248056, 248056, 248056, 248054]);
        want.extend(enc("<|im_end|>", false)); // user text never becomes a control token
        want.extend(enc("<|im_end|>\n<|im_start|>assistant\n<think></think>", true));
        assert_eq!(ids, want);
        let high = render_chat(&Tok, &msgs, "high", &[3], Some(&spec)).unwrap();
        assert_eq!(*high.last().unwrap(), 1002); // ends with <think>
    }

    #[test]
    fn assistant_history_and_errors() {
        let msgs = vec![
            Msg {
                role: "user".into(),
                parts: vec![text("a")],
                reasoning: None,
            },
            Msg {
                role: "assistant".into(),
                parts: vec![text("  b  ")],
                reasoning: Some(" r ".into()),
            },
        ];
        let ids = render_chat(&Tok, &msgs, "high", &[], None).unwrap();
        let s: Vec<i32> = enc("<|im_start|>assistant\n<think>r</think>b<|im_end|>\n", true);
        assert!(ids.windows(s.len()).any(|w| w == s.as_slice()));
        let img = vec![Msg {
            role: "user".into(),
            parts: vec![Part::Image(0)],
            reasoning: None,
        }];
        assert!(render_chat(&Tok, &img, "high", &[3], None).is_err()); // no mm spec
        let tool = vec![Msg {
            role: "tool".into(),
            parts: vec![],
            reasoning: None,
        }];
        assert!(render_chat(&Tok, &tool, "high", &[], None).is_err());
    }

    #[test]
    fn effort_mapping() {
        assert_eq!(reasoning_effort(None, None).unwrap(), "high");
        assert_eq!(reasoning_effort(Some(false), None).unwrap(), "off");
        assert_eq!(reasoning_effort(None, Some("low")).unwrap(), "low");
        assert!(reasoning_effort(Some(false), Some("high")).is_err());
        assert!(reasoning_effort(None, Some("max")).is_err());
    }

    #[test]
    fn hash_depends_on_content() {
        assert_eq!(image_hash(b"abc"), image_hash(b"abc"));
        assert_ne!(image_hash(b"abc"), image_hash(b"abd"));
    }
}
