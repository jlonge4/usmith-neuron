# GOAL: Qwen4-35B-A3B vision on usmith (trn2.3xlarge, TP8, LNC1, BF16, images only)

Campaign `campaigns/qwen4-35b-a3b-vision/`. Builds on the text engine (`campaigns/qwen4-35b-a3b`):
same checkpoint, same text programs; adds the vision encoder and image inputs. Done when:

1. The vision encoder kernels (patch embed + position embedding, ViT block, 2x2 merger to 2048)
   match transformers' `qwen4_moe_vision` in `nki.simulate` at per-rank shapes (1 and 2 blocks),
   and the full 27-block encoder compiles.
2. On device, image embeddings for 3 test images match HF, and a prompt with one image plus text
   passes the same gate as the text model: device logits vs a fp32 HF reference no worse than
   bf16 HF vs fp32 (median and p90 rel L2, top-1 agreement), over the prefill positions.
3. Host preprocessing (resize to patch multiples, normalize, patch order) gives the same pixel
   tensor and image-token count as the HF processor, bit for bit.
4. The server accepts OpenAI chat completions with `image_url` (base64) content and passes the
   coherence checks (stream equals non-stream, usage exact, no failed steps). Benchmarked with
   the vllm-neuron 0.32 `vllm bench serve` client on one 448x448 image (196 image tokens) plus
   128 text tokens, OSL 256, c=1/4/8, reporting p90 TTFT/TPOT/ITL/E2E.

## Model (config.json vision_config, transformers `models/qwen4_moe`)

ViT: 27 blocks, hidden 1152, 16 heads, MLP 4304 (gelu tanh), patch 16, temporal patch 2,
2304 learned position embeddings, 2x2 spatial merge projected to 2048 (the text hidden size).
No deepstack. Tokens: vision_start 248053, image 248056, vision_end 248054. About 0.4 B params.

## Layout decision (made by entitlement in step 0, not here)

Encoder TP8 (heads 16 -> 2 per rank) vs one image per core replicated; pick by `usmith entitle`
on the encoder program at 784 patches.

## Out of scope

Video, multi-image prompts above 4 images, images above 1024x1024, MTP, FP8.
