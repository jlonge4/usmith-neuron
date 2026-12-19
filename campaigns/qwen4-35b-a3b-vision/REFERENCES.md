# Qwen4-35B-A3B vision: prior Neuron work that applies to us

Read on 2026-12-15 from fresh public clones. "(inferred)" marks what was not read directly. Two reading
subagents covered sections 4-8; their claims were spot-checked against source (noted per section).

| repo | HEAD |
|---|---|
| vllm-project/vllm-neuron | 31403d81b8 |
| aws-neuron/neuronx-distributed-inference (NxDI) | 5b509a8996 |
| sgl-project/sglang-neuron | 4e2432622b |
| terrificdm/mimo-v2.6-flash-sglang-neuron | c7c8655d12 |
| aws-neuron/nki-library (nkilib) | 7c9c5314a9 |
| transformers (local wheel) | 5.27.1 |

Every entry in `campaign.yaml: references` exists. The NxDI entry `models/qwen3_vl` is at
`src/neuronx_distributed_inference/models/qwen3_vl`; `models/llama4` is at the same prefix.

## 0. The model: transformers `models/qwen4_moe` (`modeling_qwen4_moe.py` 1707-2027, 2217-2410)

- Patch embed: `Conv3d(3, 1152, kernel=stride=(2, 16, 16), bias)`. On a flat `[n, 1536]` pixel row this is one
  matmul `[1536, 1152]` plus bias. Flatten order is (C, T, P, P).
- Position embedding: `nn.Embedding(2304, 1152)`, a 48 x 48 grid. Each image gets 4 bilinear taps
  (`align_corners=True`, border clamp) per patch from `vision_utils.get_vision_interpolation_indices_and_weights`,
  in spatial-merge-block order. Added to the patch embedding before block 0.
- 2D RoPE (`Qwen4MoeVisionRotaryEmbedding`, rope type `axial`): 18 inverse frequencies over head_dim/2 = 36;
  row id times freqs, then column id times freqs, `[n, 36]`, then `cat(f, f)` to 72. rotate_half over the full
  head dim, computed in fp32 and cast back. theta comes from `rope_parameters` (transformers default 10000;
  the checkpoint config was not read).
- Block: `x + attn(LN1(x))`, `x + mlp(LN2(x))`. LayerNorm with bias, eps 1e-6. `qkv` Linear 1152 -> 3456 with
  bias, reshaped `(n, 3, 16, 72)`; `proj` Linear with bias. MLP fc1 1152 -> 4304, `gelu_pytorch_tanh`, fc2 back,
  both with bias. Attention is bidirectional within each image (`cu_seqlens`), scale 72^-0.5.
- Merger (`use_postshuffle_norm=False`): LayerNorm(1152) per patch, view `[n/4, 4608]`, fc1 4608 -> 4608,
  `nn.GELU()` (erf, not tanh), fc2 4608 -> 2048. One merger, no deepstack.
- Splice: `get_placeholder_mask` finds `input_ids == 248056`, checks the count equals the feature rows, and
  `masked_scatter`s the image rows into `inputs_embeds`.
- PLE uses the original `input_ids`, so image positions hash the placeholder id 248056
  (`ple_input_ids = input_ids`, line ~2353). The engine must build `ple_rows` from the placeholder tokens.
- Text positions are M-RoPE: `get_rope_index` gives image tokens (t, h + start, w + start) on the merged
  grid, and text tokens continue from `max + 1`. The text rotary interleaves T, H, W by `mrope_section`
  (`recomposition_frequencies`).
- Processor: `AutoProcessor` maps `qwen4_moe` to `Qwen3VLProcessor` with `Qwen2VLImageProcessor` (torchvision)
  or `Qwen2VLImageProcessorPil`. `smart_resize` rounds each side to the nearest multiple of 32
  (patch x merge) within min/max pixels, bicubic, rescale 1/255, normalize, then `patchify`: order
  `(gh/2, gw/2, 2, 2, C, T, P, P)`, one image broadcast to T = 2. Class defaults are CLIP mean/std and
  patch 14; the checkpoint overrides them.
- Checkpoint `preprocessor_config.json` (fetched 2026-12-15, not committed): `image_processor_type`
  `Qwen2VLImageProcessorFast` (the torchvision backend), patch 16, temporal 2, merge 2, mean = std =
  [0.5, 0.5, 0.5], `size.shortest_edge` 65536 (min pixels, 256 x 256), `size.longest_edge` 16777216 (max
  pixels). `processor_class` is remote code `processing_qwen4.Qwen4VLProcessor` (not read; it sets the chat
  template and token expansion, not the pixels). Checkpoint `config.json` vision_config equals GOAL's,
  `deepstack_visual_indexes` is empty, and there is no vision rope_theta (transformers default 10000).
- 448 x 448 gives a 28 x 28 grid: 784 patches and 196 image tokens.

## 1. `engines/qwen4_35b_a3b` (the text engine this campaign extends)

- No vision code. `engine.build_programs` builds decode, prefill and mixed programs only.
- `kernels/step.py` `prep()` gathers `embed[tokens]` and `cos_table[positions]` / `sin_table[positions]` on
  device with nkilib `gather`. Positions are 1-D, so text RoPE is single-axis today.
- Image prompts need two changes in the text programs:
  - an image-embedding splice after `prep()`;
  - per-token rotary input (M-RoPE cos/sin, or 3-axis position ids) in place of the 1-D table gather.
- `hf_map.py` maps only text weights (`embed_tokens`, `layers.*`, `hyper_connection_mixer`, `lm_head`). The
  `visual.*` weights need a new map.
- The hyper-connection residual starts from `hc_expand(embed)`. Spliced image rows must enter before
  `hc_expand`, like token embeddings (`engines/qwen4_35b_a3b/model.py` `_embed`).

## 2. nkilib (`src/nkilib_src/nkilib/core`)

- `attention/attention_cte.py`: non-causal (`causal_mask=False`) and sequence packing (`bound_min`/`bound_max`,
  per query `[B, S, 1]`, not compatible with prefix caching).
  - Head dim up to 128 (72 fits). Q is processed in 128-row groups; tuned for q length above ~256.
  - This is the kernel vllm-neuron and sglang-neuron use for the Qwen3-VL ViT.
- `qkv/qkv.py`: fused `LAYER_NORM` (gamma + `layer_norm_bias`) plus QKV matmul plus bias. This covers LN1 + qkv.
- `mlp/mlp.py` `mlp_cte` covers LN2 + fc1 + bias + GELU + fc2 + bias + residual in one kernel:
  - `skip_gate_proj=True` applies the activation to the up projection (`mlp_cte_basic_projection.py:996`);
  - `normalization_type=LAYER_NORM` with `normalization_bias_tensor`;
  - `activation_fn=GELU_Tanh_Approx`;
  - `fused_add_tensor` adds the residual.
- `output_projection` covers proj with bias.
- The only LayerNorm subkernel is `layernorm_tkg`. The merger LayerNorm needs its own kernel, or fusion into
  merger fc1.
- At TP8 the per-rank fc1 width is 538 (4304 / 8; it divides, but is not a multiple of 128). Expect a ragged
  last tile.

## 3. vllm-neuron `docs/design/multimodal/*` and `vllm_neuron/model/qwen3_vl`

Checked by us: the erf GELU (`vision_encoder_bf16.py:56,152`) and the DP default
(`docs/design/parallelism/encoder_parallelism.md:36-44`).

- **Sharding:** the encoder has its own TP and DP with `tp * dp == world`.
  - Default is TP1, DP = world (full DP). DP splits packed attention blocks across ranks; each rank holds
    full weights; one `all_gather` after the merger.
  - Under TP: heads, MLP intermediate and both merger fcs are sharded, with 2 all-reduces per block plus 1
    in the merger. Bias is added after the all-reduce. There is no sequence parallelism.
  - The 32B tutorial recommends DP for multi-image throughput and TP for one image at low latency. No
    encoder timings are published for either.
- **Attention / buckets:** `NF.flash_attention`, which wraps nkilib `attention_cte`, with `causal_mask=False`
  and per-query bounds.
  - Images are first-fit-decreasing packed into `[num_blocks, block_size]`. Block size is padded to a
    multiple of 128 (`_ATTN_SEQ_ALIGN`); pad rows get bound 0/0.
  - Graphs are `encoder_graph_shapes` pairs. The planner prices the ladders: at d=1152 and I=4304,
    attention is 13% of the tower at a 1024 block and 55% at 8192.
- **RoPE / position embedding:** computed on the host.
  - The fp32 cos/sin `[n, hd]` are cast to bf16 on device.
  - The 4-corner indices and weights come from the host; the device does the embedding gather and the
    weighted sum.
- **Merger:** LayerNorm(1152), 2x2 view to 4608, fc1, GELU, fc2. The four rows to merge are already adjacent
  in processor order.
- **Parity trap:** their MLP and merger use erf GELU even though `hidden_act` is `gelu_pytorch_tanh`. Qwen4's
  MLP needs tanh and its merger needs erf (section 0).
- **Splice:** the encoder writes its rows into an HBM cache buffer aliased in place (no device-to-host copy).
  - The prefill graph takes `encoder_slot_mapping[T]`: one int per position, and text positions get a value
    of at least num_slots.
  - An NKI gather/scatter in 128-row tiles runs after `embed_tokens`.
- **Encoder cache:** one HBM buffer `[num_blocks, cache_block_size, out_dim]`; the last block is scratch.
  - Keyed by multimodal hash and evicted by vLLM's `EncoderCacheManager`.
  - Sized by `max_num_batched_tokens` and subtracted from the KV budget.
  - Reason for keeping it on device: an eager gather of 30 images took 291-503 ms, and a CPU round trip left
    a 354 ms gap.
- **Preprocessing:** the upstream HF/vLLM `Qwen3VLMultiModalProcessor`, unchanged.
- **M-RoPE (`mrope.md`):** two inputs per step, sequential `positions [T]` and `rotary_position_ids [3, T]`.
  Decode uses `delta + context_len` on all three axes.
- **Recipe:** 32B at TP4, LNC2 on trn2.48xlarge; `encoder_graph_shapes [[2048, 4]]`, about 8 images at
  448 x 448.
- **Does not transfer:** deepstack (fat_dim, per-layer adds), the erf MLP GELU, and the vLLM scheduler
  plumbing.

## 4. vllm-neuron `docs/model-recipes/qwen3-vl.md`

- Covered with section 3. It is the closest released Qwen VL path on Neuron.
- The recipe and the tutorial give configuration only. They have no encoder ms and no TTFT for a single
  448 x 448 image.

## 5. NxDI `models/qwen3_vl`

Checked by us: attention kernel disabled (`modeling_qwen3_vl.py:140-155`) and the 2B contrib table
(`contrib/models/Qwen3.5-2B/README.md:260-262`).

- **Sharding:** the ViT is TP at the text degree (TP16 at LNC2 in the example).
  - qkv/o, MLP fc1 column / fc2 row, and merger fc1 / fc2 are sharded.
  - Patch embed and LayerNorms are replicated.
- **Attention:** `attn_kernel_enabled` and `mlp_kernel_enabled` are forced off for the vision model, which
  runs native matmul + mask + softmax. The non-causal block mask "is not supported by kernel yet".
- **Buckets:** on total pre-merge patches, all images in one sequence (example 1024 / 2048 / 16384).
  - Pads are zero pixels with position id -1.
  - The mask is block-diagonal per image.
- **RoPE / position embedding:** on the host (`fast_pos_embed_interpolate` with 4 bilinear taps, then
  `rot_pos_emb`), so buckets depend only on sequence length.
- **Merger:** LayerNorm, fc1 4608, GELU, fc2. The output is padded to the text length.
- **Splice:** `scatter_by_index_put` inside the context-encoding graph. Pad slots point at `pad_limit - 1`.
  The vision output stays on device.
- **Encoder cache:** none.
- **Preprocessing:** the HF processor via `apply_chat_template`.
- **Tests:** a 4-layer vision parity test vs HF at rtol 1e-2.
- **Measured** (Qwen3.5-2B contrib, trn2, TP8 text, one 1024 x 1024 image, bucket 4096, LNC not stated):

  | vision TP | ViT alone | E2E TTFT |
  |---|---|---|
  | TP1 | 308 ms | 526 ms |
  | TP2 | 198 ms | not given |
  | TP4 | 101 ms | 318 ms |

  This is the only measured encoder-TP scaling in the references, and it has no TP8 point.
  - (inferred) Their ViT runs with no attention or MLP kernel, so these times are far above any roofline.
- Qwen3.5-35B-A3B contrib (from the text study): 512 x 512 TTFT 1037 ms. Vision is a separate NEFF per
  patch bucket with no TP; patch embed and position interpolation run on the CPU.

## 6. NxDI `models/llama4`

- **Sharding:** the vision encoder is its own application. The example is TP16 x DP4 over 64 ranks at LNC2.
  - DP scatters image chunks and all-gathers at the end.
  - The final projection is a plain replicated Linear.
- **Buckets:** fixed 577-token chunks; buckets in chunk counts `[8, 28, 88]`.
- **Position handling:** a constant `freq_cis` for the fixed resolution, and the position embedding is
  resampled once at load. It needs no per-image interpolation, so this does not transfer.
- **Splice:** the same `scatter_by_index_put`. Text-only steps pass dummy vision inputs so the graph
  signature stays fixed.
- **Encoder cache:** none.
- **Preprocessing:** HF `AutoProcessor`.

## 7. sglang-neuron `docs/model-recipes`

- No LLM recipe serves image input. `qwen35-radix.md:63`: "The catalog does not serve the multimodal
  architecture."
- The only Qwen3-VL ViT in the tree conditions the MiniMax-H3 diffusion model
  (`diffusion/models/minimax_h3/encoders.py`).
  - **Sharding:** TP8 at LNC2 with 2 heads per rank, the same split as our TP8 option. qkv column / proj row
    + all-reduce, MLP and merger the same way.
  - **Attention:** nkilib `attention_cte`, non-causal, one keyframe per call at the exact patch count, no
    mask.
  - **RoPE / position embedding:** host cos/sin and bilinear taps; the device does the gather and the
    weighted sum.
  - **Preprocessing:** the HF `Qwen3VLProcessor`.
  - **Precision:** the tower runs in FP32.
  - No ViT timings.

## 8. terrificdm/mimo-v2.6-flash-sglang-neuron

Checked by us: `docs/limitations.md:91-96`.

- **Sharding:** TP64 x EP64, LNC2. Vision weights are stored as 1/TP row shards, but the graph all-gathers
  each weight before its matmul, so every rank computes the whole tower ("equivalent to DP encoder").
  - Buckets divisible by tp x 64 run sequence parallel: K/V all-gathered per block, rows all-gathered at the
    end.
- **Attention / buckets:** nkilib `attention_cte` with per-query bounds on full-attention blocks; Q padded to
  a multiple of 128.
  - Buckets of 1024 / 4096 / 16384 / 32768 patches.
  - Frame groups start at multiples of 64.
- **RoPE:** host cos/sin. No learned position interpolation.
- **Merger:** LayerNorm, Linear, exact GELU in FP32, Linear, no bias.
- **Encoder cache:** a device `enc_cache [R, H]` bf16 in 512-row blocks, keyed by item hash with LRU.
  - The encoder writes with `index_copy_`.
  - An oversize item returns HTTP 400.
- **Splice:** in the prefill graph, `where(mm_rows >= 0, enc_cache[mm_rows], embed(token))`. It works across
  chunks and on radix prefix hits.
- **Preprocessing:** SGLang's own MiMo processor.
- **Parity:** the error ratio vs FP32 per vision bucket is 0.95-1.11, with a limit of 1.2.
- **Perf:** image TTFT median 1.25 s vs 0.22 s for their vLLM-Neuron port, with the cause not located. No
  separate encoder time.

## What we should copy / avoid

- **Layout:** the references split. vllm-neuron defaults to DP (one replica per core) for throughput. NxDI,
  MiniMax-H3 and vllm-neuron's low-latency setting use TP. Nobody published encoder ms at TP8, so the choice
  rests on our entitlement (STATUS.md, `entitle/`).
- **Kernels:** nkilib `qkv` (LN fused), `attention_cte` (non-causal, bounds), `mlp_cte` (LN, skip_gate, tanh
  GELU, biases, fused residual) and `output_projection`. NxDI's native-matmul ViT is the thing to avoid.
- **Host:** cos/sin `[n, 72]` fp32 and 4 bilinear taps per patch, both in merge-block order. The device
  gathers 4 position rows and sums them. Patch embed runs on device as one matmul (cheap).
- **Packing:** multiples of 128 per block. One 784-patch image alone pads to 896: 14% more rows through
  every layer and 31% more attention work. Packing several images per block with bounds masks amortizes the
  pad.
- **Splice:** a slot-mapping input (one int per prompt position, text = out of range) gathered from an HBM
  encoder cache that the encoder writes in place. It must happen before `hc_expand`.
- **PLE:** n-gram hashing over the placeholder id 248056 at image positions.
- **M-RoPE:** the text programs need per-token rotary input for image prompts. Decode uses `delta + len`.
- **GELU:** tanh in the MLP, erf in the merger. Do not copy vllm-neuron's erf MLP.
- **Masking:** -65504 instead of -inf for any bf16 mask fill (NxDI, text study).
- **Avoid:** 2x2 tiling of oversize images (changes outputs), CPU round trips between the encoder and
  prefill, and a vision graph whose signature changes on text-only steps.
- **Processor parity (goal 3):** HF has two backends (torchvision and PIL) with different resize code. Pick
  one, record it, and test bit-exactness against that backend.
