# STATUS: qwen4-35b-a3b-vision

## Phase

Step 0 (project init) done on CPU, 2026-12-15 (GOAL approved 2026-12-15): all 8 references inspected
(REFERENCES.md, `init_refs.json`); encoder program added to the factory and entitled at both layouts.
Next: `usmith brief` for the CPU kernel work. No device work yet.

## Step 0 results

### References (REFERENCES.md)

- Every `campaign.yaml` reference exists. None is missing.
- Layout: no reference publishes encoder ms at TP8.
  - vllm-neuron defaults to one replica per core (DP) for throughput.
  - NxDI, MiniMax-H3 on sglang-neuron, and vllm-neuron's low-latency setting use TP.
  - The only measured scaling is NxDI Qwen3.5-2B, without kernels: one 1024x1024 image took 308 / 198 / 101 ms
    at vision TP1 / 2 / 4.
- Kernels: nkilib covers the ViT block: `qkv` (LayerNorm fused, bias), `attention_cte` (non-causal,
  `bound_min`/`bound_max`, d <= 128), `mlp_cte` (LayerNorm, `skip_gate_proj`, tanh GELU, biases, fused
  residual), `output_projection`. The merger LayerNorm needs its own kernel.
- Model facts that bind the engine:
  - The MLP uses tanh GELU and the merger uses erf GELU. vllm-neuron's MLP uses erf, so do not copy it.
  - PLE hashes the placeholder id 248056 at image positions.
  - Text positions become M-RoPE for image prompts. Today's text step gathers 1-D cos/sin tables.
  - Image rows must be spliced before `hc_expand`.

### Entitlement (factory change)

- New `usmith/models/vision.py`: a generic Qwen-VL-family ViT graph, `VisionConfig.from_hf`, layouts as
  replicas x vision TP.
- New `usmith/kernels/vision.py`: reference kernels with W/Q.
- New `usmith entitle --phase vision`.
- `tests/test_vision_encoder.py`: TP1 program equals an independent NumPy HF forward; sharded ranks equal TP1.
- Inputs: `entitle/vision_config.json` (GOAL values; rope_theta is the transformers default) on trn2-lnc1
  (BW 311 GB/s measured, P 78.6 TF/s spec, link 640 GB/s spec, all_reduce 8 us measured).

One image is 448x448 = 784 patches (196 tokens). Floors are for the busiest core:

| layout | images | patches/core | floor_ideal | W/core | Q mandatory/core | collectives | binding |
|---|---|---|---|---|---|---|---|
| TP8 (2 heads/rank) | 1 | 784 | **1.91 ms** | 94.4 GFLOP | 120 MB | 0.71 ms (55 all-reduce) | TE 1.20 ms + collectives |
| replicated (TP1 x 8) | 1 | 784 | 9.37 ms | 735.8 GFLOP | 893 MB | 0.01 ms (1 all-gather) | TE 9.36 ms |
| TP8 | 4 | 3136 | **6.32 ms** | 377.6 GFLOP | 120 MB | 1.52 ms | TE 4.80 ms + collectives |
| replicated (1 image/core) | 4 | 784 | 9.37 ms | 735.8 GFLOP | 893 MB | 0.01 ms | TE 9.36 ms |
| TP2 x 4 (extra) | 4 | 784 | 5.30 ms | 369.3 GFLOP | 451 MB | 0.60 ms | TE |
| TP4 x 2 (extra) | 4 | 1568 | 5.64 ms | 372.1 GFLOP | 230 MB | 0.90 ms | TE |

- All layouts are compute-bound (memory term 0.39 ms at TP8, 2.87 ms at TP1).
- Break-even: replicated beats TP8 only at 6 or more simultaneous images (8 images: TP8 12.2 ms vs 9.37 ms).
- For scale, text prefill C1024 entitles to 30.9 ms ideal (`../qwen4-35b-a3b/entitle`).

**Recommendation: encoder TP8.**
- The benchmark is one image per request at c = 1/4/8, so encoder time adds to TTFT.
- TP8 is 4.9x lower at 1 image and 1.5x lower at 4.
- It holds 120 MB of encoder weights per core instead of 893 MB.
- Its final all-reduce already leaves the image rows on every text rank, so it needs no all-gather.

Risks to measure:
- At 1 image, collectives are 37% of the floor. They are priced with the spec link bandwidth.
- Per-rank matmuls are narrow (qkv 432 columns, fc1 538, proj 144 rows).
- 784 is not a multiple of 128.

Outputs: `entitle/vision_N{784,3136}_tp{8,4,2,1}.txt`, plus JSON for TP8 and TP1.

## Gates

`pytest -q tests`: 148 passed, 6 skipped. `ruff check .` clean. No campaign gates run yet (no vision engine code).

## Next directions (CPU, simulate first)

1. Engine vision program:
   - `build_programs` gains `("vision", patches)` from `usmith.models.vision` at TP8;
   - `hf_map` for `visual.*` (qkv column split per head: q, k, v);
   - a torch golden vs `Qwen4MoeVisionModel` at 1 and 2 blocks.
2. NKI ViT block at TP8 per-rank shapes:
   - nkilib `qkv` (LN), `attention_cte` (non-causal, bounds), `output_projection` and `mlp_cte`, plus the
     merger;
   - `nki.simulate` at 1 and 2 blocks, rel <= 2e-2;
   - the 27-block compile is gated on a box.
3. Host preprocessing: resize, normalize and patch order bit-exact vs the HF processor; cos/sin and
   bilinear taps (`usmith.models.vision.rope_cos_sin`, `pos_taps`).
4. Text side:
   - a slot-mapped splice of image rows before `hc_expand`;
   - M-RoPE per-token rotary inputs (`delta + len` in decode);
   - PLE rows over placeholder ids.

## Questions for the human

1. Layout: confirm encoder TP8. GOAL names only TP8 vs replicated. A TP2 x 4 hybrid entitles lower at 4
   images (5.30 vs 6.32 ms) but higher at 1 image (5.30 vs 1.91 ms). Should it stay out of scope?
2. Processor parity (goal 3): transformers has two backends, torchvision (`Qwen2VLImageProcessor`) and PIL
   (`Qwen2VLImageProcessorPil`), with different resize code. Which one is the bit-exact reference?
3. Checkpoint config: `model_path` is `random-weights`. The checkpoint's `config.json` (vision
   `rope_theta`) and `preprocessor_config.json` (min/max pixels, mean/std, patch size) are needed for the
   goldens and for goal 3. May the campaign fetch those two files (configs only, no weights)?
4. Roofs: `roofs.json` has no measured all_gather latency and no measured link bandwidth. TP8 encoder
   collectives (55 all-reduces of 1.8-7.2 MB) are priced from spec. Measure on the next box session?
