# STATUS: qwen4-35b-a3b-vision

## Phase

Step 0 done on CPU, 2026-12-15: all 8 references inspected (REFERENCES.md, `init_refs.json`) and the
encoder entitled at every layout. The human answered the step 0 questions the same day (Decisions below).
PR #26 (measured collective latency) merged into main and was merged into this branch; the entitlement
below uses it. CPU kernel phase in progress: the per-rank encoder pieces match the reference kernels in
`nki.simulate`. No device work yet.

## Decisions (human, 2026-12-15)

1. Layout: encoder TP8 for 1 image per request. TP2 x 4 is out of scope for now. It entitles 5.38 ms
   against TP8's 6.40 ms at 4 images, so revisit it if batched images matter.
2. Python deps: the campaign venv stays as it is (it carries the renamed NKI simulator wheel). Goldens and
   processor checks run in a separate venv with torch 2.15.0, torchvision 0.29.2 and transformers 5.27.1.
   Tests that need torch skip cleanly without it. The processor reference is the torchvision backend.
3. Checkpoint configs were fetched (configs only, not committed). The vision_config equals
   `vision_config.json`. There is no vision rope_theta, so the transformers default 10000 applies.
   Pixels: min 65536 (256 x 256) and max 16777216. mean = std = 0.5, not the CLIP class defaults.
   The checkpoint's remote `Qwen4VLProcessor` was read, not run: it only expands each `<|image_pad|>` to
   grid.prod() // 4 placeholder tokens. Pixels come from the in-library `Qwen2VLImageProcessor`.
4. Merger MLP: two matmuls with the erf GELU between them (option b). An output-width option in the
   vendored nkilib MLP would touch about 6 files and 3000 lines (tile info, projection, tensor IO,
   allocation, validation), so the fallback was used. Details in engine NOTES.md.
5. Link bandwidth: measure it in the next device session (plan below).

## Entitlement (trn2-lnc1; `usmith entitle --phase vision`, outputs in `entitle/`)

One image is 448x448 = 784 patches (196 tokens). Floors are for the busiest core. Roofs: BW 311 GB/s
measured, P 78.6 TF/s spec, link 640 GB/s spec, collective latency measured in-kernel at TP8 LNC1
(all_reduce 9.45 us, all_gather 4.75 us per op, `methodology/hw/trn2-lnc1.md`). Rerun 2026-12-15.

| layout | images | floor_ideal | W/core | Q mandatory/core | collectives | was (8 us AR) |
|---|---|---|---|---|---|---|
| TP8 (2 heads/rank) | 1 | **1.99 ms** | 94.4 GFLOP | 120 MB | 0.79 ms (55 all-reduce) | 1.91 ms |
| replicated (TP1 x 8) | 1 | 9.38 ms | 735.8 GFLOP | 893 MB | 0.01 ms | 9.37 ms |
| TP8 | 4 | **6.40 ms** | 377.6 GFLOP | 120 MB | 1.60 ms | 6.32 ms |
| replicated (1 image/core) | 4 | 9.38 ms | 735.8 GFLOP | 893 MB | 0.01 ms | 9.37 ms |
| TP4 x 2 | 4 | 5.72 ms | 372.1 GFLOP | 230 MB | 0.99 ms | 5.64 ms |
| TP2 x 4 (out of scope) | 4 | 5.38 ms | 369.3 GFLOP | 451 MB | 0.68 ms | 5.30 ms |

- TP8 at 1 image: TE 1.20 ms plus collectives 0.79 ms. Collectives are 40% of it, and their byte term
  still uses the spec link bandwidth.
- Replicated beats TP8 only at 6 or more simultaneous images. The ranking of layouts did not change.
- For scale, text prefill C1024 entitles to 30.9 ms ideal.
- Risks: per-rank matmuls are narrow (qkv 432 columns, fc1 538, proj 144 rows); 784 is not a multiple of 128.

## CPU kernel phase

`usmith brief --phase vision` generated at 1b8a268 (nodes v0.norm1 to merger.fc2). Kernels in
`engines/qwen4_35b_a3b/kernels/` (nkilib from nki-library 7c9c5314a9 on PYTHONPATH), NKI 0.7.0b1 simulator,
bf16, rel error vs the NumPy reference kernels:

| piece | kernels | rel err |
|---|---|---|
| LN1 + qkv + bias + 2D RoPE | nkilib `qkv` (LAYER_NORM, fused_rope) | 3.4e-3 |
| attention + proj, 1 image | `attention_cte` non-causal + `output_projection_cte` | 2.2e-3 |
| attention, packed [784, 784] / [256, 64, 784] | per-image `bound_min`/`bound_max` | 2.2e-3 / 2.4e-3 |
| LN2 + MLP, 8 ranks summed | vendored nkilib CTE MLP, tanh GELU (`vit_mlp.py`) | 3.9e-3 |
| merger LN + fc1 + erf GELU + fc2 | new LN kernel, `qkv` as GEMM, `output_projection_cte` | 3.5e-3 |

- Attention: the 72^-0.5 scale is folded into the q weights and bias on the host, because the bounds path
  of `attention_cte` requires scale 1.0. Packed lengths are padded to a multiple of 128.
- `hf_map.vision_weights` maps HF `visual.*` names to the program weights of one rank.
- Golden: the reference kernels match an independent NumPy HF forward (`tests/test_vision_encoder.py`).
  Not yet matched against transformers `Qwen4MoeVisionModel`.
- Not done: patch embed and position embedding have no NKI kernel yet (host reference for now).

## Gates

`pytest -q tests`: 149 passed, 6 skipped (before the main merge). `ruff check .` clean. With nkilib on
PYTHONPATH, `engines/qwen4_35b_a3b/tests/test_vit_mlp.py` passes (2). The campaign gates have not been run.

## Next device session plan

- Measure the link bandwidth: all-reduce and all-gather at 1.8 MB and 7.2 MB, TP8 at LNC1 (the encoder's
  message sizes). Write the results to `roofs.json`.
- Compile the 27-block encoder at TP8 and profile one 784-patch image against its 1.99 ms entitlement.

## Next directions (CPU, simulate first)

1. Simulate test for the full attention block and the merger over 8 ranks (`tests/test_vit_block.py`).
2. Transformers golden in the golden venv: reference program vs `Qwen4MoeVisionModel`, and processor parity
   vs `Qwen2VLImageProcessor` (torchvision) with the checkpoint kwargs.
3. Full-encoder simulation vs the transformers output: 1 and 2 blocks as tests, 27 blocks once.
4. Patch embed as a GEMM kernel; text side splice, M-RoPE inputs and PLE placeholder rows.

## Questions for the human

None open.
