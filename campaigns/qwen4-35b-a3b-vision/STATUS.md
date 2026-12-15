# STATUS: qwen4-35b-a3b-vision

## Phase

Step 0 done on CPU, 2026-12-15: all 8 references inspected (REFERENCES.md, `init_refs.json`) and the
encoder entitled at every layout. The human answered the step 0 questions the same day (Decisions below).
PR #26 (measured collective latency) merged into main and was merged into this branch; the entitlement
below uses it. CPU kernel phase: the full 27-block TP8 per-rank encoder matches transformers in
`nki.simulate` within bf16 rounding (below). No device work yet.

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
- Risks: per-rank matmuls are narrow (qkv 432 columns, fc1 538, proj 144 rows); 784 is not a multiple of 128.

## CPU kernel phase

`usmith brief --phase vision` generated at 1b8a268. Kernels in `engines/qwen4_35b_a3b/kernels/vit.py`
(nkilib from nki-library 7c9c5314a9 on PYTHONPATH), NKI 0.7.0b1 simulator, bf16, TP8 ranks summed:

| piece | kernels | rel err vs reference |
|---|---|---|
| patch embed + position embedding | nkilib `qkv` as GEMM; new 4-tap gather by indirect DMA | 2.3e-3 |
| attention block, 1 image / 784 + 256 packed | nkilib `qkv` (LN, bias, 2D RoPE), `attention_cte` (bounds), `output_projection_cte` | 3.1e-3 / 3.4e-3 |
| LN2 + MLP | vendored nkilib CTE MLP, tanh GELU | 3.9e-3 |
| merger LN + fc1 + erf GELU + fc2 | new LN, nkilib `qkv` as GEMM, new GELU, `output_projection_cte` | 3.5e-3 |

Full encoder in `nki.simulate` (`vit_sim.py`) vs transformers `Qwen4MoeVisionModel` fp32 on the same random
bf16 weights (`vit_golden.py`), with the residual rounded to bf16 between all-reduces:

| blocks | images | rel err vs transformers fp32 | transformers bf16 vs fp32 |
|---|---|---|---|
| 1 | 784 | 5.22e-3 | 5.27e-3 |
| 2 | 784 + 256 packed | 6.03e-3 | 6.05e-3 |
| 27 | 784 | 1.13e-2 | 1.14e-2 |

- The usmith reference program matches transformers at 2.1e-6 to 2.5e-6 (fp32), including TP8 ranks.
- Attention scale 72^-0.5 is folded into the q weights (the bounds path needs scale 1.0); packed lengths
  are padded to a multiple of 128.
- NEFF entry `vision_encode` (`kernels/vit_step.py`) traced whole for 2 blocks in the simulator (rank 0, other
  shards zeroed, collectives replaced): matches the reference. Remaining for goal 1: the 27-block compile.

## Gates

`pytest -q tests` 155 passed, 6 skipped; `ruff check .` and `usmith lint` (kernels) clean. Engine tests with
nkilib on PYTHONPATH: 39 passed, 5 skipped. Golden venv: `test_vision_golden.py`, `test_vision_encoder.py` and
`test_vision_export.py` pass. The campaign gates have not been run.

## Next device session plan (encoder; tools on this branch, all untested on device)

1. Lease the 8 cores and a port. Text export first, then
   `python -m engines.qwen4_35b_a3b.vision_export export <model> <ex>` (adds `rank*/vision/`, manifest `vision`).
2. `vision_export neff <ex> --blocks 2`, then the 27-block NEFF. Record compile time, NEFF size and memory.
3. `vit_device golden <model> g.npz <3 images, 448x448>` in the torch venv, then
   `vit_device device <ex> g.npz <work> --run <nrt_run_tp>`. Proposed gate (Question 1): rel L2 vs fp32
   HF <= 1.5 x bf16 HF vs fp32, all 8 ranks identical.
4. Profile one 784-patch image against the 1.99 ms entitlement; measure all-reduce at 1.8 MB and the link
   bandwidth (all-gather 7.2 MB) and write them to `roofs.json`.

## Next directions (encoder; serving side is on branch qwen4-vision-serve)

- Program and NEFF tensor names are fixed for the serving agent: inputs pixels, pos_idx, pos_w, cos, sin
  (cos/sin bf16 in the NEFF), output image_embeds. Changes go through the coordinator first.
- After the device check: specialize the encoder against its profile (largest loss first).

## Questions for the human

1. Image-embedding gate for goal 2 is not defined. Proposed: device rel L2 vs fp32 HF no worse than
   1.5 x the bf16 HF vs fp32 rel L2, per image (the logits gate keeps its own rule).
