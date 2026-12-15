# STATUS: qwen4-35b-a3b-vision

## Phase

Device phase on trn2.3xlarge, TP8 LNC1, 2026-12-15. The 27-block encoder NEFF passes the image-embedding
gate (Decision 6) on all 3 test images. It runs one 784-patch image in 14.22 ms against a 3.93 ms floor.
Step 0 and the CPU phase are done (CPU history in `CHANGELOG.md`). Next: profile and speed.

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
5. Link bandwidth: measured 2026-12-15, 78 GB/s per rank (Device results).
6. Image-embedding gate (goal 2): the text rule (`usmith.logits_gate.fp32_rule`) per image over its 196 rows:
   device median and p90 rel L2 vs fp32 HF no worse than bf16 HF's, and all 8 ranks identical.

## Entitlement (trn2-lnc1; `usmith entitle --phase vision`, outputs in `entitle/`)

One image is 448x448 = 784 patches (196 tokens). Floors are for the busiest core. Roofs: BW 311 GB/s
measured, P 78.6 TF/s spec, link 78 GB/s measured (ring model, bf16 all-reduce of 1.8 MB), collective
latency all_reduce 9.45 us, all_gather 4.75 us (`methodology/hw/trn2-lnc1.md`). Rerun 2026-12-15.

| layout | images | floor_ideal | W/core | Q mandatory/core | collectives | at 640 GB/s spec |
|---|---|---|---|---|---|---|
| TP8 (2 heads/rank) | 1 | **3.93 ms** | 94.4 GFLOP | 120 MB | 2.73 ms | 1.99 ms |
| TP4 x 2 | 1 | 4.79 ms | 186.0 GFLOP | 230 MB | 2.43 ms | |
| replicated (TP1 x 8) | 1 | 9.44 ms | 735.8 GFLOP | 893 MB | 0.08 ms | 9.38 ms |
| TP8 | 4 | 14.15 ms | 377.6 GFLOP | 120 MB | 9.35 ms | 6.40 ms |
| TP4 x 2 | 4 | 9.06 ms | 372.1 GFLOP | 230 MB | 4.33 ms | 5.72 ms |
| TP2 x 4 (out of scope) | 4 | 6.51 ms | 369.3 GFLOP | 451 MB | 1.82 ms | 5.38 ms |

- TP8 still wins at 1 image, but collectives are now 70% of its floor.
- At 4 images TP8 is now the worst layout and TP2 x 4 the best (question below).

## Device results (2026-12-15, `vit_device.py`, 3 synthetic 448x448 images, fp32 cos/sin build)

Gate: rel L2 vs fp32 transformers over 196 rows, median / p90; all 8 ranks identical on every image.

| image | device | bf16 transformers | result |
|---|---|---|---|
| 0 shapes | 2.09e-2 / 1.067e-1 | 2.72e-2 / 1.282e-1 | PASS |
| 1 checker + text | 1.59e-2 / 6.27e-2 | 2.27e-2 / 7.74e-2 | PASS |
| 2 texture | 1.95e-2 / 4.28e-2 | 2.11e-2 / 4.73e-2 | PASS |

- Numerics needed: fp32 row-parallel partials and all-reduces (one message per [784, 1152]), an fp32 residual
  stream, no q-scale fold, RoPE in fp32 outside nkilib `qkv`, and fp32 cos/sin inputs. With bf16 cos/sin
  image 2 fails (p90 5.12e-2). History in `TACTICS.md` and engine NOTES.md.
- Time (`nrt_time_tp`, 50 runs): 27 blocks 14.22 ms median; per block 499 us ((L8 - L4) / 4: 1.24, 1.73,
  2.74, 4.73 ms at 1, 2, 4, 8 blocks); fixed part (embed, merger, launch) about 0.74 ms. With bf16
  all-reduces a block is about 370 us (4 blocks 2.22 ms), but that build fails the gate.
- Per-block floor is about 145 us (TE 44 us, two bf16 all-reduces 100 us). The fp32 all-reduces alone
  price at about 180 us per block on the measured link.
- Link (`vit_cc.py`, chains of 16 vs 1): bf16 all_reduce 295 KB 18.5 us, 1.8 MB 49.7 us; all_gather 1.8 MB
  23.1 us, 3.6 MB 39.7 us; the 7.2 MB all_gather NEFF fails at run time (NRT_STATUS 2).
- Compile: 27 blocks about 25 s, NEFF 1.9 MB.

## Gates

`pytest -q tests` 165 passed, 8 skipped; `ruff check .` and `usmith lint` (kernels) clean. Engine tests with
nkilib on PYTHONPATH: 45 passed, 5 skipped. Device: image-embedding gate PASS (above). `usmith gates` for a
milestone has not been run (no speed claim yet).

## Speedup plan (1 image, 14.22 ms now, floor 3.93 ms; device work waits for the box)

Now = 0.74 ms fixed + 27 x (180 us fp32 all-reduces + 319 us everything else). The all-reduce share is the
ring model at 78 GB/s for two 3.6 MB fp32 messages; the rest is the measured 499 us block minus that.

| order | gap | now | target | predicted step | basis |
|---|---|---|---|---|---|
| 1 | block compute (LN, qkv, RoPE, attention, o-proj, MLP) | 27 x 319 us | 27 x 120 us | 8.9 ms | TE floor 44 us/block; narrow per-rank matmuls (N 432 / 538, 144 rows) run near 1/3 of peak |
| 2 | fp32 all-reduce: bf16 partials and all-reduce, fp32 residual kept | 27 x 180 us | 27 x 110 us | 7.0 ms | bf16 ring 2 x 50 us plus casts; emulation shows bf16 partials do not move p90 |
| 3 | fixed part (embed, merger, launch) | 0.74 ms | 0.50 ms | 6.8 ms | one-collective NEFF launch is about 0.42 ms (`methodology/hw/trn2-lnc1.md`) |

- Gap 1 comes first: it is the largest (5.4 ms predicted). Its first step is a profile of the 2-block NEFF
  (`neuron-explorer capture -r 8`, then `usmith attribute`) to split the 319 us by node before any edit.
  CPU prep now: a `profile_map` for the vision block and per-kernel simulator instruction counts.
- Gap 2 is CPU-ready: build bf16 all-reduces with the fp32 residual stream, check it in emulation, then
  re-gate all 3 images on device. Any variant that fails the gate is dropped.
- After 1-3 the step is about 6.8 ms, 1.7x the floor; the remainder is mostly all-reduce latency and
  bytes (2.73 ms of the floor).
- Interface for the serving agent: inputs pixels, pos_idx, pos_w, cos, sin (cos/sin fp32, the default
  since 2026-12-15), output image_embeds. Name or dtype changes go through the coordinator first.

## Questions for the human

1. Batched images: with the measured link, TP2 x 4 (6.51 ms) beats TP8 (14.15 ms) at 4 images. Decision 1
   keeps TP8 for 1 image; should multi-image requests get a TP2 x 4 encoder later?
