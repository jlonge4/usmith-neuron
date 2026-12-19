# Qwen4-35B-A3B vision campaign: changelog

History moved out of STATUS.md (the 100-line limit), verbatim. Reasons for each change are in `tactics.jsonl` (`usmith tactic show`).

## 2026-12-15 CPU kernel phase (moved from STATUS)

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

## 2026-12-15 Decisions 2-4, full text (condensed in STATUS)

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

## 2026-12-15: encoder device results (detail moved from STATUS.md)

- Numerics needed: fp32 row-parallel partials and all-reduces (one message per [784, 1152]), an fp32 residual
  stream, no q-scale fold, RoPE in fp32 outside nkilib `qkv`, and fp32 cos/sin inputs. With bf16 cos/sin
  image 2 fails (p90 5.12e-2). History in `tactics.jsonl` (`usmith tactic show`) and engine NOTES.md.
- Time (`nrt_time_tp`, 50 runs): 27 blocks 14.22 ms median; per block 499 us ((L8 - L4) / 4: 1.24, 1.73,
  2.74, 4.73 ms at 1, 2, 4, 8 blocks); fixed part (embed, merger, launch) about 0.74 ms. With bf16
  all-reduces a block is about 370 us (4 blocks 2.22 ms), but that build fails the gate.
- Per-layer (one block) floor is about 145 us (TE 44 us, two bf16 all-reduces 100 us). The fp32 all-reduces alone
  price at about 180 us per block on the measured link.
- Link: 78 to 90 GB/s per rank (`vit_cc.py`; table in `methodology/hw/trn2-lnc1.md`). Compile 25 s.
