# Qwen4-35B-A3B vision campaign: changelog

History moved out of STATUS.md (the 100-line limit), verbatim. Reasons for each change are in `TACTICS.md`.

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
