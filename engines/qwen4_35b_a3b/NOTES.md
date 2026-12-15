# qwen4_35b_a3b engine notes

## Vision encoder kernels (campaign qwen4-35b-a3b-vision)

- `kernels/vit_mlp.py` is nkilib `core/mlp/mlp.py` vendored from aws-neuron/nki-library 7c9c5314a9, CTE only.
  The TKG dispatch is removed because `mlp_tkg` uses `nl.Op`, which the NKI 0.7.0b1 CPU simulator lacks.
  The nkilib modules it imports (`mlp_cte`, `mlp_parameters`, `utils`) import fine on that simulator.
- Non-gated use: `skip_gate_proj=True` applies the activation to `up + up_bias`. The validator still
  requires a gate tensor, so pass the up weights (they are not read).
- Row-parallel fc2 at TP8: the kernel adds `down_proj_bias` on every call, so only rank 0 gets the real
  bias and the other ranks get zeros. Add the residual after the all-reduce.
- The MLP output width must equal its input width H (down weights `[I, H]`, down bias `(1, H)`), so the
  merger MLP (4608 -> 4608 -> 2048) does not fit this kernel as is. Adding an output-width option would
  touch about 6 nkilib files and 3000 lines (tile info, projection, tensor IO, allocation, validation), so
  the merger runs as two projections with the erf GELU between them (`kernels/vit.py`, `merger_partial`).
- Merger fc1 (K 4608) runs on nkilib `qkv` with no norm and BSD output, used as a plain `x @ W + b`.
  `output_projection_cte` cannot take it: it allows at most 17 heads of D <= 128. Merger fc2 (K 576) runs
  on `output_projection_cte` with K folded into 8 heads of 72 (BSNd).
- New small kernels in `kernels/vit.py`: `layernorm_rows` (merger LN over 1152) and `gelu_rows` (erf GELU).
- Attention: `attention_cte` with `bound_min`/`bound_max` requires `scale=1.0`, so with bounds the kernel
  scales q by 72^-0.5 in SBUF while splitting it out; one image uses `scale=72^-0.5` directly. The weights
  stay the checkpoint's: folding the scale into them and re-rounding to bf16 raised the 27-block p90 rel L2
  on real weights from 3.7e-2 to 4.5e-2 (numpy emulation). With bounds, the packed length must be a
  multiple of 128 or the kernel reads out of bounds; pad rows get bounds [0, 0), cos 1 and sin 0, and are
  dropped. One unpadded image (784) runs without bounds; the simulator warns of a divide by zero there,
  but the output has no NaN.
- RoPE: nkilib `qkv` fused RoPE matches the HF 2D RoPE with the host's [h | w | h | w] cos/sin layout
  (`rope_cos_sin`), but it rotates in the bf16 matmul dtype. HF rotates q and k in fp32. On device that
  put image 2's p90 over bf16 transformers'. `attn_partial` now runs `qkv` without RoPE and rotates q and
  k in fp32 while splitting them out (`_rope_rows`). With fp32 cos/sin NEFF inputs all 3 images pass the
  gate; with bf16 cos/sin image 2 still fails (p90 5.12e-2 vs 4.73e-2).
- Numerics history on device (27 blocks, 3 images, gate = Decision 6 in STATUS): bf16 128-row all-reduces
  fail all 3 images; fp32 partials and whole-message fp32 all-reduces pass 2 of 3; an fp32 residual stream
  between all-reduces, no q-scale fold, fp32 RoPE and fp32 cos/sin pass all 3.
- On the laptop, nkilib is used from a public clone via `PYTHONPATH=<clone>/src/nkilib_src`; nothing is
  installed into the venv.
- Patch embed runs on nkilib `qkv` as a GEMM (K 1536, N 1152, bias). The position embedding
  (`pos_embed_rows`) gathers the 4 bilinear taps per patch with an indirect DMA (`vector_offset`, as
  nkilib `experimental/misc/gather`) and accumulates them with `scalar_tensor_tensor`. Both are
  replicated (every rank computes the full [n, 1152]).
- Goldens: `vit_golden.py` (torch venv) writes random bf16 weights, inputs and the transformers fp32 and
  bf16 outputs to an npz. `vit_sim.py` (NKI venv) runs the TP8 per-rank kernels on it in `nki.simulate`,
  sums the ranks and adds the residual in bf16, as the step will. `tests/test_vision_golden.py` checks
  the usmith reference program against transformers; `tests/test_vit_encoder_sim.py` checks the kernels
  against that reference program.
- NEFF entry: `kernels/vit_step.py` generates `vision_encode` (inputs pixels, pos_idx, pos_w, cos, sin, then
  the weights in `weight_names(depth)` order; output image_embeds [196, 2048] bf16). Every nkilib call runs
  under `vit.lib(tag)`: `private_shared_hbm()` (nkilib's shared_hbm intermediates would race between the
  two ranks of an HBM pair at LNC1) plus SBUF and op name prefixes, so 27 blocks trace into one program.
  The vendored MLP's three `shared_hbm` allocations carry `hbm-lint: allowed` for that reason.
- The CPU simulator has no collectives. `encoder_source(..., sim=True)` turns each all-reduce into the
  rank's own partial; `tests/test_vit_step.py` runs rank 0 with every other shard zeroed, so the whole
  entry is checked against the TP1 reference without collectives.
- Export: `vision_export export` writes `rank{r}/vision/<name>.bin` and the manifest's `vision` section.
  The checkpoint has no vision rope_theta; the export fills in transformers' axial default 10000.
  `vit_device` (golden in the torch venv, device with `nrt_run_tp`) checks the NEFF on real weights. Both
  were run on the laptop against a small fake checkpoint with a stand-in for `nrt_run_tp`; neither has seen
  the real checkpoint or a NeuronCore.
- Profiling: `profile_map.vision_block0` attributes a 1-block NEFF profile to program nodes for
  `usmith attribute --phase vision` (shared nkilib kernels split by time anchors; untested on a device
  profile yet). `vit_counts.py` counts NKI instructions and DMA bytes per node in the simulator with the
  same rules (1 block: 2359 instructions; each block adds 1601, of which attention 644 and the MLP 574).
