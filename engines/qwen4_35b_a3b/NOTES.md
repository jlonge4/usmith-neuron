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
  merger MLP (4608 -> 4608 -> 2048) does not fit this kernel as is.
- On the laptop, nkilib is used from a public clone via `PYTHONPATH=<clone>/src/nkilib_src`; nothing is
  installed into the venv.
