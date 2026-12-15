# STATUS: qwen4-35b-a3b-vision

## Phase

Step 0 done on CPU, 2026-12-15: all 8 references inspected (REFERENCES.md, `init_refs.json`) and the
encoder entitled at every layout. The human answered the step 0 questions the same day (Decisions below).
CPU kernel phase started: the encoder MLP runs on the vendored nkilib CTE MLP in `nki.simulate`.
Blocked items are listed under Questions. No device work yet.

## Decisions (human, 2026-12-15)

1. Layout: encoder TP8 for 1 image per request. TP2 x 4 is out of scope for now. It entitles 5.30 ms
   against TP8's 6.32 ms at 4 images, so revisit it if batched images matter.
2. Processor backend: use the one that runs with the deps in the campaign venv. If both run, use the
   transformers default. The checkpoint names `Qwen2VLImageProcessorFast`, which is the torchvision backend.
   With no backend set, transformers picks torchvision when it is installed and PIL otherwise. **Neither
   torchvision nor PIL imports in the venv** (nor torch or transformers), so no choice is possible yet
   (Question 1).
3. Checkpoint configs were fetched (configs only, not committed). The vision_config equals
   `vision_config.json`. There is no vision rope_theta, so the transformers default 10000 applies.
   Pixels: min 65536 (256 x 256) and max 16777216. mean = std = 0.5, not the CLIP class defaults. No fixes
   were needed (REFERENCES.md section 0).
4. Link bandwidth: measure it in the next device session (plan below). The all_gather latency is measured
   on branch qwen4-merge (PR #26). After #26 merges into main, rebase onto main and rerun the vision
   entitle with it.

## Entitlement (trn2-lnc1; `usmith entitle --phase vision`, outputs in `entitle/`)

One image is 448x448 = 784 patches (196 tokens). Floors are for the busiest core. Roofs: BW 311 GB/s
measured, P 78.6 TF/s spec, link 640 GB/s spec, all_reduce 8 us measured.

| layout | images | floor_ideal | W/core | Q mandatory/core | collectives | binding |
|---|---|---|---|---|---|---|
| TP8 (2 heads/rank) | 1 | **1.91 ms** | 94.4 GFLOP | 120 MB | 0.71 ms (55 all-reduce) | TE 1.20 ms + collectives |
| replicated (TP1 x 8) | 1 | 9.37 ms | 735.8 GFLOP | 893 MB | 0.01 ms | TE 9.36 ms |
| TP8 | 4 | **6.32 ms** | 377.6 GFLOP | 120 MB | 1.52 ms | TE 4.80 ms + collectives |
| replicated (1 image/core) | 4 | 9.37 ms | 735.8 GFLOP | 893 MB | 0.01 ms | TE 9.36 ms |
| TP2 x 4 (out of scope) | 4 | 5.30 ms | 369.3 GFLOP | 451 MB | 0.60 ms | TE |

- Replicated beats TP8 only at 6 or more simultaneous images.
- For scale, text prefill C1024 entitles to 30.9 ms ideal.
- Risks:
  - Collectives are 37% of the 1-image TP8 floor and are priced at the spec link bandwidth.
  - Per-rank matmuls are narrow (qkv 432 columns, fc1 538, proj 144 rows).
  - 784 is not a multiple of 128.

## CPU kernel phase

- `engines/qwen4_35b_a3b/kernels/vit_mlp.py`: nkilib `core/mlp/mlp.py` vendored from nki-library
  7c9c5314a9 (header kept, CTE only; see engine NOTES.md). Used non-gated with LayerNorm, up and down
  biases and tanh GELU.
- `tests/test_vit_mlp.py`: 8 TP8 ranks summed vs the TP1 reference kernels gives rel 3.9e-3 at 784 and 256
  rows (gate 2e-2). fc2's bias is passed on rank 0 only.
- Golden: the reference kernels (`usmith.kernels.vision`) match an independent NumPy HF forward
  (`tests/test_vision_encoder.py`). They are not yet matched against transformers itself (Question 1).
- Merger MLP: the nkilib MLP requires the output width to equal the input width H (down weights `[I, H]`,
  bias `(1, H)`), but the merger is 4608 -> 4608 -> 2048. The non-gated path and both GELUs are supported,
  and only this shape is missing. No workaround has been written (Question 2).
- Not started:
  - LN1 + qkv (nkilib `qkv`), `attention_cte` with per-image bounds and 2D RoPE, `output_projection`;
  - merger LayerNorm;
  - `usmith brief`.

## Gates

`pytest -q tests`: 148 passed, 6 skipped. `ruff check .` clean. With nkilib on PYTHONPATH,
`engines/qwen4_35b_a3b/tests/test_vit_mlp.py` passes (2). The campaign gates have not been run.

## Next device session plan

- Measure the link bandwidth: all-reduce and all-gather at 1.8 MB and 7.2 MB, TP8 at LNC1 (the encoder's
  message sizes). Write the results to `roofs.json`.
- Compile the 27-block encoder at TP8 and profile one 784-patch image against its 1.91 ms entitlement.

## Next directions (CPU, simulate first)

1. LN1 + qkv + bias (nkilib `qkv`, LAYER_NORM), then `attention_cte` non-causal with `bound_min`/`bound_max`
   per image (RoPE applied before it), then `output_projection`. Simulate 1 and 2 blocks at TP8 per-rank
   shapes.
2. Merger: a LayerNorm(1152) kernel, then fc1 + erf GELU + fc2 (pending Question 2).
3. Engine vision program (`build_programs` `("vision", patches)`) and `hf_map` for `visual.*`.
4. Host preprocessing parity (pending Question 1); text side splice, M-RoPE inputs and PLE placeholder rows.

## Questions for the human

1. **Blocked: Python deps.** The venv has no torch, transformers, torchvision or PIL.
   - Without them there is no transformers golden for goal 1 (the text campaign's torch goldens skip here
     too) and no processor parity for goal 3.
   - Copies exist in the uv cache, but none is installed in the venv.
   - May I install `torch`, `torchvision` and `transformers==5.27.1` into the venv, or use a separate
     `uv run --with ...` environment for the goldens? With torchvision present, the processor reference
     is torchvision (the transformers default, and what the checkpoint names).
2. **Merger MLP.** nkilib `mlp` cannot produce an output narrower than its input (4608 -> 2048). Options:
   - (a) zero-pad fc2 to 4608 output columns and drop them: +125% fc2 work and weight bytes, about 10 us (0.5% of the 1.91 ms TP8 entitlement);
   - (b) run fc1 and fc2 as two separate matmuls (nkilib `output_projection` or a GEMM) with the erf GELU
     between them;
   - (c) ask the kernel owners for an `out_size` on the CTE MLP.

   Which one?
