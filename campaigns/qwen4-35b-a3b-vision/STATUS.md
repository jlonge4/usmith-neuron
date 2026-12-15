# STATUS: qwen4-35b-a3b-vision

## Phase

Step 0 done on CPU, 2026-12-15: all 8 references inspected (REFERENCES.md, `init_refs.json`) and the
encoder entitled at every layout. The human answered the step 0 questions the same day (Decisions below).
Main (with PR #26's measured collective latency) is merged in. The 27-block TP8 encoder matches
transformers in `nki.simulate` within bf16 rounding; NEFF build and device tools are ready. No device work yet.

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

## CPU kernel phase (details in CHANGELOG.md)

The 27-block TP8 encoder (`kernels/vit.py`, nkilib kernels) matches transformers fp32 in `nki.simulate` at
1.13e-2 rel err (transformers bf16: 1.14e-2). NEFF entry `vision_encode` is in `kernels/vit_step.py`.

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

## Serving (branch qwen4-vision-serve, CPU only, untested on device)

Done: Rust preprocessing (bit-exact with HF on PNG and JPEG, libjpeg-turbo), M-RoPE, `vision=True` step
programs, chat API (text-only Qwen4 manifests too) with image_url data: URLs, encoder cache keyed by image
hash, nrt encoder call. 448x448 only. Bench recipe:

1. Text export with `mm` (campaign has `vision_config.json`): `usmith export campaigns/qwen4-35b-a3b-vision
   --model-path <model> -o <ex>`, then `vision_export export <model> <ex>` and `vision_export neff <ex>`.
2. Step NEFFs (vision sources follow from manifest `mm`): `python -m engines.qwen4_35b_a3b.build_neffs <ex>
   decode1|decode8|prefill1024|mixed8`, each copied to `<ex>/neff/`.
3. Lease 8 cores and a port. `NEURON_RT_ROOT_COMM_ID=127.0.0.1:62182 usmith-serve --executor nrt
   --manifest <ex>/manifest.json --host 127.0.0.1 --port <p>` (`--features neuron`; cmake builds libjpeg-turbo).
4. Client (vllm 0.32; flags read from vllm source, confirm with `vllm bench serve --help`), for c in 1 4 8:
   `vllm bench serve --backend openai-chat --endpoint /v1/chat/completions --host 127.0.0.1 --port <p>
   --model Qwen/Qwen4-35B-A3B --tokenizer <model> --dataset-name random-mm --random-input-len 128
   --random-output-len 256 --random-range-ratio 0 --random-mm-base-items-per-request 1
   --random-mm-num-mm-items-range-ratio 0 --random-mm-limit-mm-per-prompt '{"image": 1, "video": 0}'
   --random-mm-bucket-config '{(448, 448, 1): 1.0}' --ignore-eos --max-concurrency $c
   --num-prompts $((c * 16)) --save-result --result-filename usmith_c$c.json`
   The prompt is 128 text + 196 image tokens plus the chat format (~25 tokens); usage reports the exact
   count. Run the same command against the vllm-neuron baseline.

## Next directions (encoder; serving side is on branch qwen4-vision-serve)

- Program and NEFF tensor names are fixed for the serving agent: inputs pixels, pos_idx, pos_w, cos, sin
  (cos/sin bf16 in the NEFF), output image_embeds. Changes go through the coordinator first.
- After the device check: specialize the encoder against its profile (largest loss first).

## Questions for the human

1. Image-embedding gate for goal 2 is not defined. Proposed: device rel L2 vs fp32 HF no worse than
   1.5 x the bf16 HF vs fp32 rel L2, per image (the logits gate keeps its own rule).
