# STATUS: qwen4-35b-a3b-vision

## Phase

Device phase on trn2.3xlarge, TP8 LNC1, 2026-12-15. The 27-block encoder NEFF passes the image-embedding
gate (Decision 6) on all 3 test images. It runs one 784-patch image in 14.22 ms against a 3.93 ms floor.
Step 0 and the CPU phase are done (CPU history in `CHANGELOG.md`). Next: profile and speed.

## Decisions (human, 2026-12-15)

1. Layout: encoder TP8 for 1 image per request. TP2 x 4 is out of scope for now. It entitles 5.38 ms
   against TP8's 6.40 ms at 4 images, so revisit it if batched images matter.
2. Python deps: the campaign venv stays as it is; goldens and processor checks run in a separate torch
   venv (torch 2.15.0, torchvision 0.29.2, transformers 5.27.1). Torch tests skip without it.
3. Checkpoint configs (not committed): vision_config equals `vision_config.json`; rope_theta 10000
   (transformers default); pixels min 65536, max 16777216, mean = std = 0.5; `Qwen2VLImageProcessor`.
4. Merger MLP: two matmuls with the erf GELU between them (option b; engine NOTES.md).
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
- Per-layer (one block) floor is about 145 us (TE 44 us, two bf16 all-reduces 100 us). The fp32 all-reduces alone
  price at about 180 us per block on the measured link.
- Link: 78 to 90 GB/s per rank (`vit_cc.py`; table in `methodology/hw/trn2-lnc1.md`). Compile 25 s.

## Gates

`pytest -q tests` 177 passed, 8 skipped; `ruff check .` and `usmith lint` clean; engine tests with nkilib on
PYTHONPATH 48 passed, 5 skipped. `usmith audit <c> --config trn2-lnc1:8 --vision-config <c>/vision_config.json
--vision 784:1:8 784:1:4 784:1:1 784:4:8 784:4:4 784:4:2`: floors clean. Device gate PASS (above).

## Speedup plan (1 image, 14.22 ms now, floor 3.93 ms; device work waits for the box)

Now = 0.74 ms fixed + 27 x (180 us fp32 all-reduce on the link + 319 us everything else). CPU evidence
per block from `vit_counts.py` (simulator, NKI instructions and DMA bytes per program node):

| node | instructions | DMA MB | node Q MB | node floor |
|---|---|---|---|---|
| attention (q/k/v split, fp32 RoPE, attention_cte) | 644 | 4.9 | 1.4 | 4.5 us |
| norm2 + fc1 + fc2 (vendored MLP) | 574 | 7.9 | 11.4 | 36.6 us |
| norm1 + qkv | 294 | 4.5 | 7.1 | 22.8 us |
| o-proj | 77 | 4.5 | 2.4 | 7.6 us |
| two all-reduce + residual (`ar_residual`, fp32) | 12 | 23.5 | 6.3 (link) | 100 us |

| order | gap | change | predicted step |
|---|---|---|---|
| 1a | `ar_residual` moves 23.5 MB of HBM per block (fp32 partial, residual load, fp32 and bf16 stores) | keep the fp32 residual in SBUF (3.6 MB per rank) and all-reduce the kernel's output tile; about 18 MB less per block at 311 GB/s, 27 x 58 us | 12.6 ms |
| 1b | attention: 644 instructions and 3.6 MB of DMA above its Q, mostly the RoPE round trip through HBM | rotate q and k in SBUF straight from the qkv output; about 27 x 30 us | 11.8 ms |
| 1c | rest of the block compute (about 230 us left vs TE 44 us) | split by the device profile first, then fuse or retile the largest | 8.8 ms (to 120 us per block) |
| 2 | fp32 all-reduce on the link (2 x 90 us per block) | bf16 partials and all-reduce, fp32 residual kept; re-gate all 3 images | 6.9 ms |
| 3 | fixed part (embed, merger, launch) 0.74 ms | one-collective NEFF launch is about 0.42 ms | 6.7 ms |

- Gap 1a comes first: it is the largest measured excess on CPU and needs no numerics change.
- The first device step is a profile of a 1-block NEFF (`neuron-explorer capture -r 8`), then
  `usmith attribute <c> --phase vision --bucket 784 --vision-config <c>/vision_config.json --map
  engines.qwen4_35b_a3b.profile_map:vision_block0`, to check 1a-1c before editing.
- After all of it the step is about 6.7 ms, 1.7x the floor. The entitlement prices the all-reduces at 2.73 ms.
- Interface for the serving agent: inputs pixels, pos_idx, pos_w, cos, sin (cos/sin fp32, the default
  since 2026-12-15), output image_embeds. Name or dtype changes go through the coordinator first.

## Serving (branch qwen4-vision-serve)

Done on CPU: Rust preprocessing bit-exact with HF on PNG and JPEG (libjpeg-turbo), M-RoPE, `vision=True`
step programs, chat API (text-only Qwen4 manifests too) with image_url data: URLs, encoder cache keyed by
image hash, nrt encoder call. 448x448 only. Device 2026-12-15: single-request image chat works (stop-sign
test image described correctly); TTFT 0.272 s with encode, decode 76.4 tok/s (13.1 ms/step), encode 53.6 ms.
Bench recipe (vllm 0.32 flags read from source; confirm with `--help`), c in 1 4 8:
`vllm bench serve --backend openai-chat --endpoint /v1/chat/completions --host 127.0.0.1 --port <p>
--model Qwen/Qwen4-35B-A3B --tokenizer <model> --dataset-name random-mm --random-input-len 128
--random-output-len 256 --random-range-ratio 0 --random-mm-base-items-per-request 1
--random-mm-num-mm-items-range-ratio 0 --random-mm-limit-mm-per-prompt '{"image": 1, "video": 0}'
--random-mm-bucket-config '{(448, 448, 1): 1.0}' --ignore-eos --max-concurrency $c --num-prompts $((c*16))`

## Questions for the human

1. Batched images: with the measured link, TP2 x 4 (6.51 ms) beats TP8 (14.15 ms) at 4 images. Decision 1
   keeps TP8 for 1 image; should multi-image requests get a TP2 x 4 encoder later?
