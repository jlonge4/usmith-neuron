# DeepSeek-V4.1-Flash engine (text)

Trainium2 trn2.48xlarge (16 chips, 128 physical cores), LNC2, TP64 (logical cores 0-63), routed experts
TP (T001). 40 layers, hidden 5120, 4-stream hyper-connections (Sinkhorn mix), 384 routed experts (top 6)
plus one shared expert, sliding-window attention (128) with compressed KV at ratios 0 / 1 / 2, an indexer
top-512 over the compressed KV, candidate blocks, and engram n-gram embeddings on two layers. Vocab 129280.
Weight format T008: dense linears and engram in bf16, routed experts in trn2 e4m3 with a per-output-channel
fp32 scale (requantized from the checkpoint's FP4). Decode all-reduces add the 64 bf16 partials in fp32
(T007). Campaign: `campaigns/deepseek-v4.1-flash/`.

## Serving bench

`usmith bench`, ISL 1024, OSL 128, temperature 0, raw prompts (no chat template). The served manifest runs
prompts through decode:1, one token per step (`serve_manifest --prefill-via-decode`); no prefill NEFF is
served yet. Load: resident tensors on 64 ranks in 80.9 s (1214.9 GB). Raw:
`campaigns/deepseek-v4.1-flash/bench/tp64_lnc2_pvd_sb_isl1024_osl128.jsonl`.

| concurrency | requests | TTFT p50 | TTFT p90 | interactivity p50 | output tok/s |
|---|---|---|---|---|---|
| 1 | 7 | 25.5 s | 25.8 s | 41.3 tok/s | 4.49 |
| 8 | 8 | 117.3 s | 216.4 s | 1.23 tok/s | 4.61 |

- c1 TTFT is the 1024 prompt tokens through decode:1: 24.9 ms per prompt token, against 25.0 ms of device
  time per step.
- c8 measures the token-by-token prefill queue, not batched decode. Prompt steps take priority over decode,
  so most of the c8 span is the eight prompts going through decode:1 one token at a time.
- The server batches tokens per SSE chunk, so the client counts tokens from the usage field. c1
  interactivity (41.3 tok/s, 24.2 ms per token) is lower in time than the 25.0 ms device step. Read it as
  an upper bound until the client times each token.

Previous run (a759614 NEFFs, `tp64_lnc2_pvd_tar1_isl1024_osl128.jsonl`): c1 18.1 tok/s per user,
TTFT 56.7 s.

d1c6730 NEFFs with the host fix 3e46a31 (`tp64_lnc2_pvd_d1h_isl1024_osl128.jsonl`): c1 TTFT p50 26.26 s,
interactivity p50 39.35 tok/s. The step trace shows 3 of 5 inputs written on 64 ranks in 134-152 us,
one execute call of about 25.3 ms, and a 13-16 us read. `/stats` decode host p50 is 8 us (host fraction
0.0003). The first request after load costs about 1 s once (1997 ms for the first request); after that
52 tokens take 1474 ms and 28 tokens 837 ms. Most of the earlier 1641 ms for 32 tokens was that first-request
cost, not per-step host time.

## Step times vs floor

40-layer NEFFs, TP64 LNC2, at d1c6730 (the merged defaults: every collective in SBUF). decode:8 / decode:32:
`nrt_time_tp` pool mode (persistent rank threads, as the server), 50 runs on a quiet host. decode:1: the
execute time per step in the server's step trace at 3e46a31 (`USMITH_STEP_TRACE=1`; `/stats` decode exec p50
25.5 ms). Floors: `usmith entitle` floor_ideal for the T008 format
(`campaigns/deepseek-v4.1-flash/entitle/trn2-lnc2_tp64_tp_dev_t008_decode{1,8,32}.txt`).

| program | first bench (a759614) | ac838bb + `USMITH_AG=sb` | d1c6730 (merged) | floor | ratio |
|---|---|---|---|---|---|
| decode:1 | 55.2 ms | 25.0 ms | 25.3 ms | 3.463 ms | 7.3x |
| decode:8 | 85.7 ms | 45.9 ms | 48.8 ms | 4.95 ms | 9.9x |
| decode:32 | 173.7 ms | 112.2 ms | 117.7 ms | 9.98 ms | 11.8x |

d1c6730 is slower at B8 / B32 because its all-reduce tiles are capped at 16 KB per partition: with the fp32
decode wire every [n, 5120] fp32 all-reduce splits in two and every [n, 8192] in two, so a step issues 85
more collectives (188 instead of 103). ac838bb + `USMITH_AG=sb` used one HBM all-reduce per tensor at B8 /
B32, a form no rollout has gated.

The gains from the first bench come from the kept decode kernels: T011 (experts h-major down projection),
T012 (hc pre / post D-major), T013 (sharded greedy sample), T014 (hc_mix in blocks), T015 (whole-tile fp8 /
fp4 qdq), T016 (HBM-to-HBM step-op copies), T017 (the decode linear), T022 (hc_mix one/zero hints), T023
(kernels write program tensors in place), T024 (rmsnorm D-major) and T025 (rope cos / sin once per step). The
indexer kernels T018 and T021 are in the build, but no gate covers them (layer 0 has no indexer); they are
pending an L2 / L20 rollout gate.

## Accuracy

`device_check` runs a 256-step decode_1_L0 rollout on the device (one sequence, teacher-forced token
stream, states carried over every step) and the same steps through the lockstep NumPy reference on the
same exported weights. The reference matches the model repo's `inference/model.py` at revision 314113f8
(CPU torch kernels) to about 1e-6 on 2-4 layer models (`tests/test_logit_match.py`).

| build | NEFF | row-steps | logits rel L2 median | max | argmax agree | next_tokens agree |
|---|---|---|---|---|---|---|
| ac838bb, `USMITH_AG=sb` | decode_1_L0 | 256 | 0.0079 | 0.0987 | 242 / 256 | 242 / 256 |
| d1c6730 (SBUF defaults) | decode_1_L0 | 256 | 0.0079 | 0.0987 | 242 / 256 | 242 / 256 |
| d1c6730 (SBUF defaults) | decode_8_L0 | 1624 | 0.0081 | 0.1296 | 1551 / 1624 | 1551 / 1624 |

The B8 run (8 sequences side by side, `device_check stage --bucket 8`) stopped at the 900 s compare
timeout after about 203 of 256 steps. It is the first rollout through the multi-row SBUF all-reduce tiles.

Greedy completions from the served 40-layer build (`bench/coherence_tp64_pvd_sb.json`):

- "The capital of France is" -> " Paris.\nThe capital of France is Paris. ..." (repeats).
- "def fibonacci(n):" -> a correct recursive body (`if n <= 0: return 0 elif n == 1: return 1 else:
  return fibonacci(n-1) + fibonacci(n-2)`).
- "Q: What is 17 + 25?\nA:" -> " 42".

## Build, export, serve

Every step program is one NKI kernel lowered from the step graph and compiled with `neuronx-cc` on CPU:

```bash
# NEFFs (decode 1 / 8 / 32, 40 layers)
python -m engines.deepseek_v4_1_flash.build_step --phase decode --bucket 1 --layers all --out NEFFS/decode_1_Lall
# per-rank weights from the HF checkpoint (T008 format, about 17.9 GB per rank)
python -m engines.deepseek_v4_1_flash.export --ckpt CKPT --out EXP --workers 16
# serve manifest (prompts through decode:1 until a prefill NEFF is served)
python -m engines.deepseek_v4_1_flash.serve_manifest --export EXP --neffs NEFFS --ckpt CKPT --prefill-via-decode
# server (rust/usmith-serve, built with --features neuron; binds 127.0.0.1 by default)
NEURON_RT_ROOT_COMM_ID=127.0.0.1:62182 NEURON_RT_VISIBLE_CORES=0-63 NEURON_LOGICAL_NC_CONFIG=2 \
  usmith-serve --executor nrt --manifest EXP/serve_manifest.json
```

Checks:

- Rollout gate: `device_check stage`, then `nrt_rollout_tp`, then `device_check compare` (module docstring
  of `device_check.py`). `--bucket B` stages B sequences side by side for a decode_B NEFF.
- Debug builds: `USMITH_EXPOSE=all` makes every intermediate a NEFF output, and `compare` checks each one
  per step.
- Collectives: `usmith cclint --ops engines.deepseek_v4_1_flash.ccops:program_ccops --phase P --bucket B
  --flag-hbm` lists every collective a program issues and flags forms that are not device-proven.
- Simulator tests: `pytest -q engines/deepseek_v4_1_flash/tests`. The 64-rank step and collective tests
  need `nki.multi_rank_simulate` and run on a Neuron host.

## Known issues

- No prefill NEFF is served. prefill:1024 failed to post an SBUF [128, 8192] fp32 all-reduce at 966ed07.
  The d1c6730 prefill_1024 (40 layers, 801 collectives) compiles but fails at its first execute in
  usmith-serve: every rank logs `ENC:enc_barrier_internal [gid: N] generation ID overflow`, then
  `dlr_build_and_load_cc_resources` fails and `nrt_execute` returns status 1 (status 2 on the first
  request). Cause not yet found (see `methodology/hw/trn2.md`). Prompts run token by token, so TTFT is
  about 25 ms per prompt token.
- HBM-to-HBM collectives inside a step NEFF give wrong results on device: rank 0 reads all-zero logits
  through the HBM all_gather, while every layer-0 intermediate matches. d1c6730 makes the SBUF forms the
  default for every all_gather and all_reduce. `USMITH_AG=hbm` / `USMITH_AR=hbm` keep the HBM forms for
  probes only.
- d1c6730 is 3 ms slower at B8 and 5.5 ms at B32 than ac838bb + `USMITH_AG=sb` (85 extra split
  all-reduces under the 16 KB tile cap). Branch `dsv41-ar-row1` (ac0169b) keeps one-row tiles whole
  (default, T043) and lets tiles of up to 32 rows use 32 KB (`USMITH_AR_ROWS_BYTES=32768`, T044). Both pass
  their rollout gates (B1 242/256; B8 1957/2048), but their timings were taken under CPU load and are not
  settled; B32 showed no gain (117.9 vs 117.7 ms).
- The first request after load takes about 1 s extra (one time).
- Layer 0 has no indexer, so the L0 gates do not cover the indexer kernels (T018, T021); an L2 or L20
  rollout is pending.
- c8 is bound by the prefill queue (prompts through decode:1), not by batched decode.
- No DeepSeek chat template; the bench uses raw prompts.
