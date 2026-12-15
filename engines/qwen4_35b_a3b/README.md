# Qwen4-35B-A3B engine (text)

Trainium2 trn2.3xlarge, TP8, LNC1, bf16. 40 layers (30 DeltaNet, 10 full attention), sparse MoE,
4-stream hyper-connections, per-layer n-gram embeddings (PLE) with the 41 GB table on the host.

## Serving bench

`vllm bench serve` 0.32, random dataset, ISL 1024, OSL 512, `--ignore-eos`, 8 prompts per concurrent
request (c x 8). Output token counts are exact (`usmith audit`). Raw:
`campaigns/qwen4-35b-a3b/bench/vllm_compare/usmith_c{1,4,8}.json`.

| concurrency | TTFT p90 | TPOT p90 | ITL p90 | E2E p90 | output tok/s |
|---|---|---|---|---|---|
| 1 | 696 ms | 13.2 ms | 13.2 ms | 7.43 s | 71.5 |
| 4 | 525 ms | 25.5 ms | 24.2 ms | 14.7 s | 151.4 |
| 8 | 527 ms | 27.3 ms | 24.2 ms | 14.3 s | 287.0 |

## Step times vs floor

`nrt_time_tp` median, 40-layer NEFFs. Floors from `usmith entitle` (`campaigns/qwen4-35b-a3b/entitle/`).

| program | measured | floor | ratio |
|---|---|---|---|
| decode:1 | 13.14 ms | 4.83 ms | 2.72x |
| decode:8 | 23.8 ms | 10.98 ms | 2.17x |
| prefill:1024 | 212 ms | 31.55 ms | 6.73x |

Prefill is the largest gap and sets TTFT; decode is next.

## Accuracy

The logits gate (`logits_gate.py`) runs 512 teacher-forced positions against two goldens:
transformers in bf16 and a layer-wise fp32 forward. Pass rule: the device's median and p90
logits rel L2 vs fp32 are no worse than bf16 transformers', and its top-1 agreement with fp32
is no lower. Path A (all-rows prefill:1024) passes:

| vs fp32 | median | p90 | p99 | max | top-1 agreement |
|---|---|---|---|---|---|
| device | 0.110 | 0.193 | 0.329 | 0.432 | 0.959 |
| bf16 transformers | 0.131 | 0.232 | 0.410 | 0.576 | 0.940 |

Path B (the serving programs: prefill:1024 on the first 496 tokens, then 16 teacher-forced
decode:1 steps from the dumped state, 17 positions) passes:

| vs fp32 | median | p90 | p99 | max | top-1 agreement |
|---|---|---|---|---|---|
| device | 0.150 | 0.253 | 0.409 | 0.437 | 1.000 |
| bf16 transformers | 0.212 | 0.401 | 0.506 | 0.523 | 1.000 |

The device is worse than bf16 transformers at 2 of 17 path B positions (106 of 512 in path A).
Path A reproduced exactly on a second box. Each `nrt_run_tp` run reloads every weight (about
106 s per decode step), so the gate drops the page cache of the export after each run and
gathers the PLE rows before the first run, with the checkpoint unmapped while the device runs.

Use the checkpoint's `tokenizer-compat/tokenizer.json`: the file transformers writes with
`save_pretrained` gives wrong ids on Hindi and Thai (`tokenizer_check.py`).
