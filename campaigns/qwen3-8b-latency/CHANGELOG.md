# Qwen3-8B latency campaign: changelog

Numbers from earlier builds, moved out of the README. The newest results are in the README; the reason for
each change is in `tactics.jsonl` (`usmith tactic show`) and the details in `STATUS.md`.

## 2026-12-22 No-regression matrix; mixed-step SBUF MLP all-reduce kept; C=496 and B=16 not kept

Bench matrix on one trn2.3xlarge (ISL 1024 / OSL 512 at c = 1, 4, 8, 16 and ISL 3500 c = 1, `vllm bench serve` 0.32,
32 to 64 prompts per level, 3 repeats): `bench/mx_20261222/`. Run-to-run spread <= 1% on tok/s and TTFT p90.

* T040 kept: the mixed step's MLP all-reduce runs on one SBUF tile over all 520 rows and adds the residual in SBUF.
  mixed:8 48.85 -> 48.47 ms; ITL p99 c8/c16 51.1 -> 50.3 ms; TTFT p90 c4 153.9 -> 151.6 ms; no point worse than the
  spread; outputs bit-exact in a 2-layer device A/B; forced gate 0.9927 (unchanged).
* T038 dropped: C=496 (504 rows in 4 MLP tiles) is 30-110 us slower than C=512 per 2 layers.
* T039 dropped: the attention all-reduce in SBUF is 96 us slower per 2 layers (row-block stores back to HBM).
* T041 inconclusive: B=16 (decode:16 15.6 ms, mixed:16 52.5 ms) crashes the server at c=16 (mixed:16 output buffer
  sized for 9 tokens) and raises c=8 TTFT p90 to 207 ms with 16 slots. With 8 slots the KV_SEQS=16 build equals main.
* Batch check (8 short prompts together vs alone): 2 of 8 differ on main and on T040 (same prompts).

## 2026-12-12 512-token mixed chunk (T037)

Same engine and box, c=8, ISL 1024 / OSL 512, 300 s per run.

| build | per-user tok/s p50 | TTFT p90 | output tok/s | runs |
|---|---|---|---|---|
| T037: mixed chunk 512 | 94.0 / 94.0 | 0.130 / 0.130 s | 735 / 736 | 2 |
| T036: mixed chunk 256 | 92.2 | 0.150 s | 719 | 1 |
| control (T033 decode NEFFs, chunk 256) | 88.7 | 0.150 s | 692 | 1 |

Same-box control at c=1 for T036: 115.4 -> 124.4 tok/s p90.

## 2026-12-12 Attention and MLP all-reduce inputs in SBUF (T035, T036)

TP8, LNC1, ISL 1024 / OSL 512, `usmith bench`, 300 s per run. 36-layer step NEFF (nrt_time_tp, same box): B=1
8.83 -> 8.23 ms, B=8 10.93 -> 10.46 ms.

| build | c=1 per-user tok/s p50 / p90 / TTFT p90 | c=8 per-user tok/s p50 / TTFT p90 / output tok/s |
|---|---|---|
| T036: + SBUF all-reduce inputs | 124.6 / 124.4 / 0.065 s | 92.2 / 0.150 s / 719 |
| T033 (previous box) | 115.3 / - / 0.065 s | 88.6 / 0.150 s / 691 |

## 2026-12-11 Decode context variants (T033)

TP8, LNC1, ISL 1024 / OSL 512, `usmith bench`, 300 s per run, same box for both rows.

| build | c=1 per-user tok/s p50 / TTFT p90 | c=8 per-user tok/s p50 / TTFT p90 / output tok/s |
|---|---|---|
| T033: + decode:<b>@c2048 | 115.3 / 0.065 s | 88.6 / 0.150 s / 691 |
| control (T031 build) | 114.9 / 0.065 s | 79.3 / 0.150 s / 620 |

## 2026-12-11 Prefix-buffer variants, persistent rank threads, 1024-token chunk bucket (T029 to T031)

TP8, LNC1, ISL 1024 / OSL 512, `usmith bench`, ~300 s per run.

| build | c=1 per-user tok/s p50 / TTFT p90 | c=8 per-user tok/s p50 / TTFT p90 / output tok/s | runs |
|---|---|---|---|
| T031: 1024-token chunk bucket + T030 persistent threads | 115.1 / 0.066 s | 79.0 / 0.150 s / 618 | 1 each |
| T029: prefix-buffer variants (1024-position prior) | 112.5 / 0.101 s | 77.9 / 0.151 s / 609 | 1 (c=1), 3 (c=8) |
| T028: mixed steps, 3840-position prior | | 75.8 / 0.184 s / 591 | 2 |
| main (`1275d0c`), no chunked prefill | 112.4 (p90) / 0.065 s | | 3 |

## 2026-12-11 Continuous batching (T028)

TP8, LNC1, decode batch 8, ISL 1024 / OSL 512, concurrency 8. Prefill runs as 256-token chunks in the same
step as the running decodes (mixed step); new requests join as slots free.

| build | per-user tok/s p50 | output tok/s | TTFT p50 / p90 | runs |
|---|---|---|---|---|
| mixed steps (chunked prefill + decodes) | 75.8 | 591 | 0.183 / 0.184 s | 2 (`bench/tp8_mixed_c8_isl1024_osl512_r{1,2}.jsonl`) |
| prefill pauses decode, one request at a time | 56.0 (p90) | 445.5 | 0.29 / 0.51 s | 1 |

## Earlier builds

### Decode (one token)

| config | NEFFs per token | step time | floor (`usmith entitle`) |
|---|---|---|---|
| TP8, 8 cores, whole step in one NEFF, vocab-sharded head, SBUF all-reduce and residual, 4096-token context | 1 | 8.87 ms | 2.98 ms |
| TP8, 8 cores, whole step in one NEFF, vocab-sharded head, SBUF all-reduce, 4096-token context | 1 | 9.19 ms | 2.98 ms |
| TP8, 8 cores, whole step in one NEFF, vocab-sharded head, 4096-token context | 1 | 9.43 ms | 2.98 ms |
| TP8, 8 cores, 36 layers in one NEFF, vocab-sharded head, 4096-token context | 3 | 10.3 ms | 2.98 ms |
| TP8, 8 cores, same with every rank reading the full lm_head | 3 | 13.8 ms | 2.98 ms |
| TP4, 4 cores, 36 layers in one NEFF, 4096-token context | 3 | 18.8 ms | 5.93 ms |
| TP4, 4 cores, 36 layers in one NEFF, 2048-token context | 3 | 18.3 ms | 5.93 ms |
| TP1, 1 core, 36 layers in one NEFF | 3 | 42.2 ms | 23.8 ms |
| TP1, 1 core, one NEFF per attention / MLP | 74 | 49.6 ms | 23.8 ms |

### Prefill (one NEFF per bucket)

| prompt bucket | TP4, 4 cores | TP8, 8 cores |
|---|---|---|
| 256 tokens | 25.7 ms | |
| 1024 tokens | 88.9 ms | |
| 3584 tokens | 366.6 ms | 214.7 ms |

256 and 1024: kernel time, median of 10. 3584: server step p50 during the benchmark (35 and 46 steps).

### End to end (`usmith bench`, ISL 1024 / OSL 512, concurrency 1)

| config | interactivity p90 | time per token | TTFT p90 | runs |
|---|---|---|---|---|
| TP8, 8 cores, one NEFF per step, layer glue in SBUF | 112.4 tok/s (110.0 to 112.4) | 8.87 ms | 0.065 s | 3 (300 s each, 65 to 66 requests) |
| TP8, 8 cores, one NEFF per step | 108.0 tok/s (107.3 to 108.2) | 9.21 ms | 0.066 s | 3 (300 s each, 63 requests each) |
| TP4, 4 cores | 54.3 tok/s | 18.4 ms | 0.106 s | 1 (304 s, 32 requests) |
| TP1, 1 core (prefill one token per step) | 22.8 tok/s | 43.9 ms | 44.9 s | 2 |

### Concurrency (TP8, LNC1, decode batch 8, OSL 512)

| concurrency | ISL | interactivity p90 | output tok/s (all users) | TTFT p50 / p90 |
|---|---|---|---|---|
| 8 | 1024 | 56.0 tok/s | 445.5 | 0.29 / 0.51 s |
| 8 | 3500 | 50.3 tok/s | 394.8 | 0.96 / 1.70 s |
| 1 | 1024 | 59.0 tok/s | 58.7 | 0.065 s |

Decode step at batch 8: 16.9 ms (13.8 ms at batch 1). Batched greedy text equals one-at-a-time text for 8
prompts; recall passes at 1008 and 3492 tokens. One ~300 s run each (`bench/tp8_b8_*.jsonl`). TTFT at
concurrency 8 includes queueing: prefills run one request at a time and pause decode (no chunked prefill yet).

### 3500 input tokens, concurrency 1

| engine | config | time per output token p50 | TTFT p50 |
|---|---|---|---|
| vllm-neuron 0.24 | TP4, LNC2 (8 physical cores), older SDK | 70.9 ms | 242 ms |
| usmith | TP8, LNC1 (8 physical cores), 4096-token context, one NEFF per step, SBUF all-reduce, OSL 512 | 9.19 ms (108.2 tok/s) | 215 ms |
| usmith | TP8, LNC1, one NEFF per step | 9.43 ms (105.8 tok/s) | 215 ms |
| usmith | TP8, LNC1, same with three NEFFs per step | 10.3 ms (96.7 tok/s) | 215 ms |
| usmith | TP8, LNC1, same with the replicated head | 13.8 ms (72.3 tok/s) | 216 ms |
| usmith | TP4, LNC1 (4 physical cores), 4096-token context, OSL 512 | 18.8 ms (53.1 tok/s) | 368 ms |

usmith rows: one ~300 s `usmith bench` run each (SBUF all-reduce: 61 requests,
`bench/tp8_arsbuf_lnc1_ctx4096_isl3500_osl512.jsonl`; one NEFF per step: 60,
`bench/tp8_fused_lnc1_ctx4096_isl3500_osl512.jsonl`; three NEFFs: 55,
`bench/tp8_headtp_lnc1_ctx4096_isl3500_osl512.jsonl`; TP8: 42; TP4: 31;
`bench/tp{8,4}_lnc1_ctx4096_isl3500_osl512.jsonl`). On both, a recall prompt returns a word planted at
the start at 2007, 3006 and 3492 tokens, and TP8 layers match NumPy on every rank (STATUS).

### Where the TP8 decode step goes (device profile, B=1)

| part | before | now | floor |
|---|---|---|---|
| head (final norm, lm_head, argmax) | 4.58 ms | 1.05 ms | 0.36 ms (155 MB per rank) |
| NEFF launches per step | 3 | 1 | |
| one decoder layer (x36) | 265 us | 265 us | 116 us (50.5 MB per rank) |

Each layer is DMA-bound: 87 us with DMA idle (the first all-reduce alone takes 44.7 us), 61 us of DMA below
peak bandwidth. Bounds from `neuron-explorer` profiles (TACTICS T022).

Not done yet: TP8 prefill buckets below 3584, chunked prefill past one bucket, and the per-layer gaps above.

