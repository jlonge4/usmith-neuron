# Qwen/Qwen3.6-35B-A3B engine (trn2.3xlarge, TP8, LNC1, bf16)

Text-only serving of Qwen3.6-35B-A3B (40 layers: 3 Gated DeltaNet layers per full-attention layer,
256 routed experts top-8 plus a shared expert in every layer). The whole forward pass runs on device
as NKI kernels in four NEFFs (decode:1, decode:8, prefill:1024, mixed:8), served by the Rust engine
over libnrt with an OpenAI-compatible API (bound to 127.0.0.1).

Campaign: `campaigns/qwen3.6-35b-a3b` (goal, `STATUS.md`, every tactic tried in `TACTICS.md`).
Kernels: `kernels/`. Kernel tests (NKI simulator): `tests/`.

## Results

`usmith bench`, random prompts, ISL 1024 / OSL 512, 120 s per run, branch `qwen36-moe` 5e6e562.
Decode batches pad to 1 or 8 rows; prompts prefill in one 1024-token chunk, alone or inside a
mixed step with the running decodes.

| concurrency | output tok/s per user p50 | TTFT p50 / p90 | output tok/s (all users) | requests | raw |
|---|---|---|---|---|---|
| 1 | 106.8 | 0.176 / 0.191 s | 103 | 25 | [`r3`](../../campaigns/qwen3.6-35b-a3b/bench/tp8_c1_isl1024_osl512_r3.jsonl) |
| 4 | 33.8 | 0.391 / 0.612 s | 132 | 32 | [`r3`](../../campaigns/qwen3.6-35b-a3b/bench/tp8_c4_isl1024_osl512_r3.jsonl) |
| 8 | 32.4 | 0.392 / 0.777 s | 253 | 64 | [`r3`](../../campaigns/qwen3.6-35b-a3b/bench/tp8_c8_isl1024_osl512_r3.jsonl) |

Coherence check (greedy, 24 tokens): 8 of 8 prompts give the same text run one at a time and run 8 at
once. Server step stats over the runs: host time 4.3 us per decode step; 8.5 ms per prefill or mixed
step (4-5% of the step).

Earlier runs on the same harness: 76.1 tok/s at c=1 and 3.40 at c=8 (`r1`), then 104.3 and 31.2 (`r2`).

These runs predate the stacked decode build. With it (`vllm bench serve`, next section): 120 / 203 / 378
output tok/s at c=1 / 4 / 8, TPOT p50 8.0 / 19.0 / 20.4 ms.

Comparison with upstream vllm-neuron on the same box: next section.

## Against vllm-neuron (same box)

Upstream: vllm-neuron 0.32.0.1.3.0 (vllm 0.32.0, torch 2.13, neuronx-cc 2.29) with the merged contrib model
`contrib/models/qwen3_6_35b_a3b_fp8` (vllm-neuron PR #283), serving the same bf16 checkpoint. The contrib reads
per-expert keys, so the fused expert tensors were split into per-expert tensors (same bf16 values). Config:
TP4 LNC2 (the contrib's MoE prefill kernel runs at LNC2 only), max model length 2048, 2048-token prefill
bucket, decode buckets 1/4/8, block size 128 with 136 blocks (the 32-token default ran out of HBM: the
contrib keeps one DeltaNet state row per KV block), on-device greedy sampling. Both servers on the same
trn2.3xlarge, one at a time. Client: `vllm bench serve`, random prompts, ISL 1024 / OSL 512, `--ignore-eos`,
8 prompts per concurrency level. Raw: [`vllm_compare/`](../../campaigns/qwen3.6-35b-a3b/bench/vllm_compare/).

| ms unless noted | c=1 usmith | c=1 vllm-neuron | c=4 usmith | c=4 vllm-neuron | c=8 usmith | c=8 vllm-neuron |
|---|---|---|---|---|---|---|
| TTFT p50 | 180 | 252 | 382 | 613 | 385 | 1092 |
| TTFT p90 | 181 | 253 | 386 | 972 | 388 | 1919 |
| TPOT p50 | 8.0 | 61.8 | 19.0 | 75.6 | 20.4 | 95.1 |
| TPOT p90 | 8.1 | 62.5 | 19.4 | 76.6 | 20.8 | 97.0 |
| ITL p50 | 8.0 | 61.8 | 18.3 | 74.8 | 18.4 | 93.6 |
| ITL p90 | 8.1 | 63.3 | 18.4 | 76.6 | 18.5 | 95.5 |
| E2E p50 | 4282 | 31841 | 10108 | 39351 | 10832 | 49658 |
| E2E p90 | 4292 | 32176 | 10123 | 39545 | 10856 | 50304 |
| output tok/s | 120 | 16.1 | 203 | 52.2 | 378 | 82.4 |

usmith numbers are from the stacked decode build (one `attention_tkg` call for all rows, `gdn_tkg` over all
heads at once, DeltaNet state loaded from its slot straight into SBUF; TACTICS T033, T034, T036). Before it: TPOT p50 9.5 / 29.8 / 31.0 ms and 92 / 124 / 243 tok/s at
c=1 / 4 / 8 (those runs predate the issue #22 fix, so their token counts and tok/s are low by 3-11%). With
`usmith bench` (120 s runs, same lengths) vllm-neuron gives 16.6 / 13.4 / 10.6 tok/s per user p50 at
c=1 / 4 / 8 and TTFT p50 0.24 / 0.95 / 1.43 s (`vllm_compare/bench_vllm_tp4_c*.jsonl`). The server sends one SSE chunk per
token and a final usage chunk (`stream_options.include_usage`, issue #22). Every usmith run here counts
exactly 512 output tokens per request (`total_output_tokens` = 4096 / 16384 / 32768), and `usmith audit`
checks this for every committed bench JSON. Greedy outputs on 8 short prompts: 5 identical over
the first 80 characters, 3 differ at near-tie tokens (word order, one word late in the text).

## Device time per step (nrt_time_tp median, all 8 ranks)

| program | 2026-12-14 morning | before stacked decode | now | entitlement floor |
|---|---|---|---|---|
| decode:1 | 13.3 ms | 9.39 ms | 8.14 ms | 3.25 ms |
| decode:8 | 57.9 ms | 28.8 ms | 18.3 ms | 9.40 ms |
| prefill:1024 | 237 ms | 154 ms | 154 ms | 29.3 ms |
| mixed:8 (1024-token chunk + 8 rows) | 286-370 ms | 175 ms | 173 ms | 38.7 ms |

Floors come from `usmith entitle` (weights and KV bytes at the measured 311 GB/s). Where the gap is:
decode is chains of small dependent DMAs and per-row loops (latency, not bytes); prefill MoE runs 320
static expert blocks at about 25% fill. Details: `campaigns/qwen3.6-35b-a3b/STATUS.md`.

## Known issues

* c=4 runs the 8-row decode NEFF (18.3 ms), so per-user speed at c=4 is close to c=8. A 4-row
  bucket would help.
* mixed:8 decode rows still use the per-row attention path.
* No accuracy gate against the HF model yet (only the coherence check above and kernel-level
  simulator tests).
* Attention-only layer error on device is 1.0e-2 to 1.1e-2 against a 1e-2 bound (open).
* Only the 1024-token prefill bucket is built; longer prompts need prefill:2048 / 3072.
