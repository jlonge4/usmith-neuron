# Qwen/Qwen3-8B engine (trn2.3xlarge, TP8, LNC1, bf16)

Campaign: `campaigns/qwen3-8b-latency` (goal, status, every tactic tried). Kernels: `kernels/`.

## Results

Qwen3-8B bf16 on one trn2.3xlarge. The whole forward pass runs on device, served by the
Rust engine over its OpenAI-compatible API. Raw results: `campaigns/qwen3-8b-latency/bench/`; details,
correctness checks and next steps: `campaigns/qwen3-8b-latency/STATUS.md`; everything tried: `TACTICS.md`.

| workload (ISL / OSL, concurrency) | time per output token | TTFT p90 | output tok/s (all users) | runs |
|---|---|---|---|---|
| 1024 / 512, c=1 | 8.04 ms (124 tok/s) | 0.065 s | 123 | 1 |
| 1024 / 512, c=8, continuous batching | 10.6 ms (94.0 tok/s per user) | 0.130 s | 735 | 2 |
| 3500 / 512, c=1 | 9.19 ms (108 tok/s) | 0.215 s | 108 | 1 |

Config: TP8 at LNC1 (all 8 physical cores of a trn2.3xlarge), the whole decode step in one NEFF, 4096-token
context, with a second decode NEFF that reads only the first 2048 positions of the KV cache while every row fits. At c=8, prefill runs in 512-token chunks inside the same step as the running decodes, and new
requests join as slots free; a lone prompt of up to 1024 tokens prefills in one step. Every run is a ~300 s `usmith bench` run (`campaigns/qwen3-8b-latency/bench/`).

Measured on the previous build (T033) with vLLM's own client (`vllm bench serve`, random 1024 in / 256 out, 2 runs each): median TPOT
8.68 ms and median TTFT 69 ms at c=1, 12.3 ms and 150 ms at c=8, 605 tok/s (`bench/vllmbench/tp8_dc_*`).
vLLM PR #64979 reports 6.01 ms (c=1) and 6.40 ms (c=8) median TPOT on one H200 at the same lengths (stock
vLLM nightly, bf16).

For reference, vllm-neuron 0.24 (TP4, LNC2, 8 physical cores, older SDK) at 3500 / 512, c=1: 70.9 ms per
output token p50, TTFT p50 242 ms.

Decode step floor at TP8, B=1: 6.18 ms (`usmith entitle`; 1.92 GB of weights per core at 311 GB/s, the
bandwidth measured with all 8 cores copying at once). Measured: 8.04 ms server step p50 (1.30x the floor). History of every change and
its numbers: `campaigns/qwen3-8b-latency/CHANGELOG.md`.

## Against vllm-neuron (same box, 2026-12-14)

Upstream: vllm-neuron 0.32.0.1.3.0 (vllm 0.32.0, torch 2.13, neuronx-cc 2.29), its in-tree `qwen3` model, bf16,
TP4 LNC2, max model length 4096, 8 sequences, default buckets. usmith: TP8 LNC1, best config: decode:1/8 with
2048-context variants, mixed:8 with 512-token chunks (plus `@p1024`), prefill:1024 (plus `@p128`) and prefill:3584.
Both servers on the same trn2.3xlarge type, one at a time. Client for both: `vllm bench serve` from vllm-neuron
0.32.0.1.3.0, random prompts, OSL 512, `--ignore-eos`, 8 prompts per concurrency level. Raw:
[`vllm_compare/`](../../campaigns/qwen3-8b-latency/bench/vllm_compare/) (`usmith8bbest_*`, `vllm8b_*`).

ISL 1024 / OSL 512:

| ms unless noted | c=1 usmith | c=1 vllm-neuron | c=4 usmith | c=4 vllm-neuron | c=8 usmith | c=8 vllm-neuron |
|---|---|---|---|---|---|---|
| TTFT p50 | 81.6 | 69.9 | 153 | 138 | 204 | 239 |
| TTFT p90 | 83.6 | 71.4 | 204 | 235 | 205 | 400 |
| TPOT p50 | 8.1 | 10.4 | 10.2 | 11.8 | 10.8 | 13.3 |
| TPOT p90 | 8.1 | 10.4 | 10.4 | 12.0 | 11.0 | 13.7 |
| ITL p50 | 8.1 | 10.4 | 9.8 | 11.6 | 9.8 | 13.0 |
| ITL p90 | 8.1 | 10.6 | 9.9 | 11.8 | 10.0 | 13.3 |
| E2E p50 | 4209 | 5409 | 5374 | 6182 | 5723 | 7068 |
| E2E p90 | 4216 | 5411 | 5424 | 6186 | 5761 | 7116 |
| output tok/s | 121 | 94.6 | 373 | 332 | 706 | 580 |

ISL 3500 / OSL 512, c=1:

| ms unless noted | usmith | vllm-neuron |
|---|---|---|
| TTFT p50 / p90 | 229 / 230 | 209 / 209 |
| TPOT p50 / p90 | 8.3 / 10.8 | 10.4 / 10.4 |
| ITL p50 / p90 | 8.3 / 8.3 | 10.4 / 10.6 |
| E2E p50 / p90 | 4465 / 4468 | 5546 / 5548 |
| output tok/s | 107 | 92.3 |

Decode is faster at every concurrency (TPOT p50 22% lower at c=1, 19% at c=8) and output tok/s is 12 to 28% higher.
vllm-neuron has the lower TTFT at c=1 (69.9 vs 81.6 ms), at c=4 p50 (138 vs 153 ms) and on the 3500-token prompt
(209 vs 229 ms); ours is lower at c=8 (204 vs 239 ms p50, 205 vs 400 ms p90).
