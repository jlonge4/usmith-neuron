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
