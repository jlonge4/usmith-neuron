# Qwen/Qwen3-8B engine (trn2.3xlarge, TP8, LNC1, bf16)

Campaign: `campaigns/qwen3-8b-latency` (goal, status, every tactic tried). Kernels: `kernels/`.

## Results

Qwen3-8B bf16 on one trn2.3xlarge. The whole forward pass runs on device, served by the
Rust engine over its OpenAI-compatible API. Raw results: `campaigns/qwen3-8b-latency/bench/`; details,
correctness checks and next steps: `campaigns/qwen3-8b-latency/STATUS.md`; everything tried: `usmith tactic show campaigns/qwen3-8b-latency`.

| workload (ISL / OSL, concurrency) | TPOT p90 | TTFT p90 | E2E p90 | output tok/s (all users) |
|---|---|---|---|---|
| 1024 / 512, c=1 | 8.0 ms | 78.1 ms | 4.18 s | 123 |
| 1024 / 512, c=4, continuous batching | 10.2 ms | 152 ms | 5.37 s | 383 |
| 1024 / 512, c=8, continuous batching | 10.9 ms | 169 ms | 5.70 s | 720 |
| 3500 / 512, c=1 | 8.2 ms | 310 ms | 4.52 s | 115 |

Config: TP8 at LNC1 (all 8 physical cores of a trn2.3xlarge), the whole decode step in one NEFF, 4096-token
context, with a second decode NEFF that reads only the first 2048 positions of the KV cache while every row fits. With
running requests, prefill runs in 512-token chunks inside the same step as the running decodes, and new
requests join as slots free; a lone prompt of up to 1024 tokens prefills in one step. Client: `vllm bench serve`
from vllm-neuron 0.32.0.1.3.0, random prompts, `--ignore-eos`, 8 prompts per concurrency level; every request
counts exactly 512 output tokens (`total_output_tokens`, checked by `usmith audit`). With 8 prompts, p90 is close
to the slowest request: the 3500-token TTFT p90 (310 ms) is set by the slowest of the 8 prefills. Raw:
`campaigns/qwen3-8b-latency/bench/vllm_compare/usmith8bbest_*`.

vLLM PR #64979 reports 6.01 ms (c=1) and 6.40 ms (c=8) TPOT on one H200 at 1024 in / 256 out (stock vLLM
nightly, bf16; the PR gives medians only, no p90).

For reference, vllm-neuron 0.24 (TP4, LNC2, 8 physical cores, older SDK) at 3500 / 512, c=1: 70.9 ms per
output token and TTFT 242 ms (medians; no p90 was recorded for that run).

Decode step floor at TP8, B=1: 6.18 ms (`usmith entitle`; 1.92 GB of weights per core at 311 GB/s, the
bandwidth measured with all 8 cores copying at once). Measured: TPOT p90 8.0 ms at c=1 (1.29x the floor). History of every change and
its numbers: `campaigns/qwen3-8b-latency/CHANGELOG.md`.

## Against vllm-neuron (same box, 2026-12-14)

Upstream: vllm-neuron 0.32.0.1.3.0 (vllm 0.32.0, torch 2.13, neuronx-cc 2.29), its in-tree `qwen3` model, bf16,
TP4 LNC2, max model length 4096, 8 sequences, default buckets. usmith: TP8 LNC1, best config: decode:1/8 with
2048-context variants, mixed:8 with 512-token chunks (plus `@p1024`), prefill:1024 (plus `@p128`) and prefill:3584.
Both servers on the same trn2.3xlarge type, one at a time. Client for both: `vllm bench serve` from vllm-neuron
0.32.0.1.3.0, random prompts, OSL 512, `--ignore-eos`, 8 prompts per concurrency level. Raw:
[`vllm_compare/`](../../campaigns/qwen3-8b-latency/bench/vllm_compare/) (`usmith8bbest_*`, `vllm8b_*`).

ISL 1024 / OSL 512 (all p90):

| ms unless noted | c=1 usmith | c=1 vllm-neuron | c=4 usmith | c=4 vllm-neuron | c=8 usmith | c=8 vllm-neuron |
|---|---|---|---|---|---|---|
| TTFT p90 | 78.1 | 71.4 | 152 | 235 | 169 | 400 |
| TPOT p90 | 8.0 | 10.4 | 10.2 | 12.0 | 10.9 | 13.7 |
| ITL p90 | 8.1 | 10.6 | 9.8 | 11.8 | 9.9 | 13.3 |
| E2E p90 | 4178 | 5411 | 5372 | 6186 | 5697 | 7116 |
| output tok/s | 123 | 94.6 | 383 | 332 | 720 | 580 |

ISL 3500 / OSL 512, c=1 (all p90):

| ms unless noted | usmith | vllm-neuron |
|---|---|---|
| TTFT p90 | 310 | 209 |
| TPOT p90 | 8.2 | 10.4 |
| ITL p90 | 8.3 | 10.6 |
| E2E p90 | 4522 | 5548 |
| output tok/s | 115 | 92.3 |

TPOT p90 is lower at every point (23% at c=1, 15% at c=4, 20% at c=8, 21% at 3500 tokens) and output tok/s is
15 to 30% higher. vllm-neuron has the lower TTFT p90 at c=1 (71.4 vs 78.1 ms) and on the 3500-token prompt
(209 vs 310 ms); ours is lower at c=4 (152 vs 235 ms) and c=8 (169 vs 400 ms).
