# STATUS: qwen3-8b-latency

Live snapshot only (<= 100 lines; enforced by `usmith audit`). Chronological history lives in `CHANGELOG.md` and `tactics.jsonl` (`usmith tactic show`).

## Phase
Phase 1 (active) — Qwen3-8B BF16 on `trn2.3xlarge`, TP8 at LNC1 (all 8 physical cores), 4096 context, continuous batching (`decode:1/8@c2048`, `prefill:256/1024@p128/p1024`, `mixed:8` at C=512).

## Current best (`7e20165`, T037)
Measured roofs (`roofs.json`): 311 GB/s per core all-8-cores active (2.49 TB/s chip). Decode B=1 ideal floor: **6.18 ms** (`usmith entitle --tp 8`).

| workload (ISL / OSL, c) | decode step p50 | interactivity (tok/s/user) | TTFT p90 | total output tok/s | runs | evidence |
|---|---:|---:|---:|---:|---:|---|
| 1024 / 512, c=1 | 8.04 ms (1.30x floor) | 124.4 p90 (124.6 p50) | 0.065 s | 123 | 1 | `bench/tp8_sbuf_c1_isl1024_osl512_r1.jsonl` |
| 1024 / 512, c=8 (mixed C=512) | 10.46 ms (B=8) / 43.4 ms (mixed) | 94.0 p50 (93.5 p90) | 0.130 s | 735 | 2 | `bench/tp8_m512_c8_isl1024_osl512_r{1,2}.jsonl` |
| 3500 / 512, c=1 (v5) | 9.19 ms | 107.2 p90 | 0.215 s | 108 | 1 | `bench/tp8_arsbuf_lnc1_ctx4096_isl3500_osl512.jsonl` |

Cross-check (`vllm bench serve`, T033 build, 1024/256, 2 runs each): c=1 median TPOT 8.68 ms / TTFT 69 ms; c=8 median TPOT 12.35 ms / ITL 10.26 ms / TTFT 150 ms / 605 tok/s (`bench/vllmbench/tp8_dc_*`).

## Correctness & gates
* 1-layer device vs NumPy: TP8 decode, chunked prefill, and mixed step all <= 0.0095 rel across all 8 ranks.
* Teacher-forced logit gate vs HF fp32 (`--tokens 512 --forced`, 2,048 positions): **0.9922** (16 misses, all fp32 near-ties with top-1/top-2 gap 0.016–0.160) — passes GOAL's `>= 0.99`.
* Free-running greedy gate (default `campaign.yaml` cmd): **fails** on `"Trainium is"` token 5 (bf16 near-tie vs fp32 HF); 3/4 prompts match 64/64.
* Open check: rerun batched-vs-alone check on the T037 C=512 mixed build. Recall passes (4/4 at 1008–3492 tokens).

## Baselines
* `vllm-neuron` / `sglang-neuron` tuned Phase 0.3 runs on this box: **not yet recorded** in `baselines/`.
* Reference only (untuned, older SDK): `vllm-neuron 0.24` (TP4 LNC2, 8 physical cores, ISL 3500): TPOT p50 70.9 ms, TTFT p50 242 ms.
* Reference GPU (vLLM PR #64979, H200 bf16, 1024/256): median TPOT 6.01 ms (c=1) / 6.40 ms (c=8) — both below Trn2's 6.18 ms single-token bf16 floor.

## 2026-12-22 matrix (`bench/mx_20261222/SUMMARY.txt`, 3 repeats, `vllm bench serve` 0.32)
Main: c1 122.3 tok/s / TTFT p90 78.1 ms; c4 374.8 / 153.9; c8 715.1 / 168.0, ITL p99 51.1; c16 716.1 / 5862 (8 slots); 3500 c1 115.1 / 225.3. Spread <= 1%. T040 (mixed MLP all-reduce in SBUF, default on `mixed-sbuf-8b`): ITL p99 c8 50.3, TTFT c4 151.6, rest within spread. Dropped: C=496 (T038), SBUF attention all-reduce (T039).

## Ranked open gaps (TP8 LNC1)
1. **Vendor `nkilib` kernels & specialize weight-load DMA efficiency (~2.0 ms/step at B=1):** vendor image's `c128_giga_kernel` attention, `attention_tkg`, `qkv`, `mlp`, `gather` into `engines/qwen3_8b/kernels/vendor/` (upstream removed `c128_giga_kernel`), replace trace-time monkeypatches with source edits, then fix `wqkv`/`wo` load rates (~203–211 GB/s vs 311 GB/s roof).
2. **All-reduce contention with next-layer weight prefetch (~0.7 ms/step, ~20 us/layer):** 73 collectives slow from 8–11 us to 21–33 us when concurrent weight DMAs share queues.
3. **B=16 decode bucket & per-B mixed programs (T041, branch `b16-per-b-mixed`):** built and served 2026-12-22; panicked at c=16 (`len 8, index 8`) because `NrtExecutor::run` capped single-output `next_tokens` reads at `bucket` instead of `bucket + 1` on `Phase::Mixed` (fixed on `b16-per-b-mixed` with `staged::next_token_count`). Rerun the 3-repeat matrix (c=8 `168 -> 207 ms` was `n=1`; `engine.rs` tests prove `--max-running 8` vs `16` are step-identical at `c=8`).
4. **Baselines & milestone gates:** run tuned `vllm-neuron` / `sglang-neuron` baselines and GSM8K milestone gate; 3-repeat confirmation at c=1 and c=8.
5. **Async launch (`USMITH_NRTA`):** retry T034 with threaded first-execution CCOM bootstrap, then device-side token feedback.

## Fresh-box rebuild recipe (~25 min compiles, NVMe not `/dev/shm`)
Build B=8 (`USMITH_TP=8 USMITH_DECODE_B=8 USMITH_KV_SEQS=8 USMITH_TP4_CONTEXT=4096`), `add-decode-step-tp` (B=1), `compile-prefill-tp4` 256/1024 `--chunked` (+ `@p128`/`@p1024`), `compile-mixed-tp4 512` (+ `--prior 1024`), `USMITH_DECODE_CTX=2048` variants (skip 1536 at B=8: block len shrinks to 4), then `add_prefill_tp4` / `add_mixed_tp4` / `add_prior_variants` / `add_decode_ctx_variants`.

## Questions for the human
* **Core budget (`GOAL.md`):** GOAL specifies 4 NeuronCores, while TP8 LNC1 uses 8 physical cores (same silicon as TP4 LNC2). Approve updating `GOAL.md` & `campaign.yaml` to 8 physical cores (`tp: 8`)?
* **Logit gate (`campaign.yaml`):** Update default `logits` gate command to `--forced --ref hf --tokens 512 --min-top1 0.99` (or bf16 reference) so `usmith gates` passes cleanly?
* **Sub-6 ms TPOT:** Single-token bf16 cannot beat the 6.18 ms floor on Trn2. Next track after single-step tuning: speculative decoding (greedy-verified) or FP8 weights?
