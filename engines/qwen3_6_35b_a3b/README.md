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

There is no tuned baseline (vLLM or other) for this model on Neuron yet, so these numbers carry no
comparison.

## Device time per step (nrt_time_tp median, all 8 ranks)

| program | 2026-12-14 morning | now | entitlement floor |
|---|---|---|---|
| decode:1 | 13.3 ms | 9.39 ms | 3.25 ms |
| decode:8 | 57.9 ms | 28.8 ms | 9.40 ms |
| prefill:1024 | 237 ms | 154 ms | 29.3 ms |
| mixed:8 (1024-token chunk + 8 rows) | 286-370 ms | 175 ms | 38.7 ms |

Floors come from `usmith entitle` (weights and KV bytes at the measured 311 GB/s). Where the gap is:
decode is chains of small dependent DMAs and per-row loops (latency, not bytes); prefill MoE runs 320
static expert blocks at about 25% fill. Details: `campaigns/qwen3.6-35b-a3b/STATUS.md`.

## Known issues

* c=4 runs the 8-row decode NEFF (28.8 ms), so per-user speed at c=4 is close to c=8. A 4-row
  bucket, or a cheaper 8-row step, would help.
* No accuracy gate against the HF model yet (only the coherence check above and kernel-level
  simulator tests).
* Attention-only layer error on device is 1.0e-2 to 1.1e-2 against a 1e-2 bound (open).
* Only the 1024-token prefill bucket is built; longer prompts need prefill:2048 / 3072.
