# STATUS: qwen3.6-35b-a3b

Current state only (<= 100 lines). History: `CHANGELOG.md`; reasons: `TACTICS.md` (T001-T019).

## Phase

Target trn2.3xlarge / TP8 / LNC1 / BF16, text only. Issue #6: CPU onboarding done for the kernels
(steps 0-5); the fused decode step runs on device (T011, T013-T014). Current work, from the issue #6
comments of 2026-12-13 (13:02 decode, 13:19 prefill) and 2026-12-14 00:56 (MoE small-batch notes):
MoE layout + kernels, T010, the prefill program (simulated + compiled), routing off the load path.
Branch `qwen36-moe` (main merged in via PR #10; `.usmith/active` = qwen3.6-35b-a3b).

**Host (CPU box):** Lightsail x86_64, 2 vCPU, ~1 GB RAM + 10 GB swap. neuronx-cc 2.29, NKI 0.8.
Run compiles with `PATH=$HOME/nki/bin:$PATH` (else `can't open file '<dir>/None'`) and the simulator
with `NEURON_LOGICAL_NC_CONFIG=1`. `tests/test_step.py` (8-rank simulate) is OOM-killed here for
every MoE path: run it on the device host. Run simulator tests one at a time (memory).

## Floors (per rank, `entitle/`)

Decode B=1 3.25 ms, B=8 9.40 ms; prefill C=1024 29.26 ms; mixed B=8 + C=1024 38.66 ms.
MoE weights per layer per rank: ~197 MB (0.63 ms at 311 GB/s) for any chunk >= ~128 tokens.

## Device numbers (2026-12-14, `qwen36-moe` aa0dbe3, 40-layer NEFFs, prior 4096, nrt_time_tp median)

| program | morning (5648333 / 9545f88) | now | floor |
|---|---|---|---|
| decode:1 | 13.3 ms | 9.60 ms | 3.25 |
| decode:8 | 57.9 ms | 30.0 ms | 9.40 |
| prefill:1024 | 237 ms | 167 ms | 29.26 |
| mixed:8 (C=1024) | 286-370 ms | 190 ms | 38.66 |

1-layer B=8 builds (7e9bc2b): DeltaNet+MoE 1341 us, attention+MoE ~1.9 ms (B=1: 1028 / 1114 us).
Where the gap is (T023-T028): decode is dependent small DMAs and per-row loops (latency, not bytes);
prefill MoE is 320 static blocks at ~25% fill with 16 PE transposes per block (~0.45 us each).

## End to end (2026-12-14, `qwen36-moe` aa0dbe3, Rust engine over libnrt, TP8 LNC1 trn2.3xlarge)

ISL 1024 / OSL 512, 120 s, programs decode:1/8, prefill:1024, mixed:8 (`bench/*_r2.jsonl`, T028):
c=1 104.3 tok/s per user p50, TTFT p50 0.176 s; c=8 31.2 tok/s per user p50, TTFT p50 0.40 / p90
0.79 s, 244 tok/s total. Host time per decode step 3.8 us. Coherence: 7/8 prompts identical seq vs
concurrent; "The capital of France is" diverges under c=8 (open). No HF accuracy gate, no baseline.

## Kernels (engines/qwen3_6_35b_a3b/kernels)

| kernel | state |
|---|---|
| `step.py` decode step (embed, layers, vocab-split head) | device-validated (T011, T022); MoE path `USMITH_Q36_MOE=gather` (default) or `tkg` |
| `mixed_gdn.py` DeltaNet decode + chunk | device-validated (T009); chunk takes `chunk_len` (T010); decode re-layout ~10 DMAs at any B (T020, was 60 at B=1, ~480 at B=8) |
| `mixed_attention.py` attention decode + chunk | simulator + device (attention-only ~1e-2, open) |
| `moe_prefill.py` router + metadata + blockwise experts (T016) | simulator: T=1024/E=256 rel L2 0.29%; compile 37 s / 603 MB |
| `moe_decode.py` 8 routed + shared expert, one PSUM; router top-k into SBUF (T018) | simulator B=1, B=8 (HBM ids and router); step `gather` compiles (g, ga B=1; g B=8) |
| `prefill.py` prefill-only step, one chunk (T019) | simulator TP2/E128 n=200/256: h 7.7e-3 (g), 9.0e-3 (a); compile C=1024 TP8 g/a/ga 51/41/100 s |
| `mixed_step.py` chunk + B decode rows, one NEFF (T021) | simulator TP2/E128 chunk 200/256 + B=2: all states, K/V, tokens; compile C=1024 B=8 g/a/ga 73/45/149 s |
| `qk_norm_rope.py` | tiled over 128 rows (C > 128 hit the partition limit, found by the prefill test) |
| `mixed_moe.py` moe_tkg in 128-token tiles (T008) | superseded for prefill by `moe_prefill.py` |

One export layout serves both MoE kernels: `w_gu [E, H, 2, I]`, `w_d [E, I, H]`, shared
`w_sgu [H, 2I]`, `w_sd [I, H]`. Decode reads it with h = p*16 + j (4 KB per partition per expert).

`usmith lint` on `moe_prefill.py` / `moe_decode.py` (dims bound): ok. Per-block metadata comes from
block-transposed SBUF tables (no 4-byte loads in the block loop); the remaining per-block DMAs are
the expert weights, the token gather and the routed store (>= 4 KB rows), annotated allowed.

## Decisions in force

* T001: TP8 MoE layout. EP / all-to-all-v reconsidered 2026-12-13 and not taken: activations are
  replicated under TP (no dispatch needed), HBM holds one layout, EP decode B=1 reads ~3x the bytes.
* nkilib `moe_cte` is LNC2-only on TRN2 (T016): do not use it at LNC1.
* T003 prefill buckets 1024/2048/3072.

## Known failures

Device only, both MoE paths: test_step's exact bf16 conv-state check differs by one bf16 step in a few
entries (0.01770 vs 0.01758; the device conv rounds differently, rel ~3e-4), and attention-only h is
1.00e-2 (gather) / 1.13e-2 (tkg) against 1e-2 (open since 2026-12-12). None in `test_validate_gdn.py`
in the simulator (12 pass, 2026-12-14). The chunk state bound follows scan length:
gdn_cte alone (golden's exact inputs) 3.27e-3 @128 / 4.03e-3 @1024; the engine adds ~1.2e-3 at any
length (`test_chunk_state_error_over_gdn_cte_floor`). The chunk rec state is in/out (gdn_cte contract).

## Next

1. MoE prefill: x^T once per chunk (128 PE transposes, not 5120) + per-block column gather on GpSimd.
2. Decode: keep activations/state in SBUF across a layer (vendored nkilib kernels, Apache header kept).
3. The c=8 divergence on "The capital of France is": greedy tokens vs HF on CPU, per-row checks.
4. Decode attention: one attention call for all B rows (nkilib attention_tkg block-KV; d=256 check).
5. Accuracy gates vs HF; a tuned vllm-neuron baseline for this model; prefill:2048/3072 builds.

## Questions for the human

None.
