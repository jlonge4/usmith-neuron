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

## Device numbers (2026-12-14, `qwen36-moe` 69eb973, real per-rank shapes, B=1, median of 100)

| build | tkg | gather (default) |
|---|---|---|
| g / gg | 1216 / 1539 us | 1086 / 1334 us |
| a / aa | 1198 / 1625 us | 1125 / 1511 us |

Per layer with gather: DeltaNet+MoE 249 us (406 on 2026-12-12; T020 gave ~83, gather ~74),
attention+MoE 386 us, fixed ~840 us. Projects to ~12.2 ms per 40-layer step vs a 3.25 ms floor.

Device test runs (2026-12-14, tests run unchanged with simulate swapped for compile + NeuronCore run):
test_moe_decode + test_moe_prefill 10/10, test_prefill + test_mixed_step 4/4, test_validate_gdn 10/10
of those finished (the rollout was stopped: one process launch per step; it passes in the simulator;
the in-place test cannot pass with copied inputs). test_step: g and ga h 8.3e-3 / 9.1e-3 pass.

## End to end (2026-12-14, `qwen36-moe` 5648333, Rust engine over libnrt, TP8 LNC1 trn2.3xlarge)

40-layer `decode:1` and `prefill:1024` NEFFs (prior 4096) from the real checkpoint export; coherent
greedy text (short prompts identical through decode-only and prefill paths; a 1944-token prompt runs
as two chunks). c=1, ISL 1024, OSL 512, 120 s (`bench/tp8_c1_isl1024_osl512_r1.jsonl`): 76.1 tok/s
per user p50 (TPOT ~13.1 ms), TTFT p50 0.245 s / p90 0.262 s, 18 requests. Accuracy gates vs HF not
run yet; no tuned baseline measured. Not built: decode:8, mixed:8, prefill:2048/3072.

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

1. Device: time `moe_decode` and `moe_prefill_kernel` at T = 1, 8, 16, 32, 64, 1024; set the
   decode/blockwise crossover from data; log achieved GB/s vs 311 in each MoE tactic.
2. Device: `prefill.py` N/2N layer builds -> per-layer time, TTFT vs vllm-neuron PR #68 (228.9 ms).
3. Device: mixed step N/2N timing vs the 38.66 ms floor (B=8 + C=1024).
4. Decide the conv-state device check (exact bf16 vs a relative bound) and the attention-only bound.
5. Accuracy gates vs HF; decode:8 + mixed:8 builds for continuous batching; c=8 bench.

## Questions for the human

None.
