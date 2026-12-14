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

## Device numbers (2026-12-12, `qwen36-validate`, real per-rank shapes, B=1, median of 100)

g 1213 us, gg 1619, a 1203, aa 1630: DeltaNet+MoE 406 us/layer, attention+MoE 427, fixed ~800.
Projects to ~17.3 ms per 40-layer step vs a 3.25 ms floor. MoE (moe_tkg) ~137 us/layer of it.

## Kernels (engines/qwen3_6_35b_a3b/kernels)

| kernel | state |
|---|---|
| `step.py` decode step (embed, layers, vocab-split head) | device-validated (T011); MoE path `USMITH_Q36_MOE=tkg` (default) or `gather` |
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

None in `test_validate_gdn.py` (12 pass, 2026-12-14). The chunk state bound follows scan length:
gdn_cte alone (golden's exact inputs) 3.27e-3 @128 / 4.03e-3 @1024; the engine adds ~1.2e-3 at any
length (`test_chunk_state_error_over_gdn_cte_floor`). The chunk rec state is in/out (gdn_cte contract).

## Next

1. Device host: `USMITH_Q36_MOE=gather pytest engines/qwen3_6_35b_a3b/tests/test_step.py`, then time
   g/gg vs 1213/1619 us (target MoE ~137 -> ~30 us/layer). Make `gather` the default if it holds.
2. Device: time `moe_decode` and `moe_prefill_kernel` at T = 1, 8, 16, 32, 64, 1024; set the
   decode/blockwise crossover from data; log achieved GB/s vs 311 in each MoE tactic.
3. Device: `prefill.py` N/2N layer builds -> per-layer time, TTFT vs vllm-neuron PR #68 (228.9 ms).
4. Device: re-time g/gg after T020 (DeltaNet decode re-layout DMAs 60 -> 10 per layer at B=1).
5. Device: mixed step N/2N timing vs the 38.66 ms floor (B=8 + C=1024).

## Questions for the human

None.
