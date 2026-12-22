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

## Device numbers (2026-12-14, `qwen36-moe` 5e6e562, 40-layer NEFFs, prior 4096, nrt_time_tp median)

| program | morning (5648333 / 9545f88) | now | floor |
|---|---|---|---|
| decode:1 | 13.3 ms | 9.39 ms | 3.25 |
| decode:8 | 57.9 ms | 28.8 ms | 9.40 |
| prefill:1024 | 237 ms | 154 ms | 29.26 |
| mixed:8 (C=1024) | 286-370 ms | 175 ms | 38.66 |

Where the gap is (T023-T031): decode is dependent small DMAs and per-row loops (latency, not bytes);
prefill MoE is 320 static blocks at ~25% fill; GpSimd (software DGE) is near saturated there.
nrt_time_tp zero-fills inputs (all tokens to the same experts): serve-test every MoE change (T031).

## End to end (2026-12-14, `qwen36-moe` 5e6e562, Rust engine over libnrt, TP8 LNC1 trn2.3xlarge)

ISL 1024 / OSL 512, 120 s (`bench/*_r3.jsonl`, T032; results table in the engine README):
c=1 106.8 tok/s per user p50, TTFT p50 0.176 s; c=4 33.8, TTFT p50 0.39 s; c=8 32.4, TTFT p50 0.39 /
p90 0.78 s, 253 tok/s total. Host 4.3 us per decode step, 8.5 ms per prefill/mixed step. Coherence:
8/8 prompts identical seq vs concurrent. No baseline.

Logits gate (`engines/qwen3_6_35b_a3b/logits_gate.py`, rule in `usmith/logits_gate.py`): 512
teacher-forced tokens of the checkpoint's README.md; path A prefill:1024 all rows, path B prefill:1024 on
448 tokens then 64 decode:1 steps. Rule: device median and p90 logits rel L2 vs a layer-wise fp32 forward
no worse than bf16 transformers', top-1 agreement with fp32 no lower. Not yet judged: the bf16 golden ran
(67 s; text top-1 0.620) and A's prefill ran (h equal on all ranks), then the box was terminated by the
platform during B's decode loop (2026-12-15). Each nrt_run_tp run reloads the 70 GB export (96-142 s).

## Kernels (engines/qwen3_6_35b_a3b/kernels)

| kernel | state |
|---|---|
| `step.py` decode step (embed, layers, vocab-split head) | device-validated (T011, T022); MoE path `USMITH_Q36_MOE=gather` (default) or `tkg` |
| `mixed_gdn.py` DeltaNet decode + chunk | device-validated (T009); chunk takes `chunk_len` (T010); decode re-layout ~10 DMAs at any B (T020, was 60 at B=1, ~480 at B=8) |
| `mixed_attention.py` attention decode + chunk | simulator + device (attention-only ~1e-2, open) |
| `moe_prefill.py` router + metadata + blockwise experts (T016) | simulator: T=1024/E=256 rel L2 0.29%; compile 37 s / 603 MB |
| `moe_decode.py` 8 routed + shared expert, one PSUM; router top-k into SBUF (T018) | simulator B=1, B=8 (HBM ids and router); step `gather` compiles (g, ga B=1; g B=8) |
| `prefill.py` prefill-only step, one chunk (T019) | simulator TP2/E128 n=200/256: h 7.7e-3 (g), 9.0e-3 (a); compile C=1024 TP8 g/a/ga 51/41/100 s |
| `mixed_step.py` chunk + B decode rows, one NEFF (T021); `impl=ragged` default: ragged attention + one DeltaNet pass | ragged on device 2026-12-22 (T037, `bench/mx_20261222/`): TTFT p90 c4/c8 -2.6%, ITL p99 c8 180.8 vs 186.2 ms, tok/s equal; batch check 3 of 8 differ vs split 1: inconclusive |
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

1. MoE prefill: fewer empty blocks (320 static at ~25% fill) and less software-DGE work on GpSimd.
2. Decode: keep activations/state in SBUF across a layer (vendored nkilib kernels, Apache header kept).
3. A 4-row decode bucket (c=4 runs decode:8 today) or a cheaper decode:8.
4. Decode attention: one attention call for all B rows (nkilib attention_tkg block-KV; d=256 check).
5. Run the logits gate to a verdict; a tuned vllm-neuron baseline for this model; prefill:2048/3072 builds.

## Questions for the human

* `campaign.yaml` gate `gdn-golden` runs `engines/qwen38_27b/tests`, not the Qwen3.6 tests
  (`qwen36-golden` runs those). Should it point at the Qwen3.6 DeltaNet tests
  (`engines/qwen3_6_35b_a3b/tests/test_validate_gdn.py`) instead?
