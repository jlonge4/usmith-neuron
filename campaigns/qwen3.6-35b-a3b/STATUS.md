# STATUS: qwen3.6-35b-a3b

The coordinator keeps this file current. It rereads it after every context compaction.

## Phase

CPU phase (issue #6), target trn2.3xlarge / TP8 / LNC1 / BF16, text only.
Steps 0 and 1 are done; step 2 (NKI kernels in `nki.simulate`) is in progress.
No device runs in this phase.

**Host:** Lightsail x86_64, 2 vCPU, ~1 GB RAM + 10 GB swap, Ubuntu 24.04.
Neuron SDK: `neuronx-cc 2.29.16866.0`, NKI 0.8 (simulator + nkilib), torch
2.15.0+cpu, transformers 5.27.1, Python 3.12.

## Step 0: entitlement (done)

Campaign scaffold created with the issue's GOAL verbatim. Roofs copied from
`qwen3-8b-latency` (311 GB/s per core, all 8 cores loaded) plus the measured
8 us 8-rank all-reduce latency from `methodology/DEVICE.md`.

Ideal floors below are per rank, `usmith entitle --hardware trn2-lnc1 --tp 8`
with measured `roofs.json`; the full reports and JSON are in `entitle/`.

| step | TP8 MoE layout | ideal floor | note |
|---|---|---|---|
| decode B=1 | TP | 3.248 ms | 307.9 tok/s per request |
| decode B=1 | EP | 3.251 ms | all-to-all latency not measured, so EP is understated |
| decode B=8 | TP | 9.395 ms | 106.4 tok/s per user |
| decode B=8 | EP | 9.424 ms | |
| prefill C=512 | TP | 28.76 ms | 56.2 us/token |
| prefill C=1024 | TP | 29.26 ms | 28.6 us/token |
| prefill C=2048 | TP | 30.26 ms | 14.8 us/token |
| prefill C=3072 | TP | 31.26 ms | 10.2 us/token (W/Q at the 253 FLOP/B ridge) |
| prefill C=4096 | TP | 41.80 ms | compute-bound (W/P 37.5 ms) |
| mixed B=8 + C=1024 | TP | 38.66 ms | mixed-step floor |
| mixed B=8 + C=2048 | TP | 39.66 ms | |
| mixed B=8 + C=3072 | TP | 40.65 ms | |

Decisions: **T001** TP over EP; **T002** qualifies T001 (each rank's per-expert
slice must be exported contiguously, >=16 KB rows, or EP is likely cheaper);
**T003** prefill buckets 1024/2048/3072, chosen from the sweep.

The B=8 floor counts 64 distinct experts per layer. Uniform random routing gives
about 57 (256 x (1 - (1 - 8/256)^8)), so 9.4 ms is slightly pessimistic: it is
a floor, not a prediction.

Open: an all-to-all latency for `roofs.json` (needed before EP can be compared
fairly); the contiguous expert-slice export layout is now a requirement of the
export step (T002).

## Step 1: CPU goldens (done)

`engines/qwen3_6_35b_a3b/tests/test_goldens.py`, **8 passed**:

* full gated attention as a mixed step (B decode rows + one chunk) with a paged
  KV cache, partial rotary and output gate, checked against
  `Qwen3_5MoeAttention`; padded chunk rows inert;
* MoE block for both TP and EP layouts, checked against
  `Qwen3_5MoeSparseMoeBlock`;
* whole-model logits at TP8 (sum of 8 rank partials) against
  `Qwen3_5MoeForCausalLM`, at 2 and 4 layers.

The layer tests use **reduced dimensions** (hidden 64, 4 heads) so they fit
this host's ~1 GB RAM. The NKI simulator tests in step 2 run at the real TP8
per-rank shapes (hidden 2048, 2 query / 1 KV head, Dk=Dv=128), as the review
asked.

Reused unchanged: `engines/qwen38_27b/mixed_gdn_ref.py`, whose 8 tests pass at
both models' TP8 shapes.

## Step 2: NKI kernels in `nki.simulate` (in progress)

Validated at real TP8 per-rank shapes against the NumPy/torch goldens:

| kernel | source | simulator result |
|---|---|---|
| GDN decode (l2norm, gates, delta rule, gated norm fused) | `nkilib.experimental.gdn.gdn_tkg` | B=2: max abs out 4.4e-3 vs mean 2.1e-2; state 3.5e-4 vs 8.0e-4 |
| GDN chunk prefill (chunked delta rule) | `nkilib.experimental.gdn.gdn_cte` | S=128 carried state: out 3.5e-4 vs mean 3.3e-3; state 2.9e-3 vs mean 4.1e-2 |
| depthwise conv decode | `nkilib.experimental.gdn.gdn_conv1d_decode` | out 2.0e-4 vs scale 4.2e-2 |
| depthwise conv chunk | `nkilib.experimental.gdn.gdn_conv1d_prefill` (3-token carried state prepended) | out 3.6e-4 vs scale 7.5e-2 |

Remaining: full-attention qk-norm/partial-rope + paged KV + core attention,
MoE router/experts, collectives in `multi_rank_simulate`, then the fused
mixed programs, CPU compile, HBM-pair lint, `pyref`, and the device checklist.

## Questions for the human

None.
