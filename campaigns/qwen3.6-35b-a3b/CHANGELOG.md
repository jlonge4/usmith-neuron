# Qwen3.6-35B-A3B campaign: changelog

History moved out of STATUS.md (the 100-line limit), verbatim. The reason for each change is in
`tactics.jsonl` (`usmith tactic show`); the current state is in `STATUS.md`.

## 2026-12-12/13 CPU onboarding steps 0-5 and first device validation (issue #6)

### Step 0: entitlement (done)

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

### Step 1: CPU goldens (done)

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

### Step 2: NKI kernels in `nki.simulate` (in progress)

Validated at real TP8 per-rank shapes against the NumPy/torch goldens:

| kernel | source | simulator result |
|---|---|---|
| GDN decode (l2norm, gates, delta rule, gated norm fused) | `nkilib.experimental.gdn.gdn_tkg` | B=2: max abs out 4.4e-3 vs mean 2.1e-2; state 3.5e-4 vs 8.0e-4 |
| GDN chunk prefill (chunked delta rule) | `nkilib.experimental.gdn.gdn_cte` | S=128 carried state: out 3.5e-4 vs mean 3.3e-3; state 2.9e-3 vs mean 4.1e-2 |
| depthwise conv decode | `nkilib.experimental.gdn.gdn_conv1d_decode` | out 2.0e-4 vs scale 4.2e-2 |
| depthwise conv chunk | `nkilib.experimental.gdn.gdn_conv1d_prefill` (3-token carried state prepended) | out 3.6e-4 vs scale 7.5e-2 |
| attention core, prefill | `nkilib.core.attention.attention_cte` (dense prior + active K/V, causal) | C=128 + 128 prior, 2 q / 1 kv head, d=256: max 1.1e-3 vs scale 2.7e-1 |
| attention core, decode row | same kernel with `seqlen_q=1` + `k_prior`/`prior_used_len` | 8.3e-5 vs scale 3.0e-2 |
| qk norm + partial rotary | own `engines/qwen3_6_35b_a3b/kernels/qk_norm_rope.py` | fp32 exact (5.5e-7); bf16 5.4e-2 on a scale of 9.5 (0.6%) |
| MoE selective experts (TP) | `nkilib.core.moe.moe_tkg.moe_tkg` | T=8, 256 experts x 64 columns, top-8: passes bf16 tolerance (T=2 max 6.5e-7) |
| paged-cache gather | `nkilib.experimental.misc.gather` | 256 rows from a 512-slot paged cache |
| paged KV write | own `engines/qwen3_6_35b_a3b/kernels/kv_write.py` (indirect DMA store) | 256 rows into a 512-slot cache; 1.0e-3 vs scale 4.6e-1 |
| MoE router | `nkilib.core.router_topk.router_topk` | top-8 indices exact, renormalized affinities match, logits 1.5e-4 |
| all-reduce | `nki.collectives.all_reduce` in `multi_rank_simulate` | world=8, bf16 sum within bf16 rounding |
| all-gather | `nki.collectives.all_gather` in `multi_rank_simulate` | HBM supports collective_dim=0 only: shard is `[vocab/tp, tokens]`, gathered to `[vocab, tokens]` |

`attention_tkg`'s block-KV path requires q/k pre-loaded in SBUF, so it cannot
be called standalone from HBM. `attention_cte` with prefix caching covers both
the chunk and a decode row, so v0 uses it for both (one call per decode row
until a batched TKG path exists).

Step 2 is complete: 15 NKI tests pass at real TP8 per-rank shapes, plus the
8 goldens.

### Step 5: HBM-pair lint (done, ahead of steps 3-4)

`usmith/graph/hbm_lint.py` statically fails any `nl.shared_hbm` buffer outside
`private_shared_hbm()` (or an explicit `# hbm-lint: allowed` collective). At
LNC1 two TP ranks on one HBM pair share that buffer and race invisibly to the
simulator (Qwen3-8B T15 / issue #1). The lowering now allocates per-rank step
outputs as `nl.hbm`; the engine's qk-norm/rope outputs are private too.
`usmith/kernels/nki_utils.py:private_shared_hbm` is the shared helper for
nkilib calls. 6 lint tests pass.

### Step 3: fused mixed programs (in progress)

The graph-IR mixed program (`build_mixed`, B decode rows + one chunk) builds and
verifies. Its building-block kernels are all validated at real shapes (step 2).

**Gated DeltaNet mixed layer: done.** `kernels/mixed_gdn.py:gdn_mixed_mixer` runs
the chunk through conv prefill + in-kernel L2 normalisation + `gdn_cte` + gated
norm, and the decode rows through conv decode + `gdn_tkg`, returning both
outputs and the carried states. At real TP8 shapes (chunk 128 + 1 decode row) it
matches the token-by-token golden at 0.83% (chunk) / 1.3% (decode), with conv
states at 0.24% and recurrent states at ~1.1%. It compiles to a NEFF on CPU in
7.2 s / 172 MB / 179 KB.

Two findings (T005): `gdn_cte` needs a true L2 norm on q/k (an RMS norm left
q.k outside [-1,1] and produced NaNs/1e28 values), and NEFF entry arguments must
be shared_hbm even though nested kernels return private-HBM states, so every
returned state is copied into a shared output buffer.

**Full-attention mixed layer: done.** `kernels/mixed_attention.py` runs the
chunk (qk norm/rope -> paged KV write -> prefix gather -> `attention_cte` ->
gated epilogue) and one attention call per decode row, returning both outputs
and the updated caches. At real TP8 per-rank shapes (chunk 128 + 128 prefix, 1
decode row, d=256, rotary 64) it matches the golden in `ref_attention.py` at
1.3% (chunk) and 1.3% (decode), with the new K/V rows written at the right
slots and the prefix untouched. It compiles to a NEFF on CPU in 6.4 s / 175 MB
/ 150 KB.

Findings (T007): qk is called twice, so every SBUF name needs a per-call tag;
the decode loop's iterations are unrolled, so `epilogue_into`'s buffers are
allocated once up front (no allocation inside the loop); NEFF outputs must be
`shared_hbm`. The "chunk rows 1+ diverge" seen in T006 was a bug in the
scratchpad reference (an extra `permute` on an already token-major tensor), not
in the kernel - the same code validates against the real golden.

**Routed-experts mixed layer: done.** `kernels/mixed_moe.py` routes (softmax,
top-8, renormalized) and runs the selected 256 experts x 64 columns for the
chunk and the decode rows in one kernel. The chunk and the decode rows are one
token set, so the kernel assembles `[chunk+bsz, H]`, calls the router and the
experts once, and splits the output. At real TP8 expert shapes (8 chunk tokens
+ 2 decode rows) it matches the routed-expert golden within bf16
(rtol 5e-2, atol 1e-3; 1.25% of scale globally). Compiles on CPU in 401 s /
572 MB / 2.0 MB NEFF.

Constraint (T008): nkilib's `moe_tkg` supports batch\*seqlen <= 128 for the
selective-expert path, so a 1024+ token prefill chunk must be tiled through it
in 128-token tiles. The mixed program keeps this as one call site inside an
affine loop (two call sites fail on nkilib's fixed buffer names).

**Remaining:** the 1/2-layer step programs. Lowering a program needs NKI for
the graph's generic nodes (`linear`, `add`, `rmsnorm_1p`, `silu_mul`,
`sigmoid_mul`, `embed`, `argmax`, `all_reduce`, `all_gather`); only the fused
mixers are written so far. That is the next block of work.

### Step 4: CPU compile (partial)

`engines/qwen3_6_35b_a3b/compile_cpu.py` compiles a kernel with `nki.execute`
(neuronx-cc) on this CPU box and records wall time, peak RSS and NEFF size. The
expected terminal error is `ImportError: nki.runtime is not available` (libnrt
is absent); the NEFF is written first. Per-kernel results (real TP8 shapes):

| kernel | wall | peak RSS | NEFF |
|---|---|---|---|
| qk_norm_rope (T=128) | 7.3 s | 171 MB | 35.8 KB |
| gdn_tkg (B=8) | 5.1 s | 174 MB | 159.2 KB |
| attention_cte (C=128 + 128 prior) | 4.0 s | 173 MB | 36.7 KB |
| moe_tkg (T=8, 256 x 64) | 14.3 s | 572 MB | 155.9 KB |
| gdn_mixed (chunk 128 + B=1) | 4.2 s | 174 MB | 179.0 KB |
| attention_mixed (chunk 128 + B=8, 128 prefix) | 6.4 s | 175 MB | 150.4 KB |
| moe_mixed (chunk 120 + B=8 = 128 tokens) | 401 s | 572 MB | 2.0 MB |

JSON records: `compile/<kernel>.json`. `nki.execute` finds the compiler on
`PATH`, so run these with the venv's `bin/` first, e.g.
`PATH=$HOME/nki/bin:$PATH python -m engines.qwen3_6_35b_a3b.compile_cpu ...`;
otherwise it fails with `can't open file '<artifacts>/None'`. This pipeline's allocation report is
empty (peak SBUF 0), so SBUF use must come from a full device-host
`neuronx-cc` run. The 1/2-layer and 40-layer *program* builds await the fused
step kernels (step 3); the MoE compile alone peaks at 605 MB on a ~1 GB host,
so the full 40-layer build will need more memory (the issue allows stopping at
2 layers and reporting peak RSS).

Next: step 3 fused programs, then step 6 `pyref`, step 7 checklist.

### Decode step on device (2026-12-12, branch qwen36-validate)

Fused TP8 decode step (`kernels/step.py`) passes the 8-rank simulator test (g, g+a) and matches on
device (h rel L2 8e-3 to 9e-3, tokens equal on all ranks; attention-only stays at ~1e-2, open).
Real-shape timing (vocab 248320, KV 65536, context 2048, B=1), median of 100:

| build | us |
|---|---|
| g (1 DeltaNet + MoE) | 1213 |
| gg | 1619 |
| a (1 attention + MoE) | 1203 |
| aa | 1630 |

DeltaNet+MoE 406 us/layer, attention+MoE 427 us/layer, fixed ~800 us: about 17.3 ms per 40-layer
step projected (floor 3.25 ms). Largest remaining cost: moe_tkg gate-up (90 us/layer, 256 one-column
matmuls with a weight load each) and down (47 us). A fused MoE gemv was tried and reverted (TACTICS).

Next: MoE gate-up with per-expert 2D gathers (hardware DGE), then the 40-layer build, checkpoint
export, Rust engine run, accuracy gates, c=1 bench. Box stopped; deploy key deleted.


## 2026-12-13 MoE prefill/decode kernels and T010 (branch qwen36-moe)


Done on the CPU box (simulator + compile):

* **Prefill MoE** `kernels/moe_prefill.py` (T016). nkilib `moe_cte` is LNC2-only on TRN2
  (`shard_on_block` reads block_to_expert with stride 2; `shard_on_i` sendrecv's partials to core
  1 - shard_id), so this is a single-core blockwise kernel on moe_cte's layout (`w_gu [E,H,2,I]`,
  `w_d [E,I,H]`). Routing metadata built on device without a sort (exact vs NumPy at T=1024, uniform and
  skewed); each expert's weights read once per chunk (~197 MB/rank/layer vs ~1.58 GB with T008's
  128-token moe_tkg tiles). T=1024 / E=256 matches the golden at rel L2 0.29%; router path passes with
  an 8th/9th gap check. CPU compile T=1024: 37 s, 603 MB, 0.99 MB NEFF (no big host needed).
  Predicted ~0.97 ms/layer (300 MB at 311 GB/s) vs 0.63 ms weight floor: measure on device.
* **Decode MoE** `kernels/moe_decode.py`: reads the same layout with h = p*16 + j, one 4 KB-per-partition
  DMA per expert (2D target), 8 routed + shared expert into one PSUM. B=1 and B=8 pass in the simulator.
  One export layout serves decode and prefill. Wired into `step.py` behind `USMITH_Q36_MOE=gather`
  (default still `tkg`): **test_step.py is OOM-killed on this 1 GB box for both paths**, so run
  `USMITH_Q36_MOE=gather pytest engines/qwen3_6_35b_a3b/tests/test_step.py` on the device host, then time g/gg.
* **T010 fixed**: `gdn_mixed_mixer(..., mask_pack, chunk_len, ...)`; g = beta = 0 on pad rows, conv state
  from the last 3 real tokens. Padded 100/128 (junk, zero) and 2/128 pass, conv state bit-exact.
  Pre-existing, unchanged: chunk-1024 rec 5.32e-3 vs a 5e-3 bound; rec_state_c written in place.
* EP / all-to-all-v considered and not taken: activations are replicated under TP so EP needs no
  dispatch, and HBM holds only one layout; EP decode at B=1 reads ~3x the expert bytes (T001 stands).

Next: device check of the gather path + g/gg timing; prefill-only program (C=1024) with moe_prefill and
bench TTFT vs vllm-neuron PR #68 (228.9 ms); DeltaNet per-head DMA collapse (decode proposal 2);
DMA-count lint (proposal "Harness").


## 2026-12-14 Prefill-only program, routing off the decode load path

* `kernels/prefill.py` (T019): one chunk of one sequence per NEFF. Row-tiled RMSNorm, token-tiled
  GEMM (each 512-column weight block loaded once for all token tiles), 128-row all-reduce, head on the
  last real row. DeltaNet/attention chunk paths extracted to `gdn_chunk_body` / `attention_chunk_body`.
  Simulator (TP2, E=128, 200 real of 256 rows, warm prefix/state): DeltaNet layer h rel L2 7.65e-3,
  rec 4.9e-3, conv 0-1 bf16 ulp of 3072; attention layer h 8.98e-3, K/V rows ~1e-4. Router near-tie
  rows (8th/9th gap < 0.5%) are excluded from the h check (T011). CPU compile at C=1024, TP8 shapes:
  g 51 s / 1.16 MB, a 41 s / 1.03 MB, ga 100 s / 2.08 MB, peak <= 605 MB.
* `qk_norm_rope.py` tiled over 128 rows: a 256-row chunk hit the SBUF partition limit (all earlier
  tests used 128-token chunks).
* Issue #6 comment 2026-12-14 00:56 (Modal small-batch MoE notes), item 1 (T018): `moe_decode`
  issues the shared-expert weights, x^T, x and the gate row before the router; router_topk writes
  indices and eager affinities to SBUF (LNC1: plain tensor_copy) instead of HBM + reload. B=1 reads
  them in place; B>1 flattens [B, K] to one partition with B one-hot selector matmuls. Step `gather`
  path uses it. Simulator: B=1/8 with HBM ids and with the router, all pass.
* CPU compile of the decode step on the `gather` path (8-rank simulate OOMs here): g B=1 12 s, ga B=1
  8 s, g B=8 11 s. B=8 first failed: an engine op may write a 1-partition slice only at partition
  0/32/64/96 (`tensor_copy` into `out[b:b+1]`); the simulator accepts it. Rows b > 0 now go through
  partition 0 and one 4 KB SBUF DMA.
* Harness feedback PR #11 (lint budgets, repeated-small-DMA message, lint_dims.json, large_memory).
* The two pre-existing `test_validate_gdn.py` failures, resolved:
  - `chunk 1024 rec` 5.32e-3 vs 5e-3: nkilib gdn_cte alone, fed the golden's exact bf16 q/k/v and fp32
    g/beta, is 3.27e-3 at 128 tokens and 4.03e-3 at 1024; the engine adds 1.07e-3 / 1.29e-3 (bf16
    conv/norm staging, ~constant). The 5e-3 bound was sized at 128 tokens; 1024 now uses 7e-3, and
    a new test bounds the engine's share over gdn_cte (< 2e-3) at both lengths.
  - `rec_state_c` written in place: gdn_cte documents `recurrent_state` as mutable in/out, and every
    engine state is in place (the step/prefill programs pass a gathered slot copy). The test now
    asserts that contract (input buffer == returned new state).
* T020 DeltaNet decode per-head DMA collapse (issue #6 decode proposal 2): z/b/a passed to gdn_tkg as
  HBM views (their [B, Hv*D] layout already is [B*Hv, D]); q/k/v split + GQA expand = one SBUF load,
  free-axis copies, three stores; y = one load + one store. Per layer ~60 -> ~10 DMAs at B=1, ~480 ->
  ~10 at B=8. test_validate_gdn 12 pass incl. the 256-step B=8 rollout (rec growth 1.13x, max 3.73e-3).
  Compiles: gdn_tkg, gdn_mixed, step g B=1 / B=8 (292 KB, was 316 KB).
* T021 mixed step (`kernels/mixed_step.py`): chunk rows and B decode rows share each weight read
  (`gemm_multi`: one load per 512-column block for every tile of both row sets); chunk/decode mixer
  bodies split after the GEMM; one blockwise MoE over [chunk | decode | zero pad] (decode rows ride the
  chunk's expert stream); one head pass on [last real chunk row | decode rows]. Simulator (TP2, E=128,
  200/256 chunk rows + B=2 decode rows with their own prefixes/states): all DeltaNet states, K/V rows
  (decode exact), next tokens pass. CPU compile C=1024 B=8: g 73 s / 1.25 MB, a 45 s / 1.12 MB,
  ga 149 s / 2.27 MB, peak <= 626 MB.
* Residual-change metric floor: h is bf16 after each residual add, so rel L2 of h - embed has a floor
  of ~2^-8 |h|/|dh|; attention rows here have |h|/|dh| up to 5.3 (DeltaNet 1.6), so decode row 0 read
  2.0e-2 while the attention output alone is 2.6e-3 (probe on the exact inputs) and K/V are exact.
  test_prefill / test_mixed_step bound h - embed by 1e-2 + that floor (`dh_tol`).

## 2026-12-14 (moved from STATUS.md when the decode B>1 / prefill numbers replaced it)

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

