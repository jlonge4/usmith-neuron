# TACTICS

Optimization log. Append with `usmith tactic add`; never edit past entries.

## T001 [deployment] MoE layout: TP8 (every expert split) vs EP8 (32 whole experts/rank + all-to-all) -- **kept**
- when: 2026-12-12T15:24:23+00:00
- ideal floor, decode B=1 (us); B8 and C512 in the lesson: 3251.1 -> 3247.6 (-0.1%)
- entitlement: usmith entitle --hardware trn2-lnc1 --tp 8 --moe-layout {tp,ep}; entitl*/decode_B{1,8}_*.json, prefill_C512_*.json
- lesson: TP chosen (campaign.yaml moe_layout: tp). Floors TP vs EP: B1 3247.6 vs 3251.1 us; B8 9395.3 vs 9423.9 us; C512 28763.3 vs 30598.3 us. Expert weight bytes are equal (n*k slices of 1/8 width equals whole experts), both layouts take one all-reduce per layer, and EP adds two all-to-alls per layer (1.8 ms at C512) plus an unpriced all-to-all latency (~0.6 ms at B1). Execution risk not priced by the floor: TP's expert GEMM is 64 columns wide, so keep EP as the fallback if a 1-layer device profile shows the TE under-filling.
- evidence: `campaigns/qwen3.6-35b-a3b/entitle/decode_B1_tp.txt`, `campaigns/qwen3.6-35b-a3b/entitle/decode_B1_ep.txt`, `campaigns/qwen3.6-35b-a3b/entitle/decode_B8_tp.txt`, `campaigns/qwen3.6-35b-a3b/entitle/decode_B8_ep.txt`, `campaigns/qwen3.6-35b-a3b/entitle/prefill_C512_tp.txt`, `campaigns/qwen3.6-35b-a3b/entitle/prefill_C512_ep.txt`

## T002 [deployment] TP expert slices must be exported contiguously (DMA row-size condition on T001) -- **kept**
- when: 2026-12-12T15:58:34+00:00
- copy-probe bandwidth at short vs long rows (GB/s), campaign T032: 108.0 -> 234.0 (+116.7%)
- entitlement: T001 floors assume 311 GB/s; T032 probe: 108 GB/s at 768 B rows, 234 GB/s at 16 KB rows
- lesson: Qualifies T001. At TP8 an expert slice is 64 intermediate columns wide: in checkpoint layout gate/up stream as 128 B rows and down as a 64-column band, so expert reads could run at about half the 311 GB/s the floor assumes. TP stays the choice only if usmith export writes each rank's gate, up and down slice for every expert as one contiguous block per expert, in the >=16 KB row regime. That is now a requirement of the export step. If export cannot guarantee it, EP8's whole 2 MB expert blocks plus the all-to-all is likely cheaper than the DMA penalty.
- evidence: `campaigns/qwen3.6-35b-a3b/entitle/decode_B1_tp.json`

## T003 [deployment] Prefill chunk bucket: 512 -> 1024/2048/3072 (weight stream amortization) -- **kept**
- when: 2026-12-12T15:58:34+00:00
- prefill floor per token (us), TP8: 56.2 -> 10.2 (-81.9%)
- entitlement: usmith entitle prefill at C=512..4096: W/Q 41, 82, 166, 251, 339 FLOP/B against a bf16 ridge of 253
- lesson: Chunk floor: C512 28.76 ms (56.2 us/token), C1024 29.26 (28.6), C2048 30.26 (14.8), C3072 31.26 (10.2), C4096 41.80 (10.2, now compute-bound at W/P=37.5 ms). W/Q reaches the 253 FLOP/B ridge at C3072. Buckets chosen: 1024, 2048, 3072. Mixed-step B=8 floors (the gap a running stream sees while a prompt is chunked in): C1024 38.66 ms, C2048 39.66 ms, C3072 40.65 ms vs 38.16 ms at C512; the extra chunk is almost free on the floor, so take the throughput.
- evidence: `campaigns/qwen3.6-35b-a3b/entitle/prefill_C1024_tp.json`, `campaigns/qwen3.6-35b-a3b/entitle/prefill_C2048_tp.json`, `campaigns/qwen3.6-35b-a3b/entitle/prefill_C3072_tp.json`, `campaigns/qwen3.6-35b-a3b/entitle/prefill_C4096_tp.json`, `campaigns/qwen3.6-35b-a3b/entitle/mixed_B8_C1024_tp.json`, `campaigns/qwen3.6-35b-a3b/entitle/mixed_B8_C2048_tp.json`, `campaigns/qwen3.6-35b-a3b/entitle/mixed_B8_C3072_tp.json`

## T004 [between] LNC1 HBM-pair lint + private HBM for every per-rank buffer -- **kept**
- when: 2026-12-12T16:15:05+00:00
- nl.shared_hbm writable buffers in engine kernels and lowered step outputs: 3.0 -> 0.0 (-100.0%)
- entitlement: Qwen3-8B T15 (issue #1): two TP ranks on one HBM pair overwrote shared_hbm intermediates; the simulator runs ranks in separate processes and cannot see it
- lesson: usmith.graph.hbm_lint scans kernel source: nl.shared_hbm is a violation unless inside private_shared_hbm() or annotated '# hbm-lint: allowed' for a real collective. lower_nki now emits nl.hbm for per-rank step outputs; qk_norm_rope uses nl.hbm; nkilib calls must be wrapped with usmith.kernels.nki_utils.private_shared_hbm. 6 lint tests pass, and the qk-norm/rope simulator tests still pass with private buffers.
- evidence: `tests/test_hbm_lint.py`, `usmith/graph/hbm_lint.py`

## T005 [kernel] Fused mixed GDN layer: chunk conv+delta and decode conv+gdn_tkg in one NEFF -- **kept**
- when: 2026-12-12T16:26:59+00:00
- relative error vs the token-by-token golden (chunk / decode): 100.0 -> 0.83 (-99.2%)
- entitlement: Not a speed measurement: correctness at real TP8 shapes (chunk 128 + 1 decode row)
- lesson: Two traps. (1) gdn_cte requires L2-normalised q/k (norm ~1), not RMS-normalised: an RMS kernel left norm ~sqrt(128)=11, q.k left [-1,1], and the chunked inverse produced NaNs (32768) and 1e28 values. rms=False in _norm_tile fixed it. (2) NEFF entry arguments must be shared_hbm, but nested kernels run under private_shared_hbm and return private-HBM states; every returned state is copied into a shared_hbm output buffer. Result: y_chunk 0.83%, y_dec 1.3%, conv states 0.24%, recurrent states ~1.1% vs the recurrence; NEFF compiles in 7.2 s / 172 MB / 179 KB on CPU. Attention and MoE fused mixed layers still to build.
- evidence: `engines/qwen3_6_35b_a3b/tests/test_mixed_layers.py`, `campaigns/qwen3.6-35b-a3b/compile/gdn_mixed.json`

## T006 [kernel] Fused attention mixed layer (qk-norm/rope + paged KV + gather + attention_cte + gate, pre-o_proj) -- **inconclusive**
- when: 2026-12-12T16:31:00+00:00
- relative error vs the reference (chunk rows / decode row): 136.0 -> 0.89 (-99.3%)
- entitlement: real TP8 shapes: chunk 128 + 128 prefix, 1 decode row, d=256
- lesson: Decode row matches (0.9%) and chunk row 0 matches (1.3%), but chunk rows 1+ diverge (~30% of scale). Ruled out: qk norm/rope (0.4% vs reference), the strided [C,hq*d]->[hq,C,d] copy (exact), standalone attention_cte on the same shapes/reference (0.7%), causal vs non-causal, no-prior, row shifts, and shared/private buffer aliasing (private copies of the qk outputs did not change it). Next suspects: attention_cte's interaction with a nested qk-produced k_active vs the prior (test it with k_active replaced by the reference k inside the fused kernel), or the gate path. Kernel removed rather than shipped unvalidated.
- evidence: `/tmp/claude-1000/-home-ubuntu/8e4bfeea-6822-42ab-a733-b3a0a871365d/scratchpad/sim_attn_mixed.py`

## T007 [kernel] Fused attention mixed layer (qk-norm/rope + paged KV + gather + attention_cte + gate, pre-o_proj) -- **kept**
- when: 2026-12-12T17:46:20+00:00
- max relative error vs the ref_attention golden (chunk / decode row): 136.0 -> 1.3 (-99.0%)
- entitlement: real TP8 per-rank shapes: chunk 128 + 128 prefix, B=1..8 decode rows, d=256, rotary 64
- lesson: Resolves T006. The kernel was right; the scratchpad reference compared a head-major tensor against a token-major one (an extra permute on the einsum output), which is what produced the 'row 0 fine, rows 1+ diverge' signature. Against the validated golden (ref_attention.mixed_step, pre-o_proj) the fused layer is 1.3% on both the chunk and the decode row, with the new K/V rows at the right slots and the prefix untouched. Real findings kept: (1) qk runs twice (chunk + decode) and every SBUF name must carry a per-call tag or neuronx-cc fails with duplicate op names; (2) the decode loop is unrolled, so buffers must be allocated once up front and passed in - allocating inside the loop duplicates names; (3) NEFF outputs must be shared_hbm, private nl.hbm outputs fail BIR entry validation; (4) nki.execute resolves neuronx-cc through PATH, so the venv bin/ must be first or it dies with 'can't open file <artifacts>/None'. Compiles on CPU in 6.4 s / 175 MB / 150 KB.
- evidence: `engines/qwen3_6_35b_a3b/kernels/mixed_attention.py`, `engines/qwen3_6_35b_a3b/tests/test_mixed_layers.py`, `campaigns/qwen3.6-35b-a3b/compile/attention_mixed.json`

## T008 [kernel] Fused mixed routed-experts layer (router top-8 + selected 256x64 experts, chunk + decode rows) -- **kept**
- when: 2026-12-12T18:17:53+00:00
- max error vs the routed-expert golden (rtol 5e-2, atol 1e-3): 100.0 -> 1.25 (-98.8%)
- entitlement: real TP8 expert shapes: 256 experts sliced to 64 intermediate columns, hidden 2048, chunk 8 + 2 decode rows
- lesson: nkilib's moe_tkg caps batch*seqlen at 128 on the selective-expert path, so a prefill chunk of 1024+ tokens has to be tiled through it in 128-token tiles. Routing is per token, so the chunk and the decode rows are one token set: the kernel assembles [chunk+bsz, H], calls router_topk and moe_tkg once, and splits the output rows. That also avoids the duplicate-op-name failure the compiler raises when nkilib's kernels (fixed internal buffer names, e.g. input_sb) are called from two call sites in one program - keep them at one call site inside an affine loop instead. Compiles on CPU in 401 s / 572 MB / 2.0 MB NEFF.
- evidence: `engines/qwen3_6_35b_a3b/kernels/mixed_moe.py`, `engines/qwen3_6_35b_a3b/tests/test_mixed_layers.py`, `campaigns/qwen3.6-35b-a3b/compile/moe_mixed.json`

## T009 [kernel] Validation of the CPU-built kernels on a NeuronCore (Rust nrt_run via a pytest plugin, no nrtpy) -- **kept**
- when: 2026-12-13T03:50:21+00:00, commit `81b3ef8`
- DeltaNet decode y rel L2 B=8 (sim / device): 0.0031 -> 0.0031 (+0.0%)
- entitlement: correctness only
- lesson: All 16 kernel tests pass on device; decode y 2.5e-3..4e-3, state 7e-4..9e-4, chunk 128 4.9e-3, chunk 1024 state 5.4e-3 (gdn_cte floor, does not grow with length). Simulator defaults to LNC2 on the box: set NEURON_LOGICAL_NC_CONFIG=1. Device outputs come in alphabetical order in outputs.json; order them by the mlir return line.
- evidence: `engines/qwen3_6_35b_a3b/tests/test_validate_gdn.py`

## T010 [kernel] Padded prefill chunk (100 real tokens in a 128 bucket) through gdn_mixed_mixer -- **dropped**
- when: 2026-12-13T03:50:21+00:00
- chunk recurrent state rel L2 (junk pad / zero pad): 0.005 -> 0.6 (+11900.0%)
- entitlement: correctness only
- lesson: Bug: the chunk kernel has no chunk-length input, so pad rows run the conv and the recurrence; zero pad rows still decay the state (g = -exp(A_log)*softplus(dt_bias) is not 0). Real-row outputs are right (4.7e-3), states are wrong (0.60 junk, 0.24 zero). Fix: pass the real length; g = beta = 0 on pad rows; conv state from the last real tokens. Also: gdn_mixed_mixer writes rec_state_c in place in the simulator.
- evidence: `engines/qwen3_6_35b_a3b/tests/test_validate_gdn.py`

## T011 [kernel] Fused TP8 decode step (embed, DeltaNet/attention layers with MoE, vocab-split head) in one NEFF -- **kept**
- when: 2026-12-13T03:50:21+00:00, commit `40f4346`
- hidden-state change rel L2, device (g / g,a): 0.0378 -> 0.00903 (-76.1%)
- entitlement: correctness; floor 3247.6 us per 40-layer step
- lesson: Runs on 8 NeuronCores with the right token on every rank. Traps: (1) LNC1 collective sources cannot be shared HBM: all-gather SBUF tiles; (2) the simulator does not check op names, the compiler does (duplicate L0_z between step code and a mixer body): separate prefixes; (3) the first device miss (3.8e-2) was a router near-tie (8th/9th experts 0.7% apart, the device's lower-precision router picked the 9th), not a kernel bug: tests need a peaked router and an 8th/9th gap check; (4) the golden must sum rank partials in bf16 like the all-reduce. Attention-only is at 1.0e-2 in sim and device (bf16 attention_cte decode), open.
- evidence: `engines/qwen3_6_35b_a3b/kernels/step.py`, `engines/qwen3_6_35b_a3b/tests/test_step.py`

## T012 [kernel] Shared expert as expert 256 of moe_tkg with top-(K+1) -- **reverted**
- when: 2026-12-13T03:50:21+00:00, commit `7d7c01f`
- kernel calls per MoE block: 3.0 -> 1.0 (-66.7%)
- entitlement: saves two small matmuls
- lesson: Reverted while chasing a device miss that turned out to be a router near-tie, not this change; it may be correct. The shared expert now runs as two gemvs beside moe_tkg (matches the export layout). Retry it with the near-tie-free test before keeping it.

## T013 [kernel] First timing of the step at real per-rank shapes (vocab 248320, KV 65536, context 2048, B=1) -- **inconclusive**
- when: 2026-12-13T03:50:21+00:00
- per-layer us (DeltaNet+MoE / attention+MoE): 70.0 -> 622.0 (+788.6%)
- entitlement: per-layer floor ~70-75 us; head ~410 us
- lesson: N/2N builds: DeltaNet+MoE 622 us/layer, attention+MoE 416 us/layer, fixed ~1150 us. 40 layers project to ~24 ms/step (~42 tok/s) vs a 3.25 ms floor. Next: profile one DeltaNet layer; suspects are the slot gather/scatter of the 256 KB recurrent state (512-column DMAs), the per-head DMA loops in the mixer body, and gemv tile sizes.
- evidence: `campaigns/qwen3.6-35b-a3b/TACTICS.md`

## T014 [kernel] decode step: slot state in one indirect DMA per row (via SBUF), gemv with one weight DMA per 512-column block and x transposed on the tensor engine -- **kept**
- when: 2026-12-13T04:16:31+00:00, commit `8962c4f`
- real-shape gg step us (2 DeltaNet+MoE layers); g 1828->1213, a 1536->1203, aa 1952->1630: 2450.0 -> 1619.0 (-33.9%)
- entitlement: 3247.6
- lesson: DeltaNet+MoE layer 622 -> 406 us, fixed cost ~1150 -> ~800 us; slot scatter/gather (345 us/layer) gone from the profile. Vector DGE indirect DMA needs an SBUF non-indirect side; nc_transpose PSUM tile must match input dtype

## T015 [kernel] MoE decode as two gemvs (x stationary, 8 routed + shared expert weights streamed, one indirect DMA per expert) replacing moe_tkg's swapped one-column matmuls -- **reverted**
- when: 2026-12-13T04:16:31+00:00, commit `8895d3e`
- real-shape gg step us; g 1213->1350: 1619.0 -> 1878.0 (+16.0%)
- lesson: Correct in the simulator but slower: the gate-up expert gather (indirect into a [128,16,1152] SBUF tile) ran on GpSimd software DGE at ~167 us/layer with both 3D and 2D indirect sources, plus ~200 us unattributed GpSimd; 48 x 512-column matmuls took 47 us. Retry with one 2D [128,2048] SBUF tile per expert (like the down gather, 5 us) before dropping

## T016 [kernel] Prefill MoE: single-core blockwise experts with on-device block metadata (replaces T008's 128-token moe_tkg tiles for a 1024-token chunk) -- **kept**
- when: 2026-12-13T14:41:43+00:00, commit `f60808f`
- expert weight MB read per rank per layer, C=1024 (T008 tiles / blockwise): 1580.0 -> 197.0 (-87.5%)
- entitlement: predicted ~0.97 ms/layer MoE (~300 MB/rank: 197 MB weights, 32 MB token gathers, 64 MB routed write+combine read, 8 MB shared/IO at 311 GB/s) vs 0.63 ms weight floor; PE ~16 x 128-col matmuls + 16 transposes per block x ~256 real blocks, to be checked on device
- lesson: nkilib moe_cte TRN2 variants are LNC2-only: shard_on_block reads block_to_expert with stride 2 (half the blocks at LNC1), shard_on_i sendrecv's partials to core 1-shard_id. Kept moe_cte's weight layout [E,H,2,I]/[E,I,H] and metadata format. Metadata needs no sort: one-hot M, rank = strict-lower ones matmul, nb = ceil(count/128) by compares, starts by a triangular matmul over experts, indirect scatter of slot and token ids; pads out of range so gathers/weight loads/scatters skip them (oob_mode.skip). Static bound N = T*K/B + E = 320 blocks; ~256 real at uniform routing. Decode can read the same layout with 4 KB/partition (h = p*16 + j), so one export layout serves both. Compiles on the CPU box in 37 s / 603 MB (the 401 s case was moe_tkg).
- evidence: `engines/qwen3_6_35b_a3b/kernels/moe_prefill.py`, `engines/qwen3_6_35b_a3b/tests/test_moe_prefill.py`, `campaigns/qwen3.6-35b-a3b/compile/moe_prefill.json`

## T017 [kernel] MoE prefill/decode: move every small per-block / per-row load out of the loops (block-transposed metadata tables, batched ids/affinities/x) after usmith lint flagged them -- **kept**
- when: 2026-12-14T03:11:07+00:00, commit `eff2955`
- small (<512 B row) DMAs per layer, prefill C=1024 / decode B=8: 1210.0 -> 128.0 (-89.4%)
- predicted: 0.97 ms vs floor 0.63 ms (1.54x the floor); basis: prefill MoE per layer per rank: ~256 real blocks x (512 KB gate-up + 256 KB down weights, one DMA each, 4 KB/partition) = 197 MB, + 32 MB token gathers (4 KB rows, pads skipped), + 32 MB routed store + 32 MB combine read, + ~8 MB shared/IO = ~300 MB at 311 GB/s = 0.97 ms; 64 pad blocks issue skipped DMAs only. Small DMAs left: 128 four-byte scatters in the metadata builder (one per assignment column per 128 tokens), down from ~960 per-block loads + 128. Floor = expert weights only (0.63 ms); gap = token gather + routed round trip (Q the floor does not see).
- lesson: usmith lint caught ~3 four-byte DMAs per block (index/slot/affinity columns, 320 blocks) and per-row/per-expert id loads in decode before any device time. Fix pattern: scatter metadata into a [128, N] block-transposed table so a block's column is an SBUF slice, derive token = slot >> log2(K), and use a [1,1] slice of an SBUF row as scalar_offset (works in the simulator).
- evidence: `engines/qwen3_6_35b_a3b/kernels/moe_prefill.py`, `engines/qwen3_6_35b_a3b/kernels/moe_decode.py`, `campaigns/qwen3.6-35b-a3b/compile/moe_prefill.json`

## T018 [kernel] Decode MoE: routing off the weight-load path (preload shared expert + x before the router; router top-k into SBUF, no HBM store/reload) -- **kept**
- when: 2026-12-14T04:03:13+00:00, commit `0220870`
- HBM round-trip DMAs on the router->expert critical path per layer: 4.0 -> 0.0 (-100.0%)
- predicted: 12.9 ms vs floor 3.25 ms (3.97x the floor); basis: decode B=1, 40 layers: device 17.3 ms (moe_tkg) - 40 x (137 - 30) us for the gather kernel (T016/T017 layout) - 40 x ~4 us for the 2 HBM stores + 2 reloads (~2 us fixed each, serial before the first expert DMA); the shared expert's 0.26 MB and x^T loads overlap the router
- lesson: simulator accepts a 1-partition engine write at partition b>0; neuronx-cc requires start 0/32/64/96 - compile every B, not just B=1
- evidence: `engines/qwen3_6_35b_a3b/tests/test_moe_decode.py`, `campaigns/qwen3.6-35b-a3b/compile/step_g_gather.json`, `campaigns/qwen3.6-35b-a3b/compile/step_g_gather_b8.json`

## T019 [kernel] Prefill-only step program: one chunk per NEFF, token-tiled GEMMs (weights read once per chunk), blockwise MoE, head on last real row -- **kept**
- when: 2026-12-14T04:03:14+00:00, commit `006407b`
- dense mixer weight reads per chunk (C=1024, 128-token tiles): 8.0 -> 1.0 (-87.5%)
- predicted: 52.0 ms vs floor 29.26 ms (1.78x the floor); basis: C=1024, 40 layers per rank: moe_prefill 0.97 ms/layer (T016 prediction, 197 MB at 311 GB/s + block overhead) = 38.8 ms; in/out GEMMs ~8 MB/layer read once = 1 ms total; gdn_cte/attention_cte chunk compute ~0.3 ms/layer = 12 ms; 2 x 8 tile all-reduces/layer ~0.2 ms/layer
- evidence: `engines/qwen3_6_35b_a3b/tests/test_prefill.py`, `campaigns/qwen3.6-35b-a3b/compile/prefill_g.json`, `campaigns/qwen3.6-35b-a3b/compile/prefill_a.json`, `campaigns/qwen3.6-35b-a3b/compile/prefill_ga.json`

## T020 [kernel] DeltaNet decode: collapse per-row per-head re-layout DMAs (z/b/a as views, q/k/v split+expand in SBUF, y in one copy) -- **kept**
- when: 2026-12-14T04:15:51+00:00, commit `26a5529`
- DeltaNet decode re-layout DMAs per layer (B=1 / B=8): 60.0 -> 10.0 (-83.3%)
- predicted: 11.4 ms vs floor 3.25 ms (3.51x the floor); basis: decode B=1 40 layers: T018's 12.9 ms - 30 DeltaNet layers x 50 fewer small DMAs x ~1 us effective (fixed ~2 us each, ~half overlapped across queues) = -1.5 ms; at B=8 ~470 fewer per layer
- lesson: remaining gap to 3.25 ms: ~800 us fixed per step + gdn_tkg/attention compute and small-DMA tails; needs a device profile (usmith attribute) before the next direction
- evidence: `engines/qwen3_6_35b_a3b/tests/test_validate_gdn.py`, `campaigns/qwen3.6-35b-a3b/compile/gdn_tkg.json`, `campaigns/qwen3.6-35b-a3b/compile/step_g_gather_b8.json`

## T021 [kernel] Mixed step: prefill chunk + B decode rows in one NEFF; shared weight reads (gemm_multi), decode rows folded into the chunk's blockwise MoE, one head pass -- **kept**
- when: 2026-12-14T04:45:19+00:00, commit `ab7fef8`
- weight reads per mixed step vs separate decode + prefill programs (MoE + dense): 2.0 -> 1.0 (-50.0%)
- predicted: 55.0 ms vs floor 38.66 ms (1.42x the floor); basis: B=8 + C=1024, 40 layers per rank: T019's 52 ms prefill + decode rows' mixer work (gdn_tkg / attention decode ~0.05 ms/layer = 2 ms) + one extra 128-row MoE/GEMM tile (~1 ms); decode MoE and dense weights cost no extra bytes
- evidence: `engines/qwen3_6_35b_a3b/tests/test_mixed_step.py`, `campaigns/qwen3.6-35b-a3b/compile/mixed_g.json`, `campaigns/qwen3.6-35b-a3b/compile/mixed_a.json`, `campaigns/qwen3.6-35b-a3b/compile/mixed_ga.json`

## T022 [kernel] decode step MoE: moe_decode (gather, one 4 KB-row DMA per expert, shared expert in the same PSUM) as the default over nkilib moe_tkg; device validation of qwen36-moe -- **kept**
- when: 2026-12-14T12:36:23+00:00, commit `69eb973`
- real-shape gg step ms (2 DeltaNet+MoE layers), B=1 context 2048; g 1.216->1.086, a 1.198->1.125, aa 1.625->1.511: 1.5387 -> 1.3344 (-13.3%)
- entitlement: gg floor ~0.56 ms (head ~0.41 + 2 x ~0.075 per layer); 40-layer floor 3.2476 ms
- predicted: 1.325 ms vs floor 0.56 ms (2.37x the floor); basis: STATUS target before measuring: MoE ~137 -> ~30 us per layer (moe_tkg's 256 one-column matmuls with a weight load each replaced by 8 + 1 expert rows streamed as the moving operand), so gg 1.539 - 2 x 0.107
- lesson: Measured 1.334 vs predicted 1.325: MoE saved ~102 us per layer, close to the prediction. DeltaNet+MoE layer 323 -> 249 us, attention+MoE 427 -> 386; T020 alone took the DeltaNet layer 406 -> 323. Same device accuracy as tkg (g h 8.3e-3, ga 9.1e-3). Device-only test gaps: exact bf16 conv-state check off by one bf16 step; attention-only h 1.00e-2 vs bound 1e-2
- evidence: `engines/qwen3_6_35b_a3b/tests/test_step.py`, `engines/qwen3_6_35b_a3b/tests/test_moe_decode.py`

## T023 [kernel] prefill DeltaNet chunk: channel-major <-> token-major relayouts by contiguous loads + PE transposes instead of 2-byte strided DMAs -- **kept**
- when: 2026-12-14T15:02:57+00:00, commit `04a45c2`
- 40-layer prefill:1024 device ms (nrt_time_tp): 237.0 -> 167.0 (-29.5%)
- entitlement: 29.26
- predicted: 162.0 ms vs floor 29.26 ms (5.54x the floor); basis: strided DMAs moved one 2-byte element per descriptor, ~2.5 ms per DeltaNet layer x 30 layers
- lesson: wall-clock windows per source file located it; per-line engine sums did not
- evidence: `campaigns/qwen3.6-35b-a3b/bench/tp8_c1_isl1024_osl512_r2.jsonl`

## T024 [kernel] decode attention: KV prefix gathered by 8 KB pages (one hardware-DGE indirect DMA of P/32 partitions) instead of nkilib gather of 4096 256-B rows on GpSimd -- **kept**
- when: 2026-12-14T15:02:57+00:00, commit `c1fca81`
- 1-layer attention+MoE decode build us, B=8 / B=1: 3465.0 -> 1970.0 (-43.1%)
- entitlement: 0
- predicted: 1.9 ms vs floor 0.24 ms (7.92x the floor); basis: row gather: P=4096 indirect rows per batch row on software DGE; pages: 128 descriptors of 8 KB
- lesson: B=1 also gained 1.31->1.11 ms per attention layer

## T025 [kernel] moe_decode B>1: 4 routed experts per gate-up matmul, 2 per down matmul; expert weights on hardware DGE alternating Sync/Scalar -- **inconclusive**
- when: 2026-12-14T15:02:57+00:00, commit `44b5843`
- 1-layer DeltaNet+MoE decode build us, B=8: 1968.0 -> 2006.0 (+1.9%)
- predicted: 1.6 ms vs floor 0.24 ms (6.67x the floor); basis: 64 (row, expert) pairs, 768 KB each; matmul count cut 4x
- lesson: matmul engine time fell 384->127 us but wall time did not move: the MoE window was waiting on the conv loop and weight DMA, not on matmul count

## T026 [kernel] decode DeltaNet conv1d update for all rows at once (rows on partitions; 3 DMAs + 5 ops) instead of nkilib gdn_conv1d_decode rows x channel-tile loop -- **kept**
- when: 2026-12-14T15:02:58+00:00, commit `d8fb7ed`
- 1-layer DeltaNet+MoE decode build us, B=8 (B=1 1087->1056): 1974.0 -> 1429.0 (-27.6%)
- predicted: 1.38 ms vs floor 0.24 ms (5.75x the floor); basis: nkilib: 64 serial iterations of 5 small dependent DMAs at B=8 (~620 us window) for 48 KB of state

## T027 [kernel] moe_decode B>1: shared expert once for all rows (B stationary columns) + vendored gdn_tkg with silu(z) hoisted out of the per-head loop -- **kept**
- when: 2026-12-14T15:02:58+00:00, commit `7e9bc2b`
- 1-layer DeltaNet+MoE decode build us, B=8; 40-layer decode:8 31.8->30.0 ms: 1429.0 -> 1341.0 (-6.2%)
- predicted: 1.28 ms vs floor 0.24 ms (5.33x the floor); basis: shared expert: 8 rows x 16 matmuls -> 16; gdn_tkg: rsqrt/silu table reload per head (55 at B=8)
- lesson: gdn_tkg window 223->170 us, half the predicted saving

## T028 [serving] end to end after the decode B>1 and prefill fixes: c=1 and c=8, ISL 1024 / OSL 512, TP8 -- **kept**
- when: 2026-12-14T15:03:15+00:00, commit `de25382`
- c=8 interactivity p50 tok/s per user (c=1 76.1->104.3; c=8 TTFT p50 1.13->0.40 s; c=8 output 56->244 tok/s): 3.4 -> 31.2 (+817.6%)
- predicted: 30.0 ms vs floor 9.4 ms (3.19x the floor); basis: decode:8 step 30.0 ms device (33 tok/s per user upper bound) plus a 190 ms mixed:8 step per admitted prompt
- lesson: Q terms the floor omits: per-row serial loops and dependent small DMAs (latency, not bytes) in decode; static 320-block MoE at 25% fill and per-block PE transposes in prefill. 6/8 coherence prompts identical seq vs concurrent; 'The capital of France is' still diverges
- evidence: `campaigns/qwen3.6-35b-a3b/bench/tp8_c8_isl1024_osl512_r1.jsonl`, `campaigns/qwen3.6-35b-a3b/bench/tp8_c8_isl1024_osl512_r2.jsonl`, `campaigns/qwen3.6-35b-a3b/bench/tp8_c1_isl1024_osl512_r2.jsonl`

## T029 [kernel] moe_prefill: x^T once per chunk in SBUF, each block's x^T by one GpSimd nc_n_gather (2048 indices per partition) instead of token-row DMA + 16 PE transposes -- **reverted**
- when: 2026-12-14T15:11:48+00:00, commit `f6a785b`
- 1-layer DeltaNet+MoE prefill build us, C=1024: 4874.0 -> 349092.0 (+7062.3%)
- predicted: 3.6 ms vs floor 0.73 ms (4.93x the floor); basis: 320 blocks x (16 transposes + 16 PSUM copies + 512 KB gather DMA) replaced by 320 x (1 fp32 matmul + 16 adds + 1 nc_n_gather)
- lesson: nc_n_gather is ~1 ms for 2048 bf16 indices per partition (~0.5 us per index): not a substitute for PE transposes; measure a GpSimd op alone before building on it

## T030 [kernel] moe_prefill: per-block x^T by one indirect DMA transpose (swdge) instead of row gather + 16 PE transposes + PSUM copies; gate-up weights loaded in matching h = j*128 + p order (strided, no re-export) -- **kept**
- when: 2026-12-14T15:31:12+00:00, commit `0169871`
- 1-layer DeltaNet+MoE prefill build us, C=1024: 4872.0 -> 4646.0 (-4.6%)
- predicted: 4.3 ms vs floor 0.73 ms (5.89x the floor); basis: 320 blocks x 74 PE instructions (~0.12 us each), 34 of them transposes; microbench: DMA gather-transpose 3.6 us/block = plain gather 3.5
- lesson: ablations (no expert DMA 4.72, no expert compute 4.37) showed DMA and PE balanced; Sync-only or Sync/Scalar hwdge weights did not help (4.86, 5.07)

## T031 [kernel] moe_prefill: pad slots gather token row T-1 (clamped index, no oob skip) for the x^T indirect DMA transpose -- **kept**
- when: 2026-12-14T16:37:50+00:00, commit `5e6e562`
- prefill:1024 NEFF ms (nrt_time_tp): 149.0 -> 153.9 (+3.3%)
- correctness only (no step-time change): 0169871 hung on device in serving (execution timeout after all-reduce 7, GpSimd stalled) when a block was only partly padded; nrt_time_tp zero inputs route all tokens to the same 8 experts so blocks were all full or all empty and it passed
- lesson: test kernels with oob skip on realistic routing (partly filled blocks), not zero-filled inputs; a DMA transpose with some rows skipped can hang
- evidence: `campaigns/qwen3.6-35b-a3b/bench/tp8_c1_isl1024_osl512_r3.jsonl`

## T032 [serving] serving at 5e6e562: c=1/4/8 benches, ISL 1024 OSL 512, decode:1/8 + prefill:1024 + mixed:8 NEFFs -- **kept**
- when: 2026-12-14T16:37:50+00:00, commit `5e6e562`
- c=8 output tok/s per user p50: 31.2 -> 32.4 (+3.8%)
- predicted: 28.8 ms vs floor 9.4 ms (3.06x the floor); basis: c=8 per-token time is the decode:8 NEFF (28.8 ms) plus mixed steps for joins; decode:8 floor 9.40 ms
- lesson: c=1 106.8 tok/s (was 104.3), c=4 33.8 (runs the 8-row NEFF), c=8 32.4 (was 31.2), 253 tok/s total; 8/8 coherence prompts identical seq vs concurrent
- evidence: `campaigns/qwen3.6-35b-a3b/bench/tp8_c1_isl1024_osl512_r3.jsonl`, `campaigns/qwen3.6-35b-a3b/bench/tp8_c4_isl1024_osl512_r3.jsonl`, `campaigns/qwen3.6-35b-a3b/bench/tp8_c8_isl1024_osl512_r3.jsonl`

## T033 [kernel] decode attention: one nkilib attention_tkg call for all B rows over the paged KV caches (block table from prior rows, in-kernel length mask, active K/V appended) instead of per-row page gather + attention_cte -- **kept**
- when: 2026-12-14T23:02:28+00:00, commit `b757813`
- decode:8 NEFF ms (nrt_time_tp median, 40 layers): 28.99 -> 20.4 (-29.6%)
- predicted: 24.0 ms vs floor 9.4 ms (2.55x the floor); basis: per layer: 8 rows x 4096 prior x (K+V) bf16 = 32 MB at 311 GB/s = 0.108 ms (entitle attn_decode 1.08 ms / 10 layers) plus ~0.1 ms fixed (qk-norm, KV write, PE transposes of K for d=256); predicted 0.2 ms/layer vs ~0.7 ms, x10 layers: 29.1 -> ~24 ms
- lesson: measured beat the prediction: the attention layer cost ~0.85 ms (4-layer slice 3.66 -> 2.81 ms), not 0.7; decode:1 9.46 -> 8.59 ms. Cost does not depend on prior length (all 128 blocks read; scratch page past the prefix), so zero-filled nrt_time_tp is representative. nkilib attention_tkg names some ops with fixed strings: a 10-layer program needs the names prefixed per call. Simulator: B=1/B=8 rows with priors 0..4095 rel L2 < 1e-2; 256-step rollout output rel err 3.6e-3 flat. Device correctness of the full step not yet gated (serve test pending)

## T034 [kernel] decode DeltaNet: gdn_tkg over all heads at once (heads on the free axis; one S^T[k|q] matmul + one fused state update per head; gates, l2/RMS sums, outer products batched) instead of the per-head loop of ~16 dependent [1,V] ops -- **kept**
- when: 2026-12-14T23:29:39+00:00, commit `fdeabbe`
- 40-layer decode:8 device ms (nrt_time_tp median; decode:1 9.48->9.32; 4-layer ggga slice 3.66->3.38): 28.95 -> 26.51 (-8.4%)
- predicted: 26.0 ms vs floor 9.4 ms (2.77x the floor); basis: profile 2026-12-14 (4-layer ggga, B=8): gdn_tkg busy 413 us for 3 layers, all in the per-head loop (32 heads x 16 dependent small ops, ~4.3 us per head); batched: ~120 instructions per layer, ~25-30 us left (2 x 2 MB state DMA + ~10 us compute) -> ~108 us/layer x 30 DeltaNet layers = -3.2 ms; decode:1 4 heads ~17 -> ~8 us/layer
- lesson: Measured -2.44 ms (-81 us per DeltaNet layer) vs -3.2 ms predicted: gdn_tkg busy 413 -> 126 us per 3 layers; the rest is now the state update (32 fused ops, 11 us/layer), 32+8 matmuls, and the state's HBM round trips outside the kernel (slot gather -> private HBM -> gdn_tkg load; gdn_tkg store -> rec_out copy -> slot_store). Simulator: decode y 2.65e-3 / rec 6.8e-4 (B=8); rollout 256 steps B=1 and B=8 bounded (rec last 3.8e-3 / 3.7e-3, growth 1.12x / 1.13x); test_step g/ga, mixed layer and mixed step pass
- evidence: `engines/qwen3_6_35b_a3b/kernels/gdn_tkg.py`, `engines/qwen3_6_35b_a3b/tests/test_validate_gdn.py`

## T035 [serving] serving with stacked decode (T033 attention_tkg + T034 batched gdn_tkg): vllm bench serve 0.32 client, ISL 1024 OSL 512, c=1/4/8 -- **kept**
- when: 2026-12-15T00:17:28+00:00, commit `242776b`
- c=8 output tok/s (vllm bench serve): 243.3 -> 340.5 (+40.0%)
- predicted: 19.8 ms vs floor 9.4 ms (2.11x the floor); basis: c=8 per-token time is the decode:8 NEFF (19.8 ms nrt_time_tp, was 28.8) plus mixed steps for joins; decode:8 floor 9.40 ms
- lesson: same-session A/B, same client: base TPOT p50 9.5/29.8/31.0 ms -> stacked 8.4/20.6/22.0 at c=1/4/8; tok/s 92/124/243 -> 102/180/341; TTFT unchanged (~184/388/390 ms); 0 failed steps. Device: decode:1 9.39->8.27, decode:8 28.8->19.8, mixed:8 175->173 ms. Greedy coherence vs base: 5/8 identical over 64 tokens, 3 split after 112-273 chars; parallel vs sequential differs on 4/8 (base also differs on 3/8), so batch-dependent bf16 near-ties predate this change
- evidence: `campaigns/qwen3.6-35b-a3b/bench/vllm_compare/usmith_c8.json`

## T036 [kernel] decode DeltaNet: recurrent state loaded from its slot straight into SBUF and stored back in place (one hop per row) instead of slot gather -> private HBM -> gdn_tkg load and store -> rec_out -> slot_store -- **kept**
- when: 2026-12-15T00:43:50+00:00, commit `22a0969`
- 40-layer decode:8 device ms (nrt_time_tp median): 19.8 -> 18.34 (-7.4%)
- predicted: 18.0 ms vs floor 9.4 ms (1.91x the floor); basis: agent A/B without T033: decode:8 26.38 -> 24.57 ms (-1.8 ms, five 2 MB state HBM trips per DeltaNet layer removed); same delta on the stacked 19.8 ms step -> ~18.0
- lesson: Stacked on T033+T034: decode:8 19.8 -> 18.34 ms, decode:1 8.27 -> 8.14. Serving (vllm bench serve 0.32, ISL 1024 OSL 512): TPOT p50 8.4/20.6/22.0 -> 8.2/19.2/20.6 ms, tok/s 102/180/341 -> 105/193/363 at c=1/4/8, 0 failed steps. Greedy vs base: same 5/8 identical as T035, 3 split at the same characters. Gap to floor: gdn_tkg ~40 us/layer vs ~14 us mixer floor (32 per-head state updates ~11 us), conv state still via slot_rows/slot_store, mixed:8 decode rows on the old path. Simulator: rollouts B=1/B=8 bounded (3.8e-3/3.7e-3); new B=4 own-slot test in test_step
- evidence: `campaigns/qwen3.6-35b-a3b/bench/vllm_compare/usmith_c8.json`

## T037 [kernel] Ragged mixed step (chunk + decode rows in one attention kernel, one DeltaNet pass; branch qwen36-mixed-kernels d25e076, impl=ragged) vs split, first device run (issue #40) -- **inconclusive**
- when: 2026-12-22T22:13:56+00:00
- serving matrix 1024/512 c1/4/8/16 (split 3 repeats, ragged 1 repeat), vllm bench serve 0.32; ITL p99 at c8 (ms): 186.2 -> 180.8 (-2.9%)
- predicted: 175.0 ms vs floor 30.45 ms (5.75x the floor); basis: replaces B per-row prior gathers + attention_cte calls with one ragged attention over live KV; the MoE and DeltaNet chunk cost (the bulk of the 175 ms mixed step) is unchanged
- lesson: Ragged: TTFT p90 c4/c8 -2.6% (364.8/366.6 vs 374.7/376.4 ms), ITL p99 c8/c16 -3% (180.8/181.5 vs 186.2/186.5), tok/s equal. c=1 (no mixed steps) moved by more than split's spread (tok/s 119.8 vs 120.5, ITL p99 9.1 vs 8.3), so one repeat is not enough. Batch check: ragged 3 of 8 prompts differ batched vs alone (0, 3, 7; prompts 0 and 7 only after 60 characters), split 1 (3). Not default until the leak test (#39) and the 4-layer ragged vs split numeric A/B pass. nrt_time_tp fails on prefill/mixed NEFFs with zero inputs (NRT_STATUS 1006): time them with real inputs.
- evidence: `campaigns/qwen3.6-35b-a3b/bench/mx_20261222/split`, `campaigns/qwen3.6-35b-a3b/bench/mx_20261222/ragged`, `campaigns/qwen3.6-35b-a3b/bench/mx_20261222/SUMMARY.txt`
