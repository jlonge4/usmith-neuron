# TACTICS

Optimization log. Append with `usmith tactic add`; never edit past entries.

## T001 [deployment] Layout: LNC2 TP64 vs LNC1 TP128, routed experts TP vs EP vs EP16 hybrid; decode keeps attention input weights replicated, prefill column-shards wq_a+wo_b -- **kept**
- when: 2026-12-16T16:28:54+00:00
- decode B=1 kv1536 floor_ideal (ms), best LNC1 TP128 cell -> LNC2 TP64 experts TP: 2.81 -> 2.576 (-8.3%)
- entitlement: usmith entitle (--hardware/--tp/--moe-layout, USMITH_DSV41_OPTS) over 84 cells x 4 programs; collectives at nccom-measured LNC2 latency per group size and 329 GB/s link (roofs.json)
- predicted: 2.576 ms vs floor 2.576 ms (1.00x the floor); basis: per rank per layer at B=1: about 20 MB replicated weights (wq_a 6.6, wo_b 5.3, router 3.9, wkv 2.6, hc_fn 2.0) vs 3.3 MB of experts; 93 collectives per step (2 all_reduce per layer at 64 ranks, 10.4 us each at 256 B)
- lesson: Winner LNC2 TP64, experts TP (campaign.yaml set). Floors (ideal / with collectives at measured message-size time): decode B1 2.576/3.41 ms, B32 8.94/10.85, B32 kv8192 9.07/10.98, prefill C2048 39.14 (30.03 with the wq_a+wo_b shard). LNC1 TP128 experts TP: B1 2.81/4.62, B32 9.16/12.15, C2048 52.3/77.8, with no measured 128-rank collective (its measured column is an optimistic LNC2-64 proxy), so it loses at both batch sizes and prefill. Experts EP: B1 4.37 ms (whole experts, the 6 picks land on few ranks); EP16 hybrid 2.89; equal to TP at B32 and prefill. Reference rows: LNC2 TP32 B1 2.86 ms but B32 14.97. Replicated weights set the decode bandwidth floor, but sharding them loses at decode once the 64-rank latency is priced: each single shard adds 40-80 collectives (wq_a 2.71, wkv 2.93, wo_b 2.64, router 2.86, hc 3.30 ms vs 2.57; only the 4-layer compressor shard gains 6 us) and shard-all costs 340 collectives (4.14 ms). Prefill: column-sharding wq_a and wo_b over the replicated weights (each rank reads its column slice, no extra HBM) gives 39.14 -> 30.03 ms; decode programs keep the replicated copy. Mixed B8/B32+C1024: the current graph applies the shard to the decode rows too and loses (25.07 -> 26.25, 30.00 -> 31.19 ms), so mixed stays replicated until a chunk-only shard is priced. At measured nccom bandwidth prefill is collective-bound (14.6 ms of 39 at C2048). Risk not in the floor: the TP expert slice is 36 columns per rank; export must write each rank's slices contiguously (long DMA rows), as in qwen3.6 T002.
- evidence: `campaigns/deepseek-v4.1-flash/entitle/t001_sweep.txt`, `campaigns/deepseek-v4.1-flash/entitle/trn2-lnc2_tp64_tp_hcbf16_decode1.txt`, `campaigns/deepseek-v4.1-flash/entitle/trn2-lnc2_tp64_tp_hcbf16_decode32.txt`, `campaigns/deepseek-v4.1-flash/entitle/trn2-lnc2_tp64_tp_hcbf16_prefill2048.txt`, `campaigns/deepseek-v4.1-flash/entitle/trn2-lnc1_tp128_tp_hcbf16_decode1.txt`, `campaigns/deepseek-v4.1-flash/entitle/trn2-lnc2_tp64_ep_hcbf16_decode1.txt`, `campaigns/deepseek-v4.1-flash/entitle/trn2-lnc2_tp64_tp_hcbf16_shard_wq_a_wo_b_prefill2048.txt`, `campaigns/deepseek-v4.1-flash/entitle/trn2-lnc2_tp64_tp_hcbf16_shard_hc_wq_a_wkv_wo_b_router_comp_decode1.txt`

## T002 [deployment] Weight format on trn2: experts fp8 (requantized from the checkpoint's FP4 at load, trn2 e4m3 per output channel) vs bf16 vs FP4 kept in HBM -- **kept**
- when: 2026-12-16T16:28:55+00:00
- per-chip HBM (GiB) at LNC2 TP64 experts TP, bf16 -> fp8, weights + state: 84.8 -> 53.2 (-37.3%)
- entitlement: declared program tensors of decode B=32 (t002_fit.txt) and usmith entitle decode/prefill floors (fp8 experts)
- predicted: 2.576 ms vs floor 2.576 ms (1.00x the floor); basis: fp8 experts 31.6 GiB, engram tables 11.4, other weights 9.0, per-sequence state (34 slots x 8,192 ctx) 1.2 GiB per chip; activations need about 0.4-0.5 GiB per rank per layer at C2048 if buffers are reused across layers
- lesson: fp8 kept. Per chip of 96 GiB: fp8 53.2 GiB (+ about 2 GiB activations with per-layer buffer reuse; 40 GiB headroom). bf16 84.8 GiB at LNC2 and 94.8 at LNC1 before activations: does not fit with headroom. FP4 in HBM 38.4 GiB fits and halves expert bytes at decode, but trn2 has no FP4 matmul, so every used expert weight is dequantized on VectorE/ScalarE before the TE; entitle has no vector-engine roof yet, so that cost is unpriced (it scales with the number of used experts: all of them at prefill). Kept as an open decode direction once a VE roof exists. Requirement: the prefill/mixed engine must reuse activation buffers per layer (all intermediates of a C2048 program summed are 16.7 GiB per rank). Requantization FP4 (ue8m0 32x32 blocks) -> trn2 e4m3 (max 240) per output channel is lossy against the checkpoint; the CPU golden uses random weights in the device dtypes.
- evidence: `campaigns/deepseek-v4.1-flash/entitle/t002_fit.txt`, `campaigns/deepseek-v4.1-flash/entitle/trn2-lnc2_tp64_tp_hcbf16_decode1.txt`

## T003 [deployment] Engram tables: HBM, rows sharded over all 64 ranks, host-side n-gram hashing, all_reduce of the gathered rows, then column-split e_wkv -- **kept**
- when: 2026-12-16T16:28:55+00:00
- per-chip HBM for the engram tables (GiB), replicated -> row-sharded over 64 ranks: 182.0 -> 11.4 (-93.7%)
- predicted: 2.576 ms vs floor 2.576 ms (1.00x the floor); basis: engram gather and e_wkv are 0.6 + 6.9 us of the 2.576 ms B=1 floor; the row all_reduce is one of the 93 collectives
- lesson: Kept. The two engram layers (1 and 14) hold fp8 tables of 384M x 256 with e8m0 scales: 11.4 GiB per chip when row-sharded over 64 ranks, 182 GiB if replicated (does not fit). Row-sharded lookup: each rank gathers the rows it owns for the 24 hash columns and an all_reduce assembles them (part of the 93 collectives). Hashing needs the tokenizer's compressed token map and runs on the host with the token ids, so the device sees row ids as an input. Host-resident tables were the alternative: they free 11.4 GiB per chip but add a host-to-device copy of 2 x 24 x 256 B per token on the critical path of every step; HBM has room (T002), so HBM wins.
- evidence: `campaigns/deepseek-v4.1-flash/entitle/t002_fit.txt`, `campaigns/deepseek-v4.1-flash/entitle/trn2-lnc2_tp64_tp_hcbf16_decode1.txt`

## T004 [deployment] Shard the replicated attention/router/hc_fn weights across the 64 ranks in the decode programs (column or row, plus all_gather / all_reduce) -- **dropped**
- when: 2026-12-16T16:28:55+00:00
- decode B=1 kv1536 floor_ideal (ms), replicated -> shard-all: 2.576 -> 4.138 (+60.6%)
- entitlement: usmith entitle trn2-lnc2 TP64 experts TP, USMITH_DSV41_OPTS=shard=...; collectives at nccom-measured latency per group size
- predicted: 4.138 ms vs floor 2.576 ms (1.61x the floor); basis: shard-all cuts mandatory Q from 1.14 to 0.30 GB per step but needs 340 collectives at 64 ranks (3.72 ms)
- lesson: Dropped for decode. Bytes fall about 4x, but each sharded weight needs a collective per layer at 64 ranks (all_gather 12.5 us, all_reduce 10.4 us at 256 B), which costs more than the bytes it saves. Singles (ideal ms, spec link run): wq_a 2.71, wkv 2.93, wo_b 2.64, router 2.86, hc 3.30, comp 2.565 vs 2.571. Revisit only if in-kernel collectives measure far below nccom-test (methodology/hw/trn2.md) or as a prefill-only option (kept in T001).
- evidence: `campaigns/deepseek-v4.1-flash/entitle/t001_sweep.txt`, `campaigns/deepseek-v4.1-flash/entitle/trn2-lnc2_tp64_tp_hcbf16_shard_hc_wq_a_wkv_wo_b_router_comp_decode1.txt`, `campaigns/deepseek-v4.1-flash/entitle/trn2-lnc2_tp64_tp_hcbf16_shard_wq_a_wo_b_decode1.txt`, `campaigns/deepseek-v4.1-flash/entitle/trn2-lnc2_tp64_tp_hcbf16_shard_wq_a_wo_b_wkv_router_decode1.txt`

## T005 [deployment] Attention TP8 x DP8 over attention groups (gpt-oss recipe), experts TP64 -- **dropped**
- when: 2026-12-16T16:28:55+00:00
- decode B=32 kv1536 floor with measured-size collectives (ms), attention TP64 -> TP8 x DP8: 10.847 -> 10.817 (-0.3%)
- entitlement: usmith entitle trn2-lnc2 TP64, USMITH_DSV41_OPTS=hc_dtype=bf16,attn_dp=8 (rows split 4 per group, all_gather_rows world 8)
- predicted: 9.376 ms vs floor 8.942 ms (1.05x the floor); basis: each rank reads 8x the attention weights (attention TP8) to halve per-rank attention rows; KV per group, 40 extra 8-rank all_gathers
- lesson: Dropped. At B=32 DP8 is worse on the ideal floor (9.38 vs 8.94 ms) and only 0.03 ms better once collectives are priced at measured message size; at B=1 it is 3.42 vs 2.58 ms and prefill C2048 51.5 vs 39.1 ms (the chunk is one sequence, so every group runs it whole with 8x the attention weight bytes and compute). With one KV head and 64 query heads there is no KV-cache replication to remove, which is what the gpt-oss DP recipe buys.
- evidence: `campaigns/deepseek-v4.1-flash/entitle/t001_sweep.txt`, `campaigns/deepseek-v4.1-flash/entitle/trn2-lnc2_tp64_tp_hcbf16_dp8_decode32.txt`, `campaigns/deepseek-v4.1-flash/entitle/trn2-lnc2_tp64_tp_hcbf16_dp8_prefill2048.txt`

## T006 [kernel] hc_fn (hyper-connection mix weights) in bf16 instead of fp32 -- **kept**
- when: 2026-12-16T16:28:55+00:00
- decode B=1 floor_ideal (ms), hc_fn fp32 -> bf16: 2.686 -> 2.576 (-4.1%)
- entitlement: usmith entitle trn2-lnc2 TP64 experts TP, hc_dtype fp32 vs bf16
- predicted: 2.576 ms vs floor 2.576 ms (1.00x the floor); basis: 2 x [24, 20480] hc_fn per layer, 40 layers: 157 MB per step fp32, 79 MB bf16, replicated on every rank
- lesson: Kept, pending the 2-4 layer logit match (GOAL item 4). ref_math check on random inputs: bf16 hc_fn changes pre/post/comb by at most 3.8e-3/5.8e-3/2.6e-3 (fn std 0.02) and 9.0e-3/2.1e-2/8.6e-3 (std 0.1), the same size as the reference's own bf16 residual-stream cast (2.8e-3/6.4e-3/2.6e-3 and 1.0e-2/2.4e-2/9.8e-3). The golden keeps hc_fn fp32; if the logit match shows the bf16 error above the tolerance, revert to fp32 (+0.11 ms at B=1).
- evidence: `campaigns/deepseek-v4.1-flash/entitle/trn2-lnc2_tp64_tp_hcbf16_decode1.txt`, `campaigns/deepseek-v4.1-flash/entitle/trn2-lnc2_tp64_tp_decode1.txt`

## T007 [between] fp32 wire for the attention and MoE all-reduces (ar_wire=fp32): add the 64 bf16 partials in fp32 -- **kept**
- when: 2026-12-16T18:49:00+00:00
- decode B=1 floor_ideal (ms), bf16 wire -> fp32 wire: 2.5765 -> 2.5814 (+0.2%)
- entitlement: usmith entitle trn2-lnc2 TP64 experts TP, USMITH_DSV41_OPTS=hc_dtype=bf16[,ar_wire=fp32]; decode kv_len 1536
- predicted: 2.5814 ms vs floor 2.5765 ms (1.00x the floor); basis: 2 all-reduces per layer, 80 per step, each moves 2x the bytes in fp32: B1 +4.9 us (+0.19%), B32 9.099 vs 8.942 ms (+1.75%), C2048 49.18 vs 39.14 ms (+25.7%)
- lesson: Kept for decode only; prefill keeps the bf16 wire unless the prefill logit gate fails. In the 64-rank step sim (layer 0, B=8) the bf16 all-reduce is the largest local error, 9.3e-3 / 9.8e-3 (moe_ar / attn_ar), and fp32 wire cuts it to 1.7e-3 (bf16 output rounding). Teacher-forced end-to-end logits drop from 2.19e-2 to 8.2e-3. Cost is the wire bytes only: under 2% of the decode floor, but prefill is collective-bound at C2048, where it adds 10 ms. The 40-layer decode NEFFs with ar_wire=fp32 compile at B1/8/32 (8.4 / 14.6 / 34.7 MB).
- evidence: `campaigns/deepseek-v4.1-flash/entitle/trn2-lnc2_tp64_tp_hcbf16_arfp32_decode1.txt`, `campaigns/deepseek-v4.1-flash/entitle/trn2-lnc2_tp64_tp_hcbf16_arfp32_decode32.txt`, `campaigns/deepseek-v4.1-flash/entitle/trn2-lnc2_tp64_tp_hcbf16_arfp32_prefill2048.txt`, `campaigns/deepseek-v4.1-flash/entitle/trn2-lnc2_tp64_tp_hcbf16_decode1.txt`

## T008 [deployment] first-device weight format: dense linears and engram dequantized to bf16; experts requantized from FP4+e8m0 1x32 to trn2 e4m3 with per-output-channel fp32 scales (expert_scale=1) -- **kept**
- when: 2026-12-16T19:24:59+00:00
- decode B=1 floor_ideal (ms), fp8 linears -> bf16 linears + e4m3 per-channel experts: 2.5814 -> 3.463 (+34.2%)
- entitlement: usmith entitle trn2-lnc2 TP64 experts TP, USMITH_DSV41_OPTS=hc_dtype=bf16,lin_dtype=bf16,engram_dtype=bf16,expert_scale=1 (+ar_wire=fp32 decode)
- predicted: 3.463 ms vs floor 2.5814 ms (1.34x the floor); basis: mandatory Q 1.142 -> 1.774 GB per rank at B1 (bf16 dense linears); B32 floor 8.77 -> 9.98 ms; prefill 2048 floor_ideal 39.1 ms
- lesson: Kept for first device numbers only: needs no in-kernel block-scale dequant, so the NEFFs and export are simple. Costs 0.88 ms at B1 and 1.2 ms at B32 of floor. Next direction after first device numbers: fp8 dense linears with in-kernel 32x32 block-scale dequant to win back the 0.63 GB.
- evidence: `campaigns/deepseek-v4.1-flash/entitle/trn2-lnc2_tp64_tp_dev_t008_decode1.txt`, `campaigns/deepseek-v4.1-flash/entitle/trn2-lnc2_tp64_tp_dev_t008_decode32.txt`, `campaigns/deepseek-v4.1-flash/entitle/trn2-lnc2_tp64_tp_dev_t008_prefill2048.txt`, `engines/deepseek_v4_1_flash/export.py`

## T009 [kernel] Logits all-gather as one HBM collective (collective_dim 0, one permuting DMA) instead of 8 SBUF column blocks of 256; engram e_ag 2 -> 1 -- **inconclusive**
- when: 2026-12-16T21:07:57+00:00, commit `2b334c4`
- decode_1_L0 nrt_time_tp median us: 5855.8 -> None
- predicted: 4.6 ms vs floor 0.1215 ms (37.86x the floor); basis: 7 fewer in-kernel collectives in the head (8 -> 1) at an estimated 0.15-0.3 ms each at 64 ranks (TP8 8 KB all-reduce 21-33 us busy, 8x the ring steps); bytes unchanged (2020 bf16 per row per rank)
- lesson: Not measured yet. Collective probe (f0563b8, pool mode): the first collective in a NEFF costs about 0.44 ms once, each further one about 22 us at n=1. So 8 -> 1 head gathers saves only about 0.15 ms, not the 1-2 ms the basis assumed; the 5.5 ms head-only launch was mostly nrt_time_tp spawning a thread per rank (pool: about 1 ms).
- evidence: `engines/deepseek_v4_1_flash/kernels/collectives.py`, `engines/deepseek_v4_1_flash/tests/test_nki_collectives.py`

## T010 [between] Step as layer segments (segments.py: one NEFF per distinct segment, 9 calls / 6 NEFFs per step, bind maps) so compile time does not grow with the layer count -- **dropped**
- when: 2026-12-16T21:07:57+00:00, commit `5b69a2f`
- fixed cost per call at 64 ranks, pool mode (launch + first collective, us): None -> 650.0
- entitlement: collective probe f0563b8: k=0 launch 0.21 ms, first collective +0.44 ms, then about 22 us each; head-only NEFF 0.97 ms inside nrt_execute (pool)
- lesson: The code works (segment chains bit-equal to the whole program on CpuExecutor, serve manifest binds). The first measure (5.5 ms per call) was mostly nrt_time_tp's thread spawn per rank; in pool mode a call costs about 0.21 ms launch plus about 0.44 ms for its first collective, about 0.65 ms fixed, so 9 calls add about 6 ms per step against a 3.46 ms floor. Still dropped for decode; kept in the tree (compile-time use, or prefill where 6 ms is small against the step).
- evidence: `engines/deepseek_v4_1_flash/segments.py`, `engines/deepseek_v4_1_flash/tests/test_segments.py`

## T011 [kernel] Experts decode h-major down projection with s2 after the matmul (3 experts per stationary tile, block-diagonal moving), replacing the per-row [I, H] fp32 s2 broadcast and SBUF dequantize -- **inconclusive**
- when: 2026-12-16T21:09:02+00:00, commit `bf5609e`
- decode_32_Lall nrt_time_tp median ms: 173.66 -> None
- predicted: 130.0 ms vs floor 9.98 ms (13.03x the floor); basis: Per row per layer the old kernel writes 12 s2 broadcast DMAs (4.4 MB into SBUF) and runs 3 fp32 multiplies of [72, 5120] (15.4k elements per partition); new: 6 [128, 40] scale tiles (20 KB), 6 multiplies and 5 adds of [128, 40], 80 down matmuls with 3 moving columns instead of 30 with 512. Estimated 25-40 us saved of the measured 92 us per row per layer (B32 per layer 4.2 -> about 3.1 ms); per-row SBUF 120 -> 35 KB per partition so rows can overlap. Weight bytes unchanged (experts floor 149 us per layer at B32).
- lesson: Simulate passes at B 1 / 8 / 32 with and without scales against the ds_experts ref. Not timed on device yet. Rows grouped by expert were not built: with static shapes duplicate picks still load, so bytes do not drop. The collective probe puts all-reduces at about 2.4 ms per step at B1 and 6.7 ms at B32, so the 92 us per row per layer is kernel compute and DMA, which this change targets in part.
- evidence: `engines/deepseek_v4_1_flash/kernels/experts.py`, `engines/deepseek_v4_1_flash/tests/test_nki_experts.py`

## T012 [kernel] hc_pre / hc_post with D on partitions for decode rows (n <= 8): [128, 40] ops with the per-row weights broadcast to every partition, instead of one-partition [1, 5120] ops -- **inconclusive**
- when: 2026-12-16T21:40:31+00:00
- decode_1_L0_1 device span per execution (profile, us): 2925.7 -> None
- predicted: 1.95 ms vs floor 0.2309 ms (8.45x the floor); basis: Profile of decode_1_L0_1 (tar 1, rank 0 and 63 agree): hc_apply.py takes 1162 us busy of 2926 us, all on one vector lane (partition_dimension 1, 5120 elements, 5.5 us per op, 20 ops per hc_post); the hc_post + hc_pre windows are vector-bound (267 us each, 4 per program). D-major: the same 24 ops on [128, 40] (about 0.1 us each) plus 80 B-row DMAs of 10-40 KB. Expect about 4 x 245 us saved per 2-layer program, about 0.5 ms per layer in the 40-layer B1 and B8 programs (decode_1_Lall about -20 ms); B32 keeps rows on partitions.
- lesson: Simulate matches the ref at n 1 / 3 / 8 (D-major) and 32 / 200 (rows) to bf16 rounding. Device, 64 ranks, pool mode: decode_1_Lall median 55.2 -> 43.07 ms (-12.1 ms, -22%), against about -20 ms predicted (the 40-layer NEFF has 40 layers: 1127 nodes, 40 attention / router / experts calls; about 3 min compile, 8.7 MB, in line with the earlier 107 s / 8.4 MB decode_1_Lall). The shortfall (about 8 ms) is not attributed yet: profile the 40-layer B1 NEFF. Next by the same profile: hc_mix (1312 us busy: Sinkhorn on one lane, 320 matmuls of 24 columns per call), the argmax over 129280 logits on one lane (307 us per step), the attention linears (about 255 us busy per layer against a 45 us region floor).
- evidence: `engines/deepseek_v4_1_flash/kernels/hc_apply.py`, `engines/deepseek_v4_1_flash/profile_map.py`, `campaigns/deepseek-v4.1-flash/profile/decode1_L0_1_tar1_r0.txt`

## T013 [kernel] sharded greedy sample: argmax on each rank's 2020-column logits shard (max8 / find_index8, one block), all_gather of the 64 (max, index) fp32 pairs, then the first rank holding the max gives token r * 2020 + index; replaces the argmax over the gathered 129280 logits on one lane -- **inconclusive**
- when: 2026-12-16T21:50:49+00:00, commit `423acec`
- decode_1_L0 pool-mode median per step (nrt_time_tp, us): 2010.0 -> None
- predicted: 1.75 ms vs floor 0.1215 ms (14.40x the floor); basis: Profile of decode_1_L0_1: the sample region is 307 us per step (32 blocks of 8192 columns, MAX8 + FIND_INDEX8 at 8.6 us each on [n, 8192], rows on partitions so the same at B 1 to 32). New: one [n, 2020] block (about 2.2 us), a 512 B all_gather (about 22 us, not the first collective), a [n, 64] pick (about 3 us) and 3 small DMAs: about 35 us. Saves about 0.27 ms per step at every B: decode_1_L0 2.01 to about 1.75 ms, decode_1_Lall 55.2 to about 54.9 ms, decode_8_Lall 85.7 to about 85.4 ms.
- lesson: Simulate matches np.argmax of the full logits at B 1 / 8 / 32 with ties across ranks, ties inside a rank and an all-equal row (64 shard kernels + the pair pick). The logits all_gather stays for the logits output. Not timed on device yet.
- evidence: `engines/deepseek_v4_1_flash/kernels/step_ops.py`, `engines/deepseek_v4_1_flash/tests/test_nki_step_ops.py`, `campaigns/deepseek-v4.1-flash/profile/decode1_L0_1_tar1_r0.txt`

## T014 [kernel] hc_mix for decode tiles (n <= 32): the mix matmul in blocks (stationary = 128 // n steps x n rows, moving = up to 21 steps x 24 mixes, mask t' == t, selector matmul per row: 18 / 20 / 80 matmuls at n 1 / 8 / 32 instead of 160 one-column ones), the row statistic from x^T on 128 partitions plus one matmul instead of a [1, 20480] activation, and each Sinkhorn normalize as one reduce + one divide over [n, 4, 4] views instead of 13-16 one-lane ops -- **inconclusive**
- when: 2026-12-16T22:17:19+00:00, commit `36d8c69`
- decode_1_Lall pool-mode median per step (nrt_time_tp, ms): 43.07 -> None
- predicted: 22.0 ms vs floor 3.463 ms (6.35x the floor); basis: Profile of decode_1_L0_1: hc_mix is 1312 us busy over 4 calls (about 328 us per call): 320 MATMUL + LDWEIGHTS on one stationary column (101 us), a one-partition ACTIVATE over 20480 values (35 us), about 600 one-lane Sinkhorn ops of 4 values (about 165 us vector). New per B1 call: 19 matmuls (about 10 us), mask multiplies over [128, 504] fp32 (about 6 us), the fwt reorder [128, 3840] (about 4 us), 122 Sinkhorn ops (about 22 us), setup (about 5 us): about 50 us. Saves about 278 us per call x 80 calls = about 22 ms per step: decode_1_Lall 43.07 to about 21 to 25 ms (T012 got 60% of its prediction, so expect the upper end); decode_8_Lall similar per call; B32 keeps more matmuls (80).
- lesson: Simulate matches the ref at n 1 / 3 / 8 / 32 / 128 / 160 (hc_fn^T, rtol 2e-3) and n 1 / 8 / 32 / 160 in the program layout (hc_fn mix-major, fp32 and bf16 weights, rel 1e-4); the blocked matmul alone is within fp32 summation of x @ fn^T at n 1 / 8 / 32. Prefill tiles (n > 32) keep the old path. Not timed on device yet.
- evidence: `engines/deepseek_v4_1_flash/kernels/hc_mix.py`, `engines/deepseek_v4_1_flash/tests/test_nki_hc_mix.py`, `campaigns/deepseek-v4.1-flash/profile/decode1_L0_1_tar1_r0.txt`

## T015 [kernel] T015 fp8/fp4 qdq on the whole tile: per-block scales broadcast along each block with a step-0 AP (device-proven form, as in sparse_attn / gdn_tkg) instead of a loop of ~11 ops per 32-value block -- **inconclusive**
- when: 2026-12-16T23:34:06+00:00
- decode_1_Lall pool-mode median per step (nrt_time_tp, ms): 22.0 -> None
- predicted: 19.6 ms vs floor 3.463 ms (5.66x the floor); basis: Profile of decode_1_L0_1: quant.py ops run ~64 times per layer on [1, 32] (RECIPROCAL 0.34, TS 0.23, ACT 0.23 us ...), about 76 us wall per layer, fixed-cost bound. New: ~19 ops per qdq call on [tt, d] (d <= 512, one lane at B1: ~0.4 us each), ~5 calls per layer, about 15 us. Saves ~60 us x 40 layers = ~2.4 ms from the T014 prediction (22.0).
- lesson: Same per-element ops as before (exact). Simulate: test_nki_quant, attn_rows, compressor, indexer 57 passed. Prefill tiles also take the whole-tile path (fewer, larger instructions). Not compiled on device yet.
- evidence: `engines/deepseek_v4_1_flash/kernels/quant.py`

## T016 [kernel] T016 step-op output copy: when the kernel output and the program tensor share a dtype, one HBM-to-HBM DMA per 128 rows instead of HBM-to-SBUF plus SBUF-to-HBM per 8192-column block -- **inconclusive**
- when: 2026-12-16T23:37:07+00:00
- decode_1_Lall pool-mode median per step (nrt_time_tp, ms): 19.6 -> None
- predicted: 18.2 ms vs floor 3.463 ms (5.26x the floor); basis: Profile of decode_1_L0_1 (tar 1): step_ops.py _copy is 208 source DMAs (0.53 us) and 152 destination DMAs, with 188 us of Sync semaphore waits, over 2 layers and both cores: about 38 copies per layer, 6 of them casts. Same-dtype copies drop one serial DMA plus its semaphore hop (about 1.1 us): about 32 x 1.1 = 35 us per layer, 40 layers = 1.4 ms from the T015 prediction (19.6). The Q term the floor omits is these per-op copies, which a fused step (kernels writing straight into the program tensor) would remove entirely.
- lesson: Exact (byte copy). Simulate: test_op_copy_into_program_tensor (n 1 / 8 / 200, direct and cast paths) passes; step_ops and hc_mix 29 passed. Not compiled on device yet.
- evidence: `engines/deepseek_v4_1_flash/kernels/step_ops.py`

## T017 [kernel] T017 decode linear (n <= 128): x^T loaded once, contraction step outer with up to 4 PSUM output blocks sharing each stationary x^T column, weights in <= 48 KB-per-partition chunks of up to 2048 columns, one cast and one output DMA per call -- **inconclusive**
- when: 2026-12-16T23:40:10+00:00
- decode_1_Lall pool-mode median per step (nrt_time_tp, ms): 38.41 -> None
- predicted: 33.6 ms vs floor 3.463 ms (9.70x the floor); basis: Measured head decode_1_Lall 38.41 ms (bc2b1d5). Deltas: T015 -2.4, T016 -1.4, T017 -1.0. T017: per layer about 8 linear calls; per call (blocks - 1) fewer x^T DMAs, output DMAs and casts (linear.py:44-45 CAST 0.55 us, DMA 0.53 us, xT DMA per block) is about 25 us per layer; if the compiler skips the reload of an unchanged stationary, LDWEIGHTS (151 us busy over 2 layers, about 38 us wall per layer) also drops, about -1.5 ms more. Q term the floor omits: per-matmul fixed cost of a 1-column stationary.
- lesson: Exact (same fp32 PSUM accumulation order over j). Simulate: test_nki_linear_hc linear cases 26 passed (n 1 / 32 / 200, all projection shapes). n > 128 (prefill) keeps the old path. Not compiled on device yet.
- evidence: `engines/deepseek_v4_1_flash/kernels/linear.py`

## T018 [kernel] T018 indexer top-512 for decode rows (n <= 4): scores on 128 partitions, 36-step threshold bisection with ones-matmul counts, boundary window filled in index order, slots by prefix-count matmuls and a one-hot matmul (replaces 64 serial one-lane max8 + match_replace8 rounds over Lc) -- **inconclusive**
- when: 2026-12-16T23:45:55+00:00
- decode_1_Lall pool-mode median per step (nrt_time_tp, ms): 38.41 -> None
- predicted: 27.4 ms vs floor 3.463 ms (7.91x the floor); basis: Index select runs at layers 2, 8, 14 (Lc 4096) and 20, 24, 28, 32, 36 (Lc 8192); none in decode_1_L0_1, which is why the 2-layer profile under-predicted 40 layers. Tar 1 profile: MAX8 8.56 us per 8192 values on one lane; 64 rounds x (max8 + match_replace8) = about 1.1 ms per Lc-8192 layer and 0.55 ms per Lc-4096 layer, about 7.1 ms per step. New: about 72 us bisection (36 x ~9 [128, 1] ops + one matmul), about 30 us one-hot (J ops of [128, 512] + J matmuls), about 10 us setup and ranks: about 0.11 ms per call. Saves about 6.2 ms from the T017 chain (33.6).
- lesson: Exact set; boundary ties in index order, the reference's stable order. Simulate: 14 new cases (Lc 4096 / 8192; random, coarse ties, all equal, negative, fewer than 512 valid, none valid, candidate mask) plus the existing 18 indexer tests: 32 passed. B8 / B32 / prefill keep the old path. Not compiled on device yet.
- evidence: `engines/deepseek_v4_1_flash/kernels/indexer.py`, `engines/deepseek_v4_1_flash/tests/test_nki_indexer.py`

## T019 [kernel] T019 LNC2 core split: launch the step as a 2-program grid (build_step --grid 2) and split the decode linear's output columns across the two physical cores by nl.program_id, then nisa.core_barrier on the shared output -- **inconclusive**
- when: 2026-12-16T23:51:14+00:00, commit `33d14ed`
- decode_1_Lall pool-mode median per step (nrt_time_tp, ms): 38.41 -> None
- predicted: 24.4 ms vs floor 3.463 ms (7.05x the floor); basis: Tar 1 decode_1_L0_1 profile: linear.py MATMUL runs 824 times on pcore 0 and 824 times on pcore 1 over the same window: a 1-program launch at LNC2 runs every op in full on both cores, so the second core adds nothing. Linear Tensor time is about 200 us per layer per core (MATMUL 660 + LDWEIGHTS 151 us busy over 2 cores and 2 layers incl. head); half of it is about -100 us, less about 8 barriers x ~3 us: about -75 us per layer, about -3 ms from the T018 chain (27.4). The Q term the floor omits: the LNC2 floor assumes both cores share the work.
- lesson: Simulate: ds_linear[2] is bit-identical to ds_linear at every projection shape (n 1 / 32), 40 linear tests pass. Device unknowns: grid-2 launch of a fused step with 64-rank collectives, core_barrier cost. If it holds, the same split applies to experts, index_score and hc_mix.
- evidence: `engines/deepseek_v4_1_flash/kernels/linear.py`, `engines/deepseek_v4_1_flash/build_step.py`

## T020 [kernel] T020 lin_dtype=fp8dr: dense linears (wq_a, wq_b, wkv, wo_b, s_w13, s_w2, e_wkv) as trn2 e4m3 with a pow2 scale per column, activations e4m3 with a pow2 scale per row in-kernel, double-row fp8 matmuls (ds_linear_fp8dr); additive option, bf16 and fp8 unchanged -- **inconclusive**
- when: 2026-12-17T00:11:08+00:00
- decode_1_Lall pool-mode median per step (nrt_time_tp, ms): 38.41 -> None
- predicted: 25.0 ms vs floor 3.463 ms (7.22x the floor); basis: 40-layer profile (bc2b1d5, pcore 0): linear.py MATMUL 4.97 ms + LDWEIGHTS 1.15 ms Tensor, weight DMA about 1.9 ms (bf16). Double row halves the matmul count (-2.5 and -0.6 ms) and fp8 halves the weight bytes (up to -0.9 ms); the per-row activation quant adds about 4 us per call x 7 x 40 = +1.1 ms: about -2.4 ms from the T018 chain (27.4).
- lesson: G1 simulate: ds_linear_fp8dr equals the ref rounded to bf16 at every projection shape (n 1 / 8 / 32 / 200; fp32 summation order flips one bf16 ulp on under 1%). G0 CPU (random 4-layer models A / B / smooth, weights made e4m3-representable as the checkpoint is): logits rel L2 median vs the fp32 golden 0.129 / 0.214 / 0.077 against bf16-golden noise 0.114 / 0.098 / 0.037; top-1 0.47 / 0.68 / 0.95 (bf16 golden 0.68 / 0.63 / 1.00): these models amplify noise, so G0 is inconclusive and the device rollout (G2) decides. The checkpoint golden itself quantizes these activations to e4m3 per 128-wide block; per row over K = 5120 is coarser.
- evidence: `engines/deepseek_v4_1_flash/kernels/linear.py`, `engines/deepseek_v4_1_flash/ref_kernels.py`, `engines/deepseek_v4_1_flash/model.py`, `engines/deepseek_v4_1_flash/export.py`

## T021 [kernel] T021 indexer top-512 for 4 < n <= 32 decode rows: all rows at once on 128 partitions (rows side by side on the free axis), per-row bisection, row-reset tensor_tensor_scan ranks, slots by a two-level one-hot matmul (slot // 32 in the stationary, slot % 32 in the moving, 4 rows per matmul) -- **inconclusive**
- when: 2026-12-17T00:16:59+00:00
- decode_8_Lall pool-mode median per step (nrt_time_tp, ms): 51.18 -> None
- predicted: 45.1 ms vs floor 9.98 ms (4.52x the floor); basis: B8 / B32 still ran 64 rounds of max8 + match_replace8 over [n, Lc] (about 1.1 ms per Lc-8192 layer, 0.55 ms per Lc-4096 layer, rows in parallel on lanes). New, n = 8: bisection 36 x 13 ops on [128, 8 x J] and [128, 8] (about 75 us), ranks and one-hot (J chunks of 3 ops + J x 2 matmuls, about 60 us): about 0.15 ms per call; n = 32: about 0.39 ms (Lc 8192) / 0.25 ms (Lc 4096). decode_8_Lall -6.1 ms (51.18 to 45.1); decode_32_Lall about -4.4 ms. Floor is the B32 floor (9.98 ms; B8 floor not tabled).
- lesson: Exact set, boundary ties in index order. Simulate: 42 stress cases (n 4 / 8 / 32; Lc 4096 / 8192; random, ties, all equal, negative, few valid, none valid, candidate mask) plus the existing indexer tests: 60 passed. Device unknowns: 4-D access patterns in tensor_tensor, tensor_tensor_scan. n <= 4 keeps T018's per-row path (device-proven).
- evidence: `engines/deepseek_v4_1_flash/kernels/indexer.py`, `engines/deepseek_v4_1_flash/tests/test_nki_indexer.py`

## T022 [kernel] T022 hc_mix one/zero matmul hints: the fp32 selector matmul (stationary sel is 0 / 1) with is_stationary_onezero, the row-statistic ones matmul with is_moving_onezero (exact; the hint lets fp32 run at 2x) -- **inconclusive**
- when: 2026-12-17T00:19:34+00:00
- decode_1_Lall pool-mode median per step (nrt_time_tp, ms): 23.52 -> None
- predicted: 22.9 ms vs floor 3.463 ms (6.61x the floor); basis: 40-layer profile (bc2b1d5): hc_mix.py:85 selector MATMUL 1440 x 0.90 us = 1.29 ms Tensor (fp32 moving pm, fp32 stationary sel); the nc_matmul doc: setting the one/zero hint on an fp32 0/1 operand could give 2x. About -0.65 ms on 23.52 (88db6cf).
- lesson: Exact (sel and ones are 0 / 1). Simulate: hc_mix + step_ops 35 passed. Gain depends on the compiler honoring the hint.
- evidence: `engines/deepseek_v4_1_flash/kernels/hc_mix.py`

## T023 [kernel] T023 kernels write the step's program tensors in place: every ds_* kernel takes out= (scope.into uses it when the dtype matches), so the step_ops wrappers drop the HBM -> HBM copy after each kernel; sparse_attn and experts decode cast their fp32 result to the bf16 program tensor on their last op -- **inconclusive**
- when: 2026-12-17T00:51:05+00:00
- decode_1_Lall pool-mode median per step (nrt_time_tp, ms): 23.52 -> None
- predicted: 21.5 ms vs floor 3.463 ms (6.21x the floor); basis: 40-layer profile (bc2b1d5, pcore 0): step_ops _copy 4.9 ms wall (1683 semaphore waits 2.6 ms, 2760 DMAs). T016 halved the DMAs; about 40 copies per layer remain, each a dependent DMA of about 1.5 us plus its wait: about -2 ms at B1 and B8. Prefill experts, the fp32 wire cast and the rope cs keep a copy.
- lesson: Simulate: in-place result bit-equal to the standalone kernel (cast to the program dtype) for rmsnorm, linear, hc_mix, router, sparse_attn decode, experts decode (n 1 / 8); all kernel tests pass with out=None. Needs test_step_sim on the box (64 ranks).
- evidence: `engines/deepseek_v4_1_flash/kernels/scope.py`, `engines/deepseek_v4_1_flash/kernels/step_ops.py`, `engines/deepseek_v4_1_flash/tests/test_inplace_outs.py`

## T024 [kernel] T024 rmsnorm D-major for decode rows (n <= 32): hidden index p * J + j on 128 partitions, rows side by side, per-row sum of squares as a [128, n] partial reduced and broadcast by one fp32 ones matmul (one/zero hint), rsqrt on [128, n], two broadcast multiplies, the last one writing the output dtype -- **inconclusive**
- when: 2026-12-17T00:51:05+00:00
- decode_1_Lall pool-mode median per step (nrt_time_tp, ms): 23.52 -> None
- predicted: 22.5 ms vs floor 3.463 ms (6.50x the floor); basis: 40-layer profile (bc2b1d5): norm_router.py:17-45 (rmsnorm) 1.97 ms wall over 121 calls, one-lane [n, D] ops (TENSOR_TENSOR 4.2 us, ACTIVATE 3.4 us, TENSOR_SCALAR 2.2 us, CAST 2.1 us per call, ACT_TABLE_LOAD). D-major ops cover 40 values per lane: about 5 us per call: about -1.0 ms at B1 and B8.
- lesson: Simulate: D 5120 / 1280, n 1 / 8 / 32 within one bf16 ulp of the fp32 reference, over 99% equal to the rounded reference (fp32 summation order). Prefill tiles keep the row layout.
- evidence: `engines/deepseek_v4_1_flash/kernels/norm_router.py`, `engines/deepseek_v4_1_flash/tests/test_nki_norm_router.py`

## T025 [kernel] T025 rope cos / sin once per step: step_ops._cs caches ds_rope_cs results per (positions tensor, frequencies, shift) within one trace, so 132 rope cs kernels per decode step become 3 -- **inconclusive**
- when: 2026-12-17T00:51:05+00:00
- decode_1_Lall pool-mode median per step (nrt_time_tp, ms): 23.52 -> None
- predicted: 22.8 ms vs floor 3.463 ms (6.58x the floor); basis: 40-layer profile (bc2b1d5): ds_rope_cs (step_ops.py:63-104) 0.72 ms wall over 132 calls (4224 one-column memsets 0.35 ms, sin activations, DMAs); decode_1_Lall has 3 distinct (freqs, shift) keys: about -0.7 ms at B1 and B8.
- lesson: Exact (same values reused). Simulate: three rope calls with two frequency sets compute cos / sin twice and are bit-equal to separate calls; a new trace with other positions recomputes.
- evidence: `engines/deepseek_v4_1_flash/kernels/step_ops.py`, `engines/deepseek_v4_1_flash/tests/test_inplace_outs.py`

## T026 [kernel] T026 collectives in SBUF by default: every all_gather as SBUF column blocks (ds_all_gather_sb) and every all_reduce as SBUF tiles of <= 128 rows and <= 16 KB per partition (l20.i_ar [1024, 8192] fp32 -> 16 x [128, 4096]); the HBM-to-HBM forms (T009, 788a083) only with USMITH_AG=hbm / USMITH_AR=hbm -- **kept**
- when: 2026-12-17T03:29:28+00:00, commit `d1c6730`
- decode_1_L0 device rollout logits rel L2 median (64 steps): 1.0 -> 0.0088 (-99.1%)
- correctness only (no step-time change): fixes wrong results: with the HBM all_gather rank 0 read all-zero logits and token 0 on every step while every exposed layer-0 intermediate matched (USMITH_EXPOSE=all, step 63: experts rel L2 0.039). A/B at ac838bb: USMITH_AG=sb passes (rel L2 0.0088, argmax 59/64), USMITH_EXPERTS=v1 alone fails (1.0, 1/64). The d1c6730 B8 gate is the first rollout through the multi-row SBUF all-reduce tiles. Step-time cost: with the fp32 decode wire the 16 KB tiles split every [n, 5120] fp32 all-reduce in two (decode 103 -> 188 collectives); d1c6730 timings on a loaded host: B1 28.7, B8 59.8, B32 129.9 ms vs 25.0 / 46.9 / 111.0 at ac838bb + USMITH_AG=sb, retime pending
- gate: `campaigns/deepseek-v4.1-flash/gates/2026-12-17T032923+0000.json`
- lesson: HBM-to-HBM collectives inside a step NEFF are not device-proven on LNC2 TP64: multi_rank_simulate passed them. Keep collectives in the forms a device rollout has passed; usmith cclint --flag-hbm checks every program. 256-step gate with the SBUF gather: decode_1_L0 device rollout at ac838bb + USMITH_AG=sb and again at d1c6730, 256 steps vs the reference: logits rel L2 median 0.0079, max 0.0987, argmax and next_tokens 242/256; decode_8_L0 at d1c6730, 1624 row-steps (about 203 of 256 steps before the 900 s compare timeout): rel L2 median 0.0081, max 0.1296, argmax and next_tokens 1551/1624.
- evidence: `campaigns/deepseek-v4.1-flash/bench/README.md`, `campaigns/deepseek-v4.1-flash/bench/coherence_tp64_pvd_sb.json`, `campaigns/deepseek-v4.1-flash/CHANGELOG.md`, `methodology/hw/trn2.md`, `engines/deepseek_v4_1_flash/kernels/collectives.py`

## T027 [kernel] T011 kept: experts decode h-major down projection with s2 after the matmul (see T011) -- **kept**
- when: 2026-12-17T03:29:28+00:00
- decode_32_Lall pool-mode median per step (nrt_time_tp, ms): 173.66 -> 111.0 (-36.1%)
- predicted: 130.0 ms vs floor 9.98 ms (13.03x the floor); basis: original prediction (T011)
- gate: `campaigns/deepseek-v4.1-flash/gates/2026-12-17T032923+0000.json`
- lesson: Re-recorded after the stop rule fired. In the ac838bb build, which passes the B1 gate (decode_1_L0 device rollout at ac838bb + USMITH_AG=sb and again at d1c6730, 256 steps vs the reference: logits rel L2 median 0.0079, max 0.0987, argmax and next_tokens 242/256; decode_8_L0 at d1c6730, 1624 row-steps (about 203 of 256 steps before the 900 s compare timeout): rel L2 median 0.0081, max 0.1296, argmax and next_tokens 1551/1624). Experts on layer 0 match in the exposed rollout (rel L2 0.039). Before / after is the joint measurement of every change from a759614 to ac838bb + USMITH_AG=sb at B32; no B32 rollout gate yet.
- evidence: `campaigns/deepseek-v4.1-flash/bench/README.md`, `campaigns/deepseek-v4.1-flash/bench/coherence_tp64_pvd_sb.json`, `campaigns/deepseek-v4.1-flash/CHANGELOG.md`

## T028 [kernel] T012 kept: hc_pre / hc_post with D on partitions for decode rows (see T012) -- **kept**
- when: 2026-12-17T03:29:28+00:00
- decode_1_Lall pool-mode median per step (nrt_time_tp, ms): 55.2 -> 43.07 (-22.0%)
- predicted: 35.2 ms vs floor 3.463 ms (10.16x the floor); basis: original prediction: about -20 ms on decode_1_Lall
- gate: `campaigns/deepseek-v4.1-flash/gates/2026-12-17T032923+0000.json`
- lesson: Re-recorded after the stop rule fired (14 non-kept in a row). In the ac838bb build, which passes the B1 gate (decode_1_L0 device rollout at ac838bb + USMITH_AG=sb and again at d1c6730, 256 steps vs the reference: logits rel L2 median 0.0079, max 0.0987, argmax and next_tokens 242/256; decode_8_L0 at d1c6730, 1624 row-steps (about 203 of 256 steps before the 900 s compare timeout): rel L2 median 0.0081, max 0.1296, argmax and next_tokens 1551/1624); the 40-layer build serves coherent text. Before / after: joint measurement: T011 + T012 (966ed07).
- evidence: `campaigns/deepseek-v4.1-flash/bench/README.md`, `campaigns/deepseek-v4.1-flash/bench/coherence_tp64_pvd_sb.json`, `campaigns/deepseek-v4.1-flash/CHANGELOG.md`

## T029 [kernel] T013 kept: sharded greedy sample, argmax per rank's logits shard plus an all_gather of (max, index) pairs (see T013) -- **kept**
- when: 2026-12-17T03:29:29+00:00
- decode_1_Lall pool-mode median per step (nrt_time_tp, ms): 43.07 -> 38.41 (-10.8%)
- predicted: 42.8 ms vs floor 3.463 ms (12.36x the floor); basis: original prediction: decode_1_L0 2.01 -> 1.75 ms (-0.26 ms per step)
- gate: `campaigns/deepseek-v4.1-flash/gates/2026-12-17T032923+0000.json`
- lesson: Re-recorded after the stop rule fired (14 non-kept in a row). In the ac838bb build, which passes the B1 gate (decode_1_L0 device rollout at ac838bb + USMITH_AG=sb and again at d1c6730, 256 steps vs the reference: logits rel L2 median 0.0079, max 0.0987, argmax and next_tokens 242/256; decode_8_L0 at d1c6730, 1624 row-steps (about 203 of 256 steps before the 900 s compare timeout): rel L2 median 0.0081, max 0.1296, argmax and next_tokens 1551/1624); the 40-layer build serves coherent text. Before / after: joint measurement: T013 + T014 (bc2b1d5). next_tokens agree 242/256 in the gate.
- evidence: `campaigns/deepseek-v4.1-flash/bench/README.md`, `campaigns/deepseek-v4.1-flash/bench/coherence_tp64_pvd_sb.json`, `campaigns/deepseek-v4.1-flash/CHANGELOG.md`

## T030 [kernel] T014 kept: hc_mix decode tiles in blocks, vector Sinkhorn (see T014) -- **kept**
- when: 2026-12-17T03:29:29+00:00
- decode_1_Lall pool-mode median per step (nrt_time_tp, ms): 43.07 -> 38.41 (-10.8%)
- predicted: 22.0 ms vs floor 3.463 ms (6.35x the floor); basis: original prediction: decode_1_Lall about 22 ms
- gate: `campaigns/deepseek-v4.1-flash/gates/2026-12-17T032923+0000.json`
- lesson: Re-recorded after the stop rule fired (14 non-kept in a row). In the ac838bb build, which passes the B1 gate (decode_1_L0 device rollout at ac838bb + USMITH_AG=sb and again at d1c6730, 256 steps vs the reference: logits rel L2 median 0.0079, max 0.0987, argmax and next_tokens 242/256; decode_8_L0 at d1c6730, 1624 row-steps (about 203 of 256 steps before the 900 s compare timeout): rel L2 median 0.0081, max 0.1296, argmax and next_tokens 1551/1624); the 40-layer build serves coherent text. Before / after: joint measurement: T013 + T014 (bc2b1d5).
- evidence: `campaigns/deepseek-v4.1-flash/bench/README.md`, `campaigns/deepseek-v4.1-flash/bench/coherence_tp64_pvd_sb.json`, `campaigns/deepseek-v4.1-flash/CHANGELOG.md`

## T031 [kernel] T015 kept: fp8 / fp4 qdq on the whole tile (see T015) -- **kept**
- when: 2026-12-17T03:29:29+00:00
- decode_1_Lall pool-mode median per step (nrt_time_tp, ms): 38.41 -> 25.0 (-34.9%)
- predicted: 19.6 ms vs floor 3.463 ms (5.66x the floor); basis: original prediction (T015)
- gate: `campaigns/deepseek-v4.1-flash/gates/2026-12-17T032923+0000.json`
- lesson: Re-recorded after the stop rule fired (14 non-kept in a row). In the ac838bb build, which passes the B1 gate (decode_1_L0 device rollout at ac838bb + USMITH_AG=sb and again at d1c6730, 256 steps vs the reference: logits rel L2 median 0.0079, max 0.0987, argmax and next_tokens 242/256; decode_8_L0 at d1c6730, 1624 row-steps (about 203 of 256 steps before the 900 s compare timeout): rel L2 median 0.0081, max 0.1296, argmax and next_tokens 1551/1624); the 40-layer build serves coherent text. Before / after: joint measurement: T015-T018, T021-T025 and the SBUF gathers (ac838bb + USMITH_AG=sb, 40 layers); per-layer d1: L0 1512 -> 1210 us (T016 + T017), L2 2323 -> 1629 and L20 2783 -> 1474 us (T018).
- evidence: `campaigns/deepseek-v4.1-flash/bench/README.md`, `campaigns/deepseek-v4.1-flash/bench/coherence_tp64_pvd_sb.json`, `campaigns/deepseek-v4.1-flash/CHANGELOG.md`

## T032 [kernel] T016 kept: step-op output copy HBM to HBM in one DMA per 128 rows (see T016) -- **kept**
- when: 2026-12-17T03:29:29+00:00
- decode_1_Lall pool-mode median per step (nrt_time_tp, ms): 38.41 -> 25.0 (-34.9%)
- predicted: 18.2 ms vs floor 3.463 ms (5.26x the floor); basis: original prediction (T016)
- gate: `campaigns/deepseek-v4.1-flash/gates/2026-12-17T032923+0000.json`
- lesson: Re-recorded after the stop rule fired (14 non-kept in a row). In the ac838bb build, which passes the B1 gate (decode_1_L0 device rollout at ac838bb + USMITH_AG=sb and again at d1c6730, 256 steps vs the reference: logits rel L2 median 0.0079, max 0.0987, argmax and next_tokens 242/256; decode_8_L0 at d1c6730, 1624 row-steps (about 203 of 256 steps before the 900 s compare timeout): rel L2 median 0.0081, max 0.1296, argmax and next_tokens 1551/1624); the 40-layer build serves coherent text. Before / after: joint measurement: T015-T018, T021-T025 and the SBUF gathers (ac838bb + USMITH_AG=sb, 40 layers); per-layer d1: L0 1512 -> 1210 us (T016 + T017), L2 2323 -> 1629 and L20 2783 -> 1474 us (T018).
- evidence: `campaigns/deepseek-v4.1-flash/bench/README.md`, `campaigns/deepseek-v4.1-flash/bench/coherence_tp64_pvd_sb.json`, `campaigns/deepseek-v4.1-flash/CHANGELOG.md`

## T033 [kernel] T017 kept: decode linear with x^T loaded once and shared stationary columns (see T017) -- **kept**
- when: 2026-12-17T03:29:30+00:00
- decode_1_Lall pool-mode median per step (nrt_time_tp, ms): 38.41 -> 25.0 (-34.9%)
- predicted: 33.6 ms vs floor 3.463 ms (9.70x the floor); basis: original prediction (T017)
- gate: `campaigns/deepseek-v4.1-flash/gates/2026-12-17T032923+0000.json`
- lesson: Re-recorded after the stop rule fired (14 non-kept in a row). In the ac838bb build, which passes the B1 gate (decode_1_L0 device rollout at ac838bb + USMITH_AG=sb and again at d1c6730, 256 steps vs the reference: logits rel L2 median 0.0079, max 0.0987, argmax and next_tokens 242/256; decode_8_L0 at d1c6730, 1624 row-steps (about 203 of 256 steps before the 900 s compare timeout): rel L2 median 0.0081, max 0.1296, argmax and next_tokens 1551/1624); the 40-layer build serves coherent text. Before / after: joint measurement: T015-T018, T021-T025 and the SBUF gathers (ac838bb + USMITH_AG=sb, 40 layers); per-layer d1: L0 1512 -> 1210 us (T016 + T017), L2 2323 -> 1629 and L20 2783 -> 1474 us (T018).
- evidence: `campaigns/deepseek-v4.1-flash/bench/README.md`, `campaigns/deepseek-v4.1-flash/bench/coherence_tp64_pvd_sb.json`, `campaigns/deepseek-v4.1-flash/CHANGELOG.md`

## T034 [kernel] T022 kept: hc_mix one/zero matmul hints (see T022) -- **kept**
- when: 2026-12-17T03:29:30+00:00
- decode_1_Lall pool-mode median per step (nrt_time_tp, ms): 38.41 -> 25.0 (-34.9%)
- predicted: 22.9 ms vs floor 3.463 ms (6.61x the floor); basis: original prediction (T022, from 23.52 ms)
- gate: `campaigns/deepseek-v4.1-flash/gates/2026-12-17T032923+0000.json`
- lesson: Re-recorded after the stop rule fired (14 non-kept in a row). In the ac838bb build, which passes the B1 gate (decode_1_L0 device rollout at ac838bb + USMITH_AG=sb and again at d1c6730, 256 steps vs the reference: logits rel L2 median 0.0079, max 0.0987, argmax and next_tokens 242/256; decode_8_L0 at d1c6730, 1624 row-steps (about 203 of 256 steps before the 900 s compare timeout): rel L2 median 0.0081, max 0.1296, argmax and next_tokens 1551/1624); the 40-layer build serves coherent text. Before / after: joint measurement: T015-T018, T021-T025 and the SBUF gathers (ac838bb + USMITH_AG=sb, 40 layers); per-layer d1: L0 1512 -> 1210 us (T016 + T017), L2 2323 -> 1629 and L20 2783 -> 1474 us (T018).
- evidence: `campaigns/deepseek-v4.1-flash/bench/README.md`, `campaigns/deepseek-v4.1-flash/bench/coherence_tp64_pvd_sb.json`, `campaigns/deepseek-v4.1-flash/CHANGELOG.md`

## T035 [kernel] T023 kept: kernels write the program tensors in place (see T023) -- **kept**
- when: 2026-12-17T03:29:30+00:00
- decode_1_Lall pool-mode median per step (nrt_time_tp, ms): 38.41 -> 25.0 (-34.9%)
- predicted: 21.5 ms vs floor 3.463 ms (6.21x the floor); basis: original prediction (T023, from 23.52 ms)
- gate: `campaigns/deepseek-v4.1-flash/gates/2026-12-17T032923+0000.json`
- lesson: Re-recorded after the stop rule fired (14 non-kept in a row). In the ac838bb build, which passes the B1 gate (decode_1_L0 device rollout at ac838bb + USMITH_AG=sb and again at d1c6730, 256 steps vs the reference: logits rel L2 median 0.0079, max 0.0987, argmax and next_tokens 242/256; decode_8_L0 at d1c6730, 1624 row-steps (about 203 of 256 steps before the 900 s compare timeout): rel L2 median 0.0081, max 0.1296, argmax and next_tokens 1551/1624); the 40-layer build serves coherent text. Before / after: joint measurement: T015-T018, T021-T025 and the SBUF gathers (ac838bb + USMITH_AG=sb, 40 layers); per-layer d1: L0 1512 -> 1210 us (T016 + T017), L2 2323 -> 1629 and L20 2783 -> 1474 us (T018).
- evidence: `campaigns/deepseek-v4.1-flash/bench/README.md`, `campaigns/deepseek-v4.1-flash/bench/coherence_tp64_pvd_sb.json`, `campaigns/deepseek-v4.1-flash/CHANGELOG.md`

## T036 [kernel] T024 kept: rmsnorm D-major for decode rows (see T024) -- **kept**
- when: 2026-12-17T03:29:30+00:00
- decode_1_Lall pool-mode median per step (nrt_time_tp, ms): 38.41 -> 25.0 (-34.9%)
- predicted: 22.5 ms vs floor 3.463 ms (6.50x the floor); basis: original prediction (T024, from 23.52 ms)
- gate: `campaigns/deepseek-v4.1-flash/gates/2026-12-17T032923+0000.json`
- lesson: Re-recorded after the stop rule fired (14 non-kept in a row). In the ac838bb build, which passes the B1 gate (decode_1_L0 device rollout at ac838bb + USMITH_AG=sb and again at d1c6730, 256 steps vs the reference: logits rel L2 median 0.0079, max 0.0987, argmax and next_tokens 242/256; decode_8_L0 at d1c6730, 1624 row-steps (about 203 of 256 steps before the 900 s compare timeout): rel L2 median 0.0081, max 0.1296, argmax and next_tokens 1551/1624); the 40-layer build serves coherent text. Before / after: joint measurement: T015-T018, T021-T025 and the SBUF gathers (ac838bb + USMITH_AG=sb, 40 layers); per-layer d1: L0 1512 -> 1210 us (T016 + T017), L2 2323 -> 1629 and L20 2783 -> 1474 us (T018).
- evidence: `campaigns/deepseek-v4.1-flash/bench/README.md`, `campaigns/deepseek-v4.1-flash/bench/coherence_tp64_pvd_sb.json`, `campaigns/deepseek-v4.1-flash/CHANGELOG.md`

## T037 [kernel] T025 kept: rope cos / sin once per step (see T025) -- **kept**
- when: 2026-12-17T03:29:30+00:00
- decode_1_Lall pool-mode median per step (nrt_time_tp, ms): 38.41 -> 25.0 (-34.9%)
- predicted: 22.8 ms vs floor 3.463 ms (6.58x the floor); basis: original prediction (T025, from 23.52 ms)
- gate: `campaigns/deepseek-v4.1-flash/gates/2026-12-17T032923+0000.json`
- lesson: Re-recorded after the stop rule fired (14 non-kept in a row). In the ac838bb build, which passes the B1 gate (decode_1_L0 device rollout at ac838bb + USMITH_AG=sb and again at d1c6730, 256 steps vs the reference: logits rel L2 median 0.0079, max 0.0987, argmax and next_tokens 242/256; decode_8_L0 at d1c6730, 1624 row-steps (about 203 of 256 steps before the 900 s compare timeout): rel L2 median 0.0081, max 0.1296, argmax and next_tokens 1551/1624); the 40-layer build serves coherent text. Before / after: joint measurement: T015-T018, T021-T025 and the SBUF gathers (ac838bb + USMITH_AG=sb, 40 layers); per-layer d1: L0 1512 -> 1210 us (T016 + T017), L2 2323 -> 1629 and L20 2783 -> 1474 us (T018).
- evidence: `campaigns/deepseek-v4.1-flash/bench/README.md`, `campaigns/deepseek-v4.1-flash/bench/coherence_tp64_pvd_sb.json`, `campaigns/deepseek-v4.1-flash/CHANGELOG.md`

## T038 [kernel] T018 not kept yet: indexer top-512 for decode rows n <= 4 (see T018) -- **inconclusive**
- when: 2026-12-17T03:29:31+00:00
- decode_1_Lall pool-mode median per step (nrt_time_tp, ms): 38.41 -> None
- lesson: In the ac838bb build, but layer 0 has no indexer (ratio 0), so the B1 L0 gate does not cover it. Per-layer d1 L2 2323 -> 1629 us and L20 2783 -> 1474 us. Needs an L2 or L20 rollout gate.
- evidence: `campaigns/deepseek-v4.1-flash/bench/README.md`, `campaigns/deepseek-v4.1-flash/bench/coherence_tp64_pvd_sb.json`, `campaigns/deepseek-v4.1-flash/CHANGELOG.md`

## T039 [kernel] T021 not kept yet: indexer top-512 for 4 < n <= 32 decode rows (see T021) -- **inconclusive**
- when: 2026-12-17T03:29:31+00:00
- decode_8_Lall pool-mode median per step (nrt_time_tp, ms): 85.7 -> 46.9 (-45.3%)
- lesson: Only on decode:8 / decode:32 indexer layers; no B8 rollout gate yet (decode_8_L0 has no indexer either). Needs a B8 L2 or L20 rollout.
- evidence: `campaigns/deepseek-v4.1-flash/bench/README.md`, `campaigns/deepseek-v4.1-flash/bench/coherence_tp64_pvd_sb.json`, `campaigns/deepseek-v4.1-flash/CHANGELOG.md`

## T040 [kernel] T019 dropped: LNC2 core split as a 2-program grid (see T019) -- **dropped**
- when: 2026-12-17T03:29:31+00:00
- decode_1_L0 nrt_time_tp pool median (us): 1210.5 -> 1249.9 (+3.3%)
- lesson: Device: g1 1210.5 vs g2 1249.9 us, no gain. Also live by accident in every LNC2 build (device num_programs returns 2); 35cba9a gates it on USMITH_CORE_SPLIT=1, off by default.
- evidence: `campaigns/deepseek-v4.1-flash/bench/README.md`, `campaigns/deepseek-v4.1-flash/bench/coherence_tp64_pvd_sb.json`, `campaigns/deepseek-v4.1-flash/CHANGELOG.md`

## T041 [kernel] T020 not kept: lin_dtype=fp8dr dense linears (see T020) -- **inconclusive**
- when: 2026-12-17T03:29:31+00:00
- decode_1_Lall pool-mode median per step (nrt_time_tp, ms): 25.0 -> None
- lesson: Not in the gated build (opt-in lin_dtype=fp8dr). The device compile failed with NCC_INLA001 before 35cba9a; not compiled or gated since.
- evidence: `campaigns/deepseek-v4.1-flash/bench/README.md`, `campaigns/deepseek-v4.1-flash/bench/coherence_tp64_pvd_sb.json`, `campaigns/deepseek-v4.1-flash/CHANGELOG.md`

## T042 [serving] T042 usmith-serve nrt host path: step input writes and the admission state reset (2.0 GB of zeros over 64 ranks) run per rank on the rank pool, unchanged inputs are skipped (staged::InputCache), USMITH_STEP_TRACE=1 per-step split -- **kept**
- when: 2026-12-17T03:50:03+00:00, commit `3e46a31`
- served wall per generated token, short prompt, after the first request (ms): 51.3 -> 28.3 (-44.8%)
- predicted: 25.75 ms vs floor 3.463 ms (7.44x the floor); basis: 320 serial nrt_tensor_write per step become 3-5 per rank thread in parallel; the 2 GB reset runs on 64 threads
- gate: `campaigns/deepseek-v4.1-flash/gates/2026-12-17T032923+0000.json`
- lesson: Before: 1641 ms for 32 tokens (51.3 ms per token, 37 steps) at ac838bb + USMITH_AG=sb. After (d1c6730 NEFFs, server at 3e46a31): 1474 ms for 52 tokens (28.3 ms per token, prompt steps included) and 837 ms for 28 after the first request; the first request after load still costs about 1 s once (1997 ms). Step trace: 3 of 5 inputs written on 64 ranks in 134-152 us, execute about 25.3 ms, read 13-16 us; /stats decode host p50 8 us (fraction 0.0003). Most of the old gap was first-request cost, not per-step host time: the 1024-token TTFT was already 24.9 ms per step before the fix, so the per-step saving is small and not isolated. Coherence unchanged (Paris / fibonacci / 42); c1 TTFT 26.26 s, interactivity 39.35 tok/s.
- evidence: `campaigns/deepseek-v4.1-flash/bench/tp64_lnc2_pvd_d1h_isl1024_osl128.jsonl`, `campaigns/deepseek-v4.1-flash/bench/README.md`, `rust/usmith-serve/src/executor/nrt.rs`

## T043 [between] T043 decode all-reduce tiles: one-row all-reduces kept whole up to 32 KB per partition (default at ac0169b), so decode:1 issues 103 collectives instead of 188 -- **inconclusive**
- when: 2026-12-17T04:39:39+00:00, commit `ac0169b`
- decode_1_Lall pool-mode median per step (nrt_time_tp, ms): 25.3 -> None
- predicted: 25.0 ms vs floor 3.463 ms (7.22x the floor); basis: removes 85 chained split all-reduces of about 22 us each at B1
- lesson: Accuracy passes: decode_1_L0 256-step rollout rel_l2 median 0.0079, max 0.0987, argmax 242/256, tok 242/256. Timing unsettled: measured under CPU load from rollout compares, median 30.0 ms min 24.46 ms vs d1c6730 median 30.0 min 25.76 in the same window; the quiet retime was not completed before the device host was stopped.

## T044 [between] T044 multi-row all-reduce tiles up to 32 KB per partition for tiles of 32 rows or fewer (opt-in USMITH_AR_ROWS_BYTES=32768 at ac0169b), so decode:8 and decode:32 issue 103 collectives instead of 188 -- **inconclusive**
- when: 2026-12-17T04:39:40+00:00, commit `ac0169b`
- decode_8_Lall / decode_32_Lall pool-mode median per step (nrt_time_tp, ms): 48.8 -> None
- predicted: 44.0 ms vs floor 4.95 ms (8.89x the floor); basis: removes 85 chained split all-reduces at B8 / B32, estimated 50-78 us each
- lesson: Accuracy passes: decode_8_L0 rollout on the 8-row stage, 2048 row-steps, rel_l2 median 0.0080, max 0.1296, argmax 1957/2048 (95.6%), tok 1957. Timing under CPU load: B8 median 52.8 ms min 49.4 (d1c6730 quiet 48.8), B32 median 117.9 min 117.1 (d1c6730 quiet 117.7), so no gain seen at B32. Needs a quiet retime before it can become the default.
