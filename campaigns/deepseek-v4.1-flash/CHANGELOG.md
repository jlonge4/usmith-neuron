# CHANGELOG: deepseek-v4.1-flash

## 2026-12-16 (late)

- ac0169b (branch `dsv41-ar-row1`): T043 one-row all-reduces whole (default) and T044 tiles of <= 32
  rows at 32 KB (`USMITH_AR_ROWS_BYTES=32768`). Gates pass: decode_1_L0 256 steps rel_l2 median 0.0079,
  argmax 242/256; decode_8_L0 2048 row-steps rel_l2 median 0.0080, argmax 1957/2048. Timings under CPU
  load only (B1 median 30.0 / min 24.5 ms; B8 52.8 / 49.4; B32 117.9 / 117.1); quiet retime not done.
- d1c6730 prefill_1024_Lall compiles but fails at first execute: `generation ID overflow` in the
  collective LOAD barrier on every rank, then `dlr_build_and_load_cc_resources` fails. Device fact and
  runtime notes in `methodology/hw/trn2.md` (a156e45). Device host stopped.

## 2026-12-16

- First served run on device (usmith-serve, TP64 LNC2, tar 1 decode NEFFs, prefill via decode:1):
  coherent greedy output; c1 18.1 tok/s per user, TTFT 56.7 s at 1024 in. Parallel rank load:
  1215 GB resident in 81 s. The a759614 prefill:1024 NEFF fails on device (sb2sb all_gather).
  Files: `bench/`.

- Human edits to GOAL.md and campaign.yaml for the full trn2.48xlarge core count (128 physical
  cores; candidates LNC2 TP64 and LNC1 TP128), committed alone (319f23b).
- Golden change, human-approved on 2026-12-16: "just make deepseekv4.1 match torch". transformers
  has no DeepSeek-V4.1 model, so the golden is the model repo's inference/model.py at 314113f8
  with CPU torch versions of its tilelang kernels. GOAL.md item 4 wording committed alone (4251430).
- Project-init reference gate closed; findings in REFERENCES.md.
- Factory: layout.weight_dtype, hybrid epN MoE layout, fp4/e8m0/int64 dtypes (d81975d); collective
  latency keyed by group size (ea62a20); measured LNC2 small-message latency at 8-64 ranks.
- Engine graph (CPU): config, numpy reference math, registered kernels with costs, decode /
  prefill / mixed programs with shard, attention-DP and hc_fn dtype options.
- Step 0: T001 layout LNC2 TP64 experts TP; T002 fp8 experts; T003 engram tables row-sharded in
  HBM; T004 decode sharding of replicated weights dropped; T005 attention DP8 dropped; T006 hc_fn
  bf16 (pending the logit match). campaign.yaml: moe_layout ep -> tp (pre-approved edit);
  hardware and tp unchanged (already the winner).
- roofs.json: trn2-lnc2 link 329 GB/s from nccom-test at 64 ranks.
- Kernels: every engine kernel in `nki.simulate` at TP64 per-rank shapes (attention rows, sparse
  attention, compressor, indexer, engram, experts decode and prefill, hc mix/pre/post, norms,
  router, quantizers), and the prefill chunk kernels (index select mask, ring write, compress,
  index score, sparse attention) in 128-row tiles. Step sim: 64-rank `multi_rank_simulate`
  against a lockstep NumPy executor, teacher forced at the quantizers (d45936b).
- T007: fp32 all-reduce wire, decode only. T008: first-device weight format (bf16 dense linears
  and engram, e4m3 experts with per-channel scales), priced with entitle.
- Compiles: 1, 2 and 40-layer NEFFs of decode 1/8/32, prefill 1024/2048 and mixed 8x1024 and
  32x1024 (CPU options and device options); `compile/neffs_2026-12-16.jsonl`.
- Device prep (b72eab6): `export.py` (HF fp8/fp4 checkpoint to per-rank TP64 files),
  `device_check.py` (stage, golden compare, timing), `nrt_rollout_tp` (256-step rollout).
- Serving (54edcc8): Rust `engram.rs` hasher and `executor/slot_rows.rs` state-slot inputs,
  `engram_tables.py`, `serve_manifest.py`; engine-driven test with slot reuse.
- Device, first run: export done on the device host (17.9 GB per rank); decode_1_L0 rollout
  median 5.88 ms per step; no logits dumped (NEFF outputs are `output_<i>`), fixed with
  `outputs.json` (30e6eda). LNC2 needs `NEURON_RT_VISIBLE_CORES=0-63` for 64 ranks.
- Step-sim harness: top-k positions compared as a set; open compression group entries left out
  of the final-state check (30e6eda).

## 2026-12-16 (evening): head gather, segmented step, launch probes, experts h-major

- T009: logits all-gather as one HBM collective (2b334c4, 6624203: source and destination private HBM for
  the LNC2 simulator). `compare` logs the argmax gap per step.
- T010 (dropped): `segments.py` cuts the step into layer segments, one NEFF per distinct segment (9 calls,
  6 NEFFs). Segment chains are bit-equal to the whole program on CpuExecutor. A head-only segment at 64
  ranks takes min 5.5 ms per launch, so 9 calls would add about 45 ms per step.
- nrt_time_tp launch probes (042fcc7): spawn / pool / nrta modes, per-rank trace, independent 1-rank loads.
- T011: experts decode h-major down projection, s2 after the matmul (bf5609e), simulate at B 1 / 8 / 32.
- decode_1_L0 compare: rel L2 median 0.0079, max 0.099, argmax 240/256, no drift.
- T013 (423acec): greedy sample sharded by rank (argmax on the 2020-column shard, all_gather of the
  64 (max, index) pairs, first best rank). Simulated at B 1 / 8 / 32 against np.argmax; predicted 1.75 ms
  for decode_1_L0 (pool, from 2.01 ms).
- logit match: rows an fp8 midpoint tie can explain are excluded and logged (85a63d3); case A was one tie.
- T012 measured: decode_1_Lall pool 55.2 to 43.07 ms. T014 (36d8c69): hc_mix blocked matmul and vector Sinkhorn.

## 2026-12-16 late (STATUS device section replaced by the 40-layer re-rank)

### Device (previous STATUS text) (trn2.48xlarge, 2026-12-16, T008 opts, nrt_time_tp medians)

- decode_1_L0 5.86 ms, L0_1 7.09 ms, Lall 58.7 ms; Lall 89.1 ms at B8 and 173.7 ms at B32 (16.9x, 17.4x entitled).
- Per layer 1.35 / 2.1 / 4.2 ms at B1 / 8 / 32: about 92 us more per decode row per layer.
- Those timings spawn a thread per rank per run (nrt_time_tp spawn mode): about 3.4 ms per step of host
  cost. Pool mode (persistent rank threads, as the server): a 64-rank launch is 0.21 ms, the first
  collective in a NEFF adds about 0.44 ms, each further one about 22 us (n=1) or 78 us (all_reduce n=32).
  Pool medians: decode_1_L0 2.21 ms old, 2.01 ms at cb7d7f2; decode_1_Lall 55.2 ms, decode_8_Lall 85.7 ms old.
- decode_1_L0 compare, 256 steps: rel L2 median 0.0079, max 0.099, argmax 240/256, no drift.

Gaps, decode_1_L0_1 profile (`profile/`, `profile_map.py`): device 2.93 ms vs 230.9 us entitled (12.7x).
1. hc_pre / hc_post on one vector lane: 1162 us busy (T012 D-major: decode_1_Lall 55.2 -> 43.07 ms, pool).
2. hc_mix: 1312 us busy (one-lane Sinkhorn, 320 one-column matmuls). T014 (36d8c69): about 50 us per call.
3. Argmax over the gathered 129280 logits on one lane: 307 us per step (T013: sharded, about 35 us).
4. Attention linears: about 255 us busy per layer against a 45 us region floor; fp8 quant 135 us.
5. Collectives about 0.3 ms per 2 layers; experts 0.2 ms.

## 2026-12-16 night: rollout failure bisected, SBUF collectives, served build, host overhead

### Device (previous STATUS text)

- decode_1_Lall: 55.2 ms (T008) -> 43.07 (T012) -> 38.41 ms at bc2b1d5 (T013+T014). Floors B1 3.46, B32 9.98 ms.
- One layer at d1 (us): L0 1512 (T015) -> 1210 (T016+T017); L2 2323 -> 1629, L20 2783 -> 1474 (T018). L20_24 2210.
- T019 (2-program grid, split linear) L0: g1 1210.5 vs g2 1249.9 us: no gain.
- Gaps from the bc2b1d5 40-layer profile (rank 0, span 37.25 ms): indexer top-k 7.25 ms Vector (T018),
  dense linears 6.1 ms Tensor + 1.9 ms DMA (T017, fp8dr), step-op copies 4.2 ms Sync (T016, T023),
  hc_mix 5.5 ms (T014, T022), fp8 / fp4 qdq 3.1 ms Vector (T015).

### What happened

- Every decode rollout after a759614 failed (rel L2 1.0). Bisect on decode_1_L0: a759614 good; cb7d7f2,
  6782faa, e600c8c, 441a8cf, ac838bb bad. The commits in between that change the program: 2b334c4 (HBM
  logits all_gather), 6624203 (private-HBM gather source and destination), bf5609e (experts h-major).
- T019's core split was live in every LNC2 build: the device tracer's `nl.num_programs(0)` returns 2 even
  without a grid. 35cba9a gates it on `USMITH_CORE_SPLIT=1`. Not the rollout cause (441a8cf also failed).
- ac838bb: explicit `accumulate=False` on matmuls into PSUM slices (experts h-major down projection, and
  three more); `usmith lint` rule mm-implicit-accumulate. Not the rollout cause either.
- `USMITH_EXPOSE=all` (215d37a) at step 63: every layer-0 intermediate matched (experts rel L2 0.039), but
  rank 0's logits were all zero and its token 0. A/B at ac838bb: `USMITH_AG=sb` passes (64 steps, rel L2
  0.0088, argmax 59/64), `USMITH_EXPERTS=v1` alone fails. Cause: the HBM all_gather inside a step NEFF.
- 788a083: prefill op 362 (l20.i_ar, SBUF [128, 8192] fp32 all-reduce) failed to post; `usmith cclint`
  lists every collective of a program and flags forms that do not post.
- d1c6730: SBUF forms by default for every all_gather and all_reduce (all-reduce tiles <= 128 rows and
  <= 16 KB per partition: l20.i_ar becomes 16 x [128, 4096]); cclint `--sb-max-bytes`, `--flag-hbm`.
- Gate at ac838bb + `USMITH_AG=sb`: decode_1_L0, 256 steps, rel L2 median 0.0079, max 0.0987, argmax and
  next_tokens 242/256.
- 40-layer pool medians at ac838bb + `USMITH_AG=sb`: decode:1 25.0 ms, decode:8 46.9 ms, decode:32 111.0 ms.
- Served (prefill via decode:1): c1 TTFT 25.5 s, interactivity p50 41.3 tok/s; c8 TTFT p50 117 s (prefill
  queue). Coherent: Paris / fibonacci / 42 (`bench/`).
- 3e46a31: usmith-serve writes step inputs and zeroes the admitted slot's state (54 tensors, 31.5 MB per
  rank, 2.0 GB over 64 ranks) per rank in parallel on the rank pool, and skips unchanged inputs
  (`USMITH_INPUT_CACHE=0` writes all); `USMITH_STEP_TRACE=1` prints the per-step split. Not measured yet.
- B8 floor computed: decode:8 floor_ideal 4.95 ms (`entitle/trn2-lnc2_tp64_tp_dev_t008_decode8.txt`).
- Quiet retime (nrt_time_tp pool, 50 runs): d1c6730 B8 48.82 ms (min 48.47), B32 117.74 ms (min 116.82);
  ac838bb + USMITH_AG=sb B8 45.86 ms, B32 112.22 ms. The d1c6730 B1 run under load (28.7 ms) is not valid;
  served at 3e46a31 the decode:1 execute is 25.2-25.3 ms per step (/stats exec p50 25.5 ms). Cause of the B8 /
  B32 gap: 85 extra split all-reduces under the 16 KB tile cap (188 vs 103 collectives per step).
- d1c6730 gates: decode_1_L0 256 steps rel L2 0.0079, 242/256; decode_8_L0 1624 row-steps rel L2 0.0081, max
  0.1296, 1551/1624 (the first rollout through the multi-row SBUF all-reduce tiles).
- 3e46a31 measured (T042 kept): per step 3 of 5 inputs written in 134-152 us, read 13-16 us, /stats host p50
  8 us. The first request after load costs about 1 s once; c1 TTFT 26.26 s, interactivity 39.35 tok/s.
