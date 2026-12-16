# CHANGELOG: deepseek-v4.1-flash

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
