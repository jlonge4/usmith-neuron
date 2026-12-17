# STATUS: deepseek-v4.1-flash

Current state only (<= 100 lines). History: `CHANGELOG.md`; reasons: `TACTICS.md` (T001-T019).

## Phase

CPU onboarding (GOAL.md items 1-5) is done except the open points below. Device bring-up started
2026-12-16 on a trn2.48xlarge (LNC2, 64 ranks = logical cores 0-63). Branch `deepseek-v4.1-flash`.
Golden: the model repo's `inference/model.py` at 314113f8 with CPU torch kernels (human-approved).

## GOAL items

| item | state | evidence |
|---|---|---|
| 1 kernels in `nki.simulate`, collectives in `multi_rank_simulate` | done; B8 step-sim reruns open | `tests/test_nki_*.py` (216 engine tests pass), `tests/test_step_sim.py` |
| 2 NEFFs compile (1, 2, 40 layers; decode, prefill, mixed) | done | `compile/neffs_2026-12-16.jsonl` (65 of 65 builds ok) |
| 3 engine end to end on CPU: mixed steps, batched = alone, pads inert | done | `rust/usmith-serve/tests/dsv41_pyref.rs` (pyref worker), `tests/test_logit_match.py` |
| 4 2-4 layer logit match vs inference/model.py | done | `tests/test_logit_match.py` (fp32 golden ~1e-6 rel) |
| 5 device handoff checklist | done | last section |

Step sim (64 ranks, teacher forced at the quantizers and discrete picks): layer 0 B1 2.2e-2,
B8 8.2e-3 with the fp32 wire. Every node is at bf16 output rounding or exact on its own inputs.
B8 harness fixes for layers 2+3 / 14+15 are in 30e6eda (CHANGELOG). Rerun on the device host (2 TB RAM):
`pytest -q engines/deepseek_v4_1_flash/tests/test_step_sim.py -k "8"` (about 1 TB and 40 min per case).

## Open points

- GOAL 3 runs the Rust engine through the pyref executor on the 4-layer models A and B.
  - Setup: 5 requests on 3 state slots, two-chunk prefills, 6 mixed steps per run.
  - Outputs equal each request alone, and garbage in the padded rows changes nothing.
- Mixed programs keep the attention input weights replicated (a chunk-only shard is unpriced).

## Layout and formats

- T001: LNC2 TP64, experts TP. T004 and T005 dropped. T006: hc_fn in bf16.
- T007: fp32 all-reduce wire for decode only. It costs +0.19% at B1 and cuts the forced logit error from 2.2e-2 to 8.2e-3.
- T008, the first-device format: dense linears and engram in bf16, experts e4m3 with per-channel fp32 scales.

| program | fp8 floor_ideal / with nccom | T008 floor_ideal |
|---|---|---|
| decode B1 | 2.571 / 3.41 ms | 3.463 ms |
| decode B32 | 8.77 / 10.85 ms | 9.98 ms |
| prefill C2048 | 39.14 ms | 39.1 ms |

- Memory: the T008 export is 17.9 GB per rank (1004 tensors). The fp8 plan is 53.2 GiB per chip (T002).

## Device (trn2.48xlarge LNC2, 64 ranks, pool-mode nrt_time_tp medians)

- decode_1_Lall: 55.2 ms (T008) -> 43.07 (T012) -> 38.41 ms at bc2b1d5 (T013+T014). Floors B1 3.46, B32 9.98 ms.
- One layer at d1 (us): L0 1512 (T015) -> 1210 (T016+T017); L2 2323 -> 1629, L20 2783 -> 1474 (T018). L20_24 2210.
- T019 (2-program grid, split linear) L0: g1 1210.5 vs g2 1249.9 us: no gain; per-core profiles pending.
- Launch 0.21 ms; first collective +0.44 ms, each further about 22 us (B1).
- decode_1_L0 compare, 256 steps: rel L2 median 0.0079, max 0.099, argmax 240/256, no drift.
- First served bench (bc2b1d5, `bench/`): coherent, c1 18.1 tok/s per user, prefill via decode:1.

Gaps, 40-layer decode_1_Lall profile at bc2b1d5 (rank 0, pcore 0, span 37.25 ms; busy ms per engine:
Vector 19.6, Tensor 12.2, Sync 5.5, Scalar 5.0, GpSimd 4.8). Both pcores run every op in full (1-program launch).
1. indexer top-k: 7.25 ms Vector (64 one-lane max8 + match_replace8 rounds, 8 layers). T018: about 0.11 ms per call.
2. dense linears: 6.1 ms Tensor (MATMUL 4.97, LDWEIGHTS 1.15) + 1.9 ms DMA (bf16 weights). T017; fp8dr (approved, gated).
3. step-op copies: 4.2 ms Sync (2.6 semaphore waits, 1.5 DMA) + 0.9 Vector cast/memset. T016.
4. hc_mix: 3.55 Vector + 1.95 Tensor (Sinkhorn one-lane ops ~2.1 ms; blocked matmuls ~1.7 ms).
5. fp8 / fp4 qdq: 3.1 ms Vector (one-lane [1, 32] blocks). T015.
6. experts 2.2 ms Tensor; norm_router 1.5 Vector (rmsnorm one-lane) + 0.8 Tensor (router).
7. sparse_attn 0.6, hc_apply 0.5, compressor 0.4, attn_rows 0.3, engram 0.2, collectives 0.1 ms.
After T015-T018 Vector drops to about 9 ms and Tensor (about 11 ms) binds: next are fp8dr (halves the
linear passes and bytes), the LNC2 core split (if T019 shows why g2 gave nothing), hc_mix Sinkhorn op count.

## Serving path (Rust, usmith-serve over libnrt)

- `executor/slot_rows.rs` builds the state-slot step inputs: a state slot per row, `nvalid`, engram
  ids, and the `_chunk` / `_dec` row sets of mixed steps. The nrt executor uses it when the manifest
  has `slot_rows`.
- `engram.rs` is the n-gram hasher. Its tables come from `engram_tables.py`, and it matches the golden
  on the real tokenizer tables.
- `serve_manifest.py` turns the export plus the NEFFs into `serve_manifest.json`.
- Start: `usmith-serve --executor nrt --manifest EXP/serve_manifest.json` (127.0.0.1).
- Gaps: no DeepSeek chat template (bench uses raw prompts); the engine runs one mixed program (mixed:32).

## Next

1. decode_1/8/32_Lall at 88db6cf (T015-T018) timed and served; record T015-T018 outcomes with gates.
2. T019: per-core instruction counts of g1 / g2 L0 profiles decide the core split; else fp8dr (G0 on CPU first).

## Questions for the human

- None open.

## Device handoff checklist

- [x] Export on the device host: `python -m engines.deepseek_v4_1_flash.export --ckpt CKPT --out EXP --workers 16`.
- [x] NEFF tar 1 relayed and sha256-checked (decode, prefill_1024_L0, mixed_8x1024_L0).
- [ ] NEFF tar 2: prefill 1024/2048 and mixed 8x1024/32x1024, 40 layers (from `build/dev/`).
- [ ] Rollouts: `device_check stage` (`--engram-tables` for layer 1), `nrt_rollout_tp` with
      `NEURON_RT_VISIBLE_CORES=0-63 NEURON_LOGICAL_NC_CONFIG=2`, `device_check compare`, for
      L0, L0_1, L2_3, L20_24. Accept: argmax agreement and logits rel L2 at the step-sim level.
- [ ] `nrt_time_tp` medians: L0, L0_1, Lall at B1; Lall at B8 and B32 (`device_check time`).
- [ ] Measure HBM and TE roofs and 64-rank collectives inside a step NEFF; replace the spec roofs.
- [ ] Profile decode_1_L0_1 (done, `profile/`) and the 40-layer B1 NEFF; attribute against entitle.
- [ ] `serve_manifest.py`, then `usmith-serve --executor nrt`, then `usmith bench` against vllm/sglang baselines.
- [ ] fp8 dense linears (block dequant in kernel); prefill fp32 wire only if the prefill logit gate fails.
