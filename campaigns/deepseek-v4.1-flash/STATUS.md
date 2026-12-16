# STATUS: deepseek-v4.1-flash

Current state only (<= 100 lines). History: `CHANGELOG.md`; reasons: `TACTICS.md` (T001-T008).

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
The B8 runs of layers 2+3 and 14+15 failed two harness checks, both fixed in 30e6eda:
- top-k positions were compared in order (the kernel emits score order, the reference ascending);
- ckv entries of open compression groups were compared (the kernel writes them, nothing reads them).
The reruns were stopped when the CPU box was retired. Next, on the device host (2 TB RAM):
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

- Next weight direction after the first device numbers: fp8 dense linears with in-kernel 32x32 block dequant.
- Memory: the T008 export is 17.9 GB per rank (1004 tensors). The fp8 plan is 53.2 GiB per chip (T002).

## Device (trn2.48xlarge, 2026-12-16, T008 opts, nrt_time_tp medians)

- decode_1_L0 5.86 ms, L0_1 7.09 ms, Lall 58.7 ms; Lall 89.1 ms at B8 and 173.7 ms at B32 (16.9x, 17.4x entitled).
- Per layer 1.35 / 2.1 / 4.2 ms at B1 / 8 / 32: about 92 us more per decode row per layer.
- Those timings spawn a thread per rank per run (nrt_time_tp spawn mode): about 3.4 ms per step of host
  cost. Pool mode (persistent rank threads, as the server): a 64-rank launch is 0.21 ms, the first
  collective in a NEFF adds about 0.44 ms, each further one about 22 us (n=1) or 78 us (all_reduce n=32).
- decode_1_L0 compare, 256 steps: rel L2 median 0.0079, max 0.099, argmax 240/256, no drift (gap now logged).

Gaps, decode_1_L0_1 profile (`profile/`, `profile_map.py`): device 2.93 ms vs 230.9 us entitled (12.7x).
1. hc_pre / hc_post on one vector lane: 1162 us busy, about 0.5 ms per layer (T012: D on partitions).
2. hc_mix: 1312 us busy (Sinkhorn on one lane, 320 matmuls of 24 columns, a 17 us activation per call).
3. Argmax over the gathered 129280 logits on one lane: 307 us per step.
4. Attention linears: about 255 us busy per layer against a 45 us region floor; fp8 quant 135 us.
5. Collectives about 0.3 ms per 2 layers; experts 0.2 ms.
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

1. Launch-cost probes A-D on the device host; then the fix they point to.
2. Time T009 (gather, 6624203) and T011 (experts, bf5609e) on decode_1_L0 and decode_32_Lall.
3. Serve bring-up: serve_manifest, start usmith-serve, `usmith bench` against it.
4. Profile decode_1_L0_1 (`NEURON_RT_INSPECT_*`), attribute per layer (`usmith attribute`).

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
- [ ] Profile decode_1_L0_1 and the 40-layer B1 NEFF; attribute against entitle.
- [ ] `serve_manifest.py`, then `usmith-serve --executor nrt`, then `usmith bench` against vllm/sglang baselines.
- [ ] fp8 dense linears (block dequant in kernel); prefill fp32 wire only if the prefill logit gate fails.
