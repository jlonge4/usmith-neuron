# STATUS: deepseek-v4.1-flash

Current state only (<= 100 lines). History: `CHANGELOG.md`; reasons: `TACTICS.md` (T001-T006).

## Phase

CPU onboarding (GOAL.md items 1-5) for deepseek-ai/DeepSeek-V4.1-Flash on trn2.48xlarge.
Branch `deepseek-v4.1-flash`. Step 0 (layout, weight format, engram placement) is done.
Project-init reference gate: done (`init_refs.json`, findings in `REFERENCES.md`).

**Host (CPU box):** x86_64, 384 vCPU, about 2.9 TiB RAM, no Neuron device. Venv `~/usmith/venv`:
neuronx-cc 2.29, nki 0.8.0, torch 2.16 (CPU), transformers 5.6.0. Checkout `~/usmith/repo`.

## Golden (human-approved 2026-12-16)

transformers has no DeepSeek-V4.1 model (5.6.0 through main ship `deepseek_v4`, a different
architecture). The human approved the change on 2026-12-16 in these words:
"just make deepseekv4.1 match torch". The golden is the model repo's `inference/model.py` at
revision 314113f8, with the tilelang kernels replaced by CPU torch functions written from their
source. GOAL.md item 4 carries the new wording (commit 4251430).

## Layout decision (T001, pre-approved campaign.yaml edit applied 2026-12-16)

`hardware: trn2-lnc2`, `layout.tp: 64`, `layout.moe_layout: tp` (was `ep`, provisional).
Ranking (floor_ideal ms / with collectives at measured nccom time for their message size):

| candidate | decode B=1 | decode B=32 | prefill C=2048 |
|---|---|---|---|
| LNC2 TP64, experts TP (winner) | 2.576 / 3.41 | 8.94 / 10.85 | 39.14 (30.03 with wq_a+wo_b shard) |
| LNC2 TP64, experts EP | 4.37 / 5.20 | 8.94 / 10.85 | 39.14 |
| LNC1 TP128, experts TP | 2.81 / 4.62 (proxy) | 9.16 / 12.15 | 52.3 / 77.8 |
| LNC1 TP128, experts EP | 6.41 / 8.22 | 11.05 / 14.04 | 52.3 |

LNC1 has no measured collective at 64 or 128 ranks: its floors price collectives at the spec
link only. Full table: `entitle/t001_sweep.txt`.

Per-program options (`USMITH_DSV41_OPTS`): decode keeps the attention input weights replicated
(T004: sharding them adds 40-340 collectives at 64 ranks and loses). Prefill column-shards
wq_a and wo_b over the replicated weights (no extra HBM). Mixed stays replicated for now: the
current graph applies the shard to the decode rows too and loses 1.2 ms. Attention DP8 dropped (T005).
hc_fn in bf16 (T006), pending the logit match.

## Weight format (T002) and memory

Experts fp8 (trn2 e4m3, per output channel), requantized from the checkpoint's FP4 at load.
Per chip of 96 GiB at the winner: fp8 53.2 GiB (experts 31.6, engram 11.4, other 9.0, state 1.2)
plus about 2 GiB of activations if buffers are reused per layer. bf16 is 84.8 GiB before
activations (no headroom). FP4-in-HBM is 38.4 GiB, but its vector-engine dequant is unpriced.
`layout.weight_dtype: fp8` already matches T002; its comment still says "provisional" (not a
pre-approved field, so left alone).

Engram (T003): tables in HBM, rows sharded over all 64 ranks; hashing on the host.

## Factory changes on this branch (tests pass: 182 passed, 9 skipped)

`layout.weight_dtype`; hybrid `epN` MoE layout; fp4 / e8m0 / int64 dtypes; collective latency
keyed by group size (`op@world`); measured LNC2 small-message latency at 8-64 ranks; a campaign
roofs.json plain op key replaces the built-in per-group table.

## Roofs

`roofs.json`: trn2-lnc2 link 329 GB/s (nccom-test all_reduce, 64 ranks, 1 GiB). Taken from the
parallelism-planner reference data, not yet measured on this campaign's host. TE and HBM roofs are
spec values.

## In progress

- GOAL item 4 (golden + 2-4 layer logit match): subagent, branch `dsv41-golden` (local), box
  directory `~/usmith/wt-golden`.
- GOAL item 2 (NKI kernels in nki.simulate at LNC2 TP64 shapes): subagent, branch `dsv41-nki`
  (local), box directory `~/usmith/wt-nki`. Order: RMSNorm, hc_mix (bf16), router, experts TP.
- Box: unit gate (`pytest -q tests`) running in `~/usmith/repo`.

## Next

1. Merge the two subagent branches after fresh review. Make hc_dtype=bf16 and the prefill
   wq_a+wo_b shard the engine defaults once the logit match accepts them.
2. Price a chunk-only shard for the mixed programs.
3. Remaining kernels (attention, compressor, indexer, engram, hc_post) in simulate; then
   multi_rank_simulate for collectives; neuronx-cc compiles (1, 2, 40 layers).
4. pyref end-to-end (GOAL item 5), then the device handoff checklist.

## Questions for the human

- None open.

## Device handoff checklist

- [ ] Measure HBM and TE roofs on trn2.48xlarge (LNC2, all cores loaded); replace spec roofs.
- [ ] Measure all_reduce / all_gather at 64 ranks inside a step NEFF (in-kernel vs nccom-test).
- [ ] Confirm LNC2 TP64 experts TP floors against a 1-2 layer device profile.
- [ ] Export: fp8 per-channel requantization of the FP4 experts; contiguous per-rank expert slices.
- [ ] Engram row ids from the host hasher (needs the tokenizer's compressed token map).
- [ ] 40-layer NEFFs for decode 1/8/32, prefill 1024/2048, mixed 8+1024 and 32+1024.
