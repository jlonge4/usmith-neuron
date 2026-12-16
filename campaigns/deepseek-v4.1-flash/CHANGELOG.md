# CHANGELOG: deepseek-v4.1-flash

## 2026-12-16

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
