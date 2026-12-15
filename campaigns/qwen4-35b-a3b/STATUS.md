# STATUS: qwen4-35b-a3b

## Phase

CPU phase done (GOAL items 1 and 2). Device phase not started: the device box failed
on 2026-12-15 (likely out of host memory during the 40-layer export plus an 8-rank
simulate running at the same time) and its local disk is gone. Paused until the human
starts a new box.

## Done

- Scaffold, references inspected (REFERENCES.md), entitlement + HC/PLE sharding (T001).
- Programs match transformers Qwen4Moe (2-4 layers, decode/prefill/two-chunk/mixed;
  2048-token QSA = dense). NKI kernels for HC mixer/inject, PLE, sigmoid DeltaNet gate
  in `nki.simulate` (T002). Gates at 0fec39d: unit 147, qwen36-golden PASS, qwen4-golden 37.
- Host PLE (Rust): hash, mapped 41 GB table, `ple_rows` step input; real-table check
  passed (30 rows and ids vs safetensors/HF; 8-row gather 66 us; prefault 289 s).
- 7804408: TP8 step kernels, step-layout export, 8-rank simulate test (not yet run).

## Resume here (new box)

1. Rebuild env; download only the Qwen4 checkpoint.
2. Export alone, a few layers at a time; one memory-heavy job at a time (`free -g`).
3. 1-layer `multi_rank_simulate` test (engines/qwen4_35b_a3b/tests/test_step.py), then
   1-layer device vs NumPy, 2 layers, 40-layer programs, measured all_gather latency at
   LNC1, real-weight logits gate, serve, bench (GOAL items 3 and 4).
4. Prefill: gather `ple_rows` on several threads or overlap with the previous step
   (single-thread gather is ~8 ms per 1024-token chunk).

## Questions for the human

(none)
