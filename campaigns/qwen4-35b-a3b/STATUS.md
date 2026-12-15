# STATUS: qwen4-35b-a3b

## Phase

Step 0 (scaffold) done 2026-12-15: GOAL and campaign.yaml approved by the human.
Next: CPU phase (goal items 1 and 2) on the device box's CPU (nkilib + simulator there).

## Plan

1. Model module `usmith/models/qwen4_moe.py` and reference ops for the new nodes
   (hyper-connection mixer/inject, PLE, sigmoid-gated DeltaNet output norm).
2. Goldens against transformers `models/qwen4_moe` (2-4 layers, random weights).
3. NKI kernels for the new nodes, reusing `engines/qwen3_6_35b_a3b/kernels` for
   DeltaNet, attention and MoE.
4. Host-side PLE n-gram table (41 GB) in the Rust engine; per-step row gather.
5. Device: 40-layer programs, logits gate, serve, bench.

## Questions for the human

(none)
