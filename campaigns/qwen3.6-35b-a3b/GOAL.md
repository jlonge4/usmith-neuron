# GOAL: Qwen3.6-35B-A3B CPU onboarding (NKI simulator + CPU compile)

Campaign `campaigns/qwen3.6-35b-a3b/`, target trn2.3xlarge, TP8 at LNC1, BF16,
text only. This CPU phase is done when:

1. Every kernel the engine uses matches its CPU golden in `nki.simulate` at real
   TP8 per-rank shapes (1 and 2 layers), and the collectives match in
   `multi_rank_simulate`.
2. Every NEFF compiles with `neuronx-cc` on CPU: the 1-layer and 2-layer builds
   of each program, and the full 40-layer decode, prefill and mixed step
   programs.
3. The served engine runs end to end on CPU through the `pyref` executor: mixed
   steps (decode rows + one prefill chunk) with DeltaNet state carried per
   sequence, batched output equal to each request alone, and padded chunk rows
   inert.
4. The logits of a 2-4 layer model with random weights match transformers'
   `Qwen3_5Moe` text model.
5. A device handoff checklist exists (last section).

Device runs, real-weight export, vision, MTP, FP8, and tuning for speed are out
of scope. Performance decisions wait for the device; CPU work only predicts
them.

Machine-readable details: `campaign.yaml`. This file is the definition of
success for the whole campaign. Agents do not change it. Propose changes under
"Questions for the human" in `STATUS.md`.

## Model (from `config.json`, text_config)

* 40 layers: 30 Gated DeltaNet (linear attention) + 10 gated full attention
  (every 4th layer). Hidden 2048, vocab 248,320.
* **Gated DeltaNet:** 16 key heads, 32 value heads, head dims 128/128, causal
  conv kernel 4.
* **Full attention:** 16 query heads, 2 KV heads, head_dim 256, partial rotary
  0.25 (text-only positions), output gate.
* **MoE:** 256 experts, top-8, expert intermediate 512, plus a shared expert of
  512.
* Ignore the vision tower and the MTP layer.
* BF16 is about 70 GB, so it fits the chip's 96 GB at TP8 (about 8.7 GB of
  weights per rank).

**Per rank at TP8:**

* DeltaNet: 2 key heads, 4 value heads (each key head serves 2 value heads).
* Full attention: 2 query heads per rank; the 2 KV heads are replicated, 4
  ranks each.
* MoE: **open question.** TP leaves each expert only 64 intermediate columns
  per rank; EP8 gives 32 whole experts per rank but needs an all-to-all. Decide
  with `usmith entitle` before writing kernels, and log both options in
  TACTICS. The decision and both floors are recorded in TACTICS T001.
