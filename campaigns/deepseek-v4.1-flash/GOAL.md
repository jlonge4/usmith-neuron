# GOAL: DeepSeek-V4.1-Flash CPU onboarding (NKI simulator + CPU compile)

Campaign `campaigns/deepseek-v4.1-flash/`. The target is a trn2.48xlarge: 16 chips, 128
physical cores, 1.5 TB HBM. The work is text only. This CPU phase is done when:

1. Every kernel the engine uses matches its CPU golden in `nki.simulate` at real per-rank
   shapes (1 and 2 layers of each layer type). The collectives match in
   `multi_rank_simulate`.
2. Every NEFF compiles with `neuronx-cc` on CPU: the 1-layer and 2-layer builds of each
   program, and the full 40-layer decode, prefill and mixed step programs.
3. The served engine runs end to end on CPU through the `pyref` executor. It runs mixed steps
   (decode rows plus one prefill chunk), carrying the per-sequence state of every attention
   kind: sliding window, compressed KV, indexer and candidate blocks. Batched output equals
   each request run alone, and padded chunk rows are inert.
4. The logits of a 2-4 layer model with random weights match the model repo's reference forward
   (`inference/model.py` at revision 314113f8, its tilelang kernels replaced by CPU torch equivalents). The layer selection covers every layer kind:
   - compress ratios 0, 1 and 2;
   - a KV-source layer and a layer that reuses its KV;
   - an indexer-source layer;
   - an engram layer.
5. A device handoff checklist exists (last section of `STATUS.md`).

**Out of scope:** device runs, the vision tower, the MTP / dspark draft layers, and tuning for
speed. Performance decisions wait for the device; CPU work only predicts them.

Machine-readable details are in `campaign.yaml`. This file is the definition of success for the
whole campaign, and agents do not change it. Propose changes under "Questions for the human" in
`STATUS.md`.

## Layout decision (human direction: "LNC = whatever is most performant")

Step 0 picks the layout from the entitlement floors (`usmith entitle`, `--hardware` and `--tp`
overrides) before any kernel is written. It records both floors and the choice in TACTICS T001.
The candidates are:

- LNC2 at TP64;
- LNC1 at TP128;
- TP or EP for the routed experts, crossed with each of the two above.

Rank the candidates by the decode floor at B=1 and B=32, then by the prefill C=2048 floor. Once
T001 is logged, the agent may set `hardware`, `layout.tp` and `layout.moe_layout` in
`campaign.yaml` to the winner. Record the change in `STATUS.md`. This is the only
`campaign.yaml` edit this goal pre-approves.

## Weight format

The checkpoint is about 763B parameters. Experts are FP4 (32x32 blocks, ue8m0 scales), and the
rest is FP8 with dynamic activations. trn2 has no FP4 matmul.

Step 0 also picks how weights are held on device and logs it in TACTICS T002. The options are:

- dequantize to FP8 at load;
- dequantize to BF16 where it fits;
- keep FP4 in HBM and dequantize inside the kernel.

Show that weights, KV and activations fit in 96 GB per chip at the chosen layout, with headroom.
The CPU phase uses random weights in the chosen device dtypes.

## Model (from `config.json`, text_config)

* 40 layers, hidden 5120, vocab 129,280, RMSNorm eps 1e-20, YaRN RoPE (factor 16, original
  64K).
* **Attention:** 64 query heads, 1 KV head, head_dim 512 (qk rope dim 64), q LoRA rank 1280,
  o LoRA rank 1024 with 8 output groups.
  - Per-layer `compress_ratios` (0 / 1 / 2) and a compressed-KV RoPE theta.
  - Sliding window 128.
  - KV shared from source layers [2, 8, 14, 20].
  - A sparse indexer (32 heads, dim 128, top-512) sourced from layers
    [2, 8, 14, 20, 24, 28, 32, 36].
  - Candidate block selection from layer 20 (block 8, top 2048 blocks).
* **MoE:** 384 routed experts, top-6, sqrtsoftplus scoring, noaux_tc, normalized top-k, scaling
  1.5. Expert intermediate 2304, plus 1 shared expert. SwiGLU with clamp limit 10.
* **Hyper-connections:** hc_mult 4, Sinkhorn with 20 iterations.
* **Engram n-gram embeddings** on layers [1, 14]:
  - n-gram up to 4;
  - 8 heads of dim 256;
  - about 384M table rows per layer.

  Step 0 decides where the tables live (HBM, sharded) and how the lookup runs, and logs it in
  TACTICS.
* Ignore the vision tower and the MTP / dspark layers (3 next-n layers, targets 37-39).

**Read the transformers modeling code (v5.6.0) for every feature above before writing a
kernel.** Where this list and the code disagree, the code wins. Log the difference in `NOTES.md`.

## Hosts

CPU work runs on a large x86 host: 384 vCPU, about 3 TB RAM, no Neuron device. Run multi-rank
simulator tests there, not on the laptop.
