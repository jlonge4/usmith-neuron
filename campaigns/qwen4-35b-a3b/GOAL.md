# GOAL: Qwen4-35B-A3B on usmith (trn2.3xlarge, TP8, LNC1, BF16, text only)

Campaign `campaigns/qwen4-35b-a3b/`. Reuse the Qwen3.6-35B-A3B engine wherever the
layers match. Done when:

1. Every new kernel (hyper-connection mixer and inject, PLE layer, DeltaNet with
   the sigmoid output gate) matches its CPU golden in `nki.simulate` at real TP8
   per-rank shapes (1 and 2 layers), with 256-step rollouts for stateful kernels.
2. The logits of a 2-4 layer model with random weights match transformers'
   `Qwen4Moe` text model (decode, prefill and mixed steps).
3. The full 40-layer decode:1, decode:8, prefill:1024 and mixed:8 programs
   compile and run on device, and a 512-token teacher-forced logits gate against
   the HF model with real weights passes.
4. The served engine passes the coherence checks (sequential equals batched
   where numerics allow; no failed steps) and is benchmarked with the
   vllm-neuron 0.32 `vllm bench serve` client at ISL 1024 / OSL 512, c=1/4/8.

## Model (config.json text_config, transformers `models/qwen4_moe`)

Same as Qwen3.6-35B-A3B: 40 layers (30 Gated DeltaNet, 10 gated full attention),
hidden 2048, vocab 248,320, MoE 256 experts top-8 (intermediate 512) plus a gated
shared expert, attention 16 q / 2 kv heads of 256, partial rotary 0.25.

New:

- **Hyper-connections:** the residual is 4 streams (4 x 2048). Before every
  attention/DeltaNet and every MoE sublayer, a grouped RMSNorm and a low-rank mixer
  (8192 -> 256 -> 8192, silu then sigmoid) give the sublayer input as a weighted
  mean of the streams; the output is added back to each stream with weights
  `2 * sigmoid(8192 -> 4)`. A final mixer (no inject) feeds the LM head. There is
  no separate input/post-attention layernorm.
- **PLE (layer 2 only):** hashed 2-gram and 3-gram token ids (8 heads each, prime
  table sizes near 1e7) index a ~41 GB bf16 embedding table. Its output is gated
  per stream and passed through a dilated depthwise conv (kernel 4, dilation 3,
  state 9 tokens) before it is added to the residual. Per-sequence state: the last
  2 token ids and the conv state.
- **QSA indexer** on full-attention layers: top-k over mean-pooled 4-token key
  blocks with a 2048-token budget. Up to 2048 tokens of context every complete
  block is selected, so attention equals dense attention; this campaign caps
  context at 2048 and keeps the indexer out of scope.
- **DeltaNet output gate** uses sigmoid instead of silu.
- Ignore vision and MTP.

## Memory

The checkpoint is 113.6 GB in bf16; the chip has 96 GB. Keep the PLE n-gram table
in host memory: the host computes the hashed ids, gathers 16 rows of 128 per
token (4 KB), and passes them to the step as an input. The rest (~72 GB) is
sharded across the 8 ranks as for Qwen3.6.

## Out of scope

Context above 2048 (QSA), MTP / speculative decoding, FP8, vision.
