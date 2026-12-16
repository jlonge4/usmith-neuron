# REFERENCES: project-init inspection (deepseek-v4.1-flash)

Each entry in `campaign.yaml: references`, what was read and what the engine takes from it.
Inspected 2026-12-16 on the CPU host (clones at the commits named below).

## transformers:models/deepseek_v41

* No transformers release has `models/deepseek_v41`. 5.6.0 (the config's `transformers_version`)
  has deepseek_v2/v3 only. 5.10.4, 5.20.0 and 5.27.1 have `models/deepseek_v4`, and main
  (222a87e) has deepseek_v4 and deepseek_v32. No version has deepseek_v41. `deepseek_v4` is the
  V4 architecture: compress ratios 0/4/128, hash MoE. It has no engram, no KV-source sharing and no
  candidate blocks, so it cannot be the V4.1 golden.
* The model repo (`deepseek-ai/DeepSeek-V4.1-Flash`, revision 314113f8a7dadb388215396ba5fbee2c610a04d6)
  ships no transformers remote code: there is no `auto_map` in `config.json` and no `modeling_*.py`.
  It ships a reference forward in `inference/model.py`, with `kernel.py` (tilelang GPU kernels) and
  `engram.py`. That forward is the golden for this campaign (see `STATUS.md`, Questions for the
  human, and `engines/deepseek_v4_1_flash/NOTES.md`). The tilelang kernels get CPU torch
  equivalents written from their source: act_quant, fp4_act_quant, fp8/fp4 GEMM, sparse_attn and
  hc_split_sinkhorn.
* What the reference forward does, per feature. The engine follows it:
  * **Hyper-connections.** The residual stream is `[hc=4, D]` per token. Each sublayer computes
    `hc_mixes` from an RMS-scaled projection `[24, 4D]` (fp32), split by Sinkhorn
    (`hc_split_sinkhorn`, 20 iterations) into pre `[4]`, post `[4]` and comb `[4, 4]`. The
    pre-mix a sublayer computes is used by the next sublayer. Layer 0 attention uses the one-hot
    mix `[1, 0, 0, 0]`. The head collapses with the last FFN's pre-mix.
  * **Attention.** 64 heads, head_dim 512 (the last 64 dims are rotary), one shared latent: K and V
    are the same `kv` row. The q path is LoRA: `wq_a` [D, 1280], q_norm, `wq_b` [1280, 64x512].
    Rotary uses adjacent pairs (complex view), not rotate_half. The output gets the inverse rotation
    on its rotary dims. The output projection is grouped LoRA: `wo_a` is block-diagonal over 8
    groups ([8, 1024, 4096], bf16), then `wo_b` [8192, D]. Each head has an attention sink
    (fp32 logit added to the softmax denominator only).
  * **KV sources.** Every layer attends over a 128-slot sliding window of its own `kv`. That kv is
    fp8-quantized in place (32-wide blocks, ue8m0 scales). Layers with `compress_ratio > 0` add
    compressed positions. Only `kv_source_layers` [2, 8, 14, 20] run a Compressor and own a
    compressed cache. Each later layer reads the cache of the most recent source.
  * **Compressor.** Ratio 1: `norm(wkv(x))` (bf16). Ratio 2: `wkv` and `wgate` in fp32, a softmax
    over each group of 2 tokens, pooled, then the norm. The tail of an unfinished group is carried
    across decode steps (`kv_state`/`score_state`, per sequence). A latent takes the position of the
    first token of its group. RoPE uses `compress_rope_theta` with YaRN. The cache stores the
    rotated latent, fp4-quantized (blocks of 16, e4m3 scales).
  * **Indexer.** Index sources are [2, 8, 14, 20, 24, 28, 32, 36]: 32 heads of 128 from `qr`. The
    keys are `k_norm(wk(latent))` (fp4 qdq, blocks of 32, e8m0), owned by KV-source layers.
    `score = sum_h relu(q.k) * weights_proj(x)`. Top-512 of the positions the query can reach.
    Non-index layers reuse the last index source's top-k. Layer 20 is the candidate source: it
    keeps the top 2048 blocks of 8, and its own newest block is pinned. Later index layers mask
    their scores to those blocks.
  * **MoE.** sqrtsoftplus scores (softplus then sqrt) from an fp32 gate. A correction bias selects
    the top 6; weights are the unbiased scores, normalized (+1e-20) and scaled by 1.5. There is no
    group limit. Experts are SwiGLU with up clamped to +-10 and gate clamped from above at 10.
    One shared expert (fp8). The routed experts are fp4.
  * **Engram** (layers 1 and 14) runs before the block. On the host: n-gram hash ids (24 columns =
    3 n-gram sizes x 8 heads). They need the tokenizer-derived compressed token map. On device: a
    row gather from an fp8 table [384M, 256] with e8m0 scales, `wkv` [6144, 5D], and a gate per hc
    copy: sigmoid of the signed sqrt of a normalized dot product. The shared value is added to all
    4 copies.
  * RMSNorm eps 1e-20. Final norm, then the head (fp32 weight in the reference). Embedding is bf16.
* Quantization the reference keeps in its forward, even with bf16 GEMMs: window KV fp8 qdq, o fp8
  qdq before `wo_a`, compressed KV fp4 qdq, indexer q/k fp4 qdq. The golden keeps them. The engine
  must reproduce them or the indexer top-k will differ.

## engines/qwen3_6_35b_a3b

Read `engine.py`, `compile_cpu.py`, `README.md`, the kernel list and the campaign's STATUS, TACTICS
(T001-T008) and CHANGELOG. The engine takes this structure from it:

* `build_programs(campaign, model_cfg)` returns decode / prefill / mixed programs. The model graph
  lives next to the engine. Reference kernels register infer/ref/cost in `usmith.kernels.registry`.
* Goldens first (`tests/test_goldens.py` against the HF module), then NKI kernels in the simulator
  at real per-rank shapes, then CPU compiles (`compile_cpu.py` records wall time, peak RSS, NEFF size).
* Lessons carried over: per-call tags on every SBUF name (duplicate op names fail neuronx-cc), NEFF
  outputs must be shared_hbm, nkilib calls under `private_shared_hbm()`, `PATH` must put the venv
  `bin/` first for `nki.execute`, and MoE floors use `min(E, n*k)` touched experts.
* T001 there chose TP over EP because expert bytes are equal and EP adds all-to-alls. The same
  calculation is redone here: at 384 experts top-6 and 64-128 ranks, EP at B=1 reads one whole
  expert on the critical rank.

## nkilib

aws-neuron/nki-library 7c9c531. Kernels relevant to this model:

* `core/moe/moe_tkg`, `core/moe/moe_cte`: the MX (mxfp4/mxfp8) paths are gen4+ (trn3) only
  (`moe_tkg.py:474`). On trn2 the static-quant path is "BF16 x FP8 matmul" (`moe_tkg.py:527`). fp8
  on trn2 is `float8_e4m3`, not the checkpoint's `e4m3fn` (`DtypeMode.AUTO`), so a checkpoint
  conversion must rescale values above the trn2 e4m3 range.
* `experimental/deepseek_v32/`: `sparse_indexer` (MX query projection, trn3 or later),
  `mla_decode_attention` (selected-prior MLA decode with gather from a token-major cache),
  `mla_decode_qkv`, `deepseek_v3_router` (sigmoid + group-limited noaux_tc; V4.1 is sqrtsoftplus
  with no groups). These are the starting points for the attention and indexer kernels, specialized
  to trn2 and bf16/fp8.
* `core/attention/attention_cte`, `attention_tkg` (prior + active KV), `core/router_topk`,
  `core/topk/rotational_topk` (indexer top-512), `core/rmsnorm`, `core/qkv`, `core/output_projection`,
  `core/embeddings/rope` (rotate-half; this model rotates adjacent pairs, so RoPE needs its own kernel
  or a de-interleave at export), `core/quantization/fp8_quantize`.

## neuronx-distributed-inference:models/deepseek

NxDI 5b509a8, `models/deepseek/modeling_deepseek.py` (339 lines, DeepSeek-V3 MLA). Weight absorption
(`q_absorb`, `out_absorb` from `wkv_b`) keeps attention in the kv_lora latent. V4.1 needs no
absorption: K = V = the 512-dim latent already, and the output path is the grouped LoRA. Its MoE uses
the NxD MoE module (TP/EP degrees from config). There is no V4 / V4.1 port in NxDI or its contrib.

## vllm-neuron:docs/model-recipes

vllm-neuron 31403d8, `docs/model-recipes/*.md`. The only large-MoE recipe is gpt-oss: BF16 on trn2,
MXFP4 on trn3 only. Its trn3 decode server runs TP8 DP16 EP128 at LNC1: attention TP8 replicated 16
times, experts EP over all 128 cores. There is no DeepSeek recipe and no trn2.48xlarge recipe for a
model of this size. The released large-MoE layout is therefore attention TP within a group plus
experts EP over the instance. It is a candidate shape for T001 (hybrid `epN`).
