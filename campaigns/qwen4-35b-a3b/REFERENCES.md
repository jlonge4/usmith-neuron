# Qwen4-35B-A3B: prior Neuron work that applies to us

Read on 2026-12-14. SHAs are repo HEADs at read time. "(inferred)" marks what was not read directly.

| repo | HEAD |
|---|---|
| vllm-project/vllm-neuron | 31403d81b8 |
| sgl-project/sglang-neuron | 4e2432622b |
| aws-neuron/neuronx-distributed-inference (NxDI) | 5b509a8996 |
| terrificdm/mimo-v2.6-flash-sglang-neuron | c7c8655d12 |

## 1. vllm-neuron `contrib/models/deepseek_v4` (mHC, 4 streams, indexer skipped)

- Config: TP64 + EP64, LNC2, one trn2.48xlarge, max_model_len 2048, 4 seqs, bf16 (FP8/FP4 dequantized at load).
  10.26 GiB weights per rank, so LNC1 (12 GiB) does not fit.
- All PyTorch, no NKI kernels in the folder (`src/README.md`, "Attention computation"). No perf numbers anywhere;
  only logit gates and serve smokes. MoE runs every local expert on every token.
- HC math (`model.py` `hyper_connection`): streams `[T, hc=4, H]`; RMSNorm (no weight) over the flattened 4*H row
  in fp32; one `F.linear` to `(2+hc)*hc = 24` mixes; `pre = sigmoid(.)+eps`, `post = 2*sigmoid(.)`,
  `comb` = softmax then 20 Sinkhorn iterations; layer input = `sum(pre * streams)`; update
  `post * out + comb^T @ streams`. Final head: a 4-way `pre` weighting, no inject.
- HC weights (`hc_attn_fn [24, 4*H]`, `hc_ffn_fn`, base, scale, `hc_head_*`) are fp32 and replicated on every
  rank (no TP split). Streams stay in the model dtype (bf16) between layers; mixer math is fp32.
- Embedding is expanded to 4 identical streams (`embeds.unsqueeze(1).expand(t, 4, -1)`), same as Qwen4's `repeat`.
- Indexer: `max_model_len <= 4 * index_topk = 2048` keeps every compressed entry, so the forward never runs the
  Lightning Indexer (weights loaded, unused). The factory refuses a longer length. Same precedent as our QSA plan.
- Refused: prefix caching (request is found from its KV block), spec decode, MTP (`mtp.*` not loaded).
- Qwen4 HC is a different function: grouped RMSNorm with weight, low-rank per-channel mixer
  (`silu(down/4)` then `sigmoid(up)` to 4*2048 weights), mean over streams, inject `2*sigmoid(W x / 4)`,
  update `hyper_input + inject * out`, no comb matrix (`modeling_qwen4_moe.py` lines 1494-1575). Only the
  layout and the replicate-in-fp32 choice transfer.

## 2a. vllm-neuron `contrib/models/qwen3_6_35b_a3b_fp8` (same text model as ours, minus Qwen4 additions)

- TP16 LNC2 on trn2.48xlarge, max_model_len 2048, 4 seqs, 512 KV blocks of 32. No perf figures in the README.
  Our own side-by-side (engine README) measured it at TP4 LNC2: TPOT p50 61.8 ms at c=1 vs our 8.2 ms.
- Kernels: `NF.qkv_proj`/`NF.o_proj`, nkilib `attention_cte` (head_dim 256 needed a local predicate copy; the
  plugin accepts <= 128), `NF.attention_decode`, nkilib `gdn_conv1d_prefill`/`gdn_conv1d_decode`, `gdn_cte`
  (fp32 inputs) and `gdn_tkg` (fuses the gated RMSNorm, eps 1e-6), nkilib `router_topk` (fp32 logits, softmax,
  top-8, renorm; the plugin's own predicate is hard-disabled due to a Trn3 compile issue),
  `NF.build_blockwise_mapping` + `NF.moe_cte` shard_on_block (block 256, LNC2 only), `NF.moe_tkg` all-expert.
- Shared-expert gate runs as `router_topk` with 1 expert, top-1 (gives `sigmoid(x @ w)`).
- Numerics: residual fp32 between layers; router fp32 ("a bf16 logit can change the top-8 near a boundary");
  recurrent state fp32, conv state bf16.
- RoPE trick: loader reorders q/k rows so the 64 rotated dims sit at the start of each 128-half, letting the
  fused (i, i+128) RoPE kernels serve partial rotary 0.25. K cache stores the kernel order.
- DeltaNet state: one row per KV block (4,024,320 B per row per rank at TP16), so prefix caching is refused and
  the KV block count must be set by hand.
- `gdn_tkg` fuses silu-gated norm (inferred from "RMSNormGated"); Qwen4's sigmoid gate needs our own variant.

## 2b. vllm-neuron `contrib/models/qwen3_5`, `qwen3_next`

- qwen3_5: dense Qwen3.5 text stack (18 GDN + 6 attention), TP2 LNC1. qwen3_next: 36 GDN + 12 attention,
  512 experts, TP16/EP16 LNC2. Both: `moe_cte`/`moe_tkg` need LNC2 for bf16; at LNC1 experts fall back to
  torch. Nothing faster than our path.

## 2c. vllm-neuron `contrib/models/gemma4` (PLE code, d256 attention fork)

- PLE path exists in `model.py` (gate `H->256`, multiply by per-layer input, project back, post-norm) but is
  untested; the factory rejects checkpoints with `hidden_size_per_layer_input > 0` because gemma-4-E4B "loaded and
  produced wrong output" on hardware. Tables stay on device. No host-side table.
- Vendored nkilib 2.34 `attention_tkg` / `attention_block_tkg` patches for d_head 256 and 512 (in-kernel o_proj,
  block-KV update, d-tiled K stitch). Markers: `SUPPORTS_D256_OUT_PROJ`, `SUPPORTS_D256_BLOCK_KV_UPDATE`,
  `D_TILED_STITCH`.
- neuronx-cc 2.29 rejects any DMA descriptor element above 64 KiB (`NCC_IBVF083`); at d512 a 128-row V gather
  is 128 KiB. The NKI simulator does not model DGE descriptor limits; they wrote a trace-time guard.
- Eligibility of their decode kernel: bf16 cache, `B * S <= 128`, `S <= 7`.

## 2d. NxDI `contrib/models/Qwen3.5-35B-A3B` (DeltaNet + MoE + vision, TP8 trn2)

- Same text shapes as ours (40 layers, 256 experts top-8, I=512). trn2.48xlarge TP8, bf16, NxDI `moe_v2`,
  `moe_tp_degree 8`, `moe_ep_degree 1` (EP>1 decode raises NotImplementedError in selective loading).
  LNC2 (inferred from "LNC=2 NKI kernel").
- Text, batch 1, seq_len 512: TPOT 7.4-7.7 ms; TTFT 480 / 575 / 667 ms at 16 / 64 / 256 prompt tokens
  (`use_shard_on_intermediate_dynamic_while`). Prefill MoE is their bottleneck (TTFT/TPOT 62x).
- VL (CTE buckets 512-8192): 512x512 image TTFT 1037 ms, 1024x1024 2004 ms, 2048x2048 (2x2 tiles) 5490 ms,
  TPOT ~8.1 ms. Image tokens ~278 / 1046 / 4712.
- Vision encoder: separate `torch_neuronx.trace` NEFF per patch-token bucket (1024, 4096; default list
  1024/4096/16384), no TP. Patch embed and pos-embed interpolation run on CPU (HF modules).
- Above the largest bucket they split the patch grid 2x2 and encode tiles alone (no cross-tile attention:
  an approximation).
- Vision attention mask uses -65504 instead of -inf: "bf16 -inf produces NaN that bleeds from padding".
- Splice: `scatter_by_index_put` of vision rows at positions; pad slots point at `pad_limit - 1` (a padded slot).
  batch 1 only for VL.
- Positions: they pass sequential position ids for logit selection / mask and a separate rotary id input for
  M-RoPE; an inferred attention mask from M-RoPE positions masked most of the prompt, so they pass an explicit one.

## 3. vllm-neuron multimodal design (`docs/design/multimodal/*`, `vllm_neuron/model/qwen3_vl`)

- Qwen3-VL ViT = 1152 wide, 27 layers, 16 heads x 72, MLP 4304, patch 16, temporal patch 2, merge 2, LayerNorm
  fp32, GELU, 2D RoPE (rotate_half), bilinear pos-embed. Qwen4's vision tower has the same shape family and no
  deepstack mergers (`Qwen4MoeVisionModel` has one `merger`).
- Vision TP group is separate from text TP; heads and MLP intermediate sharded; no SP. Fused QKV in the checkpoint
  needs an interleaved per-head loader.
- `_ATTN_SEQ_ALIGN = 128`: the packed attention reads bounds in 128 tiles; an unaligned length bakes an
  out-of-bounds DMA that the runtime rejects at load.
- `F.gelu` is patched by a C extension Dynamo cannot trace; they use an erf GELU.
- Block packing: FFD-pack images into `[num_blocks, block_size]` (multiple of 128), run `attention_cte` with
  `num_blocks` as batch and per-block `bound_min/bound_max`. Block must hold the largest image.
  Graphs are `[block_size, num_blocks]` pairs (`encoder_graph_shapes`); a planner prices candidate ladders.
- On-device encoder cache: encoder writes into an HBM block buffer via I/O aliasing; prefill gathers by block id.
  Reason: eager on-device gather of 30 images took 291-503 ms; a CPU round trip left a 354 ms gap.
- Splice kernel `vllm_neuron/functional/merge_multimodal_embeddings.py`: `encoder_slot_mapping` per token
  (slot = block_id * block_size + offset, or >= num_slots for text), NKI gather+scatter in 128-row tiles,
  exact parity with the torch reference.
- M-RoPE (`mrope.md`): two inputs per step, sequential `positions [T]` (KV slot, decode mask) and
  `rotary_position_ids [3, T]`; decode uses `delta + context_len` on all 3 axes. `delta = max(pos)+1-len`.
  Qwen3-VL sections [24,20,20] interleaved T,H,W; Qwen4 uses [11,11,10] over 32 pairs with the same interleave
  (`recomposition_frequencies`).
- `contrib/models/qwen2_5_vl` serves text only (no vision encoder); nothing to copy for vision.

## 4. Llama 4 (NxDI `models/llama4`)

- Vision encoder is its own application/NEFF (`NeuronLlama4ForImageEncoding`), example TP16 x DP4 for vision vs
  TP64 text, LNC2, buckets in image chunks `[8, 28, 88]` (`VISION_MAX_NUM_CHUNKS = 88`). The bucket generator
  returns only `[max_chunks]` with a "fix me once all buckets work" note.
- Image chunks padded at the end; vision embeddings flattened and padded to the text bucket, spliced in the text
  graph with `scatter_by_index_put`; text-only steps pass dummy vision inputs (fixed graph signature).
- MoE via `initialize_moe_module` (moe_v2): router fp32 sigmoid, one shared expert, early affinity modulation,
  MoE every `interleave_moe_layer_step` layers. Nothing here beats our MoE path.

## 5. sglang-neuron `models/qwen35` (Qwen3.5-397B hybrid GDN+MoE, whole-model NKI, LNC1)

- `kernels/giga/multistep.py` `qwen35_hybrid_multistep`: whole-model decode for N steps per launch, LNC1,
  58 operands, stacked per-layer weights, rank-dependent values passed as data so all ranks share one NEFF.
  Embedding replicated per rank (one indirect row gather per token); LM head vocab-sharded, per-rank argmax then
  an all-gather of (max, id).
- A collective inside `nl.fori_loop` fails at run time on trn3; persistent mode is blocked for that reason.
- `gdn_decode.py`: one kernel for in_proj, conv+SiLU, l2norm/gates, delta rule, gated norm, out_proj slice;
  feature-major SBUF layout; every DMA >= 2 KB per partition; state super-blocks resident in SBUF.
- MoE prefill (`moe_prefill.py`): per local expert, an exact runtime-count row list (prefix count on the PE), then
  an `nl.fori_loop` over `ceil(n_j / 128)` chunks, tokens stationary, scatter-add into fp32. Reason given: one
  128-row block costs one full pass of the expert weights regardless of fill. Weights-stationary never won.
- `nki.collectives.all_to_all_v` needs LNC2 on trn3; at LNC1 they dispatch by all-gather instead.
- `moe_lowc.py` (C = 1..16): compact the selected experts into slots, one runtime-trip loop over 8/16-slot tiles,
  skip unused slots with `oob_mode=skip`. `moe_compact.py` (high C): compact routed rows into one 128-row block.
- Router fold (`layer_decode.py`): fold the router into extra out-proj columns so the replicated router matmul
  disappears (inferred: needs an adaptation for Qwen4, whose MoE input is the HC mixer, not a norm).
- `row_valid` input: padding rows route to no expert; without it padding rows overflow the compaction cap.
- MTP (`mtp.py`, `gdn_verify.py`, `verify_stack.py`): Qwen3.5 MTP = `fc([norm(embed(tok)) | norm(h)])`, one full
  attention + MoE layer with its own KV, shared LM head. Draft k tokens = one extend pass over k+1 rows plus k-1
  chain steps. `gdn_verify_tkg` runs S = k+1 tokens and writes a state snapshot after every step; the next round
  starts from `src_slot = accepted - 1`, so rollback costs nothing. `spec_accept_greedy` does acceptance on device.
- These MTP kernels are not wired into the sglang server: `megakernel.md` says the host offers no draft entries.
- Perf numbers were deliberately removed from the repo text ("perf text" row of `PROVENANCE.md`).
- Recipes are trn3 only (TP128 DP8). Greedy output depends on batch composition: 23/40 identical one at a time
  vs 64 in flight.

## 5b. sglang-neuron `models/glm52` (indexer + MTP K7 on device)

- Decode kernel runs 78 layers including a DSA indexer; MTP layer drafts 7 tokens in one NKI kernel; each step is
  one NEFF and nothing is read back before the next launch; positions kept on device.
- Indexer top-k is two-stage and exact: each shard keeps its full local top-K, then a merge (`indexer_topk_local.py`).

## 5c. terrificdm/mimo-v2.6-flash-sglang-neuron (image/video/audio + MTP on trn2)

- TP64 x EP64 LNC2 on trn2.48xlarge, FP8 W8A8, BF16 KV; 3 MTP layers as EAGLE k=3, topk 1.
- MTP gain (8k profile, 32 natural prompts, c=1, 256 out): no spec 30.87 tok/s; mtp1 35.73 (1.16x),
  mtp2 40.02 (1.30x), mtp3 41.85 (1.36x, mean accept length 2.64); DFlash 35.37 (1.15x).
- Random-token benchmark prompts are the worst case: drafts are almost never accepted.
- Drafting pauses at concurrency >= 17. Greedy output with spec is not bit-identical to no-spec.
- Vision and audio towers on device, matmul weights row-sharded across TP with an in-graph all-gather; encoder
  cache in 512-row blocks; embeddings injected by position at prefill.
- Their 1m profile numbers: 512/128 c=1 TPOT 17.6 ms, image/video/audio TTFT about 1.25 s.

## 6. Host-side tables and spec decode elsewhere

- No reference keeps an embedding table in host RAM. Closest patterns: vllm-neuron `prompt_embeds`
  (`docs/design/vllm/prompt-embeddings.md`): host builds `inputs_embeds [T, H]` and `is_token_ids [T]`, always
  attached (dummy when unused) so the graph signature is fixed; merged with one `torch.where`.
- vllm-neuron spec decode (`docs/design/speculation/speculative_decoding_design.md`): rejection sampler inside the
  target graph; extra verify graph `(1 + K)` tokens per request; MTP targets declare hidden-state width
  (`SupportsMTPHiddenStates`). Draft greedy always.

## What we should copy / avoid

(a) Hyper-connections
- Copy: replicate all HC weights on every rank (small); compute mixer math in fp32; carry streams as `[T, 4, H]`.
- Copy (from 2a): keep the residual streams fp32 between sublayers. Our choice, not DSV4's (DSV4 uses bf16).
- Avoid: reusing DSV4 math. Qwen4 has no Sinkhorn/comb matrix and a per-channel low-rank mixer.
- No one has a fused HC kernel or HC perf numbers. Ours is new work.

(b) PLE host table
- No prior art. Use the prompt_embeds pattern: fixed-shape per-token input every step, zero/dummy when unused.
- Padding: HF replaces masked positions with eos before hashing (`modeling_qwen4_moe.py` ~1662); match it.
- Keep each PLE gather element far below the 64 KiB DMA descriptor limit (4 KB rows are fine).
- PLE conv state (9 tokens) needs the same per-step snapshot scheme as GDN state if we add MTP (see f).

(c) QSA indexer later
- Copy the DSV4 rule: cap context at 2048, load the indexer weights, skip the forward, refuse longer lengths.
- For later: glm52's exact two-stage top-k (full local K per shard, then merge).

(d) DeltaNet / MoE
- Copy: sglang `moe_prefill` per-expert runtime-count lists with a runtime-trip `fori_loop`. It targets our
  "320 static blocks at 25% fill" prefill gap directly.
- Copy: `moe_lowc` compaction of selected experts for decode at c<=8; `row_valid` to keep padding rows unrouted.
- Copy: router in fp32 (2a); shared-expert gate as one-expert top-1 router.
- Need our own `gdn_tkg` variant for the sigmoid output gate.
- Avoid: vllm `moe_cte`/`moe_tkg` (LNC2 only for bf16); NxDI moe_v2 (no EP decode; TTFT 480+ ms).
- Avoid: collectives inside `nl.fori_loop` (fails at run time on trn3; check on trn2 before relying on it).

(e) Vision encoder + M-RoPE + splice
- Copy: vllm-neuron Qwen3-VL ViT structure (no deepstack for Qwen4), FFD block packing with bounds masks,
  128-aligned lengths, `[block_size, num_blocks]` graph pairs.
- Copy: two position inputs (sequential `[T]` for KV/mask, rotary `[3, T]`), decode positions = delta + len.
- Copy: slot-mapping splice (one int per token, text = out-of-range); a small NKI gather/scatter is enough.
- Copy: -65504 mask fill in bf16. Patch embed on host is acceptable (NxDI does it).
- Avoid: 2x2 tiling of oversize images (changes outputs); cap image size by bucket instead.
- Reference numbers to beat (TP8 trn2, NxDI): 512x512 TTFT 1037 ms; MiMo about 1.25 s.

(f) MTP speculative decoding
- Copy: sglang `gdn_verify_tkg` design: per-step state snapshots, next round reads `src_slot`, no rollback
  copy. Apply the same to the PLE conv state and the 2-token n-gram history.
- Copy: draft = one extend pass + k-1 chain steps; greedy acceptance on device; positions kept on device.
- Expect about 1.3x at c=1 with k=2-3 on natural text (MiMo), nothing on random prompts. Our `usmith bench` and
  `vllm bench serve` runs use random prompts, so MTP needs a natural-text benchmark to show a gain.
- Pause drafting at high concurrency (MiMo: >= 17).
