# deepseek_v4_1_flash engine notes

- Golden: the model repo's `inference/model.py` at 314113f8 (human-approved 2026-12-16), run with
  dtype bf16 and expert_dtype None, with CPU torch versions of the tilelang kernels. transformers
  has no DeepSeek-V4.1 model.
- `USMITH_DSV41_OPTS` selects per-program options, for example
  `shard=wq_a+wo_b,hc_dtype=bf16,attn_dp=8`. `shard` names replicated weights to split over the
  ranks (hc, wq_a, wkv, wo_b, router, comp). `attn_dp` splits decode rows over attention groups.
  `USMITH_DSV41_RANK` picks the rank whose program is built.
- KV is held per sequence slot (window ring, compressed KV, indexer keys, pooling state). The
  layout's page fields are unused; `max_ctx = page_size * max_pages_per_seq` (8,192).
- Reproduced quantize-dequantize steps: fp8 window KV, fp4 compressed KV and index keys (blocks
  of 16, e4m3 scales), the fp8 qdq after inverse rope on the attention output. Not reproduced: the
  fp8 activation quant in front of the linears (the golden runs without it).
- At 8,192 context the candidate-block selection from layer 20 never masks anything (it binds
  above 16K compressed positions). Tests use a reduced config to exercise it. The reference's
  -inf picks in that path are not replicated.
- The mixed program calls every layer twice (chunk, then decode rows), so its weight bytes are
  counted twice in entitle.
- trn2 fp8 is e4m3 with max 240 (not e4m3fn). FP4 checkpoint experts are requantized to it per
  output channel at load (T002).
- Golden code: `golden/` vendors `model.py` and `engram.py` (MIT, LICENSE kept, edits marked: the
  imports only). `golden/kernel_cpu.py` holds the CPU torch versions of the tilelang kernels.
  `golden/loader.py` builds a small random-weight model and maps its weights into the program
  tensors. The engram compressed token map needs the tokenizer, so the golden uses
  `token % compressed_vocab`; the hash itself runs unchanged.
- Logit match (`tests/test_logit_match.py`): against the fp32 run of the golden the pyref
  programs agree to about 1e-6 relative. Against the bf16 golden the distance is the golden's own
  bf16 rounding (rel L2 up to 0.5 in the 4-layer random models), because the discrete picks
  (indexer top-4, routing top-2 of 8, fp8 / fp4 rounding) amplify it. With every expert routed and
  top-k over all positions it drops to about 0.06.
- fp8 / fp4 rounding flips: a quantize input within one fp32 ulp of a rounding boundary flips
  under any change of summation order. The golden itself moves by up to 2e-2 rel L2 when its hc
  weights get 1e-6 relative noise, so tests bound the fp32 match by that sensitivity.
- Step sim (`step_sim.py`, `tests/test_step_sim.py`): the lowered step in a 64-rank
  `nki.multi_rank_simulate` against a lockstep NumPy executor with real cross-rank sums. Each
  node is checked on the kernel's own inputs. Every node is at bf16 output rounding (about
  1.6e-3) or exact, except the bf16 all-reduce of 64 partials (9.3e-3 to 9.8e-3).
- The end-to-end logit error of 0.12 to 0.15 (layer 0, B=1 and B=8) comes from fp8 rounding,
  not from a kernel bug. On the kernel's own inputs the fp8 quantizers (kv_new, o_post) match
  their reference exactly: 0.00% of elements differ at B=1. Unforced, the reference chain
  sees inputs that differ at bf16 rounding level. Its fp8 outputs then differ from the
  kernel's in 6.8% (kv_new) and 8.7% (o_post) of elements, and 84% / 87% of those differ by
  exactly one fp8 step. Teacher forcing (`lockstep(forced=...)`) takes the outputs of the
  quantizers and discrete picks (compress, router, index select) from the kernel. Then the
  logit error is 2.2e-2, which is the bf16 all-reduce, and 8.2e-3 with `ar_wire=fp32` (T007).
  With two layers it is 3.1e-2 to 3.3e-2 (four bf16 all-reduces). The test bounds it at
  2.5e-2 per layer with the bf16 wire and 1.5e-2 per layer with the fp32 wire.
- Prefill chunk kernels go in 128-row tiles, for one slot with consecutive positions. Index
  select returns a selection mask [n, Lc], which sparse attention reads densely. The ring
  write and the pool state store only the rows that survive the chunk (the last W and the
  last r valid rows), so no cache entry is written twice. The compressor stores a latent
  only for rows that complete a group. A chunk's padded rows output 0 from sparse attention.
- The 64-rank step sims need 0.1 to 1.4 TB of RAM each (layer 1 at B=1 peaks at 1.36 TB).
  Gate them on free memory, not on cores.
- trn3 MXFP4 experts (`kernels/experts_mx.py`, `mx_layout.py`; simulator and CPU compile only): the
  checkpoint's fp4 bytes read as little-endian uint16 are `float4_e2m1fn_x4` words, and its e8m0 scales
  are used unchanged. `quantize_mx` scales are up to 2x the reference `act_quant` ue8m0 scale, but the
  quantized values match except in a block's e4m3 subnormal tail (6e-6 relative in wide-range blocks).
  neuronx-cc 2.29 (trn3) rejects an `nc_matmul_mx` stationary that starts at an odd x4 column
  (`LdweightsMX` `smx1_lw_check_tensor`); the simulator accepts it. Start every stationary slice on
  an even column.
