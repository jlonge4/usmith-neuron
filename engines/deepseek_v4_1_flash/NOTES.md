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
