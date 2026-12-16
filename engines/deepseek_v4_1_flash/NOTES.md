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
