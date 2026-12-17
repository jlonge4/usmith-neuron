# DeepSeek-V4.1-Flash bench runs

All runs: trn2.48xlarge, LNC2 TP64 (logical cores 0-63), usmith-serve over libnrt, `usmith bench`
client, temperature 0.

| file | what |
|---|---|
| `coherence_tp64_pvd_tar1.json` | three greedy completions; output is correct and fluent |
| `tp64_lnc2_pvd_tar1_isl1024_osl128.jsonl` | c1 and c8, 1024 in / 128 out |
| `coherence_tp64_pvd_sb.json` | three greedy completions, ac838bb NEFFs with SBUF gathers |
| `tp64_lnc2_pvd_sb_isl1024_osl128.jsonl` | c1 and c8, 1024 in / 128 out, ac838bb NEFFs with SBUF gathers |
| `tp64_lnc2_pvd_d1h_isl1024_osl128.jsonl` | c1, 1024 in / 128 out, d1c6730 NEFFs, server at 3e46a31 |

## 2026-12-16: first served run (prefill via decode)

- Programs: decode:1/8/32 40-layer NEFFs from a759614 (tar 1, T008 format, fp32 decode wire).
  The prefill:1024 NEFF from a759614 fails on device (SBUF 128-row all_gather, "Unsupported
  algorithm for two-dimensional (sb2sb) input"), so the manifest was built with
  `--prefill-via-decode`: prompts run one token per decode:1 step.
- c1: 18.1 tok/s per user (TPOT about 55 ms), TTFT 56.7 s (1024 prompt tokens through decode:1).
- c8: TTFT p50 256 s, p90 454 s; prompt steps take priority over decode, so the c8 numbers
  measure the token-by-token prefill queue, not batched decode.
- None of T012-T014 are in these NEFFs. Next run: prefill_1024 at 966ed07 (HBM all_gather) and
  decode NEFFs with T012-T014.

## 2026-12-16 night: ac838bb NEFFs with SBUF gathers (prefill via decode)

- Programs: decode:1/8/32 40-layer NEFFs built at ac838bb with `USMITH_AG=sb` (every all_gather in SBUF
  column blocks; the default from d1c6730). They include T012-T018 and T021-T025. Prompts still run through
  decode:1 (`--prefill-via-decode`). Load: 80.9 s (1214.9 GB).
- Device step times (nrt_time_tp pool): decode:1 25.0 ms, decode:8 46.9 ms, decode:32 111.0 ms.
- decode_1_L0 rollout gate, 256 steps: rel L2 median 0.0079, max 0.0987, argmax 242/256.
- c1: TTFT p50 25.5 s (24.9 ms per prompt token through decode:1), interactivity p50 41.3 tok/s. The server
  batches tokens per SSE chunk, and 41.3 tok/s (24.2 ms per token) is lower in time than the 25.0 ms device
  step, so read it as an upper bound.
- c8: TTFT p50 117 s, p90 216 s. As before, this measures the token-by-token prefill queue, not batched
  decode.
- Coherence: Paris / a correct fibonacci body / 42. The France completion repeats its sentence; the tar 1
  run degenerated to "The" after one sentence.
- A 32-token completion of a 5-token prompt took 1641 ms: 37 decode:1 steps, so about 19 ms per step above
  device time on average. The 1024-token TTFT (24.9 ms per step) shows the steady-state host cost per step is
  small, so most of it is per request (the 2.0 GB state reset on admission). 3e46a31 parallelizes the reset
  and the step input writes across ranks (not measured yet).

## 2026-12-16 night: d1c6730 NEFFs, server at 3e46a31 (host fix)

- c1: TTFT p50 26.26 s, interactivity p50 39.35 tok/s.
- Step trace (`USMITH_STEP_TRACE=1`): 3 of 5 inputs written on 64 ranks in 134-152 us, one execute call of
  about 25.3 ms, read 13-16 us. `/stats` decode exec p50 25.5 ms, host p50 8 us (host fraction 0.0003).
- Coherence unchanged (Paris / fibonacci / 42). The first request after load took 1997 ms (about 1 s once);
  then 1474 ms for 52 tokens and 837 ms for 28. The earlier 1641 ms for 32 tokens was mostly that
  first-request cost, not per-step host time.
