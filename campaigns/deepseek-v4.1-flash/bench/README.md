# DeepSeek-V4.1-Flash bench runs

All runs: trn2.48xlarge, LNC2 TP64 (logical cores 0-63), usmith-serve over libnrt, `usmith bench`
client, temperature 0.

| file | what |
|---|---|
| `coherence_tp64_pvd_tar1.json` | three greedy completions; output is correct and fluent |
| `tp64_lnc2_pvd_tar1_isl1024_osl128.jsonl` | c1 and c8, 1024 in / 128 out |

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
