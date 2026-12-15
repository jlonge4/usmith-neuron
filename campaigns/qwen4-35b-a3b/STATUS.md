# STATUS: qwen4-35b-a3b

## Phase

Device phase: the 40-layer text engine serves on trn2.3xlarge, TP8, LNC1, bf16, and passes the
real-weight logits gate on both paths (GOAL item 3). Bench done (GOAL item 4, numbers in
`engines/qwen4_35b_a3b/README.md`). Next: kernel specialization, starting with prefill.

## Done

- CPU phase (GOAL items 1 and 2): programs match transformers Qwen4Moe; NKI kernels for HC
  mixer/inject, PLE and the sigmoid DeltaNet gate (T001, T002); host PLE in Rust.
- 8-rank simulate and device tests at real dims (1 and 2 layers, decode and prefill): every
  rank within 2e-2 of transformers, 3 bit-identical device runs.
- 40-layer NEFFs: decode:1, decode:8, prefill:1024, mixed:8, and the gate's prefill:1024 all-rows
  variant. Step times vs floor: decode:1 2.72x, decode:8 2.17x, prefill:1024 6.73x.
- Measured TP8 LNC1 collective latency (`methodology/hw/trn2-lnc1.md`): all_reduce 9.45 us,
  all_gather 4.75 us per op at decode sizes; in `roofs.json` and the floors above.
- Logits gate, fp32-relative rule (approved): the device's median and p90 logits rel L2 vs a
  layer-wise fp32 golden are no worse than bf16 transformers', and its top-1 agreement is no
  lower. 512 teacher-forced tokens.
  - Path A (all-rows prefill, 512 positions): device median 0.110, p90 0.193, top-1 0.959;
    bf16 transformers 0.131, 0.232, 0.940. PASS (reproduced exactly on a second box).
  - Path B (serving prefill:1024 on 496 tokens, then 16 decode:1 steps, 17 positions): device
    median 0.150, p90 0.253, top-1 1.000; bf16 transformers 0.212, 0.401, 1.000. PASS.
  - A bf16 golden alone cannot gate this model: bf16 transformers is itself 8-13% rel L2 from
    fp32 at 40 layers, and greedy text against it flips at near ties (e.g. position 33 of the
    33-token prompt: fp32 margin 0.84 between the top two tokens).
- Tokenizer: the checkpoint's `tokenizer-compat/tokenizer.json`; `save_pretrained` output gives
  wrong ids on Hindi and Thai (`tokenizer_check.py`, 50 strings vs tiktoken).

## Lessons for the box

- The pod is killed near 118 GiB of cgroup memory, page cache included; `free` does not show it.
  Guard on `/sys/fs/cgroup/memory.current`, drop the page cache of the checkpoint, the export
  and the gate's work dir between runs, and do not hold the checkpoint mapped during device runs.
- `nrt_run_tp` reloads every weight per run (about 106 s per decode step at 40 layers).

## Next

1. Prefill kernel specialization (6.73x of floor; sets TTFT): profile the 40-layer
   prefill:1024, remove the largest losses first in the vendored kernels.
2. Decode: collectives cost about 1.9 ms per decode:1 step at measured latency; fuse or
   overlap the HC all_reduce / all_gather pairs.
3. Gather `ple_rows` on several threads or overlap them with the previous step.

## Questions for the human

(none)
