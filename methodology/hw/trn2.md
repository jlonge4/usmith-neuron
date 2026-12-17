# Trainium2 (`trn2.3xlarge`) chip and runtime facts

Chip- and SDK-level facts measured on `trn2.3xlarge` (Neuron SDK 2.34, NKI 0.8). Model- or engine-specific kernel quirks belong in `engines/<engine>/NOTES.md`.

## Host, memory and runtime

| Fact | Evidence |
|---|---|
| Compile and serve at LNC1: `NEURON_LOGICAL_NC_CONFIG=1`. At default LNC2, nkilib's gather fails at B=1 (`index size (1) must be divisible by num_shards (2)`). | compile error, 2026-12-09 |
| LNC1 exposes 8 NeuronCores sharing HBM capacity in pairs (0-1, 2-3, 4-5, 6-7): core 1 failed to allocate while core 0 held 17 GB; core 4 worked. | serve logs, 2026-12-09 |
| A process must own both cores of an HBM pair: with `NEURON_RT_VISIBLE_CORES=0` alone, loading a NEFF fails with `TDRV:tdrv_scratchpad_model_init current process does not own all physical cores on HBM, while enabled optimizations assume otherwise`. Use `NEURON_RT_VISIBLE_CORES=0-1` and run on core 0. | prefill stage timing, 2026-12-10 |
| All-core HBM roof: 1 core alone 622 GB/s, 2 cores of a pair 320 GB/s each, all 8 cores 311 GB/s each (2.49 TB/s chip). Measure with every core copying at once. | `scripts/probe/hbm_roof.py`, 2026-12-11 |
| `nki.execute` writes `$NKI_ARTIFACTS_DIR/kernel.neff`, then raises `ImportError` (no nrtpy in container); Rust `nrt` runs the NEFF. | every compile |
| NKI parses kernel source from a `.py` file; generated kernels must be written to disk and imported. | `device.py:layers_source` |
| Collective NEFFs require `NEURON_RT_ROOT_COMM_ID` (`127.0.0.1:<port>` on one node) and concurrent first-execution across all rank threads (serial scheduling deadlocks CCOM bootstrap). | commit `d8918d5`, T034 |
| At LNC1 with `NKI_LNC1_SHARED_HBM=1`, `nl.shared_hbm` is one buffer shared by both cores of an HBM pair (0-1, 2-3, ...); private `nl.hbm` is per core. TP across paired cores at LNC1 must not write intermediates to `nl.shared_hbm` (enforced by `usmith lint`). | 1-layer TP4 runner, T015 |
| 8-rank 8 KB all-reduce: 8-11 us idle, 21-33 us when weight DMAs run concurrently. HBM store+reload of an 8 KB tile costs ~15 us on critical path. | 4-layer TP8 profile, 2026-12-11 |
| DMA lint cutoffs (`usmith/hw.py: TRN2_LNC1/LNC2`): `min_dma_row_bytes=512`, `min_dma_bulk_bytes=64 KiB`, `max_static_dmas=128`. | row-size probe T032, T014 |
| trn2.48xlarge LNC2, 64 ranks (16 chips), pool-mode nrt_time_tp: a NEFF launch with no collective 0.21 ms; the first in-kernel collective adds about 0.44 ms; each further chained collective about 22 us (all_reduce [1, 5120] fp32, HBM all_gather [1, 2020] bf16, SBUF all_gather [1, 256] bf16) and about 78 us (all_reduce [32, 5120] fp32). A thread spawned per rank per call adds about 32 us per rank, serially (3.4 ms at 64). | collective probe f0563b8, 2026-12-16 |

- Compiler (neuronx-cc via `nki` on the device host, 2026-12-16): `nisa.tensor_tensor(..., nl.divide)` is
  rejected on float tiles ("op=divide is only supported on integer tiles ... Multiply by the reciprocal of
  the divisor instead"), while the NKI CPU simulator computes it. `usmith lint` now flags it (isa_lint).
| `nisa.tensor_scalar` / `tensor_scalar_reduce` / `scalar_tensor_tensor` with a bf16 tile operand0/operand1 fails the device compile ("a tile operand0 of an arithmetic tensor_scalar must be float32, got bfloat16"); the simulator accepts it. `usmith lint` (isa_lint ts-bf16-operand) flags it. | T018 compile, 2026-12-16 |
| LNC2 TP64 runtime, SBUF-to-SBUF all_reduce: [128, 8192] fp32 fails to post ("enc_post_operation Unsupported algorithm for two-dimensional (sb2sb) input. allreduce: alg(3), dtype(10)", after "Falling back to intermediate buffer in HBM"), while [128, 5120] bf16, [128, 6144] bf16, [128, 4096] fp32 and [32, 8192] fp32 post. The default (sb) form splits into SBUF tiles of <= 128 rows and <= 16 KB per partition (`usmith cclint --sb-max-rows 128 --sb-dtypes bf16,fp32 --sb-max-bytes 16384 --flag-hbm` checks it); the HBM form (`USMITH_AR=hbm`) posts but is not rollout-proven. | prefill_1024 device run at 966ed07, op 362 = l20.i_ar, 2026-12-16 |
| LNC2 TP64, HBM-to-HBM ncc.all_gather inside a step NEFF (head_ag / argmax_ag): rank 0 reads all-zero logits and token 0 on every step (decode_1_L0, 64 of 64 steps) while every exposed layer-0 intermediate matches the reference (experts rel_l2 0.039). The same build with SBUF column-block gathers (USMITH_AG=sb) passes: rel_l2 median 0.0088, argmax 59/64. SBUF gathers are now the default. | decode_1_L0 rollouts at ac838bb and 215d37a, 2026-12-16 |
| NKI device tracer at LNC2: `nl.num_programs(0)` returns 2 for every compile, with or without a `kernel[2]` grid (the kernel is traced once per physical core, `program_id` 0 and 1); the simulator returns 1 without a grid. Code gated only on `num_programs(0) == 2` therefore runs on device but never in a 1-program simulate. | nki mlir_tracer `num_programs` (ctx.lnc); dsv41 T019 g1 = g2 timing and the all-zero 88db6cf rollout, 2026-12-16 |
| `nc_matmul(perf_mode="double_row")`: the device compiler requires the pair (second) AP dim to have Num 2 and a step that is a multiple of 16 elements ("NCC_INLA001 ... second dim of the input AP must have Num=2, Size%16==0"); the simulator accepts step 1. | dsv41 T020 fp8dr compile at 35030dc, 2026-12-16 |
| `nc_matmul` with the default `accumulate=None` into separate column slices of one PSUM tile: the compiler infers "first write overwrites, later writes accumulate", so slices after the first add onto uninitialized PSUM; the simulator starts PSUM at zero. Pass `accumulate` explicitly (usmith lint rule mm-implicit-accumulate). | dsv41 bf5609e experts h-major down projection: decode_1_L0 rollout bisect a759614 good / cb7d7f2 bad, 2026-12-16 |
