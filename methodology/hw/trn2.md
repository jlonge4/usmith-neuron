# Trainium2 (`trn2.3xlarge`) facts and evidence

Facts measured or observed on `trn2.3xlarge` with Neuron SDK 2.34 (NKI 0.8, nkilib). Each fact names its evidence; unverified observations belong in `STATUS.md`.

## Host and runtime

| Fact | Evidence |
|---|---|
| Compile and serve at LNC1: `NEURON_LOGICAL_NC_CONFIG=1`. At default LNC2, nkilib's gather fails at B=1 (`index size (1) must be divisible by num_shards (2)`). | compile error, 2026-12-09 |
| LNC1 exposes 8 NeuronCores sharing HBM capacity in pairs (0-1, 2-3, 4-5, 6-7): core 1 failed to allocate while core 0 held 17 GB; core 4 worked. | serve logs, 2026-12-09 |
| A process must own both cores of an HBM pair: with `NEURON_RT_VISIBLE_CORES=0` alone, loading a NEFF fails with `TDRV:tdrv_scratchpad_model_init current process does not own all physical cores on HBM, while enabled optimizations assume otherwise`. Use `NEURON_RT_VISIBLE_CORES=0-1` and run on core 0. | prefill stage timing, 2026-12-10 |
| All-core HBM roof: 1 core alone 622 GB/s, 2 cores of a pair 320 GB/s each, all 8 cores 311 GB/s each (2.49 TB/s chip). Measure with every core copying at once. | `scripts/probe/hbm_roof.py`, 2026-12-11 |
| `nki.execute` writes `$NKI_ARTIFACTS_DIR/kernel.neff`, then raises `ImportError` (no nrtpy in container); Rust `nrt` runs the NEFF. | every compile |
| NKI parses kernel source from a `.py` file; generated kernels must be written to disk and imported. | `device.py:layers_source` |
| Collective NEFFs require `NEURON_RT_ROOT_COMM_ID` (`127.0.0.1:<port>` on one node) and concurrent first-execution across all rank threads (serial scheduling deadlocks CCOM bootstrap). | commit `d8918d5`, T034 |
| At LNC1 with `NKI_LNC1_SHARED_HBM=1`, `nl.shared_hbm` is one buffer for both cores of an HBM pair (0-1, 2-3, ...). Two TP ranks overwrite each other's intermediates: nkilib's gpt_oss `attention_block_tkg` fork keeps attention output, folded positions and KV indices in `shared_hbm`, giving one correct and one wrong rank per pair at TP4 LNC1 (varying run to run). Private `nl.hbm` is per core (enforced by `usmith lint`). | 1-layer TP4 runner, T015 |
| 8-rank 8 KB all-reduce: 8-11 us idle, 21-33 us when weight DMAs run concurrently. HBM store+reload of an 8 KB tile costs ~15 us on critical path. | 4-layer TP8 profile, 2026-12-11 |
| nkilib block-KV shrinks page length to fit 128-partition multiples (e.g. 1536 ctx -> 4-token blocks, slower than 2048 ctx at 16-token blocks). Time every context variant. | T033, 2026-12-11 |

## Composing nkilib kernels in one NEFF

| Fact | Evidence |
|---|---|
| Mainline `attention_block_tkg` / `mlp` hardcode DMA names (`qkv_w_sb_block_0`, `mlp_`); multi-layer fusion requires `nkilib.models.gpt_oss.c128_giga_kernel` with `set_dma_name_scope`. | T004 |
| Cap both attention and MLP at explicit `SbufManager(0, 200 KiB)` (auto SBUF gives `NCC_EGCA111`; full SBUF gives `NCC_INLA001`). | T005 |
| Call `reset_trace_state()` per layer: the fork memoizes block-table index tiles in SBUF (`_ABT_CACHE`) that the next layer overwrites. | T004, T006 |
| In-kernel KV write takes `kv_cache_update_idx` shape `(B*HKV, 1)` uint32 (`staged.rs:DERIVED_INPUTS`). Attention returns `(B, H)`; MLP expects `(B, 1, H)`. | `staged.rs`, compile error |
| For a 2048-token bucket the fork prints `reducing block length 32->16` and halves its block length internally. | compile log |
| `_rearrange_indices_for_batched_dma` names DMAs `v_idx_deinterleave_store_g{G}_n{N}` with no per-call index; collides at 64-token prefill chunks when called >1x per layer. Wrap only around prefill trace (vendor, never patch site-packages). | fork source |
