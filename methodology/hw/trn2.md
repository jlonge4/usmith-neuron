# Trainium2 (`trn2.3xlarge`) facts and evidence

Facts measured or observed on `trn2.3xlarge` with Neuron SDK 2.34 (NKI 0.8, nkilib). Each fact names its evidence; unverified observations belong in `STATUS.md`.

## Host and runtime

| Fact | Evidence |
|---|---|
| Compile and serve at LNC1: `NEURON_LOGICAL_NC_CONFIG=1`. At default LNC2, nkilib's gather fails at B=1 (`index size (1) must be divisible by num_shards (2)`). | compile error, 2026-12-09 |
| LNC1 exposes 8 NeuronCores sharing HBM in pairs (0-1, 2-3, 4-5, 6-7). A process must own both cores of a pair (`NEURON_RT_VISIBLE_CORES=0-1`). | serve logs & prefill timing, 2026-12-09/10 |
| All-core HBM roof: 1 core alone 622 GB/s, 2 cores of a pair 320 GB/s each, all 8 cores 311 GB/s each (2.49 TB/s chip). Measure with every core copying at once. | `scripts/probe/hbm_roof.py`, 2026-12-11 |
| `nki.execute` writes `$NKI_ARTIFACTS_DIR/kernel.neff`, then raises `ImportError` (no nrtpy in container); Rust `nrt` runs the NEFF. | every compile |
| NKI parses kernel source from a `.py` file; generated kernels must be written to disk and imported. | `device.py:layers_source` |
| Collective NEFFs require `NEURON_RT_ROOT_COMM_ID` (`127.0.0.1:<port>` on one node) and concurrent first-execution across all rank threads (serial scheduling deadlocks CCOM bootstrap). | commit `d8918d5`, T034 |
| At LNC1 with `NKI_LNC1_SHARED_HBM=1`, `nl.shared_hbm` is shared across paired cores — two TP ranks overwrite each other's intermediates. Use private `nl.hbm` (enforced by `usmith lint`). | 1-layer TP4 runner, T015 |
| 8-rank 8 KB all-reduce: 8-11 us idle, 21-33 us when weight DMAs run concurrently. HBM store+reload of an 8 KB tile costs ~15 us on critical path. | 4-layer TP8 profile, 2026-12-11 |
| nkilib block-KV shrinks page length to fit 128-partition multiples (e.g. 1536 ctx -> 4-token blocks, slower than 2048 ctx at 16-token blocks). Time every context variant. | T033, 2026-12-11 |

## Composing nkilib kernels in one NEFF

| Fact | Evidence |
|---|---|
| Mainline `attention_block_tkg` / `mlp` hardcode DMA names (`qkv_w_sb_block_0`, `mlp_`); multi-layer fusion requires `nkilib.models.gpt_oss.c128_giga_kernel` with `set_dma_name_scope`. | T004 |
| Cap both attention and MLP at explicit `SbufManager(0, 200 KiB)` (auto SBUF gives `NCC_EGCA111`; full SBUF gives `NCC_INLA001`). | T005 |
| Call `reset_trace_state()` per layer: the fork memoizes block-table index tiles in SBUF (`_ABT_CACHE`) that the next layer overwrites. | T004, T006 |
| In-kernel KV write takes `kv_cache_update_idx` shape `(B*HKV, 1)` uint32 (`staged.rs:DERIVED_INPUTS`). Attention returns `(B, H)`; MLP expects `(B, 1, H)`. | `staged.rs`, compile error |
| `_rearrange_indices_for_batched_dma` collides at 64-token prefill chunks when called >1x per layer; wrap only around prefill trace (vendor, never patch site-packages). | fork source |
