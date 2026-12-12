# Device facts and rules (trn2)

Facts measured or observed on a trn2.3xlarge with the Neuron SDK 2.34 container (NKI 0.8, nkilib).
Each fact names its evidence. An entry without evidence does not go here. It goes in STATUS
under open questions.

## Host and runtime

| Fact | Evidence |
|---|---|
| Compile and serve at LNC1: `NEURON_LOGICAL_NC_CONFIG=1`. At the default LNC2, nkilib's gather fails at B=1: `index size (1) must be divisible by num_shards (2)`. | compile error, 2026-12-09 |
| LNC1 exposes 8 NeuronCores. Cores share HBM capacity in pairs: core 1 failed to allocate while core 0 held 17 GB; core 4 worked. | serve logs, 2026-12-09 |
| A process must own both cores of an HBM pair: with `NEURON_RT_VISIBLE_CORES=0` alone, loading a NEFF fails with `TDRV:tdrv_scratchpad_model_init current process does not own all physical cores on HBM, while enabled optimizations assume otherwise`. Use `NEURON_RT_VISIBLE_CORES=0-1` and run on core 0. | prefill stage timing, 2026-12-10 |
| HBM roof: measure it with every core copying at once. One core alone reached 622 GB/s (read + write) and both cores of an HBM pair 320 GB/s each; all 8 cores 311 GB/s each (2.49 TB/s for the chip). A one-core roof overstates a TP8 floor by 2x. | `scripts/probe/hbm_roof.py` copy probe on 1, 2, 4, 8 cores, 2026-12-11 |
| `nki.execute` writes `$NKI_ARTIFACTS_DIR/kernel.neff`, then raises ImportError because nrtpy is not in the image. That is expected: the Rust `nrt` executor runs the NEFF. | every compile |
| NKI parses kernel source from a file. A generated kernel (for example one with a per-layer argument list) must be written to a `.py` file and imported. | `device.py:layers_source` |
| libnrt refuses a collective NEFF unless `NEURON_RT_ROOT_COMM_ID` is set. On one node use `127.0.0.1:<port>`. | commit d8918d5 |
| One engine process has one LNC setting (`NEURON_LOGICAL_NC_CONFIG`): every NEFF it loads (prefill and decode) must be compiled at that LNC. | engine design |
| At LNC1 with `NKI_LNC1_SHARED_HBM=1`, a `nl.shared_hbm` tensor is one buffer for both cores of an HBM pair (0-1, 2-3, ...). Two TP ranks on one pair overwrite each other's `shared_hbm` intermediates: nkilib's gpt_oss `attention_block_tkg` fork keeps its attention output, folded positions and KV indices there, so TP4 at LNC1 gave one correct and one wrong rank per pair, varying run to run. Private `nl.hbm` is per core. TP across paired cores at LNC1 needs kernels with no `shared_hbm` intermediates. | 1-layer TP4 device runner, 2026-12-10 |
| Each NEFF launch per step costs time: merging a step's NEFFs into fewer launches is a direction to measure (one campaign saved 0.1 ms per launch removed). | campaign TACTICS |
| An 8-rank all-reduce of 8 KB per rank takes 8-11 us when nothing else uses DMA, and 21-33 us when weight loads run beside it (the collective shares the DMA engines). The compiler hoists independent weight loads into the collective's window. | 4-layer TP8 decode profile, CcOp vs DmaPacketAggregated windows, 2026-12-11 |
| A kernel output stored to HBM and reloaded by the next op costs about 15 us on the critical path for an 8 KB tile (the store starts about 5 us after it is issued, then the reload). | same profile, MLP output before its all-reduce |
| A collective NEFF's first execution runs the communicator bootstrap inside every rank's execute call. Scheduling ranks one at a time from one thread deadlocks it; run the first execution from all rank threads at once. | async runtime attempt, 2026-12-11 |
| nkilib block-KV attention needs blocks per row to be a multiple of 128 partitions and shrinks the page to fit; a context that forces a small block (1536 tokens: 4-token blocks) was slower than a longer context with 16-token blocks. Time every context variant. | decode context variants, 2026-12-11 |

## Entitlement on the host you run on

The campaign target (`campaign.yaml: hardware`) can differ from the Phase 0 host. Compute floors
for the host you run on, from the factory. Do not do this math by hand:

```
usmith entitle campaigns/<c> --bucket 1 --kv-len 2048 --hardware trn2-lnc1 --tp 1
```

`roofs.json` names the hardware it was measured on. It applies only to that hardware.

Attribute a 1-layer profile from the factory too: `usmith attribute <c> --profile-dir <parquet>
--map engines.<e>.profile_map:LAYER0`. The engine maps library source files to step nodes. The
check that must hold: every byte the profile reads is attributed, and bytes above a node's Q are
extra traffic.

## Composing nkilib kernels in one NEFF

Facts from putting all decoder layers of a model in one NEFF with nkilib's transformer kernels.

| Fact | Evidence |
|---|---|
| Mainline `attention_block_tkg` uses fixed DMA names (for example `qkv_w_sb_block_0`), and mainline mlp uses the fixed prefix `mlp_`. Two layers in one kernel give duplicate-name errors. The gpt_oss giga-kernel fork (`nkilib.models.gpt_oss.c128_giga_kernel`) names DMAs through `set_dma_name_scope`. | campaign TACTICS |
| A compiler-allocated (auto) SBUF manager for attention next to mlp's fixed 200 KiB manager gives `NCC_EGCA111` at one layer. An explicit manager over all of SBUF gives `NCC_INLA001`. Capping both attention and mlp at an explicit `SbufManager(0, 200 KiB)` compiles. | campaign TACTICS |
| The fork memoizes block-table index tiles in SBUF (`_ABT_CACHE`). The next layer's managers overwrite them. Without `reset_trace_state()` at the start of each layer, layer 2 onward does an out-of-bounds indirect DMA on device. | campaign TACTICS |
| The fork's in-kernel KV write takes `kv_cache_update_idx` of shape (B*HKV, 1), uint32: per-head rows into the cache viewed as `[pages*heads*page_size, d]` (the executor's derived `kv_rows`). | `rust/usmith-serve/src/executor/staged.rs` DERIVED_INPUTS |
| The attention block returns `(B, H)`. mlp needs `a.reshape((B, 1, H))`. | compile error |
| For a 2048-token bucket the kernel prints `reducing block length 32->16` and halves its block length internally. | compile log |
| In the fork, `_rearrange_indices_for_batched_dma` names its DMA `v_idx_deinterleave_store_g{G}_n{N}` with no per-call index. At a 64-token prefill chunk it runs more than once per layer, so the names collide. Wrap it only around the prefill trace. Never patch site-packages. | fork source |

## Kernels that carry state between steps

A kernel whose output state is read back on the next step (a linear-attention or Gated DeltaNet
recurrent state, a short-conv history, a KV cache it writes itself) is validated over **at least 256
consecutive steps, each fed its own previous state**, not one step. A one-step check cannot see error
that compounds: a decay that is 0.5% off passes a one-step test and drifts several-fold over a reply.

```
from usmith.kernels.rollout import rollout, assert_no_drift
errs = rollout(kernel_step, ref_step, state0, inputs)   # step(state, x) -> (out, new_state)
assert_no_drift(errs, max_rel=...)                       # bounded late error, no growth (tests/test_rollout.py)
print(errs.summary())                                    # put this line in the step comment / TACTICS lesson
```

Run it in `nki.simulate` before the device, and again on the device with the kernel's real dtypes.
Keep recurrent state fp32 end to end, including any SBUF staging, unless the model's reference is not fp32.

## Rules for agents on a shared host

* Agent worktrees are created from `main`. Before working, check out the campaign branch head
  (`git checkout -B <name> <sha>`).
* Run every kernel in the NKI simulator on the host first (`nki.simulate(kernel)(*numpy_args)`, or
  the multi-rank simulator for collectives), checked against NumPy, before compiling it for the device.
  A device compile takes 2 to 10 minutes. The simulator catches shape, dtype, naming and SBUF errors.
  Simulate 1 and 2 layers at real shapes, not 36: full-size CPU simulation is slow.
* Never modify site-packages or a clone that other agents copy from. Vendor any patched module
  into your own working copy.
* Each agent gets named NeuronCores (`NEURON_RT_VISIBLE_CORES`) and its own server port. Cores
  share HBM in pairs (above), so give an agent both cores of a pair or neither. On the host, the agent
  runs `usmith lease acquire --cores <pair> --port <p> --owner <name>` before its first device run and
  `usmith lease check --owner <name>` before each one; a lease on one core reserves its pair neighbour.
  `usmith lease release` when done.
* `pkill -f` / `pgrep -f` match the shell command that runs them. Use a bracket pattern
  (`"manifest[.]json"`) so the command does not match itself.
* `/dev/shm` is RAM. It counts toward the host's memory cap together with every process, and going
  over the cap kills the whole host and its `/dev/shm` (a trn2.3xlarge desktop has a 117.9 GiB cap;
  two hosts were lost this way: a 16 GB model plus engine directories in `/dev/shm` while a weight
  export (~45-50 GB RSS) and a second build ran at once). Run one weight export or engine build at a
  time, and lease its memory first: `usmith lease acquire --owner <name> --cores "" --mem-gb <peak>`.
  Delete NEFF and engine directories you no longer need.
* Large files (weights, NEFF directories, logs over a few MB) go on local disk, not in `/dev/shm` (RAM, see
  above) and not in a home directory that syncs to object storage. Commit code and copy small results off
  the host as you go.
* Verify every number an agent reports against its primary evidence (profile row, benchmark JSON,
  timing output) before recording it. A per-phase table must sum to the measured total.
