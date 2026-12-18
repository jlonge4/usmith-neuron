# Handoff to the trn2 agent: ragged mixed step (Qwen3.6-35B-A3B)

From: CPU agent (no Neuron hardware), 2026-12-18. Branch `qwen36-mixed-kernels` (off `main` 8e55e47):
61ace96 (ragged attention), aa7a77c (ragged DeltaNet, one switch), plus this note.

**Status: numerically correct in the NKI simulator only, and both programs compile on CPU. Nothing has
run on a device. No performance claim of any kind.** Comparisons against vllm-neuron stay BF16 with a
matched serving config.

## What changed

The mixed program (`kernels/mixed_step.py`, one chunk + B decode rows per NEFF) used to run the chunk and
the decode rows through separate bodies inside each mixer. `impl="ragged"` (now the default; env
`USMITH_Q36_MIXED=ragged|split`, `split` = the old bodies, unchanged) runs each mixer as one pass:

* **Attention** (`usmith/kernels/ragged_attention.py`, model-agnostic: any GQA ratio, head_dim <= 512,
  token- or head-major paged caches, block a multiple of 8, scale, sliding window; Qwen3.6 calls it with
  `kv_heads=1, kv_layout="token"`): the vllm-neuron fork's mixed-step kernel
  (jlonge4/vllm-neuron `mixed-fused-attn` e9561ca, `ragged_attention.py`) ported to head_dim 256 (every
  D-on-partitions operand cut into 128-partition slices), one kv head, LNC1 (no two-core split),
  static chunk rows, decode items packed in 128-row tiles. Every key is read from the paged caches through
  each sequence's page table, so all new K/V rows are written first (`attention_ragged_body` in
  `mixed_attention.py`). Tables are built once per step on device by `ragged_tables`.
* **DeltaNet** (`gdn_ragged_body` in `mixed_gdn.py`): one causal conv over
  `[chunk state | chunk | row 0 state | x0 | row 1 state | x1 | ...]`, then the chunk's gdn_cte and the
  decode rows' gdn_tkg_heads, with decode states slot -> SBUF -> slot in place.
* **New entry inputs** for programs with attention layers: `block_table` (the chunk's page table,
  `[1, max_pages_per_seq]`) and `block_tables` (`[B, max_pages_per_seq]`), placed after `sin_table`. Both
  names are already in `staged.rs` `ENGINE_INPUTS`, and a program that declares `block_table` receives it
  as is (`input_key`). No executor change was made: **check this on the device before trusting it.**

## What was validated (CPU, simulator target trn2, `pytest --timeout 60`)

| test | result |
|---|---|
| `tests/test_ragged_attention_kernel.py` (6 synthetic configs: MHA/GQA/MQA, D 64-256, both layouts, block 16/32, windows) | rel L2 <= 4.3e-3; mutations (kv head, layout, window +1, scale, item map) all fail it |
| engine `tests/test_ragged_attention.py` (5 kernel cases) | rel L2 <= 2.3e-3 vs NumPy. Cases: prior 100 (not page aligned), C=1024 B=8, 2 chunk + 2 decode folds (4096 keys), P^T by DMA and by PE. Mutations (mask +1, prior -1, swapped pages) all fail it |
| `test_ragged_attention_layer` (pad rows, 2 layers in one program) | y <= 2.9e-3, new K/V rows exact |
| `tests/test_ragged_gdn.py` (B=8, B=1..3, padded chunks n=100 / n=2, C=256) | chunk y <= 5.0e-3, decode y <= 3.2e-3, decode rec <= 8.4e-4, conv states bit-exact, unowned slots intact |
| `test_ragged_gdn_rollout_256_steps` at 64 steps (`USMITH_SIM_ROLLOUT=1 USMITH_SIM_ROLLOUT_STEPS=64`) | flat, except decode rec 1.75e-3 -> 3.0e-3 (1.21x per quarter). The existing decode kernel gives the identical numbers on the same inputs |
| `test_mixed_step_mixers[g]`, `[a]` (TP2, whole program without MoE) | pass; errors equal to `split` to 3 digits |
| `test_validate_gdn` (6 cases), qwen4 `test_gdn_sigmoid_gate` (refactor regression) | pass |
| CPU compile (`compile_cpu --kernel mixed_a / mixed_g`, C=1024 B=8, prior 128) | NEFF 797 KB in 44 s / 904 KB in 36 s |

## Not validated (your list)

1. `test_mixed_step` **with MoE** (`[kinds0]`, `[kinds1]`) under ragged: its 128-expert weights alone outlast
   60 s on the 1 GB CPU box, so it never ran. Run both impls.
2. **256-step rollout**: `USMITH_SIM_ROLLOUT=1 pytest -s engines/qwen3_6_35b_a3b/tests/test_ragged_gdn.py -k rollout`
   (~3.5 min, no 60 s timeout). Watch decode rec against the 5e-3 bound.
3. **Device numerics**, ragged vs split on the same box: 1-layer g and a mixed NEFFs, then 40 layers. Check
   h, every state, the K/V rows and the next tokens. Then a serve-test with realistic routing (T031: nrt_time_tp
   zero-fills inputs).
4. **Engine wiring**: confirm the executor writes `block_table` / `block_tables` into the mixed NEFF, with
   matching byte sizes (`[1, 128]` / `[B, 128]` int32 at max_pages_per_seq 128).
5. **Compile variants not yet built**: the real prior bucket of the device export (the plan's chunk folds come
   from `prior_max_c`), and a decode context in (2048, 3072]. A 3072-key decode fold uses 6 fp32 score banks
   plus the O^T and P^T PSUM tiles; the fork hit NCC_ILMM003 near this edge at d=128.
6. **Performance**: mixed:8 C=1024 `nrt_time_tp` median (>= 5 runs after warmup), ragged vs split on the same
   box, then serve c=1/4/8 at the campaign's ISL/OSL. Log it with `usmith tactic add` (kept or dropped,
   `--predicted-ms` from `usmith entitle`). Until then the campaign's mixed number is the split path's 175 ms.

## Risks to look at first

* Page-table padding: entries past a sequence's pages must be valid page ids. The engine pads with 0, the
  scratch page; those keys sit past every row's position and are masked.
* Slot ids are not range-checked: a negative slot passed the simulator silently in a test bug.
* The fork's P^T DMA-vs-PE heuristic (`p_dma`: chunk P bytes vs decode KV bytes) is untuned for these shapes.
* `ragged_tables` issues about B x folds small page-id DMAs once per step (shared by all 10 attention layers).
* The fork's own TP8 result is prior art for serving: ragged mixed won TTFT at >= 8 users but had ITL p99
  spikes of 155-199 ms, because decode rows wait for a 4096-token chunk step. Chunk size matters here too.
