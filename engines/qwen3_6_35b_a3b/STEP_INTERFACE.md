# Proposed step-kernel interface (Qwen3.6-35B-A3B, TP8, LNC1)

What the Rust engine (`rust/usmith-serve`) and `usmith export` (`usmith/runtime/export_qwen36.py`)
provide to the step NEFFs, and what they expect back. The step kernel must match this, or this file
and the export change together. Per-rank weight layouts are in the `export_qwen36.py` docstring; they
are checked against the goldens in `tests/test_qwen36_export.py`.

## Programs and names

* One NEFF per program: `decode:1`, `decode:8`, `prefill:1024`, `prefill:2048`, `prefill:3072`, and
  one `mixed:8` (chunk = the first `buckets.mixed` entry, 1024; the engine runs one mixed chunk size).
  Files: `neff/step_<phase>_<bucket>.neff` next to the manifest.
* NEFF argument names are the manifest names: resident tensors (`embed`, `lm_head`, `norm`,
  `l{i}_wqkv`, ..., `l{i}_conv_state`, `l{i}_k_cache`, ...), step inputs, and derived inputs.
  No `bind` except `output_0 -> next_tokens`: `next_tokens` (int32) must be the first returned tensor
  that is not an aliased argument.
* `next_tokens` rows: decode `[B]` (row j = decode row j); prefill `[1]` (the chunk's last real row);
  mixed `[1 + B]` (the chunk's token first, then the B decode rows).

## Step inputs (int32 unless noted)

| name | decode:B | prefill:C | mixed:B (chunk C) |
|---|---|---|---|
| `tokens`, `positions`, `slots` | `[B]` | `[C]` | `[C + B]`, chunk rows first |
| `block_tables` | `[B, 128]` | | `[B, 128]` (decode rows) |
| `block_table` | | `[128]` | `[128]` (the chunk) |
| `seq_lens` | `[B]` (= position + 1) | `[1]` = chunk start + real rows | `[1]`, the chunk |
| `state_slots` | `[B]` | | `[B]` |
| `state_slot` | | `[1]` | `[1]` |

Derived inputs (`paged_kv` with `heads = 1`, `page_size = 32`; `staged.rs` computes them):
`positions_f32`, `block_tables_hm`, `kv_rows`, and for prefill and mixed (`prior = 4096`)
`prior_rows [4096]`, `prior_len [1]` f32 (the chunk start), `last_row [1]` (index of the chunk's last
real row).

Padded rows: decode rows past the real ones have token 0, position 0, KV slot 0 (scratch page) and
state slot 0. Chunks are back-padded: rows `[0, n)` are real with `n = seq_lens[0] - positions[0]`
(= `last_row + 1`); pad rows continue the positions and write KV slot 0.

## Per-sequence DeltaNet state (30 layers, per rank)

| tensor | shape | dtype |
|---|---|---|
| `l{i}_conv_state` | `[S, 1024, 3]` | bf16 |
| `l{i}_rec_state` | `[S, 4, 128, 128]` | fp32 |

`S = 9` (largest decode bucket + 1; `usmith export --state-slots` overrides). Kind `seq_state` in the
manifest. The kernel must:

1. Read decode row j's state at slot `state_slots[j]` and the chunk's at slot `state_slot[0]`, and
   write the new state back to the same slot, in place: return each `l{i}_conv_state` and
   `l{i}_rec_state` as an aliased argument (`<name>.must_alias_input` + output `<name>`), like the KV
   cache. The fused `gdn_mixed_mixer` today takes per-row states `[B, C_r, 3]` / `[B*Hv_r, 128, 128]`
   and `[C_r, 3]` / `[1, Hv_r, 128, 128]`, so the step kernel gathers by slot before it and scatters
   after it (indirect DMA on the leading axis).
2. Treat slot 0 as scratch: padded decode rows read and write it, possibly several rows in one step.
   Its contents are never read for a real row.
3. Leave the state untouched by chunk pad rows: after the step, `conv_state` holds the last 3
   pre-conv qkv rows of the real rows (oldest in column 0; with fewer than 3 real rows, the newest
   rows of the previous state shift left), and `rec_state` is the state after real row `n - 1`.
4. Not zero anything itself: the engine zeroes a slot's row of every `seq_state` tensor on every
   rank (host writes) when it admits a request, before that request's first chunk runs. A chunk with
   `prior_len = 0` therefore always starts from a zero state.
5. Rely on one sequence per slot per step: the engine never puts two real rows of one step on the
   same slot, and a request keeps its slot for its whole life (all chunks and decode steps).

`conv_state` channel order is the `l{i}_wqkv` column order (q of the rank's 2 key heads, k of the
same heads, v of its 4 value heads). `rec_state[h]` is `[dk, dv]` with `o = S^T q` (as
`engines/qwen38_27b/mixed_gdn_ref.py`).

## KV cache (10 attention layers, per rank)

`l{i}_k_cache`, `l{i}_v_cache`: `[num_pages * 32, 1, 256]` bf16 (65,536 rows), kind `state`, one
replicated KV head per rank (head `rank // 4`). Row of a token = its KV slot (`slots`).

## Weights the kernel reads (rank r, layer i)

bf16 except where the checkpoint stores fp32 (the hub checkpoint is bf16 throughout). `[in, out]`
for every linear.

* `embed [248320, 2048]` (full, replicated), `lm_head [2048, 31040]` (vocab rows `r*31040 ...`),
  `norm [2048]`; `l{i}_ln1`, `l{i}_ln2 [2048]`. RMSNorms here apply `(1 + w)`.
* DeltaNet: `wqkv [2048, 1024]`, `conv_w [1024, 4]`, `wz [2048, 512]`, `wb`, `wa [2048, 4]`,
  `dt_bias`, `a_log [4]`, `norm_w [128]` (applied as `w`, no `+1`), `w_out [512, 2048]` (partial sum).
* Attention: `wqgate [2048, 1024]` (2 heads, each `[q 256 | gate 256]`), `wk`, `wv [2048, 256]`,
  `wo [512, 2048]` (partial sum), `q_norm`, `k_norm [256]`.
* MoE: `router [2048, 256]`, `w_gu [256, 2048, 2, 64]` (`moe_tkg` expert_gate_up_weights, gate then
  up, 512 KB contiguous per expert), `w_d [256, 64, 2048]` (expert_down_weights, 256 KB contiguous per
  expert), `w_sgu [2048, 128]` (shared `[gate 64 | up 64]`), `w_sd [64, 2048]`, `w_sgate [2048, 1]`.
