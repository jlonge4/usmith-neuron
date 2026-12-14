# Qwen3-8B engine: measured facts

Model-specific results from the qwen3-8b-latency campaign (trn2.3xlarge, TP1, one NeuronCore at
LNC1). Hardware and library facts that apply to any engine are in `methodology/DEVICE.md`.

| Fact | Evidence |
|---|---|
| Decode step 42.2 ms with prep + all 36 layers + head as 3 NEFFs, vs 49.6 ms with 74 NEFFs. | TACTICS T004, `campaigns/qwen3-8b-latency/bench/` |
| Host time per decode step 6.9 µs (p50), 0.14% of a 42.25 ms step. | `campaigns/qwen3-8b-latency/bench/v1_mega_tp1_stats.json` |
| Decode bound at TP1 with the one-core 648 GB/s roof (2026-12-09): 23.8 ms (`usmith entitle campaigns/qwen3-8b-latency --bucket 1 --hardware trn2-lnc1 --tp 1`). | factory output |
| Production 1-layer decode NEFF: 1064.2 µs, 394.35 MB read. `usmith attribute` with `profile_map.py:LAYER0` attributes 394.27 MB. Each node's bytes equal its Q within 0.1% (qkv 50.3, attn 8.4, o_proj 33.6, gate_up 201.3, down 100.7 MB). The gap is achieved bandwidth: 371 GB/s. | profile of the 1-layer build, 2026-12-10 |
| The in-kernel KV slot write costs 2 x ~1.2 µs (2 KB K and V per layer). | same profile, attention_block_tkg.py:3124, :3166 |
| nkilib mlp TKG at an SbufManager over 200 KiB does not compile (tried 512 to 576 KiB): its weight-tile ring fills the manager, and the activation buffer then lands past the 512 KiB partition limit. | MLP direction, 2026-12-10 |
| In the gpt_oss fork's qkv_tkg.py:1565-1567 the space check multiplies the partition dim (BxS) into the bytes needed, while alloc_stack charges per partition (allocator.py:388). Prefill at BxS=64 fails the assert at :1578 even though the space exists. | nkilib source |
| Mainline `attention_block_tkg` / `mlp` hardcode DMA names (`qkv_w_sb_block_0`, `mlp_`); multi-layer fusion uses `nkilib.models.gpt_oss.c128_giga_kernel` with `set_dma_name_scope`, explicit `SbufManager(0, 200 KiB)`, and `reset_trace_state()` per layer (its `_ABT_CACHE` SBUF memo otherwise causes out-of-bounds indirect DMA from layer 2 on). | TACTICS T004–T006 |
| The gpt_oss `attention_block_tkg` fork keeps attention output, folded positions and KV indices in `nl.shared_hbm`, causing paired LNC1 TP ranks to overwrite each other unless traced under `_private_shared_hbm`. | 1-layer TP4 runner, TACTICS T015 |
| The fork's block-KV path requires blocks/row to be a multiple of 128 partitions: at 2048 context it prints `reducing block length 32->16`, and at 1536 context shrinks block length to 4 (slower at B=8 than 2048). `_rearrange_indices_for_batched_dma` collides at 64-token prefill chunks when called >1x/layer (wrap only around prefill trace). | compile logs, TACTICS T033, fork source |
