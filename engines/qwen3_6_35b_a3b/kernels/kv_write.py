"""Paged KV-cache row write in NKI (indirect DMA store).

``kv_write(k_new, v_new, slots, k_cache, v_cache)`` writes one row per slot and
returns the updated caches. K and V are separate [num_slots, head_dim] row
arrays per rank (the 2 replicated KV heads live on 4 ranks each, one head per
rank).
"""
from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl


def _store_rows(dst_cache, src_rows, slots, rows: int, d: int):
    k_tile = nl.tile_size.pmax
    d_tile = nl.tile_size.psum_fmax
    for r0 in nl.sequential_range(0, rows, k_tile):
        r_valid = min(k_tile, rows - r0)
        idx = nl.ndarray((r_valid, 1), dtype=slots.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=idx, src=slots.ap(pattern=[[1, r_valid], [1, 1]], offset=r0))
        for c0 in nl.sequential_range(0, d, d_tile):
            c_valid = min(d_tile, d - c0)
            tile = nl.ndarray((r_valid, c_valid), dtype=src_rows.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=tile, src=src_rows.ap(pattern=[[d, r_valid], [1, c_valid]],
                                                    offset=c0 + r0 * d))
            nisa.dma_copy(dst=dst_cache.ap(pattern=[[d, r_valid], [1, c_valid]], offset=c0,
                                           vector_offset=idx, indirect_dim=0),
                          src=tile)


@nki.jit
def kv_write(k_new, v_new, slots, k_cache, v_cache):
    """k_new/v_new [rows, D], slots [rows] int32; caches [num_slots, D] updated in place."""
    rows, d = k_new.shape
    _store_rows(k_cache, k_new, slots, rows, d)
    _store_rows(v_cache, v_new, slots, rows, d)
    return k_cache, v_cache
