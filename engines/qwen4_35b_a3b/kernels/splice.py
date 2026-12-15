"""Embedding gather with image rows spliced in (image prompts, campaign qwen4-35b-a3b-vision).

``embed_splice(embed, tokens, enc_cache, image_slots)`` -> [K, D]: row k is ``embed[tokens[k]]``, except
where ``image_slots[k]`` is a row of the encoder cache ``enc_cache`` [R, D] (an image placeholder position),
where it is that cache row. Text and pad rows carry ``image_slots = R`` (out of range).

Per 128-row tile and 2048-column block: one indirect DMA loads the embedding rows into SBUF, a second
indirect DMA loads the cache rows over them with ``oob_mode.skip``, so out-of-range slots leave the
embedding row untouched (no arithmetic on any row: a text-only step gives the plain gather bit for bit),
then one store. Same structure as nkilib ``experimental/misc/gather`` (LNC1, no sharding).
"""
from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl
from nki.isa.constants import oob_mode

P = 128
D_TILE = 2048


def embed_splice_body(embed, tokens, enc_cache, image_slots, out, tag="spl"):
    """Write the spliced rows into ``out`` [K, D] (HBM)."""
    K, D = out.shape
    for t in nl.affine_range((K + P - 1) // P):
        k0 = t * P
        kv = min(P, K - k0)
        tok = nl.ndarray((kv, 1), dtype=tokens.dtype, buffer=nl.sbuf, name=f"{tag}_tok{t}")
        nisa.dma_copy(dst=tok, src=tokens.ap(pattern=[[1, kv], [1, 1]], offset=k0))
        slot = nl.ndarray((kv, 1), dtype=image_slots.dtype, buffer=nl.sbuf, name=f"{tag}_slot{t}")
        nisa.dma_copy(dst=slot, src=image_slots.ap(pattern=[[1, kv], [1, 1]], offset=k0))
        for j in nl.affine_range((D + D_TILE - 1) // D_TILE):
            d0 = j * D_TILE
            dv = min(D_TILE, D - d0)
            rows = nl.ndarray((kv, dv), dtype=embed.dtype, buffer=nl.sbuf, name=f"{tag}_rows{t}_{j}")
            nisa.dma_copy(dst=rows, src=embed.ap(pattern=[[D, kv], [1, dv]], offset=d0, vector_offset=tok,
                                                 indirect_dim=0), oob_mode=oob_mode.error)
            nisa.dma_copy(dst=rows, src=enc_cache.ap(pattern=[[D, kv], [1, dv]], offset=d0, vector_offset=slot,
                                                     indirect_dim=0), oob_mode=oob_mode.skip)
            nisa.dma_copy(dst=out[nl.ds(k0, kv), nl.ds(d0, dv)], src=rows)
    return out


@nki.jit
def embed_splice(embed, tokens, enc_cache, image_slots):
    """Standalone entry (tests): returns the spliced rows [K, D]."""
    out = nl.ndarray((tokens.shape[0], embed.shape[1]), dtype=embed.dtype, buffer=nl.shared_hbm)
    return embed_splice_body(embed, tokens, enc_cache, image_slots, out)
