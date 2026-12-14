"""Fused mixed full-attention mixer (decode rows + one prefill chunk), pre-o_proj.

Inputs are the already-projected q|gate, k and v for the chunk and the decode
rows (the linear projections are separate nodes). The kernel does qk norm +
partial rotary, writes K/V into the paged caches, gathers the prefix from the
cache, runs ``attention_cte`` (prefix + causal chunk, and one call per decode
row), and applies the sigmoid output gate.

The gate epilogue runs as its own child kernel (``epilogue_into``) writing
straight into the parent's output buffer. ``attention_cte`` returns
``[Hq, rows, D]`` in private HBM; reading that buffer with a strided-column DMA
straight into ``[rows, Hq*D]`` silently corrupts rows 1+ (row 0 stays correct),
and ``reshape`` on it is C-order, i.e. head-major. Staging it into a buffer the
caller owns and gating there is correct; doing that inline in this kernel is
also correct only when the staging buffers are returned, which is why the
epilogue is a separate child. See TACTICS T006.

Real TP8 per-rank shapes: Hq=2, one replicated KV head, d=256, rotary 64.
"""
from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl

from engines.qwen3_6_35b_a3b.kernels.kv_write import kv_write
from engines.qwen3_6_35b_a3b.kernels.qk_norm_rope import qk_norm_rope_gated
from usmith.kernels.nki_utils import private_shared_hbm


def _qk(qgate, k, q_w, k_w, cos, sin, eps, tag):
    return qk_norm_rope_gated(qgate, k, q_w, k_w, cos, sin, eps, tag)


def _kv(k, v, slots, kc, vc):
    return kv_write(k, v, slots, kc, vc)


def _gather(cache, idx):
    from nkilib.experimental.misc.gather import gather
    with private_shared_hbm():
        return gather(cache, 0, idx)


def _attn(q, k_active, v_active, k_prior, v_prior, prior_len, scale, chunk):
    from nkilib.core.attention.attention_cte import attention_cte
    with private_shared_hbm():
        return attention_cte(q, k_active, v_active, scale=scale, causal_mask=True, tp_k=True,
                             k_prior=k_prior, v_prior=v_prior, prior_used_len=prior_len)


def _epilogue(o, gate, out, staged, flat, a_tile, g_tile, rows, hq, d):
    """out[rows, hq*d] = token_major(o[hq, rows, d]) * sigmoid(gate), written in place.

    Three steps: a same-shape staging copy out of the nested attention result,
    one strided DMA per head into token-major order, then the gate in SBUF tiles.
    The caller allocates ``staged``/``flat``/``a_tile``/``g_tile`` up front so no
    allocation happens inside the decode loop (whose iterations are unrolled, and
    every allocation needs a unique name).
    """
    for h in nl.affine_range(hq):
        nisa.dma_copy(dst=staged[h, 0:rows, 0:d], src=o[h, 0:rows, 0:d])
    for h in nl.affine_range(hq):
        nisa.dma_copy(dst=flat[0:rows, h * d:(h + 1) * d], src=staged[h, 0:rows, 0:d])
    for s0 in nl.affine_range(0, rows, 128):
        tile = min(128, rows - s0)
        nisa.dma_copy(dst=a_tile[0:tile, 0:hq * d], src=flat[s0:s0 + tile, 0:hq * d])
        nisa.dma_copy(dst=g_tile[0:tile, 0:hq * d], src=gate[s0:s0 + tile, 0:hq * d])
        nisa.activation(g_tile[0:tile, 0:hq * d], op=nl.sigmoid, data=g_tile[0:tile, 0:hq * d])
        nisa.tensor_tensor(a_tile[0:tile, 0:hq * d], a_tile[0:tile, 0:hq * d], g_tile[0:tile, 0:hq * d], nl.multiply)
        nisa.dma_copy(dst=out[s0:s0 + tile, 0:hq * d], src=a_tile[0:tile, 0:hq * d])


@nki.jit
def attention_mixed_mixer(qgate_c, k_c, v_c, slots_c, prior_idx_c, prior_len_c,
                          qgate_d, k_d, v_d, slots_d, prior_idx_d, prior_len_d,
                          q_w, k_w, cos_c, sin_c, cos_d, sin_d,
                          k_cache_c, v_cache_c, k_cache_d, v_cache_d,
                          chunk: int, bsz: int, hq: int, d: int, prior_c: int, prior_max: int):
    """Returns y_chunk, y_dec, then the updated caches (in-place aliases).

    Positions enter only through the precomputed ``cos_*``/``sin_*`` tables.
    """
    scale = d ** -0.5
    dt = qgate_c.dtype
    y_c = nl.ndarray((chunk, hq * d), dtype=dt, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    y_d = nl.ndarray((bsz, hq * d), dtype=dt, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    q_cte_c = nl.ndarray((hq, chunk, d), dtype=dt, buffer=nl.hbm, name="qc")
    stage_c = nl.ndarray((hq, chunk, d), dtype=dt, buffer=nl.hbm, name="sc")
    flat_c = nl.ndarray((chunk, hq * d), dtype=dt, buffer=nl.hbm, name="fc")
    tile_c = nl.ndarray((128, hq * d), dtype=nl.float32, buffer=nl.sbuf, name="tc")
    gtile_c = nl.ndarray((128, hq * d), dtype=nl.float32, buffer=nl.sbuf, name="tcg")

    # chunk: qk prep, cache write, prefix gather, attention, gated epilogue
    q_c, kq_c, gate_c = _qk(qgate_c, k_c, q_w, k_w, cos_c, sin_c, 1e-6, "c")
    _kv(kq_c, v_c, slots_c, k_cache_c, v_cache_c)
    for h in nl.affine_range(hq):
        nisa.dma_copy(dst=q_cte_c[h, 0:chunk, 0:d], src=q_c[0:chunk, h * d:(h + 1) * d])
    pk_c = _gather(k_cache_c, prior_idx_c).reshape((1, prior_c, d))
    pv_c = _gather(v_cache_c, prior_idx_c).reshape((1, prior_c, d))
    o_c = _attn(q_cte_c, kq_c.reshape((1, chunk, d)), v_c.reshape((1, chunk, d)),
                pk_c, pv_c, prior_len_c.reshape((1,)), scale, chunk)
    _epilogue(o_c, gate_c, y_c, stage_c, flat_c, tile_c, gtile_c, chunk, hq, d)

    # decode rows: one attention call per row (different prior lengths)
    attention_decode_body(qgate_d, k_d, v_d, slots_d, prior_idx_d, prior_len_d, q_w, k_w, cos_d, sin_d,
                          k_cache_d, v_cache_d, y_d, bsz, hq, d, prior_max, "d")
    return y_c, y_d, k_cache_c, v_cache_c, k_cache_d, v_cache_d


def attention_decode_body(qgate_d, k_d, v_d, slots_d, prior_idx_d, prior_len_d, q_w, k_w, cos_d, sin_d,
                          k_cache_d, v_cache_d, y_d, bsz: int, hq: int, d: int, prior_max: int, tag: str):
    """Decode rows of the attention mixer, writing y_d [bsz, hq*d] (gated, pre-o_proj) and the new
    K/V rows into the caches in place. ``tag`` prefixes buffer names (one call per layer in a step)."""
    dt = qgate_d.dtype
    scale = d ** -0.5
    q_row = nl.ndarray((hq, 1, d), dtype=dt, buffer=nl.hbm, name=f"{tag}_qrow")
    stage_r = nl.ndarray((hq, 1, d), dtype=dt, buffer=nl.hbm, name=f"{tag}_sr")
    flat_r = nl.ndarray((1, hq * d), dtype=dt, buffer=nl.hbm, name=f"{tag}_fr")
    tile_r = nl.ndarray((1, hq * d), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_tr")
    gtile_r = nl.ndarray((1, hq * d), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_trg")
    q_d, kq_d, gate_d = _qk(qgate_d, k_d, q_w, k_w, cos_d, sin_d, 1e-6, tag)
    _kv(kq_d, v_d, slots_d, k_cache_d, v_cache_d)
    for r in nl.affine_range(bsz):
        for h in nl.affine_range(hq):
            nisa.dma_copy(dst=q_row[h, 0:1, 0:d], src=q_d[r:r + 1, h * d:(h + 1) * d])
        kr = _gather(k_cache_d, prior_idx_d[r, 0:prior_max].reshape((prior_max,))).reshape((1, prior_max, d))
        vr = _gather(v_cache_d, prior_idx_d[r, 0:prior_max].reshape((prior_max,))).reshape((1, prior_max, d))
        o_r = _attn(q_row, kq_d[r:r + 1, 0:d].reshape((1, 1, d)), v_d[r:r + 1, 0:d].reshape((1, 1, d)),
                    kr, vr, prior_len_d[r:r + 1], scale, 1)
        _epilogue(o_r, gate_d[r:r + 1, 0:hq * d], y_d[r:r + 1, 0:hq * d],
                  stage_r, flat_r, tile_r, gtile_r, 1, hq, d)
    return y_d
