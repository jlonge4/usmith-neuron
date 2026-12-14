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


PAGE = 32  # KV page rows (manifest paged_kv.page_size; heads = 1 at TP8)


def _page_gather(cache, prior_idx, r: int, prior_max: int, d: int, tag: str):
    """Row r's prefix [1, prior_max, d] from ``cache`` [rows, d] by pages: the engine's prior rows are
    page-aligned (row j = page(j) * PAGE + j % PAGE, or scratch page 0 past the prefix), so the page of
    every PAGE-th entry names a contiguous PAGE * d run. One hardware-DGE indirect DMA of prior_max / PAGE
    partitions (8 KB each) replaces a row-by-row GpSimd gather of prior_max 256 B rows. Rows of a
    partial last page past the prefix length are masked by attention_cte's prior_len."""
    np_ = prior_max // PAGE
    assert prior_max % PAGE == 0 and cache.shape[0] % PAGE == 0 and np_ <= 128
    pi = nl.ndarray((np_, 1), dtype=nl.int32, buffer=nl.sbuf, name=f"{tag}_pi")
    nisa.dma_copy(dst=pi, src=prior_idx.ap(pattern=[[PAGE, np_], [1, 1]], offset=r * prior_max))  # dma-lint: allowed (512 B)
    nisa.tensor_scalar(pi, pi, op0=nl.right_shift, operand0=PAGE.bit_length() - 1)
    view = cache.reshape((cache.shape[0] // PAGE, PAGE * d))
    t = nl.ndarray((np_, PAGE * d), dtype=cache.dtype, buffer=nl.sbuf, name=f"{tag}_pg")
    nisa.dma_copy(dst=t, src=view.ap(pattern=[[PAGE * d, np_], [1, PAGE * d]], offset=0, vector_offset=pi,
                                      indirect_dim=0))
    out = nl.ndarray((prior_max, d), dtype=cache.dtype, buffer=nl.hbm, name=f"{tag}_ph")
    nisa.dma_copy(dst=out.reshape((np_, PAGE * d)), src=t)
    return out.reshape((1, prior_max, d))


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
    dt = qgate_c.dtype
    y_c = nl.ndarray((chunk, hq * d), dtype=dt, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    y_d = nl.ndarray((bsz, hq * d), dtype=dt, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    attention_chunk_body(qgate_c, k_c, v_c, slots_c, prior_idx_c, prior_len_c, q_w, k_w, cos_c, sin_c,
                         k_cache_c, v_cache_c, y_c, chunk, hq, d, prior_c, "c")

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
    for r in range(bsz):
        for h in nl.affine_range(hq):
            nisa.dma_copy(dst=q_row[h, 0:1, 0:d], src=q_d[r:r + 1, h * d:(h + 1) * d])
        kr = _page_gather(k_cache_d, prior_idx_d, r, prior_max, d, f"{tag}_k{r}")
        vr = _page_gather(v_cache_d, prior_idx_d, r, prior_max, d, f"{tag}_v{r}")
        o_r = _attn(q_row, kq_d[r:r + 1, 0:d].reshape((1, 1, d)), v_d[r:r + 1, 0:d].reshape((1, 1, d)),
                    kr, vr, prior_len_d[r:r + 1], scale, 1)
        _epilogue(o_r, gate_d[r:r + 1, 0:hq * d], y_d[r:r + 1, 0:hq * d],
                  stage_r, flat_r, tile_r, gtile_r, 1, hq, d)
    return y_d


def attention_chunk_body(qgate_c, k_c, v_c, slots_c, prior_idx_c, prior_len_c, q_w, k_w, cos_c, sin_c,
                         k_cache, v_cache, y_c, chunk: int, hq: int, d: int, prior_c: int, tag: str):
    """The chunk path as a traced body: qk norm/rope -> paged KV write -> prefix gather ->
    attention_cte (prefix + causal chunk) -> gated epilogue into y_c [chunk, hq*d] (pre-o_proj).
    ``tag`` prefixes its buffer names (one call per layer in a step program). Pad rows past the real
    length are causal-after every real row, so they cannot change a real row; their K/V go to the
    slots the caller gives them (a scratch slot)."""
    dt = qgate_c.dtype
    scale = d ** -0.5
    q_cte = nl.ndarray((hq, chunk, d), dtype=dt, buffer=nl.hbm, name=f"{tag}_qc")
    stage = nl.ndarray((hq, chunk, d), dtype=dt, buffer=nl.hbm, name=f"{tag}_sc")
    flat = nl.ndarray((chunk, hq * d), dtype=dt, buffer=nl.hbm, name=f"{tag}_fc")
    tile = nl.ndarray((128, hq * d), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_tc")
    gtile = nl.ndarray((128, hq * d), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_tcg")
    q, kq, gate = _qk(qgate_c, k_c, q_w, k_w, cos_c, sin_c, 1e-6, tag)
    _kv(kq, v_c, slots_c, k_cache, v_cache)
    for h in nl.affine_range(hq):
        nisa.dma_copy(dst=q_cte[h, 0:chunk, 0:d], src=q[0:chunk, h * d:(h + 1) * d])
    pk = _gather(k_cache, prior_idx_c).reshape((1, prior_c, d))
    pv = _gather(v_cache, prior_idx_c).reshape((1, prior_c, d))
    o = _attn(q_cte, kq.reshape((1, chunk, d)), v_c.reshape((1, chunk, d)), pk, pv,
              prior_len_c.reshape((1,)), scale, chunk)
    _epilogue(o, gate, y_c, stage, flat, tile, gtile, chunk, hq, d)
    return y_c
