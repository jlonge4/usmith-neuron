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

The decode step (``step.py``) uses ``attention_decode_tkg_body`` instead: one nkilib ``attention_tkg``
call for all decode rows, reading the paged caches through a block table (no per-row gather).

Real TP8 per-rank shapes: Hq=2, one replicated KV head, d=256, rotary 64.
"""
from __future__ import annotations

import contextlib
import functools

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


@contextlib.contextmanager
def _op_name_scope(prefix: str):
    """Prefix every explicit ``name=`` given to an nki.isa op or ``nl.ndarray`` while tracing one library call.

    attention_tkg names some ops with fixed strings (``rope_pos_ids_load``), so a second call in one
    program (the step has 10 attention layers) fails with "duplicate op name". ``sbuf_name_scope`` only
    covers names that go through the SbufManager."""
    patched = []
    for mod, names in ((nisa, [n for n in dir(nisa) if not n.startswith("_")]), (nl, ["ndarray"])):
        for n in names:
            f = getattr(mod, n)
            if not callable(f) or isinstance(f, type) or getattr(f, "_q36_scoped", False):
                continue

            def wrap(f):
                @functools.wraps(f)
                def g(*a, **k):
                    if isinstance(k.get("name"), str) and k["name"]:
                        k["name"] = prefix + k["name"]
                    return f(*a, **k)
                g._q36_scoped = True  # ty: ignore[missing-attribute]
                return g
            patched.append((mod, n, f))
            setattr(mod, n, wrap(f))
    try:
        yield
    finally:
        for mod, n, f in patched:
            setattr(mod, n, f)


def _d_tiles(x2, rows: int, d: int, scale: float, tag: str):
    """x2 [rows, d] (HBM) -> SBUF [128, (d / 128) * rows] with out[p, i * rows + r] = x2[r, i * 128 + p] * scale:
    the d-tiled transposed layout attention_tkg reads for q and k_active when d > 128 (qk_in_sb)."""
    nt = d // 128
    xs = nl.ndarray((rows, d), dtype=x2.dtype, buffer=nl.sbuf, name=f"{tag}_ld")
    nisa.dma_copy(dst=xs, src=x2)
    out = nl.ndarray((128, nt * rows), dtype=x2.dtype, buffer=nl.sbuf, name=f"{tag}_dt")
    for i in range(nt):
        tp = nl.ndarray((128, rows), dtype=x2.dtype, buffer=nl.psum, name=f"{tag}_tp{i}")
        nisa.nc_transpose(dst=tp, data=xs[0:rows, i * 128:(i + 1) * 128])
        nisa.activation(out[0:128, i * rows:(i + 1) * rows], op=nl.copy, data=tp, scale=scale)
    return out


def _block_table(prior_idx, bsz: int, prior_max: int, tag: str):
    """[bsz, prior_max / PAGE] int32 page ids (private HBM) from the engine's page-aligned prior rows: the
    page of every PAGE-th row. Pages past a row's length are the scratch page; the mask hides them."""
    np_ = prior_max // PAGE
    t = nl.ndarray((bsz, np_), dtype=nl.int32, buffer=nl.sbuf, name=f"{tag}_bt")
    nisa.dma_copy(dst=t, src=prior_idx.ap(pattern=[[prior_max, bsz], [PAGE, np_]], offset=0))  # dma-lint: allowed (bsz * 128 ids, once per layer)
    nisa.tensor_scalar(t, t, op0=nl.right_shift, operand0=PAGE.bit_length() - 1)
    out = nl.ndarray((bsz, np_), dtype=nl.int32, buffer=nl.hbm, name=f"{tag}_bth")
    nisa.dma_copy(dst=out, src=t)
    return out


def attention_decode_tkg_body(qgate_d, k_d, v_d, slots_d, prior_idx_d, prior_len_d, q_w, k_w, cos_d, sin_d,
                              k_cache_d, v_cache_d, y_d, bsz: int, hq: int, d: int, prior_max: int, tag: str):
    """Same contract as ``attention_decode_body``, with one nkilib ``attention_tkg`` call for all rows.

    attention_tkg reads the paged caches through a [bsz, prior_max / PAGE] block table (page size 32), masks
    prior slot j of row b unless j < prior_len[b] (mask built in-kernel from the position ids) and appends
    the row's own new K/V as the one active token. q (scaled by d^-0.5) and k enter in SBUF in the d-tiled
    layout; the output is [bsz, hq, d, 1] in HBM, i.e. [bsz, hq * d] token-major, gated in one SBUF tile."""
    from nkilib.core.attention.attention_tkg import attention_tkg
    from nkilib.core.attention.attention_tkg_utils import AttnTKGConfig
    from nkilib.core.utils.allocator import create_auto_alloc_manager

    dt = qgate_d.dtype
    assert prior_max % 128 == 0 and k_cache_d.shape[0] % PAGE == 0 and bsz * hq <= 128 and d % 128 == 0
    q_d, kq_d, gate_d = _qk(qgate_d, k_d, q_w, k_w, cos_d, sin_d, 1e-6, tag)
    _kv(kq_d, v_d, slots_d, k_cache_d, v_cache_d)

    qs = _d_tiles(q_d.reshape((bsz * hq, d)), bsz * hq, d, d ** -0.5, f"{tag}_q")
    ks = _d_tiles(kq_d, bsz, d, 1.0, f"{tag}_k")
    bt = _block_table(prior_idx_d, bsz, prior_max, tag)

    pl = nl.ndarray((bsz, 1), dtype=nl.int32, buffer=nl.sbuf, name=f"{tag}_pl")
    nisa.dma_copy(dst=pl, src=prior_len_d.reshape((bsz, 1)))
    pf = nl.ndarray((bsz, 1), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_pf")
    nisa.tensor_copy(dst=pf, src=pl)
    pos = nl.ndarray((bsz, 1), dtype=nl.float32, buffer=nl.hbm, name=f"{tag}_pos")
    nisa.dma_copy(dst=pos, src=pf)
    ones = nl.ndarray((1, bsz * hq), dtype=nl.uint8, buffer=nl.sbuf, name=f"{tag}_m1")
    nisa.memset(ones, value=1)
    mask = nl.ndarray((1, bsz, hq, 1), dtype=nl.uint8, buffer=nl.hbm, name=f"{tag}_am")
    nisa.dma_copy(dst=mask.reshape((1, bsz * hq)), src=ones)

    out = nl.ndarray((bsz, hq, d, 1), dtype=dt, buffer=nl.hbm, name=f"{tag}_ao")
    cfg = AttnTKGConfig(bs=bsz, q_head=hq, s_active=1, curr_sprior=prior_max, full_sprior=prior_max, d_head=d,
                        block_len=PAGE, tp_k_prior=True, strided_mm1=False, use_pos_id=True, fuse_rope=False,
                        qk_in_sb=True, k_out_in_sb=False, out_in_sb=False)
    sbm = create_auto_alloc_manager()
    sbm.set_name_prefix(f"{tag}_tkg_")
    kc = k_cache_d.reshape((k_cache_d.shape[0] // PAGE, PAGE, d))
    vc = v_cache_d.reshape((v_cache_d.shape[0] // PAGE, PAGE, d))
    sbm.open_scope()
    with private_shared_hbm(), _op_name_scope(f"{tag}_tkg_"):
        attention_tkg(q=qs, k_active=ks, v_active=v_d.reshape((bsz, 1, 1, d)), k_prior=kc, v_prior=vc, mask=mask,
                      out=out, cfg=cfg, sbm=sbm, rope_pos_ids=pos, active_blocks_table=bt)
    sbm.close_scope()

    a = nl.ndarray((bsz, hq * d), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_ea")
    g = nl.ndarray((bsz, hq * d), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_eg")
    nisa.dma_copy(dst=a, src=out.reshape((bsz, hq * d)))
    nisa.dma_copy(dst=g, src=gate_d)
    nisa.activation(g, op=nl.sigmoid, data=g)
    nisa.tensor_tensor(a, a, g, nl.multiply)
    nisa.dma_copy(dst=y_d[0:bsz, 0:hq * d], src=a)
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


def _gate_rows(o, gate, y, rows: int, hq: int, d: int, tag: str):
    """y[rows, hq*d] = o * sigmoid(gate), in 128-row SBUF tiles (o, gate, y token-major in HBM)."""
    for r0 in range(0, rows, 128):
        n = min(128, rows - r0)
        a = nl.ndarray((n, hq * d), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_ga{r0}")
        g = nl.ndarray((n, hq * d), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_gg{r0}")
        nisa.dma_copy(dst=a, src=o[r0:r0 + n, 0:hq * d])
        nisa.dma_copy(dst=g, src=gate[r0:r0 + n, 0:hq * d])
        nisa.activation(g, op=nl.sigmoid, data=g)
        nisa.tensor_tensor(a, a, g, nl.multiply)
        nisa.dma_copy(dst=y[r0:r0 + n, 0:hq * d], src=a)


def attention_ragged_body(qgate_c, k_c, v_c, slots_c, qgate_d, k_d, v_d, slots_d, q_w, k_w,
                          cos_c, sin_c, cos_d, sin_d, k_cache, v_cache, tables, pl: dict,
                          y_c, y_d, hq: int, d: int, tag: str):
    """The mixed step's attention mixer with one ragged kernel for the chunk and the decode rows
    (``ragged_attention``, ported from the vllm-neuron fork's mixed step).

    qk norm + partial rotary on both row sets, every new K/V row (chunk: ``slots_c``, pad rows to the
    scratch slot; decode: ``slots_d``) written into the caches, then ``ragged_attention_body`` reads all
    keys from the caches through the page tables in ``tables`` (``ragged_tables``, once per step) and the
    sigmoid gate writes y_c [C, hq*d] / y_d [B, hq*d] (pre-o_proj). ``pl``: ``ragged_attention.plan``."""
    from engines.qwen3_6_35b_a3b.kernels.ragged_attention import (
        pack_decode_q,
        ragged_attention_body,
        unpack_decode_rows,
    )
    dt = qgate_c.dtype
    if len(k_cache.shape) == 3:  # the engine's KV cache is [rows, 1 head, HD]
        k_cache, v_cache = k_cache.reshape((k_cache.shape[0], d)), v_cache.reshape((v_cache.shape[0], d))
    q_c, kq_c, gate_c = _qk(qgate_c, k_c, q_w, k_w, cos_c, sin_c, 1e-6, f"{tag}c")
    q_d, kq_d, gate_d = _qk(qgate_d, k_d, q_w, k_w, cos_d, sin_d, 1e-6, f"{tag}d")
    _kv(kq_c, v_c, slots_c, k_cache, v_cache)
    _kv(kq_d, v_d, slots_d, k_cache, v_cache)
    chunk_ids, dec_ids, cqp, dqp = tables
    C, B = pl["chunk"], pl["bsz"]
    qdec = pack_decode_q(q_d, hq=hq, tag=tag, **pl)
    o_c = nl.ndarray((C, hq * d), dtype=dt, buffer=nl.hbm, name=f"{tag}_roc")
    o_dec = nl.ndarray((pl["n_dec_tiles"] * 128, d), dtype=dt, buffer=nl.hbm, name=f"{tag}_rod")
    ragged_attention_body(q_c, qdec, k_cache, v_cache, cqp, chunk_ids, dqp, dec_ids, o_c, o_dec, block_size=PAGE, **pl)
    o_d = unpack_decode_rows(o_dec, hq=hq, tag=tag, **pl)
    _gate_rows(o_c, gate_c, y_c, C, hq, d, f"{tag}c")
    _gate_rows(o_d, gate_d, y_d, B, hq, d, f"{tag}d")
    return y_c, y_d
