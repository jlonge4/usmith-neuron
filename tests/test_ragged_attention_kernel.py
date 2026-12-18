"""usmith.kernels.ragged_attention against a NumPy golden in the NKI simulator, on synthetic configs:
MHA / GQA / MQA, head_dim 64 / 128 / 192 / 256, both cache layouts, block 16 / 32, a non-default scale,
sliding windows (including folds the window masks completely) and a decode tile of 80 items.

Page tables are shuffled and disjoint per sequence (page 0 is scratch), the chunk's runtime prior is
below its static bucket and not page aligned, decode rows sit at position 0, page edges and partial
pages: a row that reads another sequence's page or kv head, a wrong fold, or a mask off by one fails.
Skipped without NKI (CI); run with ``NEURON_PLATFORM_TARGET_OVERRIDE=trn2``.
"""
import warnings

import numpy as np
import pytest

nki = pytest.importorskip("nki", reason="needs NKI")

import ml_dtypes
import nki.isa as nisa
import nki.language as nl

from usmith.kernels.ragged_attention import (
    LAYOUTS,
    pack_decode_q,
    plan,
    ragged_attention_body,
    ragged_tables,
    unpack_decode_rows,
)

warnings.filterwarnings("ignore")
TOL = 1e-2


@nki.jit
def ragged_attn(q_c, q_d, k_cache, v_cache, block_table, block_tables, positions_c, positions_d,
                chunk: int, prior_bucket: int, bsz: int, dec_ctx: int, hq: int, hkv: int, bs: int, layout: int,
                window: int, scale_milli: int, p_dma: int):
    D = q_c.shape[1] // hq
    pl = plan(chunk, prior_bucket, bsz, dec_ctx, q_heads=hq, kv_heads=hkv, block_size=bs)
    chunk_ids, dec_ids, cqp, dqp = ragged_tables(block_table, block_tables, positions_c, positions_d, **pl)
    qdec = pack_decode_q(q_d, tag="t", **pl)
    out_c = nl.ndarray((chunk, hq * D), dtype=q_c.dtype, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    out_dec = nl.ndarray((pl["n_dec_tiles"] * 128, D), dtype=q_c.dtype, buffer=nl.hbm, name="t_odec")
    ragged_attention_body(q_c, qdec, k_cache, v_cache, cqp, chunk_ids, dqp, dec_ids, out_c, out_dec,
                          kv_layout=LAYOUTS[layout], window=window,
                          scale=None if scale_milli < 0 else scale_milli / 1000.0,
                          p_dma=None if p_dma < 0 else bool(p_dma), **pl)
    yd = unpack_decode_rows(out_dec, tag="t", **pl)
    out_d = nl.ndarray((bsz, hq * D), dtype=q_c.dtype, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    t = nl.ndarray((bsz, hq * D), dtype=q_c.dtype, buffer=nl.sbuf, name="t_cp")
    nisa.dma_copy(dst=t, src=yd)
    nisa.dma_copy(dst=out_d, src=t)
    return out_c, out_d


def bf(a):
    return np.asarray(a, dtype=np.float32).astype(ml_dtypes.bfloat16)


def rel_l2(got, ref):
    got, ref = np.asarray(got, np.float64), np.asarray(ref, np.float64)
    return float(np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1e-30))


def attend(q, K, V, pages, pos, bs, hkv, window, scale):
    """q [Hq, D] at ``pos`` over its sequence's keys (logical caches [pages, bs, Hkv, D]); q head h reads
    kv head h // (Hq / Hkv); keys pos - window < key <= pos (window 0: all keys <= pos)."""
    lo = max(0, pos - window + 1) if window else 0
    p = np.arange(lo, pos + 1)
    pg, off = pages[p // bs], p % bs
    S = q.shape[0] // hkv
    out = []
    for h in range(q.shape[0]):
        k = K[pg, off, h // S].astype(np.float64)
        v = V[pg, off, h // S].astype(np.float64)
        s = (q[h].astype(np.float64) @ k.T) * scale
        s = np.exp(s - s.max())
        out.append((s / s.sum()) @ v)
    return np.stack(out)


CASES = {
    # name: (Hq, Hkv, D, layout, block, C, prior bucket, runtime prior, decode positions, decode table width,
    #        window, scale (None = D**-0.5), p_dma (-1 = heuristic))
    "mha_d128_head_bs16": (4, 4, 128, "head", 16, 128, 128, 90, [0, 17, 250], 16, 0, None, -1),
    "gqa_d64_token_pdma": (8, 2, 64, "token", 32, 128, 256, 200, [31, 32, 63, 400, 511], 16, 0, None, 1),
    "mqa_d256_token": (2, 1, 256, "token", 32, 128, 128, 100, [40, 300], 16, 0, None, -1),
    "gqa_d192_head_window_scale": (4, 2, 192, "head", 32, 256, 128, 128, [5, 150, 300], 16, 100, 0.05, 0),
    # 4224 chunk keys (2 page folds, 2 key-tile folds) and 2 decode folds; the window masks whole folds
    "mqa_d128_window_folds": (4, 1, 128, "token", 32, 128, 4096, 4000, [3100, 4095], 128, 1000, None, -1),
    # 20 rows x 4 kv heads = 80 decode items of one row each in one 128-group tile
    "mha_d64_80_items": (4, 4, 64, "token", 16, 128, 0, 0, list(range(0, 400, 20)), 32, 0, None, -1),
}


@pytest.mark.parametrize("name", list(CASES))
def test_ragged_attention_kernel(name):
    hq, hkv, D, layout, bs, C, pb, prior, dpos, wd, window, scale, p_dma = CASES[name]
    rng = np.random.default_rng(7)
    B = len(dpos)
    wc = -(-(pb + C) // bs)
    n_pages = 1 + wc + B * wd
    perm = rng.permutation(np.arange(1, n_pages))
    ctab = perm[:wc].astype(np.int32)
    dtab = perm[wc:].reshape(B, wd).astype(np.int32)
    K = bf(rng.standard_normal((n_pages, bs, hkv, D)))
    V = bf(rng.standard_normal((n_pages, bs, hkv, D)))
    to_cache = (lambda a: a.reshape(n_pages * bs, hkv, D)) if layout == "token" else (
        lambda a: np.ascontiguousarray(a.transpose(0, 2, 1, 3)))
    q_c = bf(rng.standard_normal((C, hq * D)) * 3)
    q_d = bf(rng.standard_normal((B, hq * D)) * 3)
    pos_c = (prior + np.arange(C)).astype(np.int32)
    pos_d = np.asarray(dpos, np.int32)
    out_c, out_d = nki.simulate(ragged_attn)(
        q_c, q_d, to_cache(K), to_cache(V), ctab.reshape(1, -1), dtab, pos_c, pos_d, C, pb, B, wd * bs,
        hq, hkv, bs, LAYOUTS.index(layout), window, -1 if scale is None else round(scale * 1000), p_dma)
    sc = D ** -0.5 if scale is None else scale
    out_c = np.asarray(out_c, np.float32).reshape(C, hq, D)
    out_d = np.asarray(out_d, np.float32).reshape(B, hq, D)
    Kf, Vf = K.astype(np.float32), V.astype(np.float32)
    ref_c = np.stack([attend(q_c[t].astype(np.float32).reshape(hq, D), Kf, Vf, ctab, prior + t, bs, hkv, window, sc)
                      for t in range(C)])
    ref_d = np.stack([attend(q_d[b].astype(np.float32).reshape(hq, D), Kf, Vf, dtab[b], dpos[b], bs, hkv, window, sc)
                      for b in range(B)])
    ec = rel_l2(out_c, ref_c)
    ed = [rel_l2(out_d[b], ref_d[b]) for b in range(B)]
    print(f"{name}: chunk rel L2 {ec:.2e}; decode max {max(ed):.2e}")
    worst = max(range(C), key=lambda t: rel_l2(out_c[t], ref_c[t]))
    assert ec < TOL, (ec, worst, rel_l2(out_c[worst], ref_c[worst]))
    assert max(ed) < TOL, [(b, dpos[b], e) for b, e in enumerate(ed) if e >= TOL]
