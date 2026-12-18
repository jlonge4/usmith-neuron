"""Ragged mixed-step attention (usmith.kernels.ragged_attention) against a NumPy golden, in the NKI simulator,
at the real per-rank head shapes: 2 query heads, one KV head of 256, 32-row pages.

The kernel reads every key from the paged caches through each sequence's page table, so the caches here
already hold all K/V. Page tables are shuffled and disjoint per sequence (page 0 is scratch), the chunk's
runtime prior is below its static bucket and not page aligned, and decode rows sit at position 0, page
edges and partial pages: a row that reads another sequence's page, a wrong fold, or a mask off by one fails.
The tables come from ``ragged_tables`` (on device, from the engine's inputs), so they are tested too.
"""
import warnings

import numpy as np
import pytest

nki = pytest.importorskip("nki", reason="needs NKI")

import ml_dtypes
import nki.language as nl

from usmith.kernels.ragged_attention import (
    pack_decode_q,
    plan,
    ragged_attention_body,
    ragged_tables,
    unpack_decode_rows,
)

warnings.filterwarnings("ignore")
HQ, HD, PAGE = 2, 256, 32
TOL = 1e-2


@nki.jit
def ragged_attn(q_c, q_d, k_cache, v_cache, block_table, block_tables, positions_c, positions_d,
                chunk: int, prior_bucket: int, bsz: int, dec_ctx: int, p_dma: int = -1):
    pl = plan(chunk, prior_bucket, bsz, dec_ctx, q_heads=HQ, kv_heads=1, block_size=PAGE)
    chunk_ids, dec_ids, cqp, dqp = ragged_tables(block_table, block_tables, positions_c, positions_d, **pl)
    qdec = pack_decode_q(q_d, tag="t", **pl)
    out_c = nl.ndarray((chunk, HQ * HD), dtype=q_c.dtype, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    out_dec = nl.ndarray((pl["n_dec_tiles"] * 128, HD), dtype=q_c.dtype, buffer=nl.hbm, name="t_odec")
    ragged_attention_body(q_c, qdec, k_cache, v_cache, cqp, chunk_ids, dqp, dec_ids, out_c, out_dec,
                          kv_layout="token", p_dma=None if p_dma < 0 else bool(p_dma), **pl)
    yd = unpack_decode_rows(out_dec, tag="t", **pl)
    out_d = nl.ndarray((bsz, HQ * HD), dtype=q_c.dtype, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    t = nl.ndarray((bsz, HQ * HD), dtype=q_c.dtype, buffer=nl.sbuf, name="t_cp")
    nl_copy(t, yd)
    nl_copy(out_d, t)
    return out_c, out_d


def nl_copy(dst, src):
    import nki.isa as nisa
    nisa.dma_copy(dst=dst, src=src)


def bf(a):
    return np.asarray(a, dtype=np.float32).astype(ml_dtypes.bfloat16)


def rel_l2(got, ref):
    got, ref = np.asarray(got, np.float64), np.asarray(ref, np.float64)
    return float(np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1e-30))


def attend(q, kc, vc, pages, pos):
    """q [HQ, D] at position ``pos`` over keys 0..pos of the sequence with page table ``pages``."""
    p = np.arange(pos + 1)
    rows = pages[p // PAGE] * PAGE + p % PAGE
    k, v = kc[rows].astype(np.float64), vc[rows].astype(np.float64)
    s = (q.astype(np.float64) @ k.T) * HD ** -0.5
    s = np.exp(s - s.max(-1, keepdims=True))
    return (s / s.sum(-1, keepdims=True)) @ v


CASES = {
    # name: (C, prior bucket, runtime prior, decode positions, decode table width, p_dma)
    "c128_prior100_b2": (128, 128, 100, [40, 300], 16, -1),
    "c256_noprior_b1_pdma": (256, 0, 0, [31], 4, 1),
    "c128_prior256_b5_pe": (128, 256, 256, [0, 32, 63, 200, 511], 16, 0),
    # several chunk folds (4224 keys: 2 page folds, 2 key-tile folds) and two decode folds (4096 keys)
    "c128_prior4096_b2_folds": (128, 4096, 4000, [3100, 4095], 128, -1),
    # the real mixed bucket: C=1024, B=8 decode rows
    "c1024_prior0_b8": (1024, 0, 0, [5, 31, 32, 100, 257, 600, 1000, 1023], 32, -1),
}


@pytest.mark.parametrize("name", list(CASES))
def test_ragged_attention(name):
    C, pb, prior, dpos, wd, p_dma = CASES[name]
    rng = np.random.default_rng(7)
    B = len(dpos)
    wc = -(-(pb + C) // PAGE)
    n_pages = 1 + wc + B * wd
    perm = rng.permutation(np.arange(1, n_pages))
    ctab = perm[:wc].astype(np.int32)
    dtab = perm[wc:].reshape(B, wd).astype(np.int32)
    kc = bf(rng.standard_normal((n_pages * PAGE, HD)))
    vc = bf(rng.standard_normal((n_pages * PAGE, HD)))
    q_c = bf(rng.standard_normal((C, HQ * HD)) * 3)
    q_d = bf(rng.standard_normal((B, HQ * HD)) * 3)
    pos_c = (prior + np.arange(C)).astype(np.int32)
    pos_d = np.asarray(dpos, np.int32)
    dec_ctx = wd * PAGE
    out_c, out_d = nki.simulate(ragged_attn)(
        q_c, q_d, kc, vc, ctab.reshape(1, -1), dtab, pos_c, pos_d, C, pb, B, dec_ctx, p_dma)
    out_c = np.asarray(out_c, np.float32).reshape(C, HQ, HD)
    out_d = np.asarray(out_d, np.float32).reshape(B, HQ, HD)
    kf, vf = kc.astype(np.float32), vc.astype(np.float32)
    ref_c = np.stack([attend(q_c[t].astype(np.float32).reshape(HQ, HD), kf, vf, ctab, prior + t) for t in range(C)])
    ref_d = np.stack([attend(q_d[b].astype(np.float32).reshape(HQ, HD), kf, vf, dtab[b], dpos[b]) for b in range(B)])
    ec = rel_l2(out_c, ref_c)
    print(f"{name}: chunk rel L2 {ec:.2e}")
    worst = max(range(C), key=lambda t: rel_l2(out_c[t], ref_c[t]))
    assert ec < TOL, (ec, worst, rel_l2(out_c[worst], ref_c[worst]))
    for b in range(B):
        e = rel_l2(out_d[b], ref_d[b])
        print(f"{name}: decode row {b} (position {dpos[b]}) rel L2 {e:.2e}")
        assert e < TOL, (b, e)


# ------------------------------------------------------------------ the mixed step's attention mixer
ROT, EPS, THETA = 64, 1e-6, 1e7


@nki.jit
def ragged_layer(qgate_c, k_c, v_c, slots_c, qgate_d, k_d, v_d, slots_d, q_w, k_w, cos_c, sin_c, cos_d, sin_d,
                 k_cache, v_cache, block_table, block_tables, positions_c, positions_d,
                 chunk: int, prior_bucket: int, bsz: int, dec_ctx: int, layers: int = 1):
    """``layers`` > 1 traces the mixer that many times in one program (same inputs): names must not collide."""
    from engines.qwen3_6_35b_a3b.kernels.mixed_attention import attention_ragged_body
    pl = plan(chunk, prior_bucket, bsz, dec_ctx, q_heads=HQ, kv_heads=1, block_size=PAGE)
    tables = ragged_tables(block_table, block_tables, positions_c, positions_d, **pl)
    y_c = nl.ndarray((chunk, HQ * HD), dtype=qgate_c.dtype, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    y_d = nl.ndarray((bsz, HQ * HD), dtype=qgate_c.dtype, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    for i in range(layers):
        attention_ragged_body(qgate_c, k_c, v_c, slots_c, qgate_d, k_d, v_d, slots_d, q_w, k_w,
                              cos_c, sin_c, cos_d, sin_d, k_cache, v_cache, tables, pl, y_c, y_d, HQ, HD, f"L{i}")
    return y_c, y_d, k_cache, v_cache


def gated_golden(qgate, k, v, q_w, k_w, pos, kc, vc, slots):
    """Rows' q / k after norm + rope (bf16), written into (copies of) the caches at ``slots``."""
    import torch

    from engines.qwen3_6_35b_a3b.ref_common import apply_partial_rope, rmsnorm_1p
    t = lambda a: torch.from_numpy(np.asarray(a, np.float32))
    rb = lambda x: x.to(torch.bfloat16).float()
    n = qgate.shape[0]
    p = torch.from_numpy(np.asarray(pos, np.int64))
    qg = t(qgate).reshape(n, HQ, 2, HD)
    q = rb(apply_partial_rope(rmsnorm_1p(qg[:, :, 0], t(q_w), EPS), p, ROT, THETA))
    kk = rb(apply_partial_rope(rmsnorm_1p(t(k)[:, None], t(k_w), EPS), p, ROT, THETA))[:, 0]
    kc[slots], vc[slots] = kk.numpy(), t(v).numpy()
    return q.numpy(), torch.sigmoid(qg[:, :, 1]).numpy()


@pytest.mark.parametrize("chunk_len,layers", [(100, 1), (128, 2)], ids=["pad_rows", "two_layers"])
def test_ragged_attention_layer(chunk_len, layers):
    import torch

    from engines.qwen3_6_35b_a3b.ref_common import rope_cos_sin
    rng = np.random.default_rng(11)
    C, pb, prior, dpos, wd = 128, 128, 70, [0, 45, 200], 8
    B = len(dpos)
    wc = -(-(pb + C) // PAGE)
    n_pages = 1 + wc + B * wd
    perm = rng.permutation(np.arange(1, n_pages))
    ctab, dtab = perm[:wc].astype(np.int32), perm[wc:].reshape(B, wd).astype(np.int32)
    kc = bf(rng.standard_normal((n_pages * PAGE, HD))).astype(np.float32)
    vc = bf(rng.standard_normal((n_pages * PAGE, HD)) * 0.5).astype(np.float32)
    pos_c = (prior + np.arange(C)).astype(np.int32)
    pos_d = np.asarray(dpos, np.int32)
    real = np.arange(C) < chunk_len
    slots_c = np.where(real, ctab[pos_c // PAGE] * PAGE + pos_c % PAGE, np.arange(C) % PAGE).astype(np.int32)
    slots_d = (dtab[np.arange(B), pos_d // PAGE] * PAGE + pos_d % PAGE).astype(np.int32)
    mk = lambda n, s=1.0: bf(rng.standard_normal(n) * s)
    qgate_c, k_c, v_c = mk((C, HQ * 2 * HD)), mk((C, HD)), mk((C, HD), 0.5)
    qgate_d, k_d, v_d = mk((B, HQ * 2 * HD)), mk((B, HD)), mk((B, HD), 0.5)
    q_w, k_w = bf(rng.random(HD) * 0.2), bf(rng.random(HD) * 0.2)
    cs = lambda p: [a[:, :ROT // 2].contiguous().numpy() for a in rope_cos_sin(torch.from_numpy(p.astype(np.int64)), ROT, THETA)]
    (cos_c, sin_c), (cos_d, sin_d) = cs(pos_c), cs(pos_d)
    y_c, y_d, kc2, vc2 = nki.simulate(ragged_layer)(
        qgate_c, k_c, v_c, slots_c, qgate_d, k_d, v_d, slots_d, q_w, k_w, cos_c, sin_c, cos_d, sin_d,
        bf(kc), bf(vc), ctab.reshape(1, -1), dtab, pos_c, pos_d, C, pb, B, wd * PAGE, layers)
    kr, vr = kc.copy(), vc.copy()
    qc, gc = gated_golden(qgate_c[real], k_c[real], v_c[real], q_w, k_w, pos_c[real], kr, vr, slots_c[real])
    qd, gd = gated_golden(qgate_d, k_d, v_d, q_w, k_w, pos_d, kr, vr, slots_d)
    ref_c = np.stack([attend(qc[t], kr, vr, ctab, pos_c[t]) * gc[t] for t in range(chunk_len)])
    ref_d = np.stack([attend(qd[b], kr, vr, dtab[b], dpos[b]) * gd[b] for b in range(B)])
    got_c = np.asarray(y_c, np.float32).reshape(C, HQ, HD)[:chunk_len]
    got_d = np.asarray(y_d, np.float32).reshape(B, HQ, HD)
    ec, ed = rel_l2(got_c, ref_c), [rel_l2(got_d[b], ref_d[b]) for b in range(B)]
    ek = rel_l2(np.asarray(kc2, np.float32)[slots_c[real]], kr[slots_c[real]])
    ekd = rel_l2(np.asarray(kc2, np.float32)[slots_d], kr[slots_d])
    new = np.concatenate([slots_c[real], slots_d])
    ev = rel_l2(np.asarray(vc2, np.float32)[new], vr[new])
    print(f"chunk y rel L2 {ec:.2e}; decode y {', '.join(f'{e:.2e}' for e in ed)}; "
          f"new K rows chunk {ek:.2e} decode {ekd:.2e}; new V rows {ev:.2e}")
    assert ec < TOL and max(ed) < TOL, (ec, ed)
    assert ek < TOL and ekd < TOL and ev < TOL, (ek, ekd, ev)
