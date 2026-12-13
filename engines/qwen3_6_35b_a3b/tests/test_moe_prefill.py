"""Prefill MoE (kernels/moe_prefill.py) in nki.simulate at real per-rank expert shapes (H 2048, 64
intermediate columns per rank, top-8): on-device block metadata exact against NumPy; blockwise experts +
gated shared expert against a float golden; the router-integrated entry against softmax/top-8/renorm."""
from __future__ import annotations

import numpy as np
import pytest

nki = pytest.importorskip("nki", reason="needs NKI")
pytest.importorskip("nkilib", reason="needs nkilib")

import ml_dtypes  # noqa: E402
import nki.isa as nisa  # noqa: E402
import nki.language as nl  # noqa: E402

from engines.qwen3_6_35b_a3b.kernels.moe_prefill import (  # noqa: E402
    moe_prefill_experts,
    moe_prefill_kernel,
    routing_metadata,
)

BF = ml_dtypes.bfloat16
H, I, K, B = 2048, 64, 8, 128


def _copy_out(src, rows, cols, dtype, name):
    o = nl.ndarray((rows, cols), dtype=dtype, buffer=nl.shared_hbm, name=name)  # hbm-lint: allowed (NEFF entry argument)
    for r0 in range(0, rows, 128):
        n = min(128, rows - r0)
        t = nl.ndarray((128, cols), dtype=dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=t[0:n, 0:cols], src=src[r0:r0 + n, 0:cols])
        nisa.dma_copy(dst=o[r0:r0 + n, 0:cols], src=t[0:n, 0:cols])
    return o


def _metadata_golden(idx, E):
    T = idx.shape[0]
    N = T * K // B + E
    cnt = np.bincount(idx.reshape(-1), minlength=E)
    nb = -(-cnt // B)
    fill = np.concatenate([[0], np.cumsum(nb)[:-1]]) * B
    slot = np.full(N * B, T * K)
    tok = np.full(N * B, T)
    for t in range(T):
        for j in range(K):
            e = idx[t, j]
            slot[fill[e]], tok[fill[e]] = t * K + j, t
            fill[e] += 1
    b2e = np.full(N, E)
    b2e[: nb.sum()] = np.repeat(np.arange(E), nb)
    return slot, tok, b2e, int(nb.sum())


def _idx(rng, T, E, skew):
    idx = np.stack([rng.choice(E, K, replace=False) for _ in range(T)]).astype(np.int32)
    if skew:  # half the tokens on experts 0..7: those experts span several blocks
        idx[: T // 2] = np.arange(K)
    return idx


@pytest.mark.parametrize("T,E,skew", [(256, 256, False), (1024, 256, False), (1024, 256, True)])
def test_routing_metadata_exact(T, E, skew):
    N = T * K // B + E

    @nki.jit
    def k(idx):
        s, t, b = routing_metadata(idx, T, K, E, B)
        return (_copy_out(s, N * B, 1, nl.int32, "os"), _copy_out(t, N * B, 1, nl.int32, "ot"),
                _copy_out(b, N, 1, nl.int32, "ob"))

    idx = _idx(np.random.default_rng(1), T, E, skew)
    s, t, b = [np.asarray(a).reshape(-1) for a in nki.simulate(k)(idx)]
    gs, gt, gb, used = _metadata_golden(idx, E)
    assert used <= N
    np.testing.assert_array_equal(b, gb)
    np.testing.assert_array_equal(s, gs)
    np.testing.assert_array_equal(t, gt)


def _silu(v):
    return v / (1 + np.exp(-v))


def _golden(x, idx, aff, wgu, wd, wsgu, wsd, wsg):
    f = lambda v: np.asarray(v, dtype=np.float32)  # noqa: E731
    xf = f(x)
    T, E = x.shape[0], wgu.shape[0]

    def mlp(xx, gu, d):
        h = xx @ gu.reshape(H, 2 * I)
        return (_silu(h[:, :I]) * h[:, I:]) @ d

    ref = np.zeros((T, H), np.float32)
    for e in range(E):
        rows, js = np.nonzero(idx == e)
        if len(rows):
            ref[rows] += aff[rows, js][:, None] * mlp(xf[rows], f(wgu[e]), f(wd[e]))
    sg = 1 / (1 + np.exp(-(xf @ wsg[0])))
    return ref + sg[:, None] * mlp(xf, f(wsgu), f(wsd))


def _weights(rng, E):
    return ((rng.standard_normal((E, H, 2, I)) * 0.02).astype(BF), (rng.standard_normal((E, I, H)) * 0.02).astype(BF),
            (rng.standard_normal((H, 2 * I)) * 0.02).astype(BF), (rng.standard_normal((I, H)) * 0.02).astype(BF),
            (rng.standard_normal((1, H)) * 0.02).astype(np.float32))


def _rel(y, ref):
    return float(np.linalg.norm(y - ref) / np.linalg.norm(ref)), float(np.abs(y - ref).max() / np.abs(ref).max())


@pytest.mark.parametrize("skew", [False, True])
def test_moe_prefill_experts(skew):
    T, E = 256, 128

    @nki.jit
    def k(x, idx, aff, wgu, wd, wsgu, wsd, wsg):
        y = moe_prefill_experts(x, idx, aff, wgu, wd, wsgu, wsd, wsg)
        return _copy_out(y, T, H, nl.bfloat16, "y")

    rng = np.random.default_rng(2)
    x = rng.standard_normal((T, H)).astype(BF)
    idx = _idx(rng, T, E, skew)
    aff = rng.random((T, K)).astype(np.float32)
    aff /= aff.sum(1, keepdims=True)
    w = _weights(rng, E)
    y = np.asarray(nki.simulate(k)(x, idx, aff, *w)).astype(np.float32)
    l2, mx = _rel(y, _golden(x, idx, aff, *w))
    assert l2 < 1e-2 and mx < 2e-2, (l2, mx)


def test_moe_prefill_with_router():
    """Router + experts. Router weights are peaked so the 8th and 9th experts of every token are
    separated (a near-tie can legitimately flip between bf16 and fp32: T011)."""
    T, E = 128, 256
    rng = np.random.default_rng(3)
    x = rng.standard_normal((T, H)).astype(BF)
    rw = (rng.standard_normal((H, E)) * 0.05).astype(BF)
    rb = np.zeros((1, E), np.float32)
    w = _weights(rng, E)
    out = nki.simulate(moe_prefill_kernel)(x, rw, rb, *w, top_k=K)
    y, idx = np.asarray(out[0]).astype(np.float32), np.asarray(out[1])

    logits = x.astype(np.float32) @ rw.astype(np.float32)
    p = np.exp(logits - logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    order = np.argsort(-p, axis=1)
    gap = (np.take_along_axis(p, order[:, 7:8], 1) - np.take_along_axis(p, order[:, 8:9], 1))[:, 0]
    clear = gap > 1e-3 * p.max(1)
    assert clear.mean() > 0.8
    for t in np.nonzero(clear)[0]:
        assert set(idx[t]) == set(order[t, :K]), t
    aff = np.take_along_axis(p, idx.astype(np.int64), 1)
    aff /= aff.sum(1, keepdims=True)
    l2, mx = _rel(y, _golden(x, idx, aff, *w))
    assert l2 < 1e-2 and mx < 2e-2, (l2, mx)
