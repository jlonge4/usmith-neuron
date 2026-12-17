"""Kernels writing straight into the step's program tensors (scope.into via the step_ops wrappers): the
in-place result equals the standalone kernel result cast to the program dtype, bit for bit."""
import numpy as np
import pytest

nki = pytest.importorskip("nki", reason="needs NKI (the Neuron SDK, or the NKI CPU simulator)")
import ml_dtypes
import nki.isa as nisa
import nki.language as nl

from engines.deepseek_v4_1_flash.config import DSV41_FLASH as C
from engines.deepseek_v4_1_flash.kernels import step_ops as S
from engines.deepseek_v4_1_flash.kernels.experts import ds_experts_decode
from engines.deepseek_v4_1_flash.kernels.hc_mix import ds_hc_mix
from engines.deepseek_v4_1_flash.kernels.linear import ds_linear
from engines.deepseek_v4_1_flash.kernels.norm_router import ds_rmsnorm, ds_router
from engines.deepseek_v4_1_flash.kernels.sparse_attn import ds_sparse_attn_decode
from engines.deepseek_v4_1_flash.tests.test_nki_experts import E, _weights
from engines.deepseek_v4_1_flash.tests.test_nki_experts import K as EK
from engines.deepseek_v4_1_flash.tests.test_nki_sparse_attn import _case

BF = ml_dtypes.bfloat16


def _ret(t):
    r = nl.ndarray(t.shape, dtype=t.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=r, src=t)
    return r


def _bits(a, dt):
    return np.asarray(a).astype(dt).view(np.uint16 if dt == BF else np.uint32)


@nki.jit
def _k_rms(x, w):
    o = nl.ndarray((x.shape[0], 1, x.shape[1]), dtype=nl.bfloat16, buffer=nl.hbm)  # a 3D program view
    S.op_rmsnorm(x, w, o, tag="t", eps=1e-6)
    return _ret(o)


@nki.jit
def _k_lin(x, w):
    o = nl.ndarray((x.shape[0], w.shape[1]), dtype=nl.bfloat16, buffer=nl.hbm)
    S.op_linear(x, w, o, tag="t")
    return _ret(o)


@nki.jit
def _k_mix(x, fn, sc, base):
    n, hc = x.shape[0], x.shape[1]
    pre = nl.ndarray((n, hc), dtype=nl.float32, buffer=nl.hbm)
    post = nl.ndarray((n, hc), dtype=nl.float32, buffer=nl.hbm)
    comb = nl.ndarray((n, hc, hc), dtype=nl.float32, buffer=nl.hbm)
    S.op_hc_mix(x, fn, sc, base, pre, post, comb, tag="t", iters=20, hc_eps=1e-6, eps=1e-20)
    return _ret(pre), _ret(post), _ret(comb)


@nki.jit
def _k_router(x, gate, bias):
    idx = nl.ndarray((x.shape[0], 6), dtype=nl.int32, buffer=nl.hbm)
    wt = nl.ndarray((x.shape[0], 6), dtype=nl.float32, buffer=nl.hbm)
    S.op_router(x, gate, bias, idx, wt, tag="t")
    return _ret(idx), _ret(wt)


@nki.jit
def _k_attn(q, kv_new, ring, sink, pos, slots):
    o = nl.ndarray(q.shape, dtype=nl.bfloat16, buffer=nl.hbm)
    S.op_sparse_attn(q, kv_new, ring, sink, pos, slots, slots, o, tag="t", ratio=0, d=q.shape[2])
    return _ret(o)


@nki.jit
def _k_exp(x, idx, wt, w13, w2):
    o = nl.ndarray(x.shape, dtype=nl.bfloat16, buffer=nl.hbm)
    S.op_experts(x, idx, wt, w13, w2, o, tag="t", limit=C.swiglu_limit)
    return _ret(o)


@pytest.mark.parametrize("n", [1, 8])
def test_rmsnorm_linear_in_place(n):
    rng = np.random.default_rng(n)
    x = rng.standard_normal((n, 1024)).astype(BF)
    w = (1 + 0.1 * rng.standard_normal(1024)).astype(np.float32)
    ref = nki.simulate(ds_rmsnorm)(x, w, eps=1e-6)
    assert np.array_equal(_bits(nki.simulate(_k_rms)(x, w), BF).reshape(n, -1), _bits(ref, BF))
    wl = (rng.standard_normal((1024, 512)) * 0.03).astype(BF)
    assert np.array_equal(_bits(nki.simulate(_k_lin)(x, wl), BF), _bits(nki.simulate(ds_linear)(x, wl), BF))


@pytest.mark.parametrize("n", [1, 8])
def test_hc_mix_router_in_place(n):
    rng = np.random.default_rng(n + 1)
    hc, D = C.hc, C.dim
    x = rng.standard_normal((n, hc, D)).astype(BF)
    fn = (rng.standard_normal((24, hc * D)) * 0.01).astype(BF)
    sc = np.array([0.5, 0.7, 0.9], np.float32)
    base = (rng.standard_normal(24) * 0.1).astype(np.float32)
    got = nki.simulate(_k_mix)(x, fn, sc, base)
    ref = nki.simulate(ds_hc_mix)(x, fn, sc, base, iters=20, hc_eps=1e-6, norm_eps=1e-20, mix_major=True)
    for g, r in zip(got, ref):
        assert np.array_equal(_bits(g, np.float32), _bits(r, np.float32))
    xr = rng.standard_normal((n, D)).astype(BF)
    gate = (rng.standard_normal((D, C.experts)) * 0.02).astype(BF)
    bias = (rng.standard_normal(C.experts) * 0.01).astype(np.float32)
    gi, gw = nki.simulate(_k_router)(xr, gate, bias)
    ri, rw = nki.simulate(ds_router)(xr, gate, bias, top_k=6, route_scale=1.5)
    assert np.array_equal(np.asarray(gi), np.asarray(ri)) and np.array_equal(_bits(gw, np.float32), _bits(rw, np.float32))


@pytest.mark.parametrize("n", [1, 8])
def test_attn_experts_cast_in_place(n):
    rng = np.random.default_rng(n + 2)
    ins = _case(rng, n, 0)
    got = nki.simulate(_k_attn)(**ins)
    ref = nki.simulate(ds_sparse_attn_decode)(**ins)
    assert np.array_equal(_bits(got, BF), _bits(np.asarray(ref, np.float32), BF))
    w13, w2 = _weights(np.random.default_rng(7))
    x = (rng.standard_normal((n, C.dim)) * 0.02).astype(BF)
    idx = np.stack([rng.choice(E, EK, replace=False) for _ in range(n)]).astype(np.int32)
    wt = (rng.random((n, EK)) / EK * C.route_scale).astype(np.float32)
    got = nki.simulate(_k_exp)(x, idx, wt, w13, w2)
    ref = nki.simulate(ds_experts_decode)(x, idx, wt, w13, w2, limit=C.swiglu_limit)
    assert np.array_equal(_bits(got, BF), _bits(np.asarray(ref, np.float32), BF))


FA = tuple(float(x) for x in np.geomspace(1.0, 1e-4, 32))
FB = tuple(f * 0.5 for f in FA)


@nki.jit
def _k_rope3(x, positions):
    n = x.shape[0]
    outs = [nl.ndarray((n, 1, 512), dtype=nl.bfloat16, buffer=nl.hbm) for _ in range(3)]
    for i, fr in enumerate((FA, FB, FA)):  # the third call reuses the first call's cos / sin
        S.op_rope_heads(x, positions, outs[i], tag=f"t{i}", d=512, freqs=fr)
    return tuple(_ret(o) for o in outs)


@nki.jit
def _k_rope1(x, positions, which: int = 0):
    o = nl.ndarray((x.shape[0], 1, 512), dtype=nl.bfloat16, buffer=nl.hbm)
    S.op_rope_heads(x, positions, o, tag="t", d=512, freqs=(FA, FB)[which])
    return _ret(o)


@pytest.mark.parametrize("n", [1, 8])
def test_rope_cs_once_per_step(n):
    rng = np.random.default_rng(n + 3)
    x = rng.standard_normal((n, 512)).astype(BF)
    pos = rng.integers(0, 8192, n).astype(np.int32)
    a, b, c = nki.simulate(_k_rope3)(x, pos)
    ra = nki.simulate(_k_rope1)(x, pos, which=0)
    rb = nki.simulate(_k_rope1)(x, pos, which=1)
    assert np.array_equal(_bits(a, BF), _bits(ra, BF)) and np.array_equal(_bits(c, BF), _bits(ra, BF))
    assert np.array_equal(_bits(b, BF), _bits(rb, BF)) and not np.array_equal(_bits(a, BF), _bits(b, BF))
    pos2 = (pos + 7).astype(np.int32)  # a new trace with other positions recomputes
    assert not np.array_equal(_bits(nki.simulate(_k_rope1)(x, pos2, which=0), BF), _bits(ra, BF))
