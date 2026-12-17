"""RMSNorm and router (kernels/norm_router.py) in nki.simulate at LNC2 TP64 per-rank shapes."""
import numpy as np
import pytest

nki = pytest.importorskip("nki", reason="needs NKI (the Neuron SDK, or the NKI CPU simulator)")
import ml_dtypes

from engines.deepseek_v4_1_flash import ref_kernels  # noqa: F401  (registers the ds_* refs)
from engines.deepseek_v4_1_flash import ref_math as M
from engines.deepseek_v4_1_flash.config import DSV41_FLASH as C
from engines.deepseek_v4_1_flash.kernels.norm_router import ds_rmsnorm, ds_router
from usmith.kernels.registry import get

D, E, K = C.dim, C.experts, C.top_k
BF = ml_dtypes.bfloat16


def bf(a):
    return np.asarray(a, np.float32).astype(BF)


@pytest.mark.parametrize("n", [1, 8, 32, 128, 200])
def test_rmsnorm(n):
    rng = np.random.default_rng(n)
    x = bf(rng.standard_normal((n, D)) * 2)
    w = (1 + 0.1 * rng.standard_normal(D)).astype(np.float32)
    y = np.asarray(nki.simulate(ds_rmsnorm)(x, w, eps=C.eps)).astype(np.float32)
    ref = M.rms(x.astype(np.float32), w, C.eps)
    np.testing.assert_allclose(y, ref, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("n", [1, 8, 32, 128])
def test_router(n):
    rng = np.random.default_rng(100 + n)
    x = bf(rng.standard_normal((n, D)))
    gate = bf(rng.standard_normal((D, E)) * 0.02)
    bias = (0.05 * rng.standard_normal(E)).astype(np.float32)
    idx, wt = nki.simulate(ds_router)(x, gate, bias, top_k=K, route_scale=C.route_scale)
    idx, wt = np.asarray(idx), np.asarray(wt, np.float32)
    ridx, rwt = get("ds_router").ref({"top_k": K, "route_scale": C.route_scale},
                                     [x.astype(np.float32), gate.astype(np.float32), bias], None)
    # the kernel accumulates in fp32 PSUM from bf16 operands like the ref; rows whose 6th/7th biased
    # scores tie within that rounding may pick another expert, so compare as sets and count misses
    agree = np.mean([set(a) == set(b) for a, b in zip(idx.tolist(), ridx.tolist())])
    assert agree >= 0.95, agree
    for r in range(n):
        if set(idx[r]) == set(ridx[r]):
            o = np.argsort(idx[r]); ro = np.argsort(ridx[r])
            np.testing.assert_allclose(wt[r][o], rwt[r][ro], rtol=2e-3, atol=1e-5)


@pytest.mark.parametrize("D", [5120, 1280])
@pytest.mark.parametrize("n", [1, 8, 32])
def test_rmsnorm_dmajor_rounding(n, D):
    """The D-major decode path (n <= 32) matches the fp32 reference to bf16 rounding: at most one ulp apart,
    and nearly all values equal to the rounded reference."""
    rng = np.random.default_rng(7 * n + D)
    x = bf(rng.standard_normal((n, D)) * 2)
    w = (1 + 0.1 * rng.standard_normal(D)).astype(np.float32)
    y = np.asarray(nki.simulate(ds_rmsnorm)(x, w, eps=C.eps)).astype(np.float32)
    ref = M.rms(x.astype(np.float32), w, C.eps)
    rb = bf(ref).astype(np.float32)
    ulp = np.abs(rb) * 2.0 ** -7
    assert np.all(np.abs(y - rb) <= ulp + 1e-30) and np.mean(y == rb) > 0.99
