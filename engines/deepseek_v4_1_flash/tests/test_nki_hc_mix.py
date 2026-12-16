"""hc_mix (kernels/hc_mix.py) in nki.simulate at real shapes: x [n, 4, 5120] bf16, hc_fn bf16 (T006)."""
import numpy as np
import pytest

nki = pytest.importorskip("nki", reason="needs NKI (the Neuron SDK, or the NKI CPU simulator)")
import ml_dtypes

from engines.deepseek_v4_1_flash import ref_math as M
from engines.deepseek_v4_1_flash.config import DSV41_FLASH as C
from engines.deepseek_v4_1_flash.kernels.hc_mix import ds_hc_mix

BF = ml_dtypes.bfloat16
HC, D = C.hc, C.dim
MIX = (2 + HC) * HC


@pytest.mark.parametrize("n", [1, 3, 8, 32, 128, 160])
def test_hc_mix(n):
    rng = np.random.default_rng(n)
    x = (rng.standard_normal((n, HC, D)) * 3).astype(BF)
    fn = (rng.standard_normal((MIX, HC * D)) * 0.02).astype(BF)
    scale = np.array([0.8, 1.1, 1.3], np.float32)
    base = (rng.standard_normal(MIX) * 0.5).astype(np.float32)
    pre, post, comb = nki.simulate(ds_hc_mix)(x, np.ascontiguousarray(fn.T), scale, base, iters=C.hc_iters,
                                             hc_eps=C.hc_eps, norm_eps=C.eps)
    rp, rq, rc = M.hc_mixes(x.astype(np.float32), fn.astype(np.float32), scale, base, HC, C.hc_iters, C.hc_eps, C.eps)
    for got, ref in ((pre, rp), (post, rq), (comb, rc)):
        np.testing.assert_allclose(np.asarray(got, np.float32), ref, rtol=2e-3, atol=2e-4)
