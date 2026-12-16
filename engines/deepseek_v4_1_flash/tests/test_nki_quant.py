"""fp32-emulated quantize-dequantize (kernels/quant.py) against ref_math's fp8_qdq / fp4_qdq."""
import numpy as np
import pytest

nki = pytest.importorskip("nki", reason="needs NKI (the Neuron SDK, or the NKI CPU simulator)")
import nki.isa as nisa
import nki.language as nl

from engines.deepseek_v4_1_flash import ref_math as M
from engines.deepseek_v4_1_flash.kernels.quant import qdq


def _kernel(block, fmt, scale):
    @nki.jit
    def k(x):
        n, d = x.shape
        o = nl.ndarray((n, d), dtype=nl.float32, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
        t = nl.ndarray((n, d), dtype=nl.float32, buffer=nl.sbuf, name="t")
        nisa.dma_copy(dst=t, src=x)
        qdq(t, n, d, block, fmt, scale, "q")
        nisa.dma_copy(dst=o, src=t)
        return o
    return k


@pytest.mark.parametrize("block,fmt,scale", [(32, "fp8", "e8m0"), (32, "fp4", "e8m0"), (16, "fp4", "e4m3")])
def test_qdq(block, fmt, scale):
    rng = np.random.default_rng(block)
    x = (rng.standard_normal((64, 512)) * np.exp(rng.uniform(-6, 6, (64, 1)))).astype(np.float32)
    x[0, :block] = 0.0  # an all-zero block
    y = np.asarray(nki.simulate(_kernel(block, fmt, scale))(x), np.float32)
    ref = M.fp8_qdq(x, block) if fmt == "fp8" else M.fp4_qdq(x, block, scale)
    exact = np.mean(y == ref)
    assert exact > 0.999, exact  # e4m3 scales divide by a non-power of two: rare boundary flips
    np.testing.assert_allclose(y, ref, rtol=0.6, atol=1e-30)
