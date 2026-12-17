"""q rope, new window KV and output post (kernels/attn_rows.py) in nki.simulate against the ds_* refs."""
import numpy as np
import pytest

nki = pytest.importorskip("nki", reason="needs NKI (the Neuron SDK, or the NKI CPU simulator)")
import ml_dtypes

from engines.deepseek_v4_1_flash import ref_kernels  # noqa: F401  (registers the ds_* refs)
from engines.deepseek_v4_1_flash import ref_math as M
from engines.deepseek_v4_1_flash.config import DSV41_FLASH as C
from engines.deepseek_v4_1_flash.kernels.attn_rows import (
    ds_kv_new,
    ds_o_post,
    ds_rope_heads,
)
from usmith.kernels.registry import get

BF = ml_dtypes.bfloat16
D = C.head_dim
LAYER = 2  # a compressed layer (YaRN rotary frequencies)


def _cs(pos):
    return M.rope_cos_sin(M.layer_rope(C, LAYER), pos)


def _attrs():
    from engines.deepseek_v4_1_flash.model import _rope_attrs
    return _rope_attrs(C, LAYER)


@pytest.mark.parametrize("n", [1, 32, 200])
def test_kv_new(n):
    rng = np.random.default_rng(n)
    kv = (rng.standard_normal((n, D)) * 2).astype(BF)
    w = (1 + 0.1 * rng.standard_normal(D)).astype(np.float32)
    pos = rng.integers(0, 8192, n).astype(np.int32)
    c, s = _cs(pos)
    y = np.asarray(nki.simulate(ds_kv_new)(kv, w, c, s, eps=C.eps), np.float32)
    ref, = get("ds_kv_new").ref({"eps": C.eps, **_attrs()}, [kv.astype(np.float32), w, pos], None)
    # rms/rope rounding can move a value across an fp8 rounding boundary: allow a few one-step flips
    bad = ~np.isclose(y, ref, rtol=1e-6, atol=1e-6)
    assert bad.mean() < 2e-3, bad.mean()
    np.testing.assert_allclose(y, ref, rtol=0.07, atol=1e-3)


@pytest.mark.parametrize("n", [1, 32, 200])
def test_rope_heads_and_o_post(n):
    rng = np.random.default_rng(10 + n)
    pos = rng.integers(0, 8192, n).astype(np.int32)
    c, s = _cs(pos)
    x = rng.standard_normal((n, D)).astype(BF)
    q = np.asarray(nki.simulate(ds_rope_heads)(x, c, s, d=D), np.float32)
    rq, = get("ds_rope_heads").ref({"d": D, **_attrs()}, [x.astype(np.float32), pos], None)
    np.testing.assert_allclose(q, rq, rtol=1e-2, atol=1e-2)
    o = rng.standard_normal((n, 1, D)).astype(np.float32)
    y = np.asarray(nki.simulate(ds_o_post)(o, c, s), np.float32)
    ro, = get("ds_o_post").ref({"d": D, **_attrs()}, [o, pos], None)
    bad = ~np.isclose(y, ro, rtol=1e-6, atol=1e-6)
    assert bad.mean() < 2e-3, bad.mean()
    np.testing.assert_allclose(y, ro, rtol=0.07, atol=1e-3)
