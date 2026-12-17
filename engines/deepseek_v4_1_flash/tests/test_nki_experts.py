"""Routed experts TP decode (kernels/experts.py) in nki.simulate at LNC2 TP64 per-rank shapes:
384 experts x 36 intermediate columns, H 5120, top-6, fp8 weights (values inside trn2 e4m3's +-240).
ds_experts_decode is the h-major kernel (s2 after the down matmul) at B 1 / 8 / 32, with and without the
per-output-channel scales; ds_experts_decode_v1 (s2 dequantized in SBUF, the T008 builds) at B 1 / 8."""
import numpy as np
import pytest

nki = pytest.importorskip("nki", reason="needs NKI (the Neuron SDK, or the NKI CPU simulator)")
import ml_dtypes

from engines.deepseek_v4_1_flash import ref_kernels  # noqa: F401  (registers the ds_* refs)
from engines.deepseek_v4_1_flash.config import DSV41_FLASH as C
from engines.deepseek_v4_1_flash.kernels.experts import (
    ds_experts_decode,
    ds_experts_decode_v1,
)
from usmith.kernels.registry import get

TP = 64
D, E, K = C.dim, C.experts, C.top_k
I = C.moe_inter // TP
BF, F8 = ml_dtypes.bfloat16, ml_dtypes.float8_e4m3  # trn2 e4m3 (IEEE-style, max 240)


def _weights(rng):
    # per-output-channel scaled weights are O(1) in fp8; keep inside +-240 (trn2 e4m3)
    w13 = np.clip(rng.standard_normal((E, D, 2 * I)), -8, 8).astype(F8)
    w2 = np.clip(rng.standard_normal((E, I, D)), -8, 8).astype(F8)
    return w13, w2


@pytest.fixture(scope="module")
def weights():
    return _weights(np.random.default_rng(7))


@pytest.mark.parametrize("bsz", [1, 8, 32])
def test_experts_decode(bsz, weights):
    """Without scales (s13 = s2 = None): the h-major kernel sums the experts unscaled."""
    rng = np.random.default_rng(bsz)
    w13, w2 = weights
    x = (rng.standard_normal((bsz, D)) * 0.02).astype(BF)
    idx = np.stack([rng.choice(E, K, replace=False) for _ in range(bsz)]).astype(np.int32)
    wt = rng.random((bsz, K)).astype(np.float32)
    wt = wt / wt.sum(1, keepdims=True) * C.route_scale
    y = np.asarray(nki.simulate(ds_experts_decode)(x, idx, wt, w13, w2, limit=C.swiglu_limit), np.float32)
    ref, = get("ds_experts").ref({"e_first": 0, "limit": C.swiglu_limit, "top_k": K},
                                 [x.astype(np.float32), idx, wt, w13.astype(np.float32), w2.astype(np.float32)], None)
    # the kernel rounds the activation to bf16 before the down matmul (as moe_decode does)
    rel = np.linalg.norm(y - ref) / np.linalg.norm(ref)
    mx = np.abs(y - ref).max() / np.abs(ref).max()
    assert rel < 1e-2 and mx < 2e-2, (rel, mx)


@pytest.mark.parametrize("bsz,kern", [(1, ds_experts_decode), (8, ds_experts_decode), (32, ds_experts_decode),
                                      (1, ds_experts_decode_v1), (8, ds_experts_decode_v1)],
                         ids=["hm-1", "hm-8", "hm-32", "v1-1", "v1-8"])
def test_experts_decode_channel_scales(bsz, kern, weights):
    """fp8 experts with per-output-channel scales (the checkpoint's FP4 experts requantized at load)."""
    rng = np.random.default_rng(50 + bsz)
    w13, w2 = weights
    s13 = np.exp2(rng.integers(-9, -5, (E, 2 * I))).astype(np.float32) * (1 + 0.5 * rng.random((E, 2 * I))).astype(np.float32)
    s2 = np.exp2(rng.integers(-9, -5, (E, D))).astype(np.float32) * (1 + 0.5 * rng.random((E, D))).astype(np.float32)
    x = rng.standard_normal((bsz, D)).astype(BF)
    idx = np.stack([rng.choice(E, K, replace=False) for _ in range(bsz)]).astype(np.int32)
    wt = (rng.random((bsz, K)) * 0.5).astype(np.float32)
    y = np.asarray(nki.simulate(kern)(x, idx, wt, w13, w2, limit=C.swiglu_limit, s13=s13, s2=s2),
                   np.float32)
    ref, = get("ds_experts").ref({"e_first": 0, "limit": C.swiglu_limit, "top_k": K},
                                 [x.astype(np.float32), idx, wt, w13.astype(np.float32), w2.astype(np.float32),
                                  s13, s2], None)
    rel = np.linalg.norm(y - ref) / np.linalg.norm(ref)
    assert rel < 1e-2, rel
