"""Routed experts for a prefill chunk (kernels/experts_prefill.py) in nki.simulate against ds_experts' ref,
at TP64 (384 experts of inter 36 per rank, fp8 weights), with skewed routing (a hot expert over one block)."""
import numpy as np
import pytest

nki = pytest.importorskip("nki", reason="needs NKI (the Neuron SDK, or the NKI CPU simulator)")
import ml_dtypes

from engines.deepseek_v4_1_flash import ref_kernels  # noqa: F401  (registers the ds_* refs)
from engines.deepseek_v4_1_flash.kernels.experts_prefill import ds_experts_prefill
from usmith.kernels.registry import get

BF, F8 = ml_dtypes.bfloat16, ml_dtypes.float8_e4m3
E, H, I, K = 384, 5120, 36, 6
f = lambda a: np.asarray(a, np.float32)


@pytest.fixture(scope="module")
def weights():
    rng = np.random.default_rng(0)
    w13 = np.clip(rng.standard_normal((E, H, 2 * I)) * 0.5, -8, 8).astype(F8)
    w2 = np.clip(rng.standard_normal((E, I, H)) * 0.5, -8, 8).astype(F8)
    return w13, w2


@pytest.mark.parametrize("T", [128, 1024, 2048])
def test_experts_prefill(weights, T):
    w13, w2 = weights
    rng = np.random.default_rng(T)
    x = (rng.standard_normal((T, H)) * 0.05).astype(BF)
    idx = np.stack([rng.choice(E, K, replace=False) for _ in range(T)]).astype(np.int32)
    for t in range(min(T, 300)):  # expert 7 takes > 2 blocks (the router never repeats an expert in a row)
        if 7 not in idx[t]:
            idx[t, 0] = 7
    wt = (rng.random((T, K)) * 0.5).astype(np.float32)
    y = f(nki.simulate(ds_experts_prefill)(x, idx, wt, w13, w2, limit=10.0))
    ref, = get("ds_experts").ref({"e_first": 0, "limit": 10.0}, [f(x), idx, wt, w13, w2], None)
    rel = np.linalg.norm(y - ref) / np.linalg.norm(ref)
    assert rel < 1e-2, rel


def test_experts_prefill_channel_scales(weights):
    w13, w2 = weights
    rng = np.random.default_rng(3)
    T = 256
    s13 = (np.exp2(rng.integers(-9, -5, (E, 2 * I))) * (1 + 0.5 * rng.random((E, 2 * I)))).astype(np.float32)
    s2 = (np.exp2(rng.integers(-9, -5, (E, H))) * (1 + 0.5 * rng.random((E, H)))).astype(np.float32)
    x = rng.standard_normal((T, H)).astype(BF)
    idx = np.stack([rng.choice(E, K, replace=False) for _ in range(T)]).astype(np.int32)
    wt = (rng.random((T, K)) * 0.5).astype(np.float32)
    y = f(nki.simulate(ds_experts_prefill)(x, idx, wt, w13, w2, limit=10.0, s13=s13, s2=s2))
    ref, = get("ds_experts").ref({"e_first": 0, "limit": 10.0}, [f(x), idx, wt, w13, w2, s13, s2], None)
    rel = np.linalg.norm(y - ref) / np.linalg.norm(ref)
    assert rel < 1e-2, rel
