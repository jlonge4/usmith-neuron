"""Dense linear and hc pre/post kernels in nki.simulate at LNC2 TP64 per-rank shapes."""
import numpy as np
import pytest

nki = pytest.importorskip("nki", reason="needs NKI (the Neuron SDK, or the NKI CPU simulator)")
import ml_dtypes

from engines.deepseek_v4_1_flash import ref_math as M
from engines.deepseek_v4_1_flash.config import DSV41_FLASH as C
from engines.deepseek_v4_1_flash.kernels.hc_apply import ds_hc_post, ds_hc_pre
from engines.deepseek_v4_1_flash.kernels.linear import ds_linear

BF, F8 = ml_dtypes.bfloat16, ml_dtypes.float8_e4m3  # trn2 e4m3, max 240
D, HC = C.dim, C.hc
TP = 64
# (K, N, weight dtype) per projection at TP64: wq_a / wkv / wo_b replicated (T001), wq_b one head,
# shared expert column/row slices, lm head vocab slice
SHAPES = {
    "wq_a": (D, C.q_lora, F8), "wkv": (D, C.head_dim, F8), "wq_b": (C.q_lora, C.head_dim, F8),
    "wo_b": (C.o_groups * C.o_lora, D, F8), "shared_w13": (D, 2 * C.moe_inter // TP, F8),
    "shared_w2": (C.moe_inter // TP, D, F8),
    "lm_head": (D, -(-C.vocab // TP), BF),
}


@pytest.mark.parametrize("name", [k for k, v in SHAPES.items() if v])  # ty: ignore[redundant-condition]
@pytest.mark.parametrize("n", [1, 32, 200])
def test_linear(name, n):
    K, N, wd = SHAPES[name]
    rng = np.random.default_rng(n + K + N)
    x = (rng.standard_normal((n, K))).astype(BF)
    w = np.clip(rng.standard_normal((K, N)) * (1.0 if wd is F8 else 0.02), -8, 8).astype(wd)
    y = np.asarray(nki.simulate(ds_linear)(x, w), np.float32)
    ref = x.astype(np.float32) @ w.astype(np.float32)
    rel = np.linalg.norm(y - ref) / np.linalg.norm(ref)
    assert rel < 5e-3, rel


@pytest.mark.parametrize("name", [k for k, v in SHAPES.items() if v])  # ty: ignore[redundant-condition]
@pytest.mark.parametrize("n", [1, 32])
def test_linear_two_core_grid(name, n, monkeypatch):
    """Launched as a 2-program grid (one per LNC2 physical core) with USMITH_CORE_SPLIT=1 the decode linear
    splits its columns by nl.program_id and meets at a core barrier: bit-identical to the 1-program launch."""
    monkeypatch.setenv("USMITH_CORE_SPLIT", "1")
    K, N, wd = SHAPES[name]
    rng = np.random.default_rng(7 + n + K + N)
    x = (rng.standard_normal((n, K))).astype(BF)
    w = np.clip(rng.standard_normal((K, N)) * (1.0 if wd is F8 else 0.02), -8, 8).astype(wd)
    y1 = np.asarray(nki.simulate(ds_linear)(x, w), np.float32)
    y2 = np.asarray(nki.simulate(ds_linear[2])(x, w), np.float32)
    np.testing.assert_array_equal(y2, y1)


@pytest.mark.parametrize("n", [1, 3, 8, 32, 200])  # 1-8: D on partitions; 32, 200: rows on partitions
def test_hc_pre_post(n):
    rng = np.random.default_rng(n)
    x = (rng.standard_normal((n, HC, D)) * 2).astype(BF)
    pre = rng.random((n, HC)).astype(np.float32)
    y = np.asarray(nki.simulate(ds_hc_pre)(x, pre), np.float32)
    np.testing.assert_allclose(y, M.hc_pre(x.astype(np.float32), pre), rtol=1e-2, atol=2e-2)
    yy = (rng.standard_normal((n, D))).astype(BF)
    post = (2 * rng.random((n, HC))).astype(np.float32)
    comb = rng.random((n, HC, HC)).astype(np.float32)
    o = np.asarray(nki.simulate(ds_hc_post)(yy, x, post, comb), np.float32)
    ref = M.hc_post(yy.astype(np.float32), x.astype(np.float32), post, comb)
    np.testing.assert_allclose(o, ref, rtol=1e-2, atol=3e-2)


@pytest.mark.parametrize("name", [k for k in SHAPES if k != "lm_head"])
@pytest.mark.parametrize("n", [1, 8, 32, 200])
def test_linear_fp8dr(name, n):
    """lin_dtype=fp8dr: e4m3 weights with a pow2 scale per column, activations quantized per row in-kernel,
    double-row matmuls: the ref (ref_kernels linear_fp8dr) rounded to bf16."""
    from engines.deepseek_v4_1_flash import ref_kernels as RK
    from engines.deepseek_v4_1_flash.export import requant_rows
    from engines.deepseek_v4_1_flash.kernels.linear import ds_linear_fp8dr
    K, N, _ = SHAPES[name]
    rng = np.random.default_rng(3 + n + K + N)
    x = (rng.standard_normal((n, K)) * np.exp(rng.uniform(-3, 3, (n, 1)))).astype(BF)
    q, s = requant_rows((rng.standard_normal((N, K)) * 0.02).astype(np.float32))
    w = np.ascontiguousarray(q.T)
    y = np.asarray(nki.simulate(ds_linear_fp8dr)(x, w, s), np.float32)
    ref = RK._linear_fp8dr_ref({}, [x.astype(np.float32), w.astype(np.float32), s], None)[0]
    rb = ref.astype(BF).astype(np.float32)
    # fp32 summation order flips a few bf16 roundings: one ulp on under 1% of the outputs
    assert np.linalg.norm(y - rb) / np.linalg.norm(ref) < 1e-4 and np.mean(y == rb) > 0.99
