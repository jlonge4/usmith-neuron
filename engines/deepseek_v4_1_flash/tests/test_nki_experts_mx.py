"""MXFP4 routed experts on trn3 (kernels/experts_mx.py) in nki.simulate against the reference itself: golden
``model.Expert`` built with fp4 weights (``linear`` -> ``act_quant`` + ``fp4_gemm``), filled with the same
checkpoint-format bytes (e2m1 codes two per byte, e8m0 scales per 32 inputs) that ``mx_layout`` repacks.

The weights are random codes with random block scales, so a wrong nibble order, scale row, quadrant
placement or contraction tile gives O(1) errors. Expert ids differ per pick and repeat across rows.
Run with ``NEURON_PLATFORM_TARGET_OVERRIDE=trn3`` (the MX ops are NeuronCore-v4 only; the simulator does
not check the target, so the test refuses to run for another one).
"""
import os

import numpy as np
import pytest

nki = pytest.importorskip("nki", reason="needs NKI (the Neuron SDK, or the NKI CPU simulator)")
torch = pytest.importorskip("torch")
import ml_dtypes

from engines.deepseek_v4_1_flash.config import DSV41_FLASH as C
from engines.deepseek_v4_1_flash.mx_layout import k_tiles, mx_pack, mx_pack_experts

pytestmark = pytest.mark.skipif(os.environ.get("NEURON_PLATFORM_TARGET_OVERRIDE") != "trn3",
                                reason="MX kernels: run with NEURON_PLATFORM_TARGET_OVERRIDE=trn3")
BF = ml_dtypes.bfloat16


def _weight(rng, n, k):
    """Checkpoint-format fp4 weight [n, k]: bytes [n, k/2] (random codes) and e8m0 scale bits [n, k/32]
    (2^-9 .. 2^-4, so expert outputs are O(0.1 .. 10))."""
    return rng.integers(0, 256, (n, k // 2), dtype=np.uint8), rng.integers(118, 124, (n, k // 32), dtype=np.uint8)


def _golden_expert(H, I, w):
    from engines.deepseek_v4_1_flash.golden import model as G
    ex = G.Expert(H, I, dtype=torch.float4_e2m1fn_x2, swiglu_limit=C.swiglu_limit)
    for name, (wb, sb) in zip(("w1", "w3", "w2"), w):
        lin = getattr(ex, name)
        lin.weight.data.view(torch.uint8).copy_(torch.from_numpy(wb))
        lin.scale.data.view(torch.uint8).copy_(torch.from_numpy(sb))
    return ex


def golden(x, idx, wt, experts, H, I):
    """y[b] = sum_j Expert_{idx[b, j]}(x[b], wt[b, j]) in fp32, as golden MoE.forward (bf16 model dtype)."""
    from engines.deepseek_v4_1_flash.golden import model as G
    y = torch.zeros(x.shape, dtype=torch.float32)
    xt = torch.from_numpy(x.astype(np.float32)).bfloat16()
    with torch.no_grad(), G.set_dtype(torch.bfloat16):
        for b in range(x.shape[0]):
            for j in range(idx.shape[1]):
                ex = _golden_expert(H, I, experts[idx[b, j]])
                y[b:b + 1] += ex(xt[b:b + 1], torch.tensor([[wt[b, j]]], dtype=torch.float32))
    return y.numpy()


def test_k_tiles_and_pack():
    """Layout: 512-input tiles then 64 / 32 partition tails; each x4 word holds 4 consecutive inputs in
    nibble order c0 | c1 << 4 | c2 << 8 | c3 << 12, and scale row g of a tile names inputs 32g .. 32g + 32."""
    assert k_tiles(5120) == [(512 * t, 128) for t in range(10)]
    assert k_tiles(2304) == [(0, 128), (512, 128), (1024, 128), (1536, 128), (2048, 64)]
    assert k_tiles(384) == [(0, 64), (256, 32)]
    rng = np.random.default_rng(0)
    wb, sb = _weight(rng, 3, 384)
    d, s = mx_pack(wb, sb)
    codes = np.stack([wb & 15, wb >> 4], -1).reshape(3, 384)
    for t, (base, p) in enumerate(k_tiles(384)):
        for pp in (0, p - 1):
            i = base + 4 * pp
            assert all(int(d[pp, t, n]) == sum(int(codes[n, i + q]) << (4 * q) for q in range(4)) for n in range(3))
        assert (s[:p // 8, t] == sb[:, base // 32:base // 32 + p // 8].T).all() and not s[p // 8:, t].any()
        assert not d[p:, t].any()


CASES = {
    # name: (H, I, local experts, B, top-k); I's contraction tiles: 384 = 64 + 32 partitions, 512 = one tile
    "h1024_i384_b3": (1024, 384, 8, 3, 6),
    "h512_i512_b4_k2": (512, 512, 4, 4, 2),
    # DeepSeek-V4.1 whole-expert shapes (EP: H 5120, I 2304 = 4 tiles + a 64-partition tail), one row, 3 picks
    # (top-6 accumulation is covered above; 6 full experts take ~55 s of the 60 s simulator budget)
    "h5120_i2304_b1_k3": (C.dim, C.moe_inter, 4, 1, 3),
}


@pytest.mark.parametrize("name", list(CASES))
def test_experts_decode_mx(name):
    from engines.deepseek_v4_1_flash.kernels.experts_mx import ds_experts_decode_mx
    H, I, E, B, K = CASES[name]
    rng = np.random.default_rng(len(name))
    experts = [(_weight(rng, I, H), _weight(rng, I, H), _weight(rng, H, I)) for _ in range(E)]
    packed = [mx_pack_experts(w1[0], w1[1], w3[0], w3[1], w2[0], w2[1]) for w1, w3, w2 in experts]
    w13, w13_s, w2, w2_s = (np.stack([p[i] for p in packed]) for i in range(4))
    x = (rng.standard_normal((B, H)) * np.exp(rng.uniform(-2, 2, (B, 1)))).astype(BF)
    idx = np.stack([rng.choice(E, K, replace=False) for _ in range(B)]).astype(np.int32)
    wt = rng.random((B, K)).astype(np.float32)
    wt = wt / wt.sum(1, keepdims=True) * C.route_scale
    y = np.asarray(nki.simulate(ds_experts_decode_mx)(x, idx, wt, w13, w13_s, w2, w2_s, limit=C.swiglu_limit),
                   np.float32)
    ref = golden(x, idx, wt, experts, H, I)
    rel = [float(np.linalg.norm(y[b] - ref[b]) / np.linalg.norm(ref[b])) for b in range(B)]
    print(f"{name}: rel L2 per row {', '.join(f'{r:.2e}' for r in rel)}")
    # same fp8 / fp4 values and scales as the reference; differences: fp32 accumulation order (the
    # reference sums per 32-input block), bf16 roundings it flips, quantize_mx's subnormal tail
    assert max(rel) < 1e-3, rel
