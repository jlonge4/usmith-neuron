"""The CPU shims of the tilelang kernels (golden/kernel_cpu.py) against a direct reading of the
tilelang semantics on small inputs, and the usmith ``ref_math`` quantizers against the shims."""
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ml_dtypes")

from engines.deepseek_v4_1_flash import ref_math as M
from engines.deepseek_v4_1_flash.golden import kernel_cpu as K

GRID = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def _pow2_ceil_exact(v: float) -> float:
    """2^ceil(log2 v) by exact float arithmetic (v > 0, normal fp32)."""
    m, e = math.frexp(v)  # v = m * 2^e, m in [0.5, 1)
    return 2.0 ** (e - 1) if m == 0.5 else 2.0 ** e


def _f32(v):
    return float(np.float32(v))


def _fp8(v: float) -> float:
    return float(torch.tensor(v, dtype=torch.float32).to(torch.float8_e4m3fn).float())


def _fp4(v: float) -> float:
    """Nearest e2m1 grid value, ties to the even code (codes 0, 2, 4, 6 = 0, 1, 2, 4), saturating."""
    a = min(abs(v), 6.0)
    best = min(range(8), key=lambda i: (abs(GRID[i] - a), i % 2))
    return math.copysign(GRID[best], v)


def _rand(shape, seed=0, scale=3.0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(*shape, generator=g) * scale
    x[0, :32] = 0.0  # an all-zero block hits the amax floor
    x[1, :32] *= 1e-6
    x[2, 5] = 448.0 * 4  # one block whose amax is an exact power-of-2 multiple of the fp8 max
    return x


def test_fast_log2_ceil_and_pow2():
    v = torch.tensor([1e-30, 2.0 ** -126, 0.1, 0.5, 1.0, 1.0000001, 3.0, 4.0, 1e20], dtype=torch.float32)
    got = K.fast_pow2(K.fast_log2_ceil(v))
    ref = torch.tensor([_pow2_ceil_exact(float(x)) for x in v], dtype=torch.float32)
    assert torch.equal(got, ref)


@pytest.mark.parametrize("round_scale", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_act_quant_matches_tilelang_reading(round_scale, dtype):
    x = _rand((4, 96)).to(dtype)
    fmt = "ue8m0" if round_scale else None
    y, s = K.act_quant(x.clone(), 32, fmt, torch.float32)
    yi = K.act_quant(x.clone(), 32, fmt, torch.float32, inplace=True)
    xf = x.float().numpy()
    inv = _f32(1.0 / 448.0)
    for r in range(4):
        for b in range(3):
            blk = xf[r, 32 * b:32 * (b + 1)]
            amax = max(float(np.abs(blk).max()), _f32(1e-4))
            sc = _pow2_ceil_exact(_f32(amax * inv)) if round_scale else _f32(amax * inv)
            assert float(s[r, b]) == sc
            for j in range(32):
                q = _fp8(min(max(_f32(float(blk[j]) / sc), -448.0), 448.0))
                assert float(y[r, 32 * b + j].float()) == q
                assert float(yi[r, 32 * b + j].float()) == float(torch.tensor(q * sc).to(dtype).float())


@pytest.mark.parametrize("scale_dtype", [torch.float8_e8m0fnu, torch.float8_e4m3fn])
def test_fp4_act_quant_matches_tilelang_reading(scale_dtype):
    bs = 32 if scale_dtype == torch.float8_e8m0fnu else 16
    x = _rand((4, 64), seed=1)
    packed, s = K.fp4_act_quant(x.clone(), bs, False, scale_dtype)
    yi = K.fp4_act_quant(x.clone(), bs, True, scale_dtype)
    vals = K.unpack_fp4(packed)
    xf = x.numpy()
    for r in range(4):
        for b in range(64 // bs):
            blk = xf[r, bs * b:bs * (b + 1)]
            amax = float(np.abs(blk).max())
            if scale_dtype == torch.float8_e4m3fn:
                sc = _fp8(_f32(max(amax, 6 * 2.0 ** -9) / 6.0))
            else:
                sc = _pow2_ceil_exact(_f32(max(amax, 6 * 2.0 ** -126) * _f32(1 / 6.0)))
            assert float(s[r, b].float()) == sc
            for j in range(bs):
                q = _fp4(min(max(_f32(float(blk[j]) / sc), -6.0), 6.0))
                assert float(vals[r, bs * b + j]) == q
                assert float(yi[r, bs * b + j]) == _f32(q * sc)


def test_fp4_pack_order_is_low_nibble_first():
    v = torch.tensor([[0.5, -6.0, 1.5, 0.0]])
    b = K.pack_fp4(v).view(torch.uint8)
    assert b.tolist() == [[0x01 | (0x0F << 4), 0x03]]
    assert torch.equal(K.unpack_fp4(K.pack_fp4(v)), v)


def test_round_fp4_ties_to_even():
    x = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 7.0, -0.25, -2.5])
    ref = torch.tensor([_fp4(float(v)) for v in x])
    assert torch.equal(K.round_fp4(x), ref)


@pytest.mark.parametrize("block", [32, 128])
def test_fp8_gemm_is_dequantized_matmul(block):
    g = torch.Generator().manual_seed(2)
    M_, N, Kd = 5, 160, 256
    a, sa = K.act_quant(torch.randn(M_, Kd, generator=g), block, "ue8m0", torch.float8_e8m0fnu)
    b = (torch.randn(N, Kd, generator=g) * 10).to(torch.float8_e4m3fn)
    sb = torch.exp2(torch.randint(-4, 2, (-(-N // block), Kd // block), generator=g).float()).to(torch.float8_e8m0fnu)
    with torch.no_grad():
        prev = torch.get_default_dtype()
        torch.set_default_dtype(torch.float32)
        try:
            c = K.fp8_gemm(a, sa, b, sb, torch.float8_e8m0fnu, block)
        finally:
            torch.set_default_dtype(prev)
    A = a.double() * sa.double().repeat_interleave(block, -1)
    Bd = b.double() * sb.double().repeat_interleave(block, 0)[:N].repeat_interleave(block, 1)
    assert torch.allclose(c.double(), A @ Bd.T, rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize("act_block", [32, 128])
def test_fp4_gemm_is_dequantized_matmul(act_block):
    g = torch.Generator().manual_seed(3)
    M_, N, Kd = 4, 96, 256
    a, sa = K.act_quant(torch.randn(M_, Kd, generator=g), act_block, "ue8m0", torch.float8_e8m0fnu)
    w = K.round_fp4(torch.randn(N, Kd, generator=g) * 3)
    b = K.pack_fp4(w)
    sb = torch.exp2(torch.randint(-3, 3, (N, Kd // 32), generator=g).float()).to(torch.float8_e8m0fnu)
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        c = K.fp4_gemm(a, sa, b, sb, torch.float8_e8m0fnu, act_block)
    finally:
        torch.set_default_dtype(prev)
    A = a.double() * sa.double().repeat_interleave(act_block, -1)
    Bd = w.double() * sb.double().repeat_interleave(32, -1)
    assert torch.allclose(c.double(), A @ Bd.T, rtol=1e-5, atol=1e-4)


def _attn_naive(q, kv, sink, idx, scale):
    b, m, h, d = q.shape
    o = torch.zeros(b, m, h, d, dtype=torch.float64)
    for bi in range(b):
        for mi in range(m):
            sel = [int(i) for i in idx[bi, mi] if i != -1]
            if not sel:
                continue
            k = kv[bi, sel].double()
            s = q[bi, mi].double() @ k.T * scale  # [h, n]
            mx = s.max(-1, keepdim=True).values
            e = torch.exp(s - mx)
            den = e.sum(-1) + torch.exp(sink.double() - mx[:, 0])
            o[bi, mi] = (e @ k) / den[:, None]
    return o


def test_sparse_attn_matches_softmax_with_sink():
    g = torch.Generator().manual_seed(4)
    b, m, h, d, n, topk = 2, 3, 4, 32, 150, 100  # two 64-blocks, the second partly past topk
    q = torch.randn(b, m, h, d, generator=g)
    kv = torch.randn(b, n, d, generator=g)
    sink = torch.randn(h, generator=g)
    idx = torch.randint(0, n, (b, m, topk), generator=g, dtype=torch.int32)
    idx[0, 0, ::3] = -1
    idx[1, 2, :] = -1  # a row with no key at all: zeros
    idx[0, 1, 64:] = -1  # a whole block of -1 after real keys
    got = K.sparse_attn(q, kv, sink, idx, d ** -0.5)
    ref = _attn_naive(q, kv, sink, idx, d ** -0.5)
    assert torch.allclose(got.double(), ref, rtol=1e-5, atol=1e-6)
    assert torch.equal(got[1, 2], torch.zeros(h, d))
    # bf16 inputs: probabilities in bf16 before the second GEMM, output bf16
    gb = K.sparse_attn(q.bfloat16(), kv.bfloat16(), sink, idx, d ** -0.5)
    assert gb.dtype == torch.bfloat16
    assert torch.allclose(gb.double(), _attn_naive(q.bfloat16().float(), kv.bfloat16().float(), sink, idx, d ** -0.5),
                          rtol=3e-2, atol=3e-2)


def test_hc_split_sinkhorn_matches_kernel_loops():
    g = torch.Generator().manual_seed(5)
    hc, iters, eps = 4, 20, 1e-6
    mixes = torch.randn(2, 3, (2 + hc) * hc, generator=g)
    sc = torch.rand(3, generator=g) + 0.5
    base = torch.randn((2 + hc) * hc, generator=g)
    pre, post, comb = K.hc_split_sinkhorn(mixes, sc, base, hc, iters, eps)
    m = mixes.view(-1, (2 + hc) * hc).double()
    sc, base = sc.double(), base.double()
    for i in range(m.shape[0]):
        r = m[i]
        p_ref = [1 / (1 + math.exp(-(r[j] * sc[0] + base[j]))) + eps for j in range(hc)]
        q_ref = [2 / (1 + math.exp(-(r[j + hc] * sc[1] + base[j + hc]))) for j in range(hc)]
        c = [[float(r[j * hc + k + 2 * hc] * sc[2] + base[j * hc + k + 2 * hc]) for k in range(hc)] for j in range(hc)]
        for j in range(hc):
            mx = max(c[j])
            e = [math.exp(v - mx) for v in c[j]]
            c[j] = [v / sum(e) + eps for v in e]
        col = [sum(c[j][k] for j in range(hc)) for k in range(hc)]
        c = [[c[j][k] / (col[k] + eps) for k in range(hc)] for j in range(hc)]
        for _ in range(iters - 1):
            c = [[v / (sum(row) + eps) for v in row] for row in c]
            col = [sum(c[j][k] for j in range(hc)) for k in range(hc)]
            c = [[c[j][k] / (col[k] + eps) for k in range(hc)] for j in range(hc)]
        assert np.allclose(pre.view(-1, hc)[i].numpy(), p_ref, rtol=1e-6)
        assert np.allclose(post.view(-1, hc)[i].numpy(), q_ref, rtol=1e-6)
        assert np.allclose(comb.view(-1, hc, hc)[i].numpy(), c, rtol=1e-5, atol=1e-7)
    r_pre, _, r_comb = M.hc_split_sinkhorn(mixes.view(-1, (2 + hc) * hc).numpy(), sc.float().numpy(),
                                                base.float().numpy(), hc, iters, eps)
    assert np.allclose(r_comb, comb.view(-1, hc, hc).numpy(), rtol=1e-5, atol=1e-7)
    assert np.allclose(r_pre, pre.view(-1, hc).numpy(), rtol=1e-6)


# ------------------------------------------------------------------ usmith ref_math against the shims
def test_ref_math_fp8_qdq_equals_act_quant():
    x = _rand((8, 128), seed=6)
    ref = K.act_quant(x.clone(), 32, "ue8m0", torch.float8_e8m0fnu, inplace=True).numpy()
    assert np.array_equal(M.fp8_qdq(x.numpy(), 32), ref)


@pytest.mark.parametrize("scale,block,sdt", [("e8m0", 32, torch.float8_e8m0fnu), ("e4m3", 16, torch.float8_e4m3fn)])
def test_ref_math_fp4_qdq_equals_fp4_act_quant(scale, block, sdt):
    x = _rand((8, 128), seed=7)
    ref = K.fp4_act_quant(x.clone(), block, True, sdt).numpy()
    assert np.array_equal(M.fp4_qdq(x.numpy(), block, scale), ref)
