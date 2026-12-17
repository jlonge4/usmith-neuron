"""CPU torch equivalents of the tilelang kernels in the model repo's ``inference/kernel.py`` (314113f8).

Written from the tilelang source, one function per kernel wrapper, same signatures. Every step keeps
the kernel's arithmetic order and casts:

* act_quant: per 32-block amax (floor 1e-4), scale ``amax * fp32(1/448)``, rounded up to a power of
  2 when ``scale_fmt`` is set (fast_round_scale: exponent bits + 1 when the mantissa is nonzero),
  ``fp8(clamp(x / s))``, and for ``inplace`` the dequantized value cast back to the input dtype.
* fp4_act_quant: e8m0 scales as ``pow2ceil(max(amax, 6 * 2^-126) * fp32(1/6))``, e4m3 scales as
  ``fp8(max(amax, 6 * 2^-9) / 6)``; values rounded to the e2m1 grid (nearest, ties to even).
* fp8_gemm / fp4_gemm: fp32 accumulation per K block, each block's partial product scaled by the
  activation scale (per row) and the weight scale, summed in K-block order.
* sparse_attn: online softmax over 64-wide blocks of the index list, running max starting at
  -1e30, the probabilities cast to the kv dtype (``acc_s_cast`` is bf16 in the kernel) before the
  second GEMM, the sink added to the denominator only, the output cast to q's dtype.
* hc_split_sinkhorn: sigmoid / 2 * sigmoid / softmax + eps, then Sinkhorn normalization.

The kernels are bf16-only; these shims follow the dtype they are given, so the same golden can also
run in fp32 (``loader.build_golden(precision="fp32")``) to separate structure from rounding.
"""
from __future__ import annotations

import torch

FP8_MAX = 448.0
FP4_MAX = 6.0
_F32 = torch.float32
_FP4_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=_F32)
# e2m1 code of each grid value (sign bit 3): 0..7 for +, 8..15 for -
_FP4_TABLE = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
                          dtype=_F32)


# ------------------------------------------------------------------ scalar helpers (kernel.py top)
def fast_log2_ceil(x: torch.Tensor) -> torch.Tensor:
    """ceil(log2 x) from the fp32 bits: biased exponent - 127, + 1 when the mantissa is nonzero."""
    bits = x.to(_F32).contiguous().view(torch.int32)
    exp = (bits >> 23) & 0xFF
    man = bits & ((1 << 23) - 1)
    return exp - 127 + (man != 0).to(torch.int32)


def fast_pow2(e: torch.Tensor) -> torch.Tensor:
    """2^e for integer e from the fp32 bits."""
    return ((e + 127) << 23).to(torch.int32).view(_F32)


def fast_round_scale(amax: torch.Tensor, max_inv: float) -> torch.Tensor:
    return fast_pow2(fast_log2_ceil(amax * torch.tensor(max_inv, dtype=_F32)))


def round_fp4(x: torch.Tensor) -> torch.Tensor:
    """fp32 -> float4_e2m1 -> fp32: nearest grid value, ties to the even code, saturating at 6."""
    a = x.abs().clamp(max=FP4_MAX)
    grid = _FP4_GRID.to(x.device)
    lo = (torch.searchsorted(grid, a.contiguous(), right=True) - 1).clamp(0, len(grid) - 2)
    g0, g1 = grid[lo], grid[lo + 1]
    d0, d1 = a - g0, g1 - a
    up = (d1 < d0) | ((d1 == d0) & (lo % 2 == 1))  # odd code below: the tie goes up to the even code
    r = torch.where(up, g1, g0)
    return torch.copysign(r, x)


def _fp4_codes(v: torch.Tensor) -> torch.Tensor:
    """Grid values (already rounded) -> 4-bit e2m1 codes."""
    mag = torch.searchsorted(_FP4_GRID.to(v.device), v.abs().contiguous())
    return (mag + 8 * (torch.signbit(v) & (v != 0)).to(mag.dtype)).to(torch.uint8)


def pack_fp4(v: torch.Tensor) -> torch.Tensor:
    """[..., K] grid values -> [..., K/2] float4_e2m1fn_x2, the even element in the low nibble
    (convert.py's unpacking order)."""
    c = _fp4_codes(v)
    byte = c[..., 0::2] | (c[..., 1::2] << 4)
    return byte.view(torch.float4_e2m1fn_x2)


def unpack_fp4(b: torch.Tensor) -> torch.Tensor:
    """[..., K/2] float4_e2m1fn_x2 -> [..., K] fp32."""
    u = b.view(torch.uint8)
    t = _FP4_TABLE.to(u.device)
    return torch.stack([t[(u & 0x0F).long()], t[((u >> 4) & 0x0F).long()]], dim=-1).flatten(-2)


# ------------------------------------------------------------------ act_quant
def _act_quant_core(z: torch.Tensor, block_size: int, round_scale: bool):
    """z [M, N] in its own dtype -> (fp8 values as fp32 [M, N], fp32 scales [M, N/block])."""
    M, N = z.shape
    x = z.to(_F32).view(M, N // block_size, block_size)
    amax = x.abs().amax(-1).clamp_min(1e-4)
    inv = 1.0 / FP8_MAX
    s = fast_round_scale(amax, inv) if round_scale else amax * torch.tensor(inv, dtype=_F32)
    q = (x / s.unsqueeze(-1)).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).to(_F32)
    return q.view(M, N), s


def act_quant(x: torch.Tensor, block_size: int = 128, scale_fmt: str | None = None,
              scale_dtype: torch.dtype = torch.float32, inplace: bool = False):
    """Block-wise FP8 quantization; ``inplace=True`` writes the dequantized values back to x."""
    N = x.size(-1)
    assert N % block_size == 0
    z = x.contiguous().view(-1, N)
    q, s = _act_quant_core(z, block_size, scale_fmt is not None)
    if inplace:
        y = (q.view(-1, N // block_size, block_size) * s.unsqueeze(-1)).view(-1, N).to(x.dtype)
        x.copy_(y.view(x.shape))
        return x
    y = q.to(torch.float8_e4m3fn).view(*x.shape)
    return y, s.to(scale_dtype).view(*x.shape[:-1], N // block_size)


# ------------------------------------------------------------------ fp4_act_quant
def _fp4_quant_core(z: torch.Tensor, block_size: int, e4m3: bool):
    M, N = z.shape
    x = z.to(_F32).view(M, N // block_size, block_size)
    amax = x.abs().amax(-1)
    if e4m3:  # training's compressed KV: keep even an all-zero group's scale nonzero
        amax = amax.clamp_min(FP4_MAX * 2.0 ** -9)
        s = (amax / FP4_MAX).to(torch.float8_e4m3fn).to(_F32)
    else:
        amax = amax.clamp_min(FP4_MAX * 2.0 ** -126)
        s = fast_round_scale(amax, 1.0 / FP4_MAX)
    q = round_fp4((x / s.unsqueeze(-1)).clamp(-FP4_MAX, FP4_MAX))
    return q.view(M, N), s


def fp4_act_quant(x: torch.Tensor, block_size: int = 32, inplace: bool = False,
                  scale_dtype: torch.dtype = torch.float8_e8m0fnu):
    """FP4 with E8M0 scales (indexer) or E4M3 scales (compressed KV); ``inplace`` dequantizes into x."""
    assert scale_dtype in (torch.float8_e8m0fnu, torch.float8_e4m3fn)
    N = x.size(-1)
    assert N % block_size == 0
    z = x.contiguous().view(-1, N)
    q, s = _fp4_quant_core(z, block_size, scale_dtype == torch.float8_e4m3fn)
    if inplace:
        y = (q.view(-1, N // block_size, block_size) * s.unsqueeze(-1)).view(-1, N).to(x.dtype)
        x.copy_(y.view(x.shape))
        return x
    return pack_fp4(q).view(*x.shape[:-1], N // 2), s.to(scale_dtype).view(*x.shape[:-1], N // block_size)


# ------------------------------------------------------------------ GEMMs
def fp8_gemm(a: torch.Tensor, a_s: torch.Tensor, b: torch.Tensor, b_s: torch.Tensor,
             scale_dtype: torch.dtype = torch.float32, block_size: int = 128) -> torch.Tensor:
    """C[M,N] = A[M,K] @ B[N,K]^T; A scales per (row, K block), B scales per (N block, K block)."""
    assert block_size in (32, 128)
    K = a.size(-1)
    M = a.numel() // K
    N = b.size(0)
    assert K % block_size == 0
    A = a.reshape(M, K).to(_F32)
    Bw = b.to(_F32)
    sa = a_s.reshape(M, -1).to(_F32)
    sb = b_s.to(_F32)
    assert sb.shape == ((N + block_size - 1) // block_size, K // block_size)
    sb_n = sb.repeat_interleave(block_size, dim=0)[:N]  # [N, K/bs]
    acc = torch.zeros(M, N, dtype=_F32)
    for k in range(K // block_size):
        ks = slice(k * block_size, (k + 1) * block_size)
        acc += (A[:, ks] @ Bw[:, ks].T) * sa[:, k:k + 1] * sb_n[:, k][None, :]
    return acc.to(torch.get_default_dtype()).view(*a.shape[:-1], N)


def fp4_gemm(a: torch.Tensor, a_s: torch.Tensor, b: torch.Tensor, b_s: torch.Tensor,
             scale_dtype: torch.dtype = torch.float32, act_block_size: int = 128) -> torch.Tensor:
    """C[M,N] = A_fp8[M,K] @ B_fp4[N,K]^T; B packed [N, K/2] with per-32 e8m0 scales on K."""
    assert act_block_size in (32, 128)
    K = a.size(-1)
    M = a.numel() // K
    N = b.size(0)
    assert K % act_block_size == 0
    A = a.reshape(M, K).to(_F32)
    Bw = unpack_fp4(b)  # [N, K]; fp4 -> fp8 is exact
    sa = a_s.reshape(M, -1).to(_F32)
    sb = b_s.to(_F32)
    assert sb.shape == (N, K // 32)
    n_sub = act_block_size // 32
    acc = torch.zeros(M, N, dtype=_F32)
    for k in range(K // 32):
        ks = slice(k * 32, (k + 1) * 32)
        acc += (A[:, ks] @ Bw[:, ks].T) * sa[:, k // n_sub:k // n_sub + 1] * sb[:, k][None, :]
    return acc.to(torch.get_default_dtype()).view(*a.shape[:-1], N)


# ------------------------------------------------------------------ sparse attention
def sparse_attn(q: torch.Tensor, kv: torch.Tensor, attn_sink: torch.Tensor, topk_idxs: torch.Tensor,
                softmax_scale: float, block: int = 64) -> torch.Tensor:
    """q [b, m, h, d], kv [b, n, d] (K = V), attn_sink [h], topk_idxs [b, m, topk] (-1 = no key)."""
    b, m, h, d = q.shape
    topk = topk_idxs.size(-1)
    pdt = kv.dtype  # acc_s_cast: the kernel's probabilities go to the second GEMM in bf16
    qf = q.to(_F32)
    kvf = kv.to(_F32)
    idx = topk_idxs.long()
    mx = torch.full((b, m, h), -1e30, dtype=_F32)
    ssum = torch.zeros(b, m, h, dtype=_F32)
    acc = torch.zeros(b, m, h, d, dtype=_F32)
    bi = torch.arange(b).view(b, 1, 1)
    for t0 in range(0, topk, block):
        ib = idx[..., t0:t0 + block]  # [b, m, blk]
        valid = ib != -1
        g = kvf[bi, ib.clamp_min(0)] * valid.unsqueeze(-1)  # [b, m, blk, d], zeros at -1
        s = torch.where(valid.unsqueeze(2), torch.zeros((), dtype=_F32), torch.tensor(-torch.inf))
        s = s + torch.einsum("bmhd,bmkd->bmhk", qf, g)
        s = s * softmax_scale
        prev = mx
        mx = torch.maximum(prev, s.amax(-1))
        sc = torch.exp(prev - mx)
        p = torch.exp(s - mx.unsqueeze(-1))
        ssum = ssum * sc + p.sum(-1)
        acc = acc * sc.unsqueeze(-1) + torch.einsum("bmhk,bmkd->bmhd", p.to(pdt).to(_F32), g)
    ssum = ssum + torch.exp(attn_sink.to(_F32).view(1, 1, h) - mx)
    return (acc / ssum.unsqueeze(-1)).to(q.dtype)


# ------------------------------------------------------------------ hyper-connections
def hc_split_sinkhorn(mixes: torch.Tensor, hc_scale: torch.Tensor, hc_base: torch.Tensor, hc_mult: int = 4,
                      sinkhorn_iters: int = 20, eps: float = 1e-6):
    """mixes [b, s, (2+hc)*hc] fp32 -> pre [b,s,hc], post [b,s,hc], comb [b,s,hc,hc]."""
    hc = hc_mult
    m = mixes.to(_F32)
    sc = hc_scale.to(_F32)
    bs = hc_base.to(_F32)
    pre = torch.sigmoid(m[..., :hc] * sc[0] + bs[:hc]) + eps
    post = 2 * torch.sigmoid(m[..., hc:2 * hc] * sc[1] + bs[hc:2 * hc])
    comb = (m[..., 2 * hc:] * sc[2] + bs[2 * hc:]).unflatten(-1, (hc, hc))
    comb = torch.exp(comb - comb.amax(-1, keepdim=True))
    comb = comb / comb.sum(-1, keepdim=True) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb
