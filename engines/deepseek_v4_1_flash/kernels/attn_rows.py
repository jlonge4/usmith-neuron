"""DeepSeek-V4.1 attention row ops in NKI: q rope, new window KV (norm + rope + fp8 qdq), output post
(inverse rope + fp8 qdq). Rows on partitions in 128-row tiles; head_dim 512, rope on the last 64 dims
as adjacent (even, odd) pairs (apply_rotary_emb). cos / sin [n, 32] come from the host (positions x
the layer's rotary frequencies), as in the qwen3.6 engine.

fp8 qdq (act_quant ue8m0, 32-blocks) is emulated in fp32 so it rounds exactly like the reference's
float8_e4m3fn (max 448), which trn2's e4m3 (max 240) cannot hold:
  s = 2^ceil(log2(max(amax, 1e-4) / 448))   (exponent bits: (bits + 0x7FFFFF) & 0xFF800000)
  y = clip(x / s, +-448); step = max(2^floor(log2|y|) / 8, 2^-9); y = rne(y / step) * step; out = y * s
"""
from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl

P = 128
FP8_MAX = 448.0
RNE = 12582912.0  # 1.5 * 2^23: (t + RNE) - RNE rounds t to the nearest integer, ties to even


def _rope_tail(x, tt: int, d: int, rd: int, cos, sin, inverse: bool, tag: str):
    """Rotate x[:, d-rd:d] (SBUF fp32 [tt, d]) in place as adjacent pairs; cos/sin SBUF [tt, rd/2]."""
    h = rd // 2
    re = x.ap(pattern=[[d, tt], [2, h]], offset=d - rd)
    im = x.ap(pattern=[[d, tt], [2, h]], offset=d - rd + 1)
    a = nl.ndarray((tt, h), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_a")
    b = nl.ndarray((tt, h), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_b")
    r0 = nl.ndarray((tt, h), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_r0")
    i0 = nl.ndarray((tt, h), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_i0")
    nisa.tensor_copy(dst=r0, src=re)
    nisa.tensor_copy(dst=i0, src=im)
    # re' = re c - im s ; im' = re s + im c   (inverse: s -> -s)
    nisa.tensor_tensor(a, r0, cos, nl.multiply)
    nisa.tensor_tensor(b, i0, sin, nl.multiply)
    nisa.tensor_tensor(re, a, b, nl.add if inverse else nl.subtract)
    nisa.tensor_tensor(a, r0, sin, nl.multiply)
    nisa.tensor_tensor(b, i0, cos, nl.multiply)
    nisa.tensor_tensor(im, b, a, nl.subtract if inverse else nl.add)


def _fp8_qdq(x, tt: int, d: int, block: int, tag: str):
    """x SBUF fp32 [tt, d] -> quantize-dequantize in place per `block` columns (see module docstring)."""
    nb = d // block
    ax = nl.ndarray((tt, d), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_ax")
    nisa.activation(ax, op=nl.abs, data=x)
    am = nl.ndarray((tt, nb), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_am")
    nisa.tensor_reduce(dst=am, data=ax.reshape((tt, nb, block)), op=nl.maximum, axis=2)
    nisa.tensor_scalar(am, am, op0=nl.maximum, operand0=1e-4, op1=nl.multiply, operand1=1.0 / FP8_MAX)
    # 2^ceil(log2 v) = f * (1 + (v > f)) with f = 2^floor(log2 v) = bits(v) & 0xFF800000
    sc = nl.ndarray((tt, nb), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_sc")
    nisa.tensor_scalar(sc.view(nl.int32), am.view(nl.int32), op0=nl.bitwise_and, operand0=-8388608)
    gt = nl.ndarray((tt, nb), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_gt")
    nisa.tensor_tensor(gt, am, sc, nl.greater)
    nisa.tensor_scalar(gt, gt, op0=nl.add, operand0=1.0)
    nisa.tensor_tensor(sc, sc, gt, nl.multiply)
    inv = nl.ndarray((tt, nb), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_inv")
    nisa.reciprocal(dst=inv, data=sc)
    y = nl.ndarray((tt, block), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_y")
    st = nl.ndarray((tt, block), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_st")
    for b in range(nb):
        xb = x[0:tt, b * block:(b + 1) * block]
        nisa.tensor_scalar(y, xb, op0=nl.multiply, operand0=inv[0:tt, b:b + 1], op1=nl.minimum, operand1=FP8_MAX)
        nisa.tensor_scalar(y, y, op0=nl.maximum, operand0=-FP8_MAX)
        nisa.activation(st, op=nl.abs, data=y)
        nisa.tensor_scalar(st.view(nl.int32), st.view(nl.int32), op0=nl.bitwise_and, operand0=-8388608)
        nisa.tensor_scalar(st, st, op0=nl.multiply, operand0=0.125, op1=nl.maximum, operand1=2.0 ** -9)
        rst = nl.ndarray((tt, block), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_rst")
        nisa.reciprocal(dst=rst, data=st)  # st is a power of two: exact
        nisa.tensor_tensor(y, y, rst, nl.multiply)
        nisa.tensor_scalar(y, y, op0=nl.add, operand0=RNE)
        nisa.tensor_scalar(y, y, op0=nl.subtract, operand0=RNE)
        nisa.tensor_tensor(y, y, st, nl.multiply)
        nisa.tensor_scalar(xb, y, op0=nl.multiply, operand0=sc[0:tt, b:b + 1])


def _load_cs(cos, sin, r0: int, tt: int, h: int, tag: str):
    c = nl.ndarray((tt, h), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_c")
    s = nl.ndarray((tt, h), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_s")
    nisa.dma_copy(dst=c, src=cos[r0:r0 + tt, 0:h])
    nisa.dma_copy(dst=s, src=sin[r0:r0 + tt, 0:h])
    return c, s


@nki.jit
def ds_kv_new(kv, w, cos, sin, eps: float = 1e-20):
    """kv [n, d] bf16 (wkv output), w [d] fp32 (kv_norm), cos/sin [n, rd/2] -> [n, d] bf16 (exact:
    fp8 values times a power of two)."""
    n, d = kv.shape
    h = cos.shape[1]
    out = nl.ndarray((n, d), dtype=nl.bfloat16, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    for r0 in range(0, n, P):
        tt = min(P, n - r0)
        g = f"r{r0}"
        x = nl.ndarray((tt, d), dtype=nl.float32, buffer=nl.sbuf, name=f"{g}_x")
        nisa.dma_copy(dst=x, src=kv[r0:r0 + tt, 0:d])
        sq = nl.ndarray((tt, d), dtype=nl.float32, buffer=nl.sbuf, name=f"{g}_sq")
        red = nl.ndarray((tt, 1), dtype=nl.float32, buffer=nl.sbuf, name=f"{g}_red")
        nisa.activation_reduce(sq, op=nl.square, data=x, reduce_op=nl.add, reduce_res=red)
        nisa.activation(red, op=nl.rsqrt, data=red, scale=1.0 / d, bias=eps)
        nisa.tensor_scalar(x, x, op0=nl.multiply, operand0=red)
        wt = nl.ndarray((tt, d), dtype=nl.float32, buffer=nl.sbuf, name=f"{g}_w")
        nisa.dma_copy(dst=wt, src=w.ap(pattern=[[0, tt], [1, d]], offset=0))
        nisa.tensor_tensor(x, x, wt, nl.multiply)
        c, s = _load_cs(cos, sin, r0, tt, h, g)
        _rope_tail(x, tt, d, 2 * h, c, s, False, f"{g}_rp")
        _fp8_qdq(x, tt, d, 32, f"{g}_q")
        y = nl.ndarray((tt, d), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"{g}_yb")
        nisa.tensor_copy(dst=y, src=x)
        nisa.dma_copy(dst=out[r0:r0 + tt, 0:d], src=y)
    return out


@nki.jit
def ds_rope_heads(x, cos, sin, d: int = 512):
    """x [n, hq * d] bf16 (wq_b output) -> [n, hq, d] bf16 with the last rd dims of every head rotated."""
    n, w = x.shape
    hq = w // d
    h = cos.shape[1]
    out = nl.ndarray((n, hq, d), dtype=nl.bfloat16, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    for r0 in range(0, n, P):
        tt = min(P, n - r0)
        g = f"r{r0}"
        c, s = _load_cs(cos, sin, r0, tt, h, g)
        for hh in range(hq):
            xs = nl.ndarray((tt, d), dtype=nl.float32, buffer=nl.sbuf, name=f"{g}h{hh}_x")
            nisa.dma_copy(dst=xs, src=x[r0:r0 + tt, hh * d:(hh + 1) * d])
            _rope_tail(xs, tt, d, 2 * h, c, s, False, f"{g}h{hh}_rp")
            y = nl.ndarray((tt, d), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"{g}h{hh}_y")
            nisa.tensor_copy(dst=y, src=xs)
            nisa.dma_copy(dst=out.reshape((n, hq * d))[r0:r0 + tt, hh * d:(hh + 1) * d], src=y)
    return out


@nki.jit
def ds_o_post(o, cos, sin):
    """o [n, hq, d] (attention output) -> [n, hq * d] bf16: inverse rope on each head's tail, fp8 qdq."""
    n, hq, d = o.shape
    h = cos.shape[1]
    out = nl.ndarray((n, hq * d), dtype=nl.bfloat16, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    for r0 in range(0, n, P):
        tt = min(P, n - r0)
        g = f"r{r0}"
        c, s = _load_cs(cos, sin, r0, tt, h, g)
        for hh in range(hq):
            xs = nl.ndarray((tt, d), dtype=nl.float32, buffer=nl.sbuf, name=f"{g}h{hh}_x")
            nisa.dma_copy(dst=xs, src=o.reshape((n, hq * d))[r0:r0 + tt, hh * d:(hh + 1) * d])
            _rope_tail(xs, tt, d, 2 * h, c, s, True, f"{g}h{hh}_rp")
            _fp8_qdq(xs, tt, d, 32, f"{g}h{hh}_q")
            y = nl.ndarray((tt, d), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"{g}h{hh}_y")
            nisa.tensor_copy(dst=y, src=xs)
            nisa.dma_copy(dst=out[r0:r0 + tt, hh * d:(hh + 1) * d], src=y)
    return out
