"""DeepSeek-V4.1 attention row ops in NKI: q rope, new window KV (norm + rope + fp8 qdq), output post
(inverse rope + fp8 qdq). Rows on partitions in 128-row tiles; head_dim 512, rope on the last 64 dims
as adjacent (even, odd) pairs (apply_rotary_emb). cos / sin [n, 32] come from the host (positions x
the layer's rotary frequencies), as in the qwen3.6 engine.

fp8 qdq (act_quant ue8m0, 32-blocks) is emulated in fp32 (kernels/quant.py) so it rounds like the
reference's float8_e4m3fn (max 448), which trn2's e4m3 (max 240) cannot hold.
"""
from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl

from engines.deepseek_v4_1_flash.kernels.scope import nm

from engines.deepseek_v4_1_flash.kernels.quant import qdq

P = 128


def _rope_tail(x, tt: int, d: int, rd: int, cos, sin, inverse: bool, tag: str):
    """Rotate x[:, d-rd:d] (SBUF fp32 [tt, d]) in place as adjacent pairs; cos/sin SBUF [tt, rd/2]."""
    h = rd // 2
    re = x.ap(pattern=[[d, tt], [2, h]], offset=d - rd)
    im = x.ap(pattern=[[d, tt], [2, h]], offset=d - rd + 1)
    a = nl.ndarray((tt, h), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_a"))
    b = nl.ndarray((tt, h), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_b"))
    r0 = nl.ndarray((tt, h), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_r0"))
    i0 = nl.ndarray((tt, h), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_i0"))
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
    qdq(x, tt, d, block, "fp8", "e8m0", tag)


def _load_cs(cos, sin, r0: int, tt: int, h: int, tag: str):
    c = nl.ndarray((tt, h), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_c"))
    s = nl.ndarray((tt, h), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_s"))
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
        x = nl.ndarray((tt, d), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_x"))
        nisa.dma_copy(dst=x, src=kv[r0:r0 + tt, 0:d])
        sq = nl.ndarray((tt, d), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_sq"))
        red = nl.ndarray((tt, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_red"))
        nisa.activation_reduce(sq, op=nl.square, data=x, reduce_op=nl.add, reduce_res=red)
        nisa.activation(red, op=nl.rsqrt, data=red, scale=1.0 / d, bias=eps)
        nisa.tensor_scalar(x, x, op0=nl.multiply, operand0=red)
        wt = nl.ndarray((tt, d), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_w"))
        nisa.dma_copy(dst=wt, src=w.ap(pattern=[[0, tt], [1, d]], offset=0))
        nisa.tensor_tensor(x, x, wt, nl.multiply)
        c, s = _load_cs(cos, sin, r0, tt, h, g)
        _rope_tail(x, tt, d, 2 * h, c, s, False, f"{g}_rp")
        _fp8_qdq(x, tt, d, 32, f"{g}_q")
        y = nl.ndarray((tt, d), dtype=nl.bfloat16, buffer=nl.sbuf, name=nm(f"{g}_yb"))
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
            xs = nl.ndarray((tt, d), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}h{hh}_x"))
            nisa.dma_copy(dst=xs, src=x[r0:r0 + tt, hh * d:(hh + 1) * d])
            _rope_tail(xs, tt, d, 2 * h, c, s, False, f"{g}h{hh}_rp")
            y = nl.ndarray((tt, d), dtype=nl.bfloat16, buffer=nl.sbuf, name=nm(f"{g}h{hh}_y"))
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
            xs = nl.ndarray((tt, d), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}h{hh}_x"))
            nisa.dma_copy(dst=xs, src=o.reshape((n, hq * d))[r0:r0 + tt, hh * d:(hh + 1) * d])
            _rope_tail(xs, tt, d, 2 * h, c, s, True, f"{g}h{hh}_rp")
            _fp8_qdq(xs, tt, d, 32, f"{g}h{hh}_q")
            y = nl.ndarray((tt, d), dtype=nl.bfloat16, buffer=nl.sbuf, name=nm(f"{g}h{hh}_y"))
            nisa.tensor_copy(dst=y, src=xs)
            nisa.dma_copy(dst=out[r0:r0 + tt, hh * d:(hh + 1) * d], src=y)
    return out
