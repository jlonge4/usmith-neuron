"""Quantize-dequantize helpers emulated in fp32, rounding like the reference's casts (kernel.py
act_quant / fp4_act_quant). trn2 has no float8_e4m3fn (max 448) and no fp4 type, so the rounding is
done arithmetically:

  grid step of y = max(2^floor(log2|y|) / 2^mbits, min_step)    (floor pow2: bits & 0xFF800000)
  rne(y)         = ((y / step + 1.5 * 2^23) - 1.5 * 2^23) * step  (ties to even)

e4m3fn: mbits 3, min_step 2^-9, max 448.  e2m1: mbits 1, min_step 0.5, max 6.
Scales: pow2 ceil (ue8m0) via f * (1 + (v > f)), f = floor pow2; e4m3 scales round with the e4m3fn grid.
All tiles are SBUF fp32 [tt, F]; rows on partitions.
"""
from __future__ import annotations

import nki.isa as nisa
import nki.language as nl

from engines.deepseek_v4_1_flash.kernels.scope import nm

RNE = 12582912.0  # 1.5 * 2^23
EXP_MASK = -8388608  # 0xFF800000: sign + exponent bits


def floor_pow2(dst, src):
    """dst = 2^floor(log2 src) for src >= 0 (0 stays 0)."""
    nisa.tensor_scalar(dst.view(nl.int32), src.view(nl.int32), op0=nl.bitwise_and, operand0=EXP_MASK)


def ceil_pow2(dst, src, tmp):
    """dst = 2^ceil(log2 src) for src > 0; tmp has src's shape."""
    floor_pow2(dst, src)
    nisa.tensor_tensor(tmp, src, dst, nl.greater)
    nisa.tensor_scalar(tmp, tmp, op0=nl.add, operand0=1.0)
    nisa.tensor_tensor(dst, dst, tmp, nl.multiply)


def round_grid(y, st, rst, mbits: int, min_step: float):
    """y (already clipped to the format's max) -> nearest grid value, ties to even. st / rst: scratch."""
    nisa.activation(st, op=nl.abs, data=y)
    floor_pow2(st, st)
    nisa.tensor_scalar(st, st, op0=nl.multiply, operand0=2.0 ** -mbits, op1=nl.maximum, operand1=min_step)
    nisa.reciprocal(dst=rst, data=st)  # powers of two: exact
    nisa.tensor_tensor(y, y, rst, nl.multiply)
    nisa.tensor_scalar(y, y, op0=nl.add, operand0=RNE)
    nisa.tensor_scalar(y, y, op0=nl.subtract, operand0=RNE)
    nisa.tensor_tensor(y, y, st, nl.multiply)


def qdq(x, tt: int, d: int, block: int, fmt: str, scale: str, tag: str):
    """In-place block quantize-dequantize of x [tt, d].

    fmt "fp8" (e4m3fn) or "fp4" (e2m1); scale "e8m0" (power of two, ceil) or "e4m3" (fp4 only:
    round_fp8(amax / 6))."""
    nb = d // block
    vmax, mbits, min_step = (448.0, 3, 2.0 ** -9) if fmt == "fp8" else (6.0, 1, 0.5)
    ax = nl.ndarray((tt, d), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_ax"))
    nisa.activation(ax, op=nl.abs, data=x)
    am = nl.ndarray((tt, nb), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_am"))
    nisa.tensor_reduce(dst=am, data=ax.reshape((tt, nb, block)), op=nl.maximum, axis=2)
    if fmt == "fp8":
        lo = 1e-4
    else:
        lo = vmax * (2.0 ** -9 if scale == "e4m3" else 2.0 ** -126)
    nisa.tensor_scalar(am, am, op0=nl.maximum, operand0=lo, op1=nl.multiply, operand1=1.0 / vmax)
    sc = nl.ndarray((tt, nb), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_sc"))
    tmp = nl.ndarray((tt, nb), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_tmp"))
    if scale == "e8m0":
        ceil_pow2(sc, am, tmp)
    else:  # e4m3 scale: round amax / 6 on the e4m3fn grid
        rt = nl.ndarray((tt, nb), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_rt"))
        nisa.tensor_copy(dst=sc, src=am)
        round_grid(sc, tmp, rt, 3, 2.0 ** -9)
    inv = nl.ndarray((tt, nb), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_inv"))
    nisa.reciprocal(dst=inv, data=sc)
    # whole tile at once: per-block scales broadcast along each block (step-0 AP), so ~19 ops in total
    # instead of ~11 per block (16 blocks of [tt, 32] per kv row were one-lane, fixed-cost bound)
    x3 = x.ap(pattern=[[d, tt], [block, nb], [1, block]], offset=0)
    y = nl.ndarray((tt, d), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_y"))
    y3 = y.ap(pattern=[[d, tt], [block, nb], [1, block]], offset=0)
    nisa.tensor_tensor(y3, x3, inv.ap(pattern=[[nb, tt], [1, nb], [0, block]], offset=0), nl.multiply)
    nisa.tensor_scalar(y, y, op0=nl.minimum, operand0=vmax, op1=nl.maximum, operand1=-vmax)
    st = nl.ndarray((tt, d), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_st"))
    rst = nl.ndarray((tt, d), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_rst"))
    round_grid(y, st, rst, mbits, min_step)
    nisa.tensor_tensor(x3, y3, sc.ap(pattern=[[nb, tt], [1, nb], [0, block]], offset=0), nl.multiply)
