"""DeepSeek-V4.1 hyper-connection pre (collapse the hc copies) and post (expand + residual mix) in NKI.

hc_pre:  y[n, :] = sum_j pre[n, j] * x[n, j, :]                     (Block.hc_pre), x bf16 -> y bf16
hc_post: out[n, k, :] = post[n, k] * y[n, :] + sum_j comb[n, j, k] * res[n, j, :]   (Block.hc_post)
Rows on partitions in 128-row tiles; D = 5120 on the free dimension, fp32 math.
"""
from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl

from engines.deepseek_v4_1_flash.kernels.scope import nm

P = 128


@nki.jit
def ds_hc_pre(x, pre):
    """x [n, hc, D] bf16, pre [n, hc] fp32 -> [n, D] bf16."""
    n, hc, D = x.shape
    out = nl.ndarray((n, D), dtype=nl.bfloat16, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    for r0 in range(0, n, P):
        tt = min(P, n - r0)
        g = f"r{r0}"
        xs = nl.ndarray((tt, hc * D), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_x"))
        nisa.dma_copy(dst=xs, src=x.ap(pattern=[[hc * D, tt], [1, hc * D]], offset=r0 * hc * D))
        pw = nl.ndarray((tt, hc), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_p"))
        nisa.dma_copy(dst=pw, src=pre[r0:r0 + tt, 0:hc])
        acc = nl.ndarray((tt, D), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_acc"))
        nisa.tensor_scalar(acc, xs[0:tt, 0:D], op0=nl.multiply, operand0=pw[0:tt, 0:1])
        for j in range(1, hc):
            nisa.scalar_tensor_tensor(dst=acc, data=xs[0:tt, j * D:(j + 1) * D], op0=nl.multiply,
                                      operand0=pw[0:tt, j:j + 1], op1=nl.add, operand1=acc)
        y = nl.ndarray((tt, D), dtype=nl.bfloat16, buffer=nl.sbuf, name=nm(f"{g}_y"))
        nisa.tensor_copy(dst=y, src=acc)
        nisa.dma_copy(dst=out[r0:r0 + tt, 0:D], src=y)
    return out


@nki.jit
def ds_hc_post(y, res, post, comb):
    """y [n, D] bf16, res [n, hc, D] bf16, post [n, hc], comb [n, hc, hc] fp32 -> [n, hc, D] bf16."""
    n, hc, D = res.shape
    out = nl.ndarray((n, hc, D), dtype=nl.bfloat16, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    for r0 in range(0, n, P):
        tt = min(P, n - r0)
        g = f"r{r0}"
        rs = nl.ndarray((tt, hc * D), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_res"))
        nisa.dma_copy(dst=rs, src=res.ap(pattern=[[hc * D, tt], [1, hc * D]], offset=r0 * hc * D))
        ys = nl.ndarray((tt, D), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_y"))
        nisa.dma_copy(dst=ys, src=y[r0:r0 + tt, 0:D])
        pw = nl.ndarray((tt, hc), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_post"))
        nisa.dma_copy(dst=pw, src=post[r0:r0 + tt, 0:hc])
        cw = nl.ndarray((tt, hc * hc), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_comb"))
        nisa.dma_copy(dst=cw, src=comb.reshape((n, hc * hc))[r0:r0 + tt, 0:hc * hc])
        o = nl.ndarray((tt, hc * D), dtype=nl.bfloat16, buffer=nl.sbuf, name=nm(f"{g}_o"))
        acc = nl.ndarray((tt, D), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_acc"))
        for k in range(hc):
            nisa.tensor_scalar(acc, ys, op0=nl.multiply, operand0=pw[0:tt, k:k + 1])
            for j in range(hc):
                nisa.scalar_tensor_tensor(dst=acc, data=rs[0:tt, j * D:(j + 1) * D], op0=nl.multiply,
                                          operand0=cw[0:tt, j * hc + k:j * hc + k + 1], op1=nl.add, operand1=acc)
            nisa.tensor_copy(dst=o[0:tt, k * D:(k + 1) * D], src=acc)
        nisa.dma_copy(dst=out.reshape((n, hc * D))[r0:r0 + tt, 0:hc * D], src=o)
    return out
