"""DeepSeek-V4.1 hyper-connection pre (collapse the hc copies) and post (expand + residual mix) in NKI.

hc_pre:  y[n, :] = sum_j pre[n, j] * x[n, j, :]                     (Block.hc_pre), x bf16 -> y bf16
hc_post: out[n, k, :] = post[n, k] * y[n, :] + sum_j comb[n, j, k] * res[n, j, :]   (Block.hc_post)
Rows on partitions in 128-row tiles; D = 5120 on the free dimension, fp32 math.

Decode rows (n <= DMAJ_ROWS): D on partitions instead (d = p * 40 + j, 40 values per partition per row),
and the per-row weights broadcast to every partition. A row-major op on one row uses one partition (one of
128 vector lanes, 5120 elements: about 5.5 us each, 20 per hc_post); D-major it is [128, 40] (profile of
decode_1_L0_1: hc_post + hc_pre took about 267 us per layer half on one lane).
"""
from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl

from engines.deepseek_v4_1_flash.kernels.scope import nm

P = 128
DMAJ_ROWS = 8  # up to this many rows, D on partitions (n * hc * (hc + 1) ops of [128, D / 128])


def _dmaj_load(t, n, k, D, name):
    """[n, k, D] (HBM) -> SBUF fp32 [128, n * k * J], column (r * k + i) * J + j = t[r, i, p * J + j]."""
    J = D // P
    s = nl.ndarray((P, n * k * J), dtype=nl.float32, buffer=nl.sbuf, name=nm(name))
    nisa.dma_copy(dst=s, src=t.ap(pattern=[[J, P], [D, n * k], [1, J]], offset=0))  # dma-lint: allowed (J-element rows, n * k * 10 KB)
    return s


def _bcast(t, cols, name):
    """[n, ...] fp32 (HBM, cols values) -> SBUF [128, cols], the same row on every partition."""
    s = nl.ndarray((P, cols), dtype=nl.float32, buffer=nl.sbuf, name=nm(name))
    nisa.dma_copy(dst=s, src=t.ap(pattern=[[0, P], [1, cols]], offset=0))
    return s


def _hc_pre_dmaj(x, pre, out):
    n, hc, D = x.shape
    J = D // P
    xs = _dmaj_load(x, n, hc, D, "dm_x")
    pw = _bcast(pre, n * hc, "dm_p")
    y = nl.ndarray((P, n * J), dtype=nl.bfloat16, buffer=nl.sbuf, name=nm("dm_y"))
    acc = nl.ndarray((P, n * J), dtype=nl.float32, buffer=nl.sbuf, name=nm("dm_acc"))
    for r in range(n):
        a = acc[0:P, r * J:(r + 1) * J]
        for j in range(hc):
            c = (r * hc + j) * J
            dst = y[0:P, r * J:(r + 1) * J] if j == hc - 1 else a
            if j == 0:
                nisa.tensor_scalar(dst, xs[0:P, c:c + J], op0=nl.multiply, operand0=pw[0:P, r * hc:r * hc + 1])
            else:
                nisa.scalar_tensor_tensor(dst=dst, data=xs[0:P, c:c + J], op0=nl.multiply,
                                          operand0=pw[0:P, r * hc + j:r * hc + j + 1], op1=nl.add, operand1=a)
    nisa.dma_copy(dst=out.ap(pattern=[[J, P], [D, n], [1, J]], offset=0), src=y)  # dma-lint: allowed (J-element rows)


def _hc_post_dmaj(y, res, post, comb, out):
    n, hc, D = res.shape
    J = D // P
    rs = _dmaj_load(res, n, hc, D, "dm_res")
    ys = _dmaj_load(y, n, 1, D, "dm_y")
    pw = _bcast(post, n * hc, "dm_post")
    cw = _bcast(comb, n * hc * hc, "dm_comb")
    o = nl.ndarray((P, n * hc * J), dtype=nl.bfloat16, buffer=nl.sbuf, name=nm("dm_o"))
    acc = nl.ndarray((P, J), dtype=nl.float32, buffer=nl.sbuf, name=nm("dm_acc"))
    for r in range(n):
        for k in range(hc):
            nisa.tensor_scalar(acc, ys[0:P, r * J:(r + 1) * J], op0=nl.multiply,
                               operand0=pw[0:P, r * hc + k:r * hc + k + 1])
            for j in range(hc):
                c = (r * hc + j) * J
                w = (r * hc + j) * hc + k  # comb[r, j, k]
                dst = o[0:P, (r * hc + k) * J:(r * hc + k + 1) * J] if j == hc - 1 else acc
                nisa.scalar_tensor_tensor(dst=dst, data=rs[0:P, c:c + J], op0=nl.multiply,
                                          operand0=cw[0:P, w:w + 1], op1=nl.add, operand1=acc)
    nisa.dma_copy(dst=out.ap(pattern=[[J, P], [D, n * hc], [1, J]], offset=0), src=o)  # dma-lint: allowed (J-element rows)


@nki.jit
def ds_hc_pre(x, pre):
    """x [n, hc, D] bf16, pre [n, hc] fp32 -> [n, D] bf16."""
    n, hc, D = x.shape
    out = nl.ndarray((n, D), dtype=nl.bfloat16, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    if n <= DMAJ_ROWS and D % P == 0:
        _hc_pre_dmaj(x, pre, out)
        return out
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
    if n <= DMAJ_ROWS and D % P == 0:
        _hc_post_dmaj(y, res, post, comb, out)
        return out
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
