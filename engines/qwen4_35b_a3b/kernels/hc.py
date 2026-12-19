"""Hyper-connection mixer and inject for Qwen4-35B-A3B (one TP rank, LNC1). Reference: ``engines.qwen4_35b_a3b.ref_kernels``.

The residual ``hyper`` [n, S*D] (S = 4 streams of D = 2048, stream-major, bf16) is replicated on every rank;
the weights are this rank's hidden slice [d_off, d_off + dr) of every stream (TACTICS T001, dr = 256 at TP8):

* ``hc_pre_rows``: grouped RMSNorm of each stream (full width, fp32), times (1 + w) on the slice, times the
  rank's rows of [W_down | W_inject] [S*dr, R + S] -> fp32 partial sums [n, R + S] (all-reduced by the step).
* ``hc_mix_rows``: silu(low / S) @ W_up[:, slice] -> sigmoid -> mean over streams of mix * normed slice
  -> x [n, dr] bf16 (all-gathered by the step); with inject also 2 * sigmoid(inject logits / S) [n, S] fp32.
* ``hc_inject_rows``: hyper + y * inj per stream (bf16 out, as transformers' bf16 residual).

``norm1p`` is the fp32 [1, S*dr] = 1 + w of the slice (the export applies the offset, as Qwen3.6's rms1p).
``d_off`` [1, 1] int32 = rank (the slice index, a per-rank resident input like the head's vocab_base): the
slice is read with one scalar-indirect DMA over the [n, S, TP, dr] view of ``hyper``.

Entitlement per mixer at decode B = 1 (TP8, 311 GB/s, ``usmith entitle``): W_down|W_inject 1024 x 260 and
W_up 256 x 1024 bf16 = 1.05 MB -> 3.4 us of weight reads; FLOPs are negligible (W/Q ~ 2 at B = 1). The
full-width norm re-reads ``hyper`` (16 KB per row) in both kernels. Rows are tiled by 128 (partitions).
Neuron host only: imports nki.
"""
from __future__ import annotations

import nki.isa as nisa
import nki.language as nl

S, D, R, TP = 4, 2048, 256, 8
EPS = 1e-6


def _stream_rsqrt(hyper, r0, tt, name):
    """rsqrt(mean(x_s^2) + eps) per stream for rows [r0, r0 + tt) -> fp32 [tt, S] SBUF."""
    x = nl.ndarray((tt, S * D), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_x")
    nisa.dma_copy(dst=x, src=hyper[r0:r0 + tt, 0:S * D])
    sq = nl.ndarray((tt, D), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_sq")
    red = nl.ndarray((tt, S), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_red")
    for s in range(S):
        nisa.activation_reduce(sq, op=nl.square, data=x[0:tt, s * D:(s + 1) * D], reduce_op=nl.add,
                               reduce_res=red[0:tt, s:s + 1])
    nisa.activation(red, op=nl.rsqrt, data=red, scale=1.0 / D, bias=EPS)
    return red


def _normed_slice(hyper, norm1p, d_off, r0, tt, dr, name):
    """(1 + w) * x_s / rms(x_s) on the rank's slice -> fp32 [tt, S*dr] SBUF (columns s*dr + j)."""
    rs = _stream_rsqrt(hyper, r0, tt, name)
    off = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf, name=f"{name}_off")
    nisa.dma_copy(dst=off, src=d_off)
    tp = D // dr
    hs = nl.ndarray((tt, S, dr), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_hs")
    view = hyper.reshape((hyper.shape[0], S, tp, dr))
    nisa.dma_copy(dst=hs, src=view.ap(pattern=[[S * D, tt], [D, S], [1, dr]], offset=r0 * S * D,
                                      scalar_offset=off, indirect_dim=2))
    hs2 = hs.reshape((tt, S * dr))
    for s in range(S):
        nisa.tensor_scalar(hs2[0:tt, s * dr:(s + 1) * dr], hs2[0:tt, s * dr:(s + 1) * dr], op0=nl.multiply,
                           operand0=rs[0:tt, s:s + 1])
    g = nl.ndarray((tt, S * dr), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_g")
    nisa.dma_copy(dst=g, src=norm1p.ap(pattern=[[0, tt], [1, S * dr]], offset=0))
    nisa.tensor_tensor(hs2, hs2, g, nl.multiply)
    return hs2


def _rows_T(x, tt, K, dtype, name):
    """SBUF [tt, K] -> [128, K/128 * tt] (column block kt holds x[:, kt*128:(kt+1)*128]^T), by TE transposes."""
    nk = K // 128
    xb = nl.ndarray((tt, K), dtype=dtype, buffer=nl.sbuf, name=f"{name}_b")
    nisa.tensor_copy(dst=xb, src=x)
    xT = nl.ndarray((128, nk * tt), dtype=dtype, buffer=nl.sbuf, name=f"{name}_T")
    for kt in range(nk):
        tp = nl.ndarray((128, tt), dtype=dtype, buffer=nl.psum)
        nisa.nc_transpose(dst=tp, data=xb[0:tt, kt * 128:(kt + 1) * 128])
        nisa.tensor_copy(dst=xT[0:128, kt * tt:(kt + 1) * tt], src=tp)
    return xT


def _matmul_rows(xT, w, tt, K, n0, nt, name):
    """xT [128, K/128 * tt] (bf16) @ w[:, n0:n0+nt] (HBM [K, N]) -> fp32 PSUM [tt, nt], nt <= 512."""
    nk = K // 128
    N = w.shape[1]
    wt = nl.ndarray((128, nk, nt), dtype=w.dtype, buffer=nl.sbuf, name=f"{name}_w{n0}")
    nisa.dma_copy(dst=wt, src=w.ap(pattern=[[N, 128], [128 * N, nk], [1, nt]], offset=n0))
    ps = nl.ndarray((tt, nt), dtype=nl.float32, buffer=nl.psum)
    for kt in range(nk):
        nisa.nc_matmul(dst=ps, stationary=xT[0:128, kt * tt:(kt + 1) * tt], moving=wt[0:128, kt, 0:nt],
                       accumulate=kt > 0)
    return ps


def hc_pre_rows(hyper, norm1p, w_dn, d_off, part, n: int, dr: int, tag: str):
    """part [n, R(+S)] fp32 (HBM, written) = normed slice @ w_dn. See the module docstring."""
    K, N = w_dn.shape
    for r0 in range(0, n, 128):
        tt = min(128, n - r0)
        name = f"{tag}_pre{r0}"
        hs = _normed_slice(hyper, norm1p, d_off, r0, tt, dr, name)
        xT = _rows_T(hs, tt, K, nl.bfloat16, f"{name}_x")
        ps = _matmul_rows(xT, w_dn, tt, K, 0, N, name)
        o = nl.ndarray((tt, N), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_o")
        nisa.tensor_copy(dst=o, src=ps)
        nisa.dma_copy(dst=part[r0:r0 + tt, 0:N], src=o)


def hc_mix_rows(low, hyper, norm1p, w_up, d_off, x_out, inj_out, n: int, dr: int, tag: str):
    """x_out [n, dr] bf16 and (if ``inj_out`` is not None) inj_out [n, S] fp32, from the all-reduced ``low``."""
    Rr, K = w_up.shape
    for r0 in range(0, n, 128):
        tt = min(128, n - r0)
        name = f"{tag}_mix{r0}"
        lw = nl.ndarray((tt, low.shape[1]), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_low")
        nisa.dma_copy(dst=lw, src=low[r0:r0 + tt, 0:low.shape[1]])
        act = nl.ndarray((tt, Rr), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_act")
        nisa.activation(act, op=nl.silu, data=lw[0:tt, 0:Rr], scale=1.0 / S)
        aT = _rows_T(act, tt, Rr, nl.bfloat16, f"{name}_a")
        hs = _normed_slice(hyper, norm1p, d_off, r0, tt, dr, name)
        prod = nl.ndarray((tt, K), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_prod")
        for n0 in range(0, K, 512):
            nt = min(512, K - n0)
            ps = _matmul_rows(aT, w_up, tt, Rr, n0, nt, name)
            nisa.activation(prod[0:tt, n0:n0 + nt], op=nl.sigmoid, data=ps)
        nisa.tensor_tensor(prod, prod, hs, nl.multiply)
        acc = nl.ndarray((tt, dr), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_acc")
        nisa.tensor_tensor(acc, prod[0:tt, 0:dr], prod[0:tt, dr:2 * dr], nl.add)
        for s in range(2, S):
            nisa.tensor_tensor(acc, acc, prod[0:tt, s * dr:(s + 1) * dr], nl.add)
        xb = nl.ndarray((tt, dr), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"{name}_xb")
        nisa.tensor_scalar(xb, acc, op0=nl.multiply, operand0=1.0 / S)
        nisa.dma_copy(dst=x_out[r0:r0 + tt, 0:dr], src=xb)
        if inj_out is not None:
            inj = nl.ndarray((tt, S), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_inj")
            nisa.activation(inj, op=nl.sigmoid, data=lw[0:tt, Rr:Rr + S], scale=1.0 / S)
            nisa.tensor_scalar(inj, inj, op0=nl.multiply, operand0=2.0)
            nisa.dma_copy(dst=inj_out[r0:r0 + tt, 0:S], src=inj)


def hc_inject_rows(hyper, y, inj, out, n: int, tag: str):
    """out [n, S*D] bf16 = hyper + y[:, None, :] * inj[:, :, None] (fp32 math)."""
    for r0 in range(0, n, 128):
        tt = min(128, n - r0)
        name = f"{tag}_inj{r0}"
        h = nl.ndarray((tt, S * D), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_h")
        nisa.dma_copy(dst=h, src=hyper[r0:r0 + tt, 0:S * D])
        yt = nl.ndarray((tt, D), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_y")
        nisa.dma_copy(dst=yt, src=y[r0:r0 + tt, 0:D])
        w = nl.ndarray((tt, S), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_w")
        nisa.dma_copy(dst=w, src=inj[r0:r0 + tt, 0:S])
        o = nl.ndarray((tt, S * D), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"{name}_o")
        for s in range(S):
            nisa.scalar_tensor_tensor(dst=o[0:tt, s * D:(s + 1) * D], data=yt, op0=nl.multiply,
                                      operand0=w[0:tt, s:s + 1], op1=nl.add, operand1=h[0:tt, s * D:(s + 1) * D])
        nisa.dma_copy(dst=out[r0:r0 + tt, 0:S * D], src=o)
