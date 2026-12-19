"""PLE layer (device part) for Qwen4-35B-A3B (one TP rank, LNC1). Reference: ``engines.qwen4_35b_a3b.ref_kernels``.

The host gathers each token's 16 hashed n-gram rows (``ple_rows`` [n, E = 2048] bf16). This rank owns the
hidden slice [d_off*dr, (d_off+1)*dr) of every stream (TACTICS T001), so its conv channels are C = S*dr
= 1024 (s-major) with a [C, 9] fp32 conv state per sequence (kernel 4, dilation 3).

* ``ple_pre_rows``: k = rows @ Wk[:, slice] [n, C], v = rows @ Wv[:, slice] [n, dr], the query norm of
  ``hyper`` on the slice, and the partial sums [n, 2S + 1] = [sum k_s^2 | sum k_s (1+nk) qn_s | sum v^2]
  (all-reduced by the step). v is kept in fp32.
* ``ple_post_dec_rows`` (B decode rows, state [B, C, 9]) and ``ple_post_chunk`` (one sequence's chunk,
  state [C, 9], ``chunk_len`` real rows): gate g_s = sign * sqrt(max(|rk_s * kq_s / sqrt(D)|, 1e-6)),
  gv = sigmoid(g_s) * v, gvn = gv * rsqrt(sigmoid(g_s)^2 mean(v^2) + eps) * (1 + nc), out = gv +
  silu(sum_j w_j * gvn[t - 3(3 - j)]) [n, C] bf16 (all-gathered by the step and added to hyper).
  The chunk's new state is the last 9 real rows (older state rows when the chunk is shorter); pad rows
  leave it alone and their outputs are not meaningful.

Entitlement at decode B = 1 (TP8, 311 GB/s, ``usmith entitle``): Wk 2048 x 1024 + Wv 2048 x 256 bf16 = 5.2 MB
-> 16.9 us; everything else is under 1 us. Rows are tiled by 128 (partitions); the chunk conv runs on
token-major rows of an HBM scratch [9 + T, C] (old state, then the chunk), so no transposes.
Neuron host only: imports nki.
"""
from __future__ import annotations

import math

import nki.isa as nisa
import nki.language as nl

from engines.qwen4_35b_a3b.kernels.hc import (
    EPS,
    D,
    S,
    _matmul_rows,
    _normed_slice,
    _rows_T,
)

K_CONV, DIL = 4, 3
L = (K_CONV - 1) * DIL  # 9 state rows


def ple_pre_rows(hyper, rows, wk, wv, nk1p, nq1p, d_off, part, v_out, n: int, dr: int, tag: str, ro: int = 0):
    """Rows [ro, ro + n) of ``rows`` (a packed step input) against the n rows of ``hyper``."""
    E = rows.shape[1]
    C = S * dr
    for r0 in range(0, n, 128):
        tt = min(128, n - r0)
        name = f"{tag}_plepre{r0}"
        rt = nl.ndarray((tt, E), dtype=rows.dtype, buffer=nl.sbuf, name=f"{name}_rows")
        nisa.dma_copy(dst=rt, src=rows[ro + r0:ro + r0 + tt, 0:E])
        rT = _rows_T(rt, tt, E, nl.bfloat16, f"{name}_r")
        k = nl.ndarray((tt, C), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_k")
        for n0 in range(0, C, 512):
            nt = min(512, C - n0)
            nisa.tensor_copy(dst=k[0:tt, n0:n0 + nt], src=_matmul_rows(rT, wk, tt, E, n0, nt, f"{name}_k"))
        v = nl.ndarray((tt, dr), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_v")
        nisa.tensor_copy(dst=v, src=_matmul_rows(rT, wv, tt, E, 0, dr, f"{name}_v"))
        qn = _normed_slice(hyper, nq1p, d_off, r0, tt, dr, f"{name}_q")
        nk = nl.ndarray((tt, C), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_nk")
        nisa.dma_copy(dst=nk, src=nk1p.ap(pattern=[[0, tt], [1, C]], offset=0))
        kq = nl.ndarray((tt, C), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_kq")
        nisa.tensor_tensor(kq, k, nk, nl.multiply)
        nisa.tensor_tensor(kq, kq, qn, nl.multiply)
        p = nl.ndarray((tt, 2 * S + 1), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_p")
        junk = nl.ndarray((tt, dr), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_junk")
        for s in range(S):
            nisa.activation_reduce(junk, op=nl.square, data=k[0:tt, s * dr:(s + 1) * dr], reduce_op=nl.add,
                                   reduce_res=p[0:tt, s:s + 1])
            nisa.activation_reduce(junk, op=nl.copy, data=kq[0:tt, s * dr:(s + 1) * dr], reduce_op=nl.add,
                                   reduce_res=p[0:tt, S + s:S + s + 1])
        nisa.activation_reduce(junk, op=nl.square, data=v, reduce_op=nl.add, reduce_res=p[0:tt, 2 * S:2 * S + 1])
        nisa.dma_copy(dst=part[r0:r0 + tt, 0:2 * S + 1], src=p)
        nisa.dma_copy(dst=v_out[r0:r0 + tt, 0:dr], src=v)


def _gate_rows(part, v, nc1p, r0, tt, dr, name):
    """-> (gv, gvn) fp32 SBUF [tt, S*dr] for rows [r0, r0 + tt) from the all-reduced partial sums."""
    C = S * dr
    p = nl.ndarray((tt, 2 * S + 1), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_p")
    nisa.dma_copy(dst=p, src=part[r0:r0 + tt, 0:2 * S + 1])
    vt = nl.ndarray((tt, dr), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_v")
    nisa.dma_copy(dst=vt, src=v[r0:r0 + tt, 0:dr])
    rk = nl.ndarray((tt, S), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_rk")
    nisa.activation(rk, op=nl.rsqrt, data=p[0:tt, 0:S], scale=1.0 / D, bias=EPS)
    g = nl.ndarray((tt, S), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_g")
    nisa.scalar_tensor_tensor(dst=g, data=p[0:tt, S:2 * S], op0=nl.multiply, operand0=1.0 / math.sqrt(D),
                              op1=nl.multiply, operand1=rk)
    mag = nl.ndarray((tt, S), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_mag")
    nisa.activation(mag, op=nl.abs, data=g)
    nisa.tensor_scalar(mag, mag, op0=nl.maximum, operand0=1e-6)
    nisa.activation(mag, op=nl.sqrt, data=mag)
    sgn = nl.ndarray((tt, S), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_sgn")
    nisa.activation(sgn, op=nl.sign, data=g)
    nisa.tensor_tensor(g, mag, sgn, nl.multiply)
    sg = nl.ndarray((tt, S), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_sg")
    nisa.activation(sg, op=nl.sigmoid, data=g)
    rc = nl.ndarray((tt, S), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_rc")
    nisa.tensor_tensor(rc, sg, sg, nl.multiply)
    nisa.tensor_scalar(rc, rc, op0=nl.multiply, operand0=p[0:tt, 2 * S:2 * S + 1])
    nisa.activation(rc, op=nl.rsqrt, data=rc, scale=1.0 / D, bias=EPS)
    gv = nl.ndarray((tt, C), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_gv")
    gvn = nl.ndarray((tt, C), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_gvn")
    for s in range(S):
        nisa.tensor_scalar(gv[0:tt, s * dr:(s + 1) * dr], vt, op0=nl.multiply, operand0=sg[0:tt, s:s + 1])
        nisa.tensor_scalar(gvn[0:tt, s * dr:(s + 1) * dr], gv[0:tt, s * dr:(s + 1) * dr], op0=nl.multiply,
                           operand0=rc[0:tt, s:s + 1])
    nc = nl.ndarray((tt, C), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_nc")
    nisa.dma_copy(dst=nc, src=nc1p.ap(pattern=[[0, tt], [1, C]], offset=0))
    nisa.tensor_tensor(gvn, gvn, nc, nl.multiply)
    return gv, gvn


def _finish(gv, acc, out, r0, tt, C, name):
    """out rows = gv + silu(acc) in bf16."""
    nisa.activation(acc, op=nl.silu, data=acc)
    o = nl.ndarray((tt, C), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"{name}_o")
    nisa.tensor_tensor(o, gv, acc, nl.add)
    nisa.dma_copy(dst=out[r0:r0 + tt, 0:C], src=o)


def ple_post_dec_rows(part, v, nc1p, conv_w, state_in, out, state_out, B: int, dr: int, tag: str):
    """B decode rows, row b with its own state_in[b] [C, 9] (oldest first); writes out [B, C] and
    state_out [B, C, 9] (may alias state_in)."""
    C = S * dr
    name = f"{tag}_pledec"
    gv, gvn = _gate_rows(part, v, nc1p, 0, B, dr, name)
    st = nl.ndarray((B, C, L), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_st")
    nisa.dma_copy(dst=st, src=state_in)
    w = nl.ndarray((B, C, K_CONV), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_w")
    nisa.dma_copy(dst=w, src=conv_w.ap(pattern=[[0, B], [K_CONV, C], [1, K_CONV]], offset=0))
    acc = nl.ndarray((B, C), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_acc")
    # tap j reads the input 3*(3 - j) tokens back: state rows 0, 3, 6, then this token
    nisa.tensor_tensor(acc.reshape((B, C, 1)), gvn.reshape((B, C, 1)), w[0:B, 0:C, K_CONV - 1:K_CONV], nl.multiply)
    tmp = nl.ndarray((B, C, 1), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_tmp")
    for j in range(K_CONV - 1):
        nisa.tensor_tensor(tmp, st[0:B, 0:C, j * DIL:j * DIL + 1], w[0:B, 0:C, j:j + 1], nl.multiply)
        nisa.tensor_tensor(acc.reshape((B, C, 1)), acc.reshape((B, C, 1)), tmp, nl.add)
    _finish(gv, acc, out, 0, B, C, name)
    new = nl.ndarray((B, C, L), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_new")
    nisa.tensor_copy(dst=new[0:B, 0:C, 0:L - 1], src=st[0:B, 0:C, 1:L])
    nisa.tensor_copy(dst=new[0:B, 0:C, L - 1:L], src=gvn.reshape((B, C, 1)))
    nisa.dma_copy(dst=state_out, src=new)


def ple_post_chunk(part, v, nc1p, conv_w, state_in, chunk_len, out, state_out, T: int, dr: int, tag: str):
    """One sequence's chunk of T rows (the first ``chunk_len`` [1, 1] int32 real), continuing state_in
    [C, 9]; writes out [T, C] and state_out [C, 9] = the conv inputs of the last 9 real rows."""
    C = S * dr
    name = f"{tag}_plec"
    seq = nl.ndarray((L + T, C), dtype=nl.float32, buffer=nl.hbm, name=f"{name}_seq")
    old = nl.ndarray((L, C), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_old")
    nisa.dma_copy(dst=old, src=state_in.ap(pattern=[[1, L], [L, C]], offset=0))
    nisa.dma_copy(dst=seq[0:L, 0:C], src=old)
    gvs = []
    for r0 in range(0, T, 128):
        tt = min(128, T - r0)
        gv, gvn = _gate_rows(part, v, nc1p, r0, tt, dr, f"{name}{r0}")
        nisa.dma_copy(dst=seq[L + r0:L + r0 + tt, 0:C], src=gvn)
        gvs.append(gv)
    for i, r0 in enumerate(range(0, T, 128)):
        tt = min(128, T - r0)
        nm = f"{name}{r0}c"
        acc = nl.ndarray((tt, C), dtype=nl.float32, buffer=nl.sbuf, name=f"{nm}_acc")
        for j in range(K_CONV):
            x = nl.ndarray((tt, C), dtype=nl.float32, buffer=nl.sbuf, name=f"{nm}_x{j}")
            nisa.dma_copy(dst=x, src=seq[r0 + j * DIL:r0 + j * DIL + tt, 0:C])
            wj = nl.ndarray((tt, C), dtype=nl.float32, buffer=nl.sbuf, name=f"{nm}_w{j}")
            nisa.dma_copy(dst=wj, src=conv_w.ap(pattern=[[0, tt], [K_CONV, C]], offset=j))
            if j == 0:
                nisa.tensor_tensor(acc, x, wj, nl.multiply)
            else:
                nisa.tensor_tensor(x, x, wj, nl.multiply)
                nisa.tensor_tensor(acc, acc, x, nl.add)
        _finish(gvs[i], acc, out, r0, tt, C, nm)
    # new state: seq rows [len, len + 9) (the 9 newest real conv inputs; old state rows if len < 9)
    li = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf, name=f"{name}_len")
    nisa.dma_copy(dst=li, src=chunk_len)
    last = nl.ndarray((L, C), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_last")
    nisa.dma_copy(dst=last, src=seq.ap(pattern=[[C, L], [1, C]], offset=0, scalar_offset=li, indirect_dim=0))
    nisa.dma_copy(dst=state_out.ap(pattern=[[1, L], [L, C]], offset=0), src=last)
