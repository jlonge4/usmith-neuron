"""DeepSeek-V4.1 RMSNorm and router (sqrtsoftplus, bias-selected top-6) in NKI.

Per-rank shapes at LNC2 TP64 (T001): hidden D=5120, 384 routed experts (router replicated, bf16 gate
[D, E]), rows n <= 128 per tile (decode 1/8/32, prefill chunks in 128-row tiles).
"""
from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl

from engines.deepseek_v4_1_flash.kernels.scope import nm

P = 128


def _rms_tile(x_hbm, w_hbm, eps: float, T: int, D: int, tag: str):
    x = nl.ndarray((T, D), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_x"))
    nisa.dma_copy(dst=x, src=x_hbm)
    sq = nl.ndarray((T, D), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_sq"))
    red = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_red"))
    nisa.activation_reduce(sq, op=nl.square, data=x, reduce_op=nl.add, reduce_res=red)
    nisa.activation(red, op=nl.rsqrt, data=red, scale=1.0 / D, bias=eps)
    nisa.tensor_scalar(x, x, op0=nl.multiply, operand0=red)
    w = nl.ndarray((T, D), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_w"))
    nisa.dma_copy(dst=w, src=w_hbm.ap(pattern=[[0, T], [1, D]], offset=0))
    nisa.tensor_tensor(x, x, w, nl.multiply)
    return x


@nki.jit
def ds_rmsnorm(x, w, eps: float = 1e-6):
    """x [n, D] (bf16 or fp32), w [D] fp32 -> [n, D] in x's dtype. RMSNorm with a plain weight."""
    n, D = x.shape
    out = nl.ndarray((n, D), dtype=x.dtype, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    for r0 in range(0, n, P):
        t = min(P, n - r0)
        y = _rms_tile(x[r0:r0 + t, 0:D], w, eps, t, D, f"r{r0}")
        yo = nl.ndarray((t, D), dtype=x.dtype, buffer=nl.sbuf, name=nm(f"r{r0}_yo"))
        nisa.tensor_copy(dst=yo, src=y)
        nisa.dma_copy(dst=out[r0:r0 + t, 0:D], src=yo)
    return out


@nki.jit
def ds_router(x, gate, bias, top_k: int = 6, route_scale: float = 1.5):
    """x [n, D] bf16, gate [D, E] bf16, bias [E] fp32 -> idx [n, k] int32, wt [n, k] fp32.

    scores = sqrt(softplus(x @ gate)); experts = top-k of scores + bias; weights = the unbiased
    scores of those experts, normalized to sum 1, times route_scale (Gate.forward, sqrtsoftplus).
    """
    n, D = x.shape
    E = gate.shape[1]
    KT = D // P
    idx_out = nl.ndarray((n, top_k), dtype=nl.int32, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    wt_out = nl.ndarray((n, top_k), dtype=nl.float32, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    # gate [D, E] as [128, KT, E]: hidden index = kt*128 + p, rows of E*2 bytes (768 B) contiguous
    g = nl.ndarray((P, KT, E), dtype=gate.dtype, buffer=nl.sbuf, name=nm("gate"))
    nisa.dma_copy(dst=g, src=gate.ap(pattern=[[E, P], [P * E, KT], [1, E]], offset=0))
    for r0 in range(0, n, P):
        t = min(P, n - r0)
        tg = f"r{r0}"
        # x^T tiles [128, KT, t]: element (p, kt, r) = x[r0 + r, kt*128 + p]
        xT = nl.ndarray((P, KT, t), dtype=x.dtype, buffer=nl.sbuf, name=nm(f"{tg}_xT"))
        nisa.dma_copy(dst=xT, src=x.ap(pattern=[[1, P], [P, KT], [D, t]], offset=r0 * D))
        ps = nl.ndarray((t, E), dtype=nl.float32, buffer=nl.psum, name=nm(f"{tg}_ps"))
        for kt in range(KT):
            nisa.nc_matmul(dst=ps, stationary=xT[0:P, kt, 0:t], moving=g[0:P, kt, 0:E], accumulate=kt > 0)
        s = nl.ndarray((t, E), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tg}_s"))
        nisa.activation(s, op=nl.softplus, data=ps)
        nisa.activation(s, op=nl.sqrt, data=s)
        b = nl.ndarray((t, E), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tg}_b"))
        nisa.dma_copy(dst=b, src=bias.ap(pattern=[[0, t], [1, E]], offset=0))
        sb = nl.ndarray((t, E), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tg}_sb"))
        nisa.tensor_tensor(sb, s, b, nl.add)
        top = nl.ndarray((t, 8), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tg}_top"))
        nisa.max8(dst=top, src=sb)
        ix = nl.ndarray((t, 8), dtype=nl.uint32, buffer=nl.sbuf, name=nm(f"{tg}_ix"))
        nisa.nc_find_index8(dst=ix, data=sb, vals=top)
        # unbiased score of each pick: sum(s * (sb == top_j))
        wsel = nl.ndarray((t, top_k), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tg}_wsel"))
        for j in range(top_k):
            m = nl.ndarray((t, E), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tg}_m{j}"))
            nisa.tensor_scalar(m, sb, op0=nl.equal, operand0=top[0:t, j:j + 1])
            prod = nl.ndarray((t, E), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tg}_p{j}"))
            nisa.tensor_tensor(prod, m, s, nl.multiply)
            nisa.tensor_reduce(dst=wsel[0:t, j:j + 1], data=prod, op=nl.add, axis=1)
        tot = nl.ndarray((t, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tg}_tot"))
        nisa.tensor_reduce(dst=tot, data=wsel, op=nl.add, axis=1)
        nisa.tensor_scalar(tot, tot, op0=nl.add, operand0=1e-20)
        nisa.reciprocal(dst=tot, data=tot)
        nisa.tensor_scalar(wsel, wsel, op0=nl.multiply, operand0=tot, op1=nl.multiply, operand1=route_scale)
        nisa.dma_copy(dst=wt_out[r0:r0 + t, 0:top_k], src=wsel)
        ixo = nl.ndarray((t, top_k), dtype=nl.int32, buffer=nl.sbuf, name=nm(f"{tg}_ixo"))
        nisa.tensor_copy(dst=ixo, src=ix[0:t, 0:top_k])
        nisa.dma_copy(dst=idx_out[r0:r0 + t, 0:top_k], src=ixo)
    return idx_out, wt_out
