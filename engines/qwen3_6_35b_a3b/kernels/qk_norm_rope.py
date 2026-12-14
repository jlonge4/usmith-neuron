"""Qwen3.6 full-attention Q/K preprocessing in NKI.

Splits the per-head [q | gate] layout of ``q_proj``, applies the Qwen3.5 RMSNorm
(``x/rms(x) * (1 + w)``) and the 0.25 partial rotary to q and the replicated KV
head, and returns ``q``, ``k`` and the output gate. The attention core
(``attention_cte``) consumes the normalized/rotated q and k.

Shapes: T tokens in 128-row tiles (a chunk or the decode rows), head_dim 256, rotary dim
64 (rotate_half inside those 64), q heads 2, kv heads 1 per rank.
"""
from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl


def _norm_rope_tile(x_hbm, w_hbm, cos_hbm, sin_hbm, eps: float, T: int, D: int, rot: int, tag: str):
    """One head: load [T, D], RMSNorm with (1+w), partial rotary, return an SBUF tile."""
    x = nl.ndarray((T, D), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_x")
    nisa.dma_copy(dst=x, src=x_hbm)
    sq = nl.ndarray((T, D), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_sq")
    red = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_red")
    nisa.activation_reduce(sq, op=nl.square, data=x, reduce_op=nl.add, reduce_res=red)
    nisa.activation(red, op=nl.rsqrt, data=red, scale=1.0 / D, bias=eps)
    nisa.tensor_scalar(x, x, op0=nl.multiply, operand0=red)

    # Broadcast the [D] gamma over the token partitions with a zero row stride; the
    # compiler rejects a [T,D] x [1,D] tensor_tensor even though the simulator broadcasts it.
    w = nl.ndarray((T, D), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_w")
    nisa.dma_copy(dst=w, src=w_hbm.ap(pattern=[[0, T], [1, D]], offset=0))
    nisa.tensor_scalar(w, w, op0=nl.add, operand0=1.0)
    nisa.tensor_tensor(x, x, w, nl.multiply)

    half = rot // 2
    c = nl.ndarray((T, half), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_c")
    s = nl.ndarray((T, half), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_s")
    nisa.dma_copy(dst=c, src=cos_hbm)
    nisa.dma_copy(dst=s, src=sin_hbm)
    first = nl.ndarray((T, half), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_f")
    second = nl.ndarray((T, half), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_g")
    nisa.tensor_copy(first, x.slice(dim=1, start=0, end=half))
    nisa.tensor_copy(second, x.slice(dim=1, start=half, end=rot))

    t1 = nl.ndarray((T, half), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_t1")
    t2 = nl.ndarray((T, half), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_t2")
    nisa.tensor_tensor(t1, first, c, nl.multiply)
    nisa.tensor_tensor(t2, second, s, nl.multiply)
    y = nl.ndarray((T, D), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_y")
    nisa.tensor_tensor(y.slice(dim=1, start=0, end=half), t1, t2, nl.subtract)
    nisa.tensor_tensor(t1, second, c, nl.multiply)
    nisa.tensor_tensor(t2, first, s, nl.multiply)
    nisa.tensor_tensor(y.slice(dim=1, start=half, end=rot), t1, t2, nl.add)
    nisa.tensor_copy(y.slice(dim=1, start=rot, end=D), x.slice(dim=1, start=rot, end=D))
    return y


@nki.jit
def qk_norm_rope_gated(qgate, k, q_w, k_w, cos, sin, eps: float = 1e-6, tag: str = ""):
    """qgate [T, hq*2*D] per-head [q | gate]; k [T, hkv*D]; cos/sin [T, rot/2].

    ``tag`` prefixes every SBUF name, so a caller can invoke this twice (a chunk
    and the decode rows) without duplicate op names in the compiled program.
    """
    T, QC = qgate.shape
    KC = k.shape[1]
    D = q_w.shape[0]
    hq = QC // (2 * D)
    hkv = KC // D
    rot = cos.shape[1] * 2

    q_out = nl.ndarray((T, hq * D), dtype=qgate.dtype, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    gate_out = nl.ndarray((T, hq * D), dtype=qgate.dtype, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    k_out = nl.ndarray((T, hkv * D), dtype=k.dtype, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)

    for r0 in range(0, T, 128):  # SBUF tiles hold at most 128 token rows
        tt = min(128, T - r0)
        rt = f"{tag}r{r0}" if T > 128 else tag
        cs, sn = cos[r0:r0 + tt, 0:rot // 2], sin[r0:r0 + tt, 0:rot // 2]
        for h in nl.affine_range(hq):
            base = h * 2 * D
            y = _norm_rope_tile(qgate[r0:r0 + tt, base:base + D], q_w, cs, sn, eps, tt, D, rot, f"{rt}q{h}")
            nisa.dma_copy(dst=q_out[r0:r0 + tt, h * D:(h + 1) * D], src=y)
            # the gate bypasses the norm and rotary
            g = nl.ndarray((tt, D), dtype=qgate.dtype, buffer=nl.sbuf, name=f"{rt}g{h}")
            nisa.dma_copy(dst=g, src=qgate[r0:r0 + tt, base + D:base + 2 * D])
            nisa.dma_copy(dst=gate_out[r0:r0 + tt, h * D:(h + 1) * D], src=g)
        for h in nl.affine_range(hkv):
            y = _norm_rope_tile(k[r0:r0 + tt, h * D:(h + 1) * D], k_w, cs, sn, eps, tt, D, rot, f"{rt}k{h}")
            nisa.dma_copy(dst=k_out[r0:r0 + tt, h * D:(h + 1) * D], src=y)

    return q_out, k_out, gate_out
