"""DeepSeek-V4.1 Engram in NKI: the row gather from this rank's share of the row-sharded table, and the gate.

gather: ids [n, c] int32 global table rows; table [R, d] (rows row0 .. row0 + R - 1 of the full table,
  row0 either a [1] int32 input, so one NEFF serves every rank, or a Python int for a per-rank NEFF) -> [n, c * d] bf16, zeros for rows this rank does
  not own (the all-reduce over ranks sums the shares). Ids reach 3.8e8 > 2^24, so the local row is formed
  exactly: hi = id >> 12 and lo = id & 4095 (integer ops), then loc = (hi - row0_hi) * 4096 + (lo - row0_lo)
  in fp32, exact whenever |loc| < 2^24 (every owned row, R < 2^24); larger |loc| are far outside [0, R).
  Unowned rows get bit 30 set and the indirect DMA skips them (oob_mode.skip) over a zeroed tile.
gate (Engram.forward after wkv): h [n, hc, D], kv [n, (hc + 1) * D] = [key_0 .. key_hc-1 | value],
  qk [hc, D] fp32; per copy j: dot = sum(h_j * qk_j * key_j) / (rms(h_j) rms(key_j) sqrt(D)),
  g = sign(dot) sqrt(max(|dot|, 1e-6)) (dot = 0 -> +), out_j = h_j + sigmoid(g) * value.
Rows on partitions in 128-row tiles.
"""
from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl

from engines.deepseek_v4_1_flash.kernels.scope import nm

P = 128
LO = 12  # id split: hi = id >> 12, lo = id & 4095


def _split(t, sh, tag):
    """int32 tile -> (hi, lo) fp32 tiles, hi = t >> LO, lo = t & (2^LO - 1)."""
    hi = nl.ndarray(sh, dtype=nl.int32, buffer=nl.sbuf, name=nm(f"{tag}_hi"))
    lo = nl.ndarray(sh, dtype=nl.int32, buffer=nl.sbuf, name=nm(f"{tag}_lo"))
    nisa.tensor_scalar(hi, t, op0=nl.right_shift, operand0=LO)
    nisa.tensor_scalar(lo, t, op0=nl.bitwise_and, operand0=(1 << LO) - 1)
    hf = nl.ndarray(sh, dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_hf"))
    lf = nl.ndarray(sh, dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_lf"))
    nisa.tensor_copy(dst=hf, src=hi)
    nisa.tensor_copy(dst=lf, src=lo)
    return hf, lf


@nki.jit
def ds_engram_gather(ids, table, row0, row0_index: int = 0):
    """ids [n, c] int32, table [R, d] (fp8 or bf16), row0 int32 [>= row0_index + 1] (element row0_index) or
    a Python int -> [n, c * d] bf16."""
    n, c = ids.shape
    R, d = table.shape
    rows = n * c
    assert R < (1 << 24)
    out = nl.ndarray((n, c * d), dtype=nl.bfloat16, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    out_rows = out.reshape((rows, d))
    ids_flat = ids.reshape((rows, 1))
    for t0 in range(0, rows, P):
        tt = min(P, rows - t0)
        g = f"t{t0}"
        it = nl.ndarray((tt, 1), dtype=nl.int32, buffer=nl.sbuf, name=nm(f"{g}_id"))
        nisa.dma_copy(dst=it, src=ids_flat[t0:t0 + tt, 0:1])
        ih, il = _split(it, (tt, 1), f"{g}_i")
        loc = nl.ndarray((tt, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_loc"))
        if isinstance(row0, int):
            nisa.tensor_scalar(loc, ih, op0=nl.subtract, operand0=float(row0 >> LO))
            nisa.tensor_scalar(il, il, op0=nl.subtract, operand0=float(row0 & ((1 << LO) - 1)))
        else:
            r0 = nl.ndarray((tt, 1), dtype=nl.int32, buffer=nl.sbuf, name=nm(f"{g}_r0"))
            nisa.dma_copy(dst=r0, src=row0.ap(pattern=[[0, tt], [1, 1]], offset=row0_index))
            rh, rl = _split(r0, (tt, 1), f"{g}_r")
            nisa.tensor_tensor(loc, ih, rh, nl.subtract)
            nisa.tensor_tensor(il, il, rl, nl.subtract)
        nisa.scalar_tensor_tensor(dst=loc, data=loc, op0=nl.multiply, operand0=float(1 << LO), op1=nl.add, operand1=il)
        ok = nl.ndarray((tt, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_ok"))
        hi_ok = nl.ndarray((tt, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_hok"))
        nisa.tensor_scalar(ok, loc, op0=nl.greater_equal, operand0=0.0)
        nisa.tensor_scalar(hi_ok, loc, op0=nl.less, operand0=float(R))
        nisa.tensor_tensor(ok, ok, hi_ok, nl.multiply)
        # off = ok ? loc : 2^30  ->  (loc - 2^30) * ok + 2^30 is inexact; use loc * ok + (1 - ok) * 2^30
        far = nl.ndarray((tt, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_far"))
        nisa.tensor_scalar(far, ok, op0=nl.multiply, operand0=-float(1 << 30), op1=nl.add, operand1=float(1 << 30))
        nisa.tensor_tensor(loc, loc, ok, nl.multiply)
        nisa.tensor_tensor(loc, loc, far, nl.add)
        off = nl.ndarray((tt, 1), dtype=nl.int32, buffer=nl.sbuf, name=nm(f"{g}_off"))
        nisa.tensor_copy(dst=off, src=loc)
        raw = nl.ndarray((tt, d), dtype=table.dtype, buffer=nl.sbuf, name=nm(f"{g}_raw"))
        nisa.memset(dst=raw, value=0.0)
        nisa.dma_copy(dst=raw, src=table.ap(pattern=[[d, tt], [1, d]], offset=0, vector_offset=off, indirect_dim=0),
                      oob_mode=nisa.oob_mode.skip, dge_mode=nisa.dge_mode.swdge)
        v = nl.ndarray((tt, d), dtype=nl.bfloat16, buffer=nl.sbuf, name=nm(f"{g}_v"))
        nisa.tensor_copy(dst=v, src=raw)
        nisa.dma_copy(dst=out_rows[t0:t0 + tt, 0:d], src=v)
    return out


@nki.jit
def ds_engram_gate(h, kv, qk, eps: float = 1e-20):
    """h [n, hc, D], kv [n, (hc + 1) * D], qk [hc, D] fp32 -> [n, hc, D] in h's dtype."""
    n, hc, D = h.shape
    out = nl.ndarray((n, hc, D), dtype=h.dtype, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    out_rows = out.reshape((n, hc * D))
    for r0 in range(0, n, P):
        tt = min(P, n - r0)
        g = f"r{r0}"
        val = nl.ndarray((tt, D), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_val"))
        nisa.dma_copy(dst=val, src=kv.ap(pattern=[[(hc + 1) * D, tt], [1, D]], offset=r0 * (hc + 1) * D + hc * D))
        for j in range(hc):
            q = f"{g}_c{j}"
            hj = nl.ndarray((tt, D), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{q}_h"))
            nisa.dma_copy(dst=hj, src=h.ap(pattern=[[hc * D, tt], [1, D]], offset=r0 * hc * D + j * D))
            kj = nl.ndarray((tt, D), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{q}_k"))
            nisa.dma_copy(dst=kj, src=kv.ap(pattern=[[(hc + 1) * D, tt], [1, D]], offset=r0 * (hc + 1) * D + j * D))
            wj = nl.ndarray((tt, D), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{q}_w"))
            nisa.dma_copy(dst=wj, src=qk.ap(pattern=[[0, tt], [1, D]], offset=j * D))
            sq = nl.ndarray((tt, D), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{q}_sq"))
            sh = nl.ndarray((tt, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{q}_sh"))
            sk = nl.ndarray((tt, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{q}_sk"))
            nisa.activation_reduce(sq, op=nl.square, data=hj, reduce_op=nl.add, reduce_res=sh)
            nisa.activation_reduce(sq, op=nl.square, data=kj, reduce_op=nl.add, reduce_res=sk)
            nisa.activation(sh, op=nl.rsqrt, data=sh, scale=1.0 / D, bias=eps)
            nisa.activation(sk, op=nl.rsqrt, data=sk, scale=1.0 / D, bias=eps)
            nisa.tensor_tensor(sq, hj, wj, nl.multiply)
            nisa.tensor_tensor(sq, sq, kj, nl.multiply)
            dot = nl.ndarray((tt, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{q}_dot"))
            nisa.tensor_reduce(dst=dot, data=sq, op=nl.add, axis=1)
            nisa.tensor_tensor(dot, dot, sh, nl.multiply)
            nisa.scalar_tensor_tensor(dst=dot, data=dot, op0=nl.multiply, operand0=float(D) ** -0.5, op1=nl.multiply,
                                      operand1=sk)
            # g = sign(dot) * sqrt(max(|dot|, 1e-6)), sign(0) = +
            ab = nl.ndarray((tt, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{q}_ab"))
            sg = nl.ndarray((tt, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{q}_sg"))
            nisa.tensor_scalar(sg, dot, op0=nl.greater_equal, operand0=0.0, op1=nl.multiply, operand1=2.0)
            nisa.tensor_scalar(sg, sg, op0=nl.subtract, operand0=1.0)
            nisa.tensor_tensor(ab, dot, sg, nl.multiply)
            nisa.tensor_scalar(ab, ab, op0=nl.maximum, operand0=1e-6)
            nisa.activation(ab, op=nl.sqrt, data=ab)
            nisa.tensor_tensor(ab, ab, sg, nl.multiply)
            nisa.activation(ab, op=nl.sigmoid, data=ab)
            o = nl.ndarray((tt, D), dtype=h.dtype, buffer=nl.sbuf, name=nm(f"{q}_o"))
            nisa.scalar_tensor_tensor(dst=o, data=val, op0=nl.multiply, operand0=ab, op1=nl.add, operand1=hj)
            nisa.dma_copy(dst=out_rows[r0:r0 + tt, j * D:(j + 1) * D], src=o)
    return out
