"""DeepSeek-V4.1 sparse attention, decode rows, in NKI (kernel.py sparse_attn; K = V, one latent).

Per rank at TP64: one query head of dim 512 per row. Row r (slot s, position p) attends to
* the sliding-window ring of slot s (W = 128 entries; entry i holds position p - W + ((i - p) mod W);
  valid when that is >= 0 and not the entry this step overwrites, i == p mod W),
* this step's new KV row (always),
* for compressed layers, the top-k selected compressed latents ckv[s, idx[r, k]] (idx < 0: unused),
plus the attention sink in the softmax denominator. Scores are fp32; keys go on partitions:
score columns come from a vector-engine dot product per key tile, are transposed to one row for the
softmax, and the probabilities are transposed back as the stationary of the P @ K matmul.
Rows are independent and unrolled (decode B <= 32).
"""
from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl

from engines.deepseek_v4_1_flash.kernels.scope import nm

P = 128
NEG = -30000.0


def _col_scores(keys, qb, d: int, tag: str):
    """keys [128, d] fp32, qb [128, d] fp32 (q broadcast) -> [128, 1] dot products."""
    pr = nl.ndarray((P, d), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_pr"))
    sc = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_sc"))
    nisa.tensor_tensor(pr, keys, qb, nl.multiply)
    nisa.tensor_reduce(dst=sc, data=pr, op=nl.add, axis=1)
    return sc


@nki.jit
def ds_sparse_attn_decode(q, kv_new, ring, sink, pos, slots, ckv=None, idx=None):  # dma-lint: budget=384 (about 11 per decode row, n <= 32)
    """q [n, 1, d] bf16, kv_new [n, d] bf16, ring [S, W, d] bf16, sink [1] fp32, pos / slots [n] int32,
    ckv [S, C, d] bf16 and idx [n, K] int32 for compressed layers -> [n, 1, d] fp32."""
    n, hq, d = q.shape
    S, W, _ = ring.shape
    assert hq == 1 and W == P
    comp = ckv is not None
    K = idx.shape[1] if comp else 0
    C = ckv.shape[1] if comp else 0
    NT = 1 + K // P  # key tiles: ring, then compressed
    scale = float(d) ** -0.5
    out = nl.ndarray((n, hq, d), dtype=nl.float32, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    sl = nl.ndarray((1, n), dtype=nl.int32, buffer=nl.sbuf, name=nm("slots"))
    nisa.dma_copy(dst=sl, src=slots.reshape((1, n)))
    snk = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm("sink"))
    nisa.dma_copy(dst=snk, src=sink.reshape((1, 1)))
    ii = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf, name=nm("ii"))
    nisa.iota(ii, [[0, 1]], offset=0, channel_multiplier=1)  # partition index
    i_f = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm("i_f"))
    nisa.tensor_copy(dst=i_f, src=ii)
    if comp:
        ckv_flat = ckv.reshape((S * C, d))
    for r in range(n):
        g = f"r{r}"
        qb = nl.ndarray((P, d), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_qb"))
        nisa.dma_copy(dst=qb, src=q.reshape((n, d)).ap(pattern=[[0, P], [1, d]], offset=r * d))
        # ---- ring keys of slot s and their validity
        kr = nl.ndarray((P, d), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_kr"))
        nisa.dma_copy(dst=kr, src=ring.ap(pattern=[[d, W], [1, d]], offset=0, scalar_offset=sl[0:1, r:r + 1]))
        pp = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf, name=nm(f"{g}_pp"))
        nisa.dma_copy(dst=pp, src=pos.ap(pattern=[[0, P], [1, 1]], offset=r))
        pm = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf, name=nm(f"{g}_pm"))
        nisa.tensor_scalar(pm, pp, op0=nl.bitwise_and, operand0=W - 1)
        pf = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_pf"))
        nisa.tensor_copy(dst=pf, src=pp)
        v = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_v"))
        nisa.tensor_copy(dst=v, src=pm)
        nisa.tensor_tensor(v, i_f, v, nl.subtract)                     # i - p mod W
        lt = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_lt"))
        nisa.tensor_scalar(lt, v, op0=nl.less, operand0=0.0, op1=nl.multiply, operand1=float(W))
        nisa.tensor_tensor(v, v, lt, nl.add)                           # (i - p) mod W
        wp = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_wp"))
        nisa.tensor_scalar(wp, pf, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=float(W))  # W - p
        ok = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_ok"))
        nisa.tensor_tensor(ok, v, wp, nl.greater_equal)
        c1 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_c1"))
        nisa.tensor_scalar(c1, v, op0=nl.greater, operand0=0.0)
        nisa.tensor_tensor(ok, ok, c1, nl.multiply)
        cols = []  # (score column [128, 1], valid column, keys [128, d])
        sc = _col_scores(kr, qb, d, f"{g}_ring")
        cols.append((sc, ok, kr))
        # ---- selected compressed latents
        # all K indices of row r in one DMA: tile t, partition p holds key p * KT + t (16 B rows)
        KT = K // P
        if KT:  # compressed layer
            ixa = nl.ndarray((P, KT), dtype=nl.int32, buffer=nl.sbuf, name=nm(f"{g}_ixa"))
            nisa.dma_copy(dst=ixa, src=idx.ap(pattern=[[KT, P], [1, KT]], offset=r * K))  # dma-lint: budget=32 (one per row)
            sf = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf, name=nm(f"{g}_sf"))
            nisa.dma_copy(dst=sf, src=slots.ap(pattern=[[0, P], [1, 1]], offset=r))
            sff = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_sff"))
            nisa.tensor_copy(dst=sff, src=sf)
        for t in range(KT):
            xf = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_xf{t}"))
            nisa.tensor_copy(dst=xf, src=ixa[0:P, t:t + 1])
            okc = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_okc{t}"))
            nisa.tensor_scalar(okc, xf, op0=nl.greater_equal, operand0=0.0)
            nisa.tensor_scalar(xf, xf, op0=nl.maximum, operand0=0.0)
            nisa.scalar_tensor_tensor(dst=xf, data=sff, op0=nl.multiply, operand0=float(C), op1=nl.add, operand1=xf)
            gi = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf, name=nm(f"{g}_gi{t}"))
            nisa.tensor_copy(dst=gi, src=xf)
            kc = nl.ndarray((P, d), dtype=ckv.dtype, buffer=nl.sbuf, name=nm(f"{g}_kc{t}"))
            nisa.dma_copy(dst=kc, src=ckv_flat.ap(pattern=[[d, P], [1, d]], offset=0, vector_offset=gi,
                                                  indirect_dim=0), dge_mode=nisa.dge_mode.swdge)
            kcf = nl.ndarray((P, d), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_kcf{t}"))
            nisa.tensor_copy(dst=kcf, src=kc)
            cols.append((_col_scores(kcf, qb, d, f"{g}_c{t}"), okc, kcf))
        # ---- this step's own KV row (partition 0)
        kn = nl.ndarray((1, d), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_kn"))
        nisa.dma_copy(dst=kn, src=kv_new[r:r + 1, 0:d])
        sn = _col_scores_1(kn, qb, d, f"{g}_new")
        # ---- scores to one row: [1, NT*128 + 1], masked, scaled
        row = nl.ndarray((1, NT * P + 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_row"))
        for t, (scc, okk, _) in enumerate(cols):
            b = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_b{t}"))
            nisa.tensor_scalar(b, okk, op0=nl.subtract, operand0=1.0, op1=nl.multiply, operand1=-NEG)
            nisa.scalar_tensor_tensor(dst=b, data=scc, op0=nl.multiply, operand0=scale, op1=nl.add, operand1=b)
            tp = nl.ndarray((1, P), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_transpose(dst=tp, data=b)
            nisa.tensor_copy(dst=row[0:1, t * P:(t + 1) * P], src=tp)
        nisa.tensor_scalar(row[0:1, NT * P:NT * P + 1], sn, op0=nl.multiply, operand0=scale)
        mx = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_mx"))
        nisa.tensor_reduce(dst=mx, data=row, op=nl.maximum, axis=1)
        nmx = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_nmx"))
        nisa.tensor_scalar(nmx, mx, op0=nl.multiply, operand0=-1.0)
        e = nl.ndarray((1, NT * P + 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_e"))
        den = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_den"))
        nisa.activation_reduce(e, op=nl.exp, data=row, bias=nmx, reduce_op=nl.add, reduce_res=den)
        es = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_es"))
        nisa.activation(es, op=nl.exp, data=snk, bias=nmx)
        nisa.tensor_tensor(den, den, es, nl.add)
        nisa.reciprocal(dst=den, data=den)
        # ---- P @ K: probabilities back to columns as the stationary, keys as the moving
        ps = nl.ndarray((1, d), dtype=nl.float32, buffer=nl.psum, name=nm(f"{g}_ps"))
        for t, (_, _, keys) in enumerate(cols):
            pt = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_transpose(dst=pt, data=e[0:1, t * P:(t + 1) * P])
            pc = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_pc{t}"))
            nisa.tensor_copy(dst=pc, src=pt)
            nisa.nc_matmul(dst=ps, stationary=pc, moving=keys, accumulate=t > 0)
        nisa.nc_matmul(dst=ps, stationary=e[0:1, NT * P:NT * P + 1], moving=kn, accumulate=True)
        o = nl.ndarray((1, d), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_o"))
        nisa.tensor_scalar(o, ps, op0=nl.multiply, operand0=den)
        nisa.dma_copy(dst=out.reshape((n, d))[r:r + 1, 0:d], src=o)
    return out


def _col_scores_1(kn, qb, d: int, tag: str):
    pr = nl.ndarray((1, d), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_pr"))
    sc = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_sc"))
    nisa.tensor_tensor(pr, kn, qb[0:1, 0:d], nl.multiply)
    nisa.tensor_reduce(dst=sc, data=pr, op=nl.add, axis=1)
    return sc
