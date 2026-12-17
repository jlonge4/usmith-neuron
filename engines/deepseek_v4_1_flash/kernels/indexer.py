"""DeepSeek-V4.1 indexer in NKI, decode rows (Indexer.forward): this rank's index heads score the
compressed positions, then top-k picks the positions sparse attention reads.

Per rank at TP64: ih = 1 index head of dim 128 (32 heads over 32 ranks; the score is a partial that an
all_reduce sums). Keys are the program's idxk [S, Lc, 128] (the compressor appends one row per key).
Cache values are stored as bf16 (fp4-qdq'd values); packing them as fp4 is a device-phase step.

score[r, j] = sum_h relu(q_h . k_j) * w_h for j < L = (pos + 1) // ratio, else 0, with
q = fp4_qdq(rope(qr @ wq), 32, e8m0) and w = (x @ wproj) * d^-0.5 * n_heads^-0.5.
"""
from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl

from engines.deepseek_v4_1_flash.kernels.scope import nm

from engines.deepseek_v4_1_flash.kernels.attn_rows import _rope_tail
from engines.deepseek_v4_1_flash.kernels.quant import qdq

P = 128
NB = 512
NEG = -3.0e38


def _rows_matmul(x, w, n: int, K: int, N: int, tag: str, r0: int = 0, wb=None):
    """SBUF fp32 [n, N] = x[r0:r0+n] [n, K] (HBM) @ w [K, N] (HBM), K = J * 128 with k = p * J + j, N <= 512.
    wb: the weight already in SBUF ([128, J, N], from an earlier row tile)."""
    J = K // P
    if wb is None:
        wb = nl.ndarray((P, J, N), dtype=w.dtype, buffer=nl.sbuf, name=nm(f"{tag}_w"))
        nisa.dma_copy(dst=wb, src=w.ap(pattern=[[J * N, P], [N, J], [1, N]], offset=0))
    xT = nl.ndarray((P, n * J), dtype=x.dtype, buffer=nl.sbuf, name=nm(f"{tag}_xT"))
    nisa.dma_copy(dst=xT, src=x.ap(pattern=[[J, P], [K, n], [1, J]], offset=r0 * K))  # dma-lint: allowed
    ps = nl.ndarray((n, N), dtype=nl.float32, buffer=nl.psum, name=nm(f"{tag}_ps"))
    for j in range(J):
        nisa.nc_matmul(dst=ps, stationary=xT.ap(pattern=[[n * J, P], [J, n]], offset=j), moving=wb[0:P, j, 0:N],
                       accumulate=j > 0)
    y = nl.ndarray((n, N), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_y"))
    nisa.tensor_copy(dst=y, src=ps)
    return y


def _load_w(w, K: int, N: int, tag: str):
    J = K // P
    wb = nl.ndarray((P, J, N), dtype=w.dtype, buffer=nl.sbuf, name=nm(f"{tag}_w"))
    nisa.dma_copy(dst=wb, src=w.ap(pattern=[[J * N, P], [N, J], [1, N]], offset=0))
    return wb


@nki.jit
def ds_index_score_chunk(x, qr, wq, wproj, idxk, cos, sin, pos, slots, ratio: int = 2, n_heads: int = 32):
    """A prefill chunk (one slot, rows in 128-row tiles): the same score as ds_index_score_decode, as matmuls.

    The slot's keys (written by this step's compressor) are transposed once on the PE into K^T [d, Lc]; per
    row tile, score = relu(q K^T) * w on the PE in 512-column blocks, masked to j < (pos + 1) // ratio.
    q (fp4 values) and the keys (fp4-qdq'd values) are exact in bf16, so the bf16 matmul with fp32
    accumulation differs from the reference only by summation order."""
    n, D = x.shape
    ql = qr.shape[1]
    S, Lc, d = idxk.shape
    ih = wproj.shape[1]
    NBK = Lc // P
    assert ih == 1 and d == P and Lc % P == 0
    out = nl.ndarray((n, Lc), dtype=nl.float32, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    sl = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf, name=nm("sl"))
    nisa.dma_copy(dst=sl, src=slots.reshape((1, n))[0:1, 0:1])
    # K^T [d, Lc] bf16: one DMA of all keys (partition p, block bb = key bb * 128 + p), a PE transpose per block
    ka = nl.ndarray((P, NBK * d), dtype=nl.float32, buffer=nl.sbuf, name=nm("ka"))
    nisa.dma_copy(dst=ka, src=idxk.ap(pattern=[[d, P], [P * d, NBK], [1, d]], offset=0, scalar_offset=sl[0:1, 0:1]))
    kT = nl.ndarray((d, Lc), dtype=nl.bfloat16, buffer=nl.sbuf, name=nm("kT"))
    for bb in range(NBK):
        tp = nl.ndarray((d, P), dtype=nl.float32, buffer=nl.psum, name=nm(f"kt{bb}"))
        nisa.nc_transpose(dst=tp, data=ka[0:P, bb * d:(bb + 1) * d])
        nisa.tensor_copy(dst=kT[0:d, bb * P:(bb + 1) * P], src=tp)
    wqb = _load_w(wq, ql, d, "wq")
    wpb = _load_w(wproj, D, ih, "wp")
    h = cos.shape[1]
    ci = nl.ndarray((P, Lc), dtype=nl.int32, buffer=nl.sbuf, name=nm("ci"))
    nisa.iota(ci, [[1, Lc]], offset=1, channel_multiplier=0)  # j + 1
    cf = nl.ndarray((P, Lc), dtype=nl.float32, buffer=nl.sbuf, name=nm("cf"))
    nisa.tensor_copy(dst=cf, src=ci)
    for r0 in range(0, n, P):
        tt = min(P, n - r0)
        g = f"t{r0}"
        q = _rows_matmul(qr, wq, tt, ql, d, f"{g}_q", r0=r0, wb=wqb)
        c = nl.ndarray((tt, h), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_c"))
        s_ = nl.ndarray((tt, h), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_s"))
        nisa.dma_copy(dst=c, src=cos[r0:r0 + tt, 0:h])
        nisa.dma_copy(dst=s_, src=sin[r0:r0 + tt, 0:h])
        _rope_tail(q, tt, d, 2 * h, c, s_, False, f"{g}_qr")
        qdq(q, tt, d, 32, "fp4", "e8m0", f"{g}_qq")
        w = _rows_matmul(x, wproj, tt, D, ih, f"{g}_wp", r0=r0, wb=wpb)
        nisa.tensor_scalar(w, w, op0=nl.multiply, operand0=float(d) ** -0.5 * float(n_heads) ** -0.5)
        qp = nl.ndarray((d, tt), dtype=nl.float32, buffer=nl.psum, name=nm(f"{g}_qp"))
        nisa.nc_transpose(dst=qp, data=q)
        qT = nl.ndarray((d, tt), dtype=nl.bfloat16, buffer=nl.sbuf, name=nm(f"{g}_qT"))
        nisa.tensor_copy(dst=qT, src=qp)
        pp = nl.ndarray((tt, 1), dtype=nl.int32, buffer=nl.sbuf, name=nm(f"{g}_pp"))
        nisa.dma_copy(dst=pp, src=pos.reshape((n, 1))[r0:r0 + tt, 0:1])
        lim = nl.ndarray((tt, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_lim"))
        nisa.tensor_copy(dst=lim, src=pp)
        nisa.tensor_scalar(lim, lim, op0=nl.add, operand0=1.0, op1=nl.multiply, operand1=1.0 / ratio)
        row = nl.ndarray((tt, Lc), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_row"))
        for c0 in range(0, Lc, NB):
            cb = min(NB, Lc - c0)
            ps = nl.ndarray((tt, cb), dtype=nl.float32, buffer=nl.psum, name=nm(f"{g}_ps{c0}"))
            nisa.nc_matmul(dst=ps, stationary=qT, moving=kT[0:d, c0:c0 + cb])
            nisa.tensor_scalar(row[0:tt, c0:c0 + cb], ps, op0=nl.maximum, operand0=0.0, op1=nl.multiply, operand1=w)
        m = nl.ndarray((tt, Lc), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_m"))
        nisa.tensor_scalar(m, cf[0:tt, 0:Lc], op0=nl.less_equal, operand0=lim)
        nisa.tensor_tensor(row, row, m, nl.multiply)
        nisa.dma_copy(dst=out[r0:r0 + tt, 0:Lc], src=row)
    return out


@nki.jit
def ds_index_score_decode(x, qr, wq, wproj, idxk, cos, sin, pos, slots, ratio: int = 2, n_heads: int = 32):  # dma-lint: budget=192 (5 per decode row, n <= 32)
    """x [n, D] bf16, qr [n, q_lora] bf16, wq [q_lora, ih*d], wproj [D, ih] bf16, idxk [S, Lc, d] bf16,
    cos/sin [n, rd/2], pos/slots [n] int32 -> score [n, Lc] fp32 (this rank's heads).

    Per row, the slot's keys are read in 128-key blocks (256 B rows); each block's scores are a [128, 1]
    column on the vector engine (keys x broadcast q, reduced over d), the columns of all blocks are
    transposed once into [Lc / 128, 128] and stored as the row."""
    n, D = x.shape
    ql = qr.shape[1]
    S, Lc, d = idxk.shape
    ih = wproj.shape[1]
    NBK = Lc // P
    assert n <= P and ih == 1 and Lc % P == 0 and NBK <= P
    out = nl.ndarray((n, Lc), dtype=nl.float32, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    q = _rows_matmul(qr, wq, n, ql, d, "q")
    c = nl.ndarray((n, cos.shape[1]), dtype=nl.float32, buffer=nl.sbuf, name=nm("c"))
    s = nl.ndarray((n, cos.shape[1]), dtype=nl.float32, buffer=nl.sbuf, name=nm("s"))
    nisa.dma_copy(dst=c, src=cos)
    nisa.dma_copy(dst=s, src=sin)
    _rope_tail(q, n, d, 2 * cos.shape[1], c, s, False, "qr")
    qdq(q, n, d, 32, "fp4", "e8m0", "qq")
    w = _rows_matmul(x, wproj, n, D, ih, "wp")
    nisa.tensor_scalar(w, w, op0=nl.multiply, operand0=float(d) ** -0.5 * float(n_heads) ** -0.5)
    # q rows and head weights to HBM scratch, read back broadcast over the 128 key partitions
    q_h = nl.ndarray((n, d), dtype=nl.float32, buffer=nl.hbm, name=nm("q_h"))
    nisa.dma_copy(dst=q_h, src=q)
    w_h = nl.ndarray((n, 1), dtype=nl.float32, buffer=nl.hbm, name=nm("w_h"))
    nisa.dma_copy(dst=w_h, src=w)
    sl = nl.ndarray((1, n), dtype=nl.int32, buffer=nl.sbuf, name=nm("sl"))
    nisa.dma_copy(dst=sl, src=slots.reshape((1, n)))
    # j of tile [NBK, 128] element (b, c) = b * 128 + c; valid while j + 1 <= (p + 1) / r
    ci = nl.ndarray((NBK, P), dtype=nl.int32, buffer=nl.sbuf, name=nm("ci"))
    nisa.iota(ci, [[1, P]], offset=1, channel_multiplier=P)
    cf = nl.ndarray((NBK, P), dtype=nl.float32, buffer=nl.sbuf, name=nm("cf"))
    nisa.tensor_copy(dst=cf, src=ci)
    for r in range(n):
        g = f"r{r}"
        qb = nl.ndarray((P, d), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_qb"))
        nisa.dma_copy(dst=qb, src=q_h.ap(pattern=[[0, P], [1, d]], offset=r * d))
        wb = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_wb"))
        nisa.dma_copy(dst=wb, src=w_h.ap(pattern=[[0, P], [1, 1]], offset=r))
        cols = nl.ndarray((P, NBK), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_cols"))
        # all of the slot's keys in one DMA: partition p, block bb holds key bb * 128 + p (256 B runs)
        ka = nl.ndarray((P, NBK * d), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_ka"))
        nisa.dma_copy(dst=ka, src=idxk.ap(pattern=[[d, P], [P * d, NBK], [1, d]], offset=0,
                                          scalar_offset=sl[0:1, r:r + 1]))
        for bb in range(NBK):
            pr = nl.ndarray((P, d), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_p{bb}"))
            nisa.tensor_tensor(pr, ka[0:P, bb * d:(bb + 1) * d], qb, nl.multiply)
            nisa.tensor_reduce(dst=cols[0:P, bb:bb + 1], data=pr, op=nl.add, axis=1)
        nisa.tensor_scalar(cols, cols, op0=nl.maximum, operand0=0.0, op1=nl.multiply, operand1=wb)
        tp = nl.ndarray((NBK, P), dtype=nl.float32, buffer=nl.psum, name=nm(f"{g}_tp"))
        nisa.nc_transpose(dst=tp, data=cols)
        row = nl.ndarray((NBK, P), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_row"))
        nisa.tensor_copy(dst=row, src=tp)
        lim = nl.ndarray((NBK, 1), dtype=nl.int32, buffer=nl.sbuf, name=nm(f"{g}_lim"))
        nisa.dma_copy(dst=lim, src=pos.ap(pattern=[[0, NBK], [1, 1]], offset=r))
        lf = nl.ndarray((NBK, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_lf"))
        nisa.tensor_copy(dst=lf, src=lim)
        nisa.tensor_scalar(lf, lf, op0=nl.add, operand0=1.0, op1=nl.multiply, operand1=1.0 / ratio)
        m = nl.ndarray((NBK, P), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_m"))
        nisa.tensor_scalar(m, cf, op0=nl.less_equal, operand0=lf)
        nisa.tensor_tensor(row, row, m, nl.multiply)
        nisa.dma_copy(dst=out.ap(pattern=[[P, NBK], [1, P]], offset=r * Lc), src=row)
    return out


SEL_ROWS = 4  # decode rows up to this many: top-k by threshold bisection with the scores on 128 partitions
SEL_STEPS = 36  # bisection steps: the window [lo, hi) ends ~2^-35 of max|score| wide


def _iota_f(shape, pattern, offset, cm, name):
    t = nl.ndarray(shape, dtype=nl.int32, buffer=nl.sbuf, name=nm(name + "_i"))
    nisa.iota(t, pattern, offset=offset, channel_multiplier=cm)
    f = nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf, name=nm(name))
    nisa.tensor_copy(dst=f, src=t)
    return f


class _SelConsts:
    """Constants of the partition-parallel top-k (one set per kernel)."""

    def __init__(self, J: int, topk: int):
        bf = nl.bfloat16
        self.ones = nl.ndarray((P, P), dtype=bf, buffer=nl.sbuf, name=nm("sl_ones"))
        nisa.memset(self.ones, 1.0)
        self.ones1 = nl.ndarray((1, P), dtype=bf, buffer=nl.sbuf, name=nm("sl_ones1"))
        nisa.memset(self.ones1, 1.0)
        col = _iota_f((P, P), [[1, P]], 0, 0, "sl_col")
        row = _iota_f((P, P), [[0, P]], 0, 1, "sl_row")
        self.ltri = nl.ndarray((P, P), dtype=bf, buffer=nl.sbuf, name=nm("sl_ltri"))  # [p', p] = p' < p
        nisa.tensor_tensor(self.ltri, col, row, nl.greater)
        self.utri = nl.ndarray((J, J), dtype=bf, buffer=nl.sbuf, name=nm("sl_utri"))  # [j', j] = j' < j
        nisa.tensor_tensor(self.utri, col[0:J, 0:J], row[0:J, 0:J], nl.greater)
        self.kio = _iota_f((P, topk), [[1, topk]], 0, 0, "sl_k")  # output slot k
        self.cf = _iota_f((P, J), [[1, J]], 1, J, "sl_cf")  # i + 1, i = p * J + j
        # stationary per column j: (p, j + 1), so p * J + j + 1 = i + 1 is rebuilt exactly from bf16 parts
        self.st2 = nl.ndarray((P, J, 2), dtype=bf, buffer=nl.sbuf, name=nm("sl_st2"))
        nisa.tensor_copy(dst=self.st2.ap(pattern=[[2 * J, P], [2, J]], offset=0), src=row[0:P, 0:J])
        nisa.tensor_copy(dst=self.st2.ap(pattern=[[2 * J, P], [2, J]], offset=1), src=col[0:P, 0:J])
        nisa.tensor_scalar(self.st2.ap(pattern=[[2 * J, P], [2, J]], offset=1),
                           self.st2.ap(pattern=[[2 * J, P], [2, J]], offset=1), op0=nl.add, operand0=1.0)
        self.w2 = nl.ndarray((2, 1), dtype=bf, buffer=nl.sbuf, name=nm("sl_w2"))
        nisa.memset(self.w2, 1.0)
        nisa.memset(self.w2[0:1, 0:1], float(J))


def _bsum(c, x, g, ps=None):
    """[P, 1] bf16 per-partition counts -> [P, 1] PSUM fp32, the total on every partition (exact)."""
    if ps is None:
        ps = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.psum, name=nm(g))
    nisa.nc_matmul(dst=ps, stationary=c.ones, moving=x, accumulate=False)
    return ps


def _rank(c, m, J, g):
    """m [P, J] bf16 0/1 -> PSUM [P, J] fp32: the number of set entries before each one in index order
    (i = p * J + j), and [P, 1] fp32 row counts."""
    rc = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(g + "_rc"))  # a tensor_scalar operand: fp32
    nisa.tensor_reduce(dst=rc, data=m, op=nl.add, axis=1)
    mt = nl.ndarray((J, P), dtype=nl.bfloat16, buffer=nl.psum, name=nm(g + "_mtp"))
    nisa.nc_transpose(dst=mt, data=m)
    mts = nl.ndarray((J, P), dtype=nl.bfloat16, buffer=nl.sbuf, name=nm(g + "_mt"))
    nisa.tensor_copy(dst=mts, src=mt)
    rcb = nl.ndarray((P, J), dtype=nl.bfloat16, buffer=nl.sbuf, name=nm(g + "_rcb"))
    nisa.memset(rcb, 0.0)
    nisa.tensor_scalar(rcb, rcb, op0=nl.add, operand0=rc)
    ps = nl.ndarray((P, J), dtype=nl.float32, buffer=nl.psum, name=nm(g + "_ps"))
    nisa.nc_matmul(dst=ps, stationary=mts, moving=c.utri, accumulate=False)  # within the partition
    nisa.nc_matmul(dst=ps, stationary=c.ltri, moving=rcb, accumulate=True)  # earlier partitions
    return ps, rc


def _select_row_dmaj(c, score, pos, cand, r: int, n: int, Lc: int, ratio: int, topk: int, sel_out, cand_out):
    """One decode row: exact top-k set with the Lc scores as [128, J] (i = p * J + j).

    Bisection on the threshold (counts by ones-matmul) leaves A = {s >= hi} (fewer than topk) and the
    window B = {lo <= s < hi}; B is filled in index order (the reference's stable order among ties). Each
    selected i goes to slot rank(i) by a one-hot matmul; empty slots are -1."""
    J = Lc // P
    g = f"sr{r}"
    f32, bf = nl.float32, nl.bfloat16
    sc = nl.ndarray((P, J), dtype=f32, buffer=nl.sbuf, name=nm(g + "_sc"))
    nisa.dma_copy(dst=sc, src=score.ap(pattern=[[J, P], [1, J]], offset=r * Lc))
    pp = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf, name=nm(g + "_pp"))
    nisa.dma_copy(dst=pp, src=pos.ap(pattern=[[0, P], [1, 1]], offset=r))
    lim = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf, name=nm(g + "_lim"))
    nisa.tensor_copy(dst=lim, src=pp)
    nisa.tensor_scalar(lim, lim, op0=nl.add, operand0=1.0, op1=nl.multiply, operand1=1.0 / ratio)
    ok = nl.ndarray((P, J), dtype=f32, buffer=nl.sbuf, name=nm(g + "_ok"))
    nisa.tensor_scalar(ok, c.cf, op0=nl.less_equal, operand0=lim)
    if cand_out is not None:
        cm = nl.ndarray((P, J), dtype=nl.int32, buffer=nl.sbuf, name=nm(g + "_cm"))
        nisa.tensor_copy(dst=cm, src=ok)
        nisa.dma_copy(dst=cand_out.ap(pattern=[[J, P], [1, J]], offset=r * Lc), src=cm)
    if cand is not None:
        cn = nl.ndarray((P, J), dtype=nl.int32, buffer=nl.sbuf, name=nm(g + "_cn"))
        nisa.dma_copy(dst=cn, src=cand.ap(pattern=[[J, P], [1, J]], offset=r * Lc))
        cnf = nl.ndarray((P, J), dtype=f32, buffer=nl.sbuf, name=nm(g + "_cnf"))
        nisa.tensor_copy(dst=cnf, src=cn)
        nisa.tensor_scalar(cnf, cnf, op0=nl.not_equal, operand0=0.0)
        nisa.tensor_tensor(ok, ok, cnf, nl.multiply)
    # bounds: R > max |s| over valid positions, on every partition
    a = nl.ndarray((P, J), dtype=f32, buffer=nl.sbuf, name=nm(g + "_a"))
    nisa.tensor_tensor(a, sc, ok, nl.multiply)
    nisa.activation(a, op=nl.abs, data=a)
    mp = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf, name=nm(g + "_mp"))
    nisa.tensor_reduce(dst=mp, data=a, op=nl.maximum, axis=1)
    mtp = nl.ndarray((1, P), dtype=f32, buffer=nl.psum, name=nm(g + "_mtp"))
    nisa.nc_transpose(dst=mtp, data=mp)
    m1 = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf, name=nm(g + "_m1"))
    nisa.tensor_reduce(dst=m1, data=mtp, op=nl.maximum, axis=1)
    m1b = nl.ndarray((1, 1), dtype=bf, buffer=nl.sbuf, name=nm(g + "_m1b"))
    nisa.tensor_scalar(m1b, m1, op0=nl.multiply, operand0=1.02, op1=nl.add, operand1=1e-30)  # > max after bf16
    rps = nl.ndarray((P, 1), dtype=f32, buffer=nl.psum, name=nm(g + "_rps"))
    nisa.nc_matmul(dst=rps, stationary=c.ones1, moving=m1b, accumulate=False)
    hi = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf, name=nm(g + "_hi"))
    nisa.tensor_copy(dst=hi, src=rps)
    lo = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf, name=nm(g + "_lo"))
    nisa.tensor_scalar(lo, hi, op0=nl.multiply, operand0=-1.0)
    # masked scores: invalid -> NEG (below lo)
    neg = nl.ndarray((P, J), dtype=f32, buffer=nl.sbuf, name=nm(g + "_neg"))
    nisa.tensor_scalar(neg, ok, op0=nl.subtract, operand0=1.0, op1=nl.multiply, operand1=-NEG)
    nisa.tensor_tensor(sc, sc, ok, nl.multiply)
    nisa.tensor_tensor(sc, sc, neg, nl.add)
    # invariant: count(s >= lo) >= topk or lo <= every valid s; count(s >= hi) < topk
    mid = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf, name=nm(g + "_mid"))
    ge = nl.ndarray((P, J), dtype=bf, buffer=nl.sbuf, name=nm(g + "_ge"))
    cnt = nl.ndarray((P, 1), dtype=bf, buffer=nl.sbuf, name=nm(g + "_cnt"))
    cc = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf, name=nm(g + "_cc"))
    nc = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf, name=nm(g + "_nc"))
    t = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf, name=nm(g + "_t"))
    tps = nl.ndarray((P, 1), dtype=f32, buffer=nl.psum, name=nm(g + "_tps"))
    for it in range(SEL_STEPS):
        nisa.tensor_scalar(mid, lo, op0=nl.add, operand0=hi, op1=nl.multiply, operand1=0.5)
        nisa.tensor_scalar_reduce(dst=ge, data=sc, op0=nl.greater_equal, operand0=mid, reduce_op=nl.add,
                                  reduce_res=cnt)
        tot = _bsum(c, cnt, "", tps)
        nisa.tensor_scalar(cc, tot, op0=nl.greater_equal, operand0=float(topk))  # 1: mid keeps >= topk
        nisa.tensor_scalar(nc, cc, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0)
        # lo = cc ? mid : lo ; hi = cc ? hi : mid  (one term is exactly 0: no rounding)
        nisa.tensor_tensor(t, lo, nc, nl.multiply)
        nisa.scalar_tensor_tensor(dst=lo, data=mid, op0=nl.multiply, operand0=cc, op1=nl.add, operand1=t)
        nisa.tensor_tensor(t, hi, cc, nl.multiply)
        nisa.scalar_tensor_tensor(dst=hi, data=mid, op0=nl.multiply, operand0=nc, op1=nl.add, operand1=t)
    am = nl.ndarray((P, J), dtype=bf, buffer=nl.sbuf, name=nm(g + "_am"))
    ca = nl.ndarray((P, 1), dtype=bf, buffer=nl.sbuf, name=nm(g + "_ca"))
    nisa.tensor_scalar_reduce(dst=am, data=sc, op0=nl.greater_equal, operand0=hi, reduce_op=nl.add, reduce_res=ca)
    need = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf, name=nm(g + "_need"))
    nisa.tensor_scalar(need, _bsum(c, ca, g + "_ta"), op0=nl.multiply, operand0=-1.0, op1=nl.add,
                       operand1=float(topk))
    bm = nl.ndarray((P, J), dtype=bf, buffer=nl.sbuf, name=nm(g + "_bm"))
    nisa.tensor_scalar(bm, sc, op0=nl.greater_equal, operand0=lo)
    nisa.tensor_tensor(bm, bm, am, nl.subtract)
    rb, _ = _rank(c, bm, J, g + "_rb")
    sm = nl.ndarray((P, J), dtype=bf, buffer=nl.sbuf, name=nm(g + "_sm"))
    nisa.tensor_scalar(sm, rb, op0=nl.less, operand0=need)
    nisa.tensor_tensor(sm, sm, bm, nl.multiply)
    nisa.tensor_tensor(sm, sm, am, nl.add)
    rs, _ = _rank(c, sm, J, g + "_rs")
    # slot of each selected i: rank; others -1 (matches no slot)
    ps_ = nl.ndarray((P, J), dtype=f32, buffer=nl.sbuf, name=nm(g + "_pos"))
    nisa.tensor_scalar(ps_, rs, op0=nl.add, operand0=1.0)
    nisa.tensor_tensor(ps_, ps_, sm, nl.multiply)
    nisa.tensor_scalar(ps_, ps_, op0=nl.subtract, operand0=1.0)
    res = nl.ndarray((2, topk), dtype=f32, buffer=nl.psum, name=nm(g + "_res"))
    for j in range(J):
        oh = nl.ndarray((P, topk), dtype=bf, buffer=nl.sbuf, name=nm(f"{g}_oh{j}"))
        nisa.tensor_scalar(oh, c.kio, op0=nl.equal, operand0=ps_[0:P, j:j + 1])
        nisa.nc_matmul(dst=res, stationary=c.st2[0:P, j, 0:2], moving=oh, accumulate=j > 0)
    rsb = nl.ndarray((2, topk), dtype=bf, buffer=nl.sbuf, name=nm(g + "_rsb"))
    nisa.tensor_copy(dst=rsb, src=res)  # p <= 127 and j + 1 <= J: exact in bf16
    ip = nl.ndarray((1, topk), dtype=f32, buffer=nl.psum, name=nm(g + "_ip"))
    nisa.nc_matmul(dst=ip, stationary=c.w2, moving=rsb, accumulate=False)  # p * J + j + 1, or 0
    io = nl.ndarray((1, topk), dtype=nl.int32, buffer=nl.sbuf, name=nm(g + "_io"))
    nisa.tensor_scalar(io, ip, op0=nl.subtract, operand0=1.0)
    nisa.dma_copy(dst=sel_out[r:r + 1, 0:topk], src=io)


SEL_BATCH = 32  # decode rows up to this many (and more than SEL_ROWS): the batched partition-parallel top-k
SEL_GROUP = 4  # rows per slot matmul: (row, slot // 32, hi / lo) = 4 * 16 * 2 stationary columns
SEL_JC = 8  # contraction columns per one-hot chunk (SBUF: 2 x [128, JC, n * 32] bf16)


def _v3(t, n, J):
    """[P, n * J] tile as (p, row, j)."""
    return t.ap(pattern=[[n * J, P], [J, n], [1, J]], offset=0)


def _bn(t, n, J):
    """[P, n] per-row values broadcast over j."""
    return t.ap(pattern=[[n, P], [1, n], [0, J]], offset=0)


def _select_rows_dmaj(score, pos, cand, n: int, Lc: int, ratio: int, topk: int, sel_out, cand_out):
    """Rows 0 .. n of the exact top-k set at once: each row's Lc scores as [128, J] (i = p * J + j), rows side
    by side on the free axis. Per-row threshold bisection (counts by ones-matmul), boundary ties in index
    order (row-reset scans + earlier-partition matmul), then slot k = 32 a + b of each pick by a two-level
    one-hot matmul (a from the stationary, b from the moving) carrying (p, j + 1); empty slots are -1."""
    J = Lc // P
    NA, NBS = topk // 32, 32
    f32, bf, i32 = nl.float32, nl.bfloat16, nl.int32
    g = "sb"

    def t(shape, dt, name):
        return nl.ndarray(shape, dtype=dt, buffer=nl.sbuf, name=nm(f"{g}_{name}"))

    # constants
    col = _iota_f((P, P), [[1, P]], 0, 0, f"{g}_col")
    row = _iota_f((P, P), [[0, P]], 0, 1, f"{g}_row")
    ones = t((P, P), bf, "ones")
    nisa.memset(ones, 1.0)
    ltri = t((P, P), bf, "ltri")  # [p', p] = p' < p
    nisa.tensor_tensor(ltri, col, row, nl.greater)
    eye = t((n, n), bf, "eye")
    nisa.tensor_tensor(eye, col[0:n, 0:n], row[0:n, 0:n], nl.equal)
    cf = _iota_f((P, J), [[1, J]], 1, J, f"{g}_cf")  # i + 1
    keep = t((P, n * J), f32, "keep")  # scan carry: 0 at each row's first column
    nisa.memset(keep, 1.0)
    for r in range(n):
        nisa.memset(keep[0:P, r * J:r * J + 1], 0.0)
    jc1 = _iota_f((P, J), [[1, J]], 1, 0, f"{g}_jc1")  # j + 1
    aio = _iota_f((P, NA), [[1, NA]], 0, 0, f"{g}_aio")
    bio = _iota_f((P, NBS), [[1, NBS]], 0, 0, f"{g}_bio")
    # combine (row, a, hi / lo) partitions into (row, a): J * hi + lo
    d2 = t((P, P // 2), f32, "d2")
    nisa.tensor_tensor(d2, row[0:P, 0:P // 2], col[0:P, 0:P // 2], nl.subtract)
    nisa.tensor_tensor(d2, d2, col[0:P, 0:P // 2], nl.subtract)  # q - 2c
    cmb = t((P, P // 2), bf, "cmb")
    c1 = t((P, P // 2), f32, "c1")
    nisa.tensor_scalar(c1, d2, op0=nl.equal, operand0=0.0, op1=nl.multiply, operand1=float(J))
    nisa.tensor_scalar(d2, d2, op0=nl.equal, operand0=1.0)
    nisa.tensor_tensor(cmb, c1, d2, nl.add)
    # scores, validity
    sc = t((P, n * J), f32, "sc")
    nisa.dma_copy(dst=sc, src=score.ap(pattern=[[J, P], [Lc, n], [1, J]], offset=0))  # dma-lint: allowed (J * 4 B rows)
    pp = t((P, n), i32, "pp")
    nisa.dma_copy(dst=pp, src=pos.ap(pattern=[[0, P], [1, n]], offset=0))
    lim = t((P, n), f32, "lim")
    nisa.tensor_copy(dst=lim, src=pp)
    nisa.tensor_scalar(lim, lim, op0=nl.add, operand0=1.0, op1=nl.multiply, operand1=1.0 / ratio)
    ok = t((P, n * J), f32, "ok")
    nisa.tensor_tensor(_v3(ok, n, J), cf.ap(pattern=[[J, P], [0, n], [1, J]], offset=0), _bn(lim, n, J),
                       nl.less_equal)
    if cand_out is not None:
        cm = t((P, n * J), i32, "cm")
        nisa.tensor_copy(dst=cm, src=ok)
        nisa.dma_copy(dst=cand_out.ap(pattern=[[J, P], [Lc, n], [1, J]], offset=0), src=cm)  # dma-lint: allowed
    if cand is not None:
        cn = t((P, n * J), i32, "cn")
        nisa.dma_copy(dst=cn, src=cand.ap(pattern=[[J, P], [Lc, n], [1, J]], offset=0))  # dma-lint: allowed
        cnf = t((P, n * J), f32, "cnf")
        nisa.tensor_copy(dst=cnf, src=cn)
        nisa.tensor_scalar(cnf, cnf, op0=nl.not_equal, operand0=0.0)
        nisa.tensor_tensor(ok, ok, cnf, nl.multiply)
    # bounds R_i > max |s| over row i's valid positions, on every partition
    a = t((P, n * J), f32, "a")
    nisa.tensor_tensor(a, sc, ok, nl.multiply)
    nisa.activation(a, op=nl.abs, data=a)
    mp = t((P, n), f32, "mp")
    nisa.tensor_reduce(dst=mp, data=_v3(a, n, J), op=nl.maximum, axis=2)
    mtp = nl.ndarray((n, P), dtype=f32, buffer=nl.psum, name=nm(f"{g}_mtp"))
    nisa.nc_transpose(dst=mtp, data=mp)
    m1 = t((n, 1), f32, "m1")
    nisa.tensor_reduce(dst=m1, data=mtp, op=nl.maximum, axis=1)
    nisa.tensor_scalar(m1, m1, op0=nl.multiply, operand0=1.02, op1=nl.add, operand1=1e-30)  # > max after bf16
    dg = t((n, n), bf, "dg")
    nisa.tensor_scalar(dg, eye, op0=nl.multiply, operand0=m1)
    ones_n = t((n, P), bf, "ones_n")
    nisa.memset(ones_n, 1.0)
    rps = nl.ndarray((P, n), dtype=f32, buffer=nl.psum, name=nm(f"{g}_rps"))
    nisa.nc_matmul(dst=rps, stationary=ones_n, moving=dg, accumulate=False)  # R_i on every partition
    hi = t((P, n), f32, "hi")
    nisa.tensor_copy(dst=hi, src=rps)
    lo = t((P, n), f32, "lo")
    nisa.tensor_scalar(lo, hi, op0=nl.multiply, operand0=-1.0)
    neg = t((P, n * J), f32, "neg")
    nisa.tensor_scalar(neg, ok, op0=nl.subtract, operand0=1.0, op1=nl.multiply, operand1=-NEG)
    nisa.tensor_tensor(sc, sc, ok, nl.multiply)
    nisa.tensor_tensor(sc, sc, neg, nl.add)
    # bisection, all rows at once
    mid, cc, nc, u, v = (t((P, n), f32, k) for k in ("mid", "cc", "nc", "u", "v"))
    ge = t((P, n * J), bf, "ge")
    cnt = t((P, n), bf, "cnt")
    tps = nl.ndarray((P, n), dtype=f32, buffer=nl.psum, name=nm(f"{g}_tps"))
    for it in range(SEL_STEPS):
        nisa.tensor_tensor(mid, lo, hi, nl.add)
        nisa.tensor_scalar(mid, mid, op0=nl.multiply, operand0=0.5)
        nisa.tensor_tensor(_v3(ge, n, J), _v3(sc, n, J), _bn(mid, n, J), nl.greater_equal)
        nisa.tensor_reduce(dst=cnt, data=_v3(ge, n, J), op=nl.add, axis=2)
        nisa.nc_matmul(dst=tps, stationary=ones, moving=cnt, accumulate=False)
        nisa.tensor_scalar(cc, tps, op0=nl.greater_equal, operand0=float(topk))
        nisa.tensor_scalar(nc, cc, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0)
        nisa.tensor_tensor(u, mid, cc, nl.multiply)  # lo = cc ? mid : lo (one term exactly 0)
        nisa.tensor_tensor(v, lo, nc, nl.multiply)
        nisa.tensor_tensor(lo, u, v, nl.add)
        nisa.tensor_tensor(u, hi, cc, nl.multiply)  # hi = cc ? hi : mid
        nisa.tensor_tensor(v, mid, nc, nl.multiply)
        nisa.tensor_tensor(hi, u, v, nl.add)
    am = t((P, n * J), f32, "am")
    nisa.tensor_tensor(_v3(am, n, J), _v3(sc, n, J), _bn(hi, n, J), nl.greater_equal)
    bm = t((P, n * J), f32, "bm")
    nisa.tensor_tensor(_v3(bm, n, J), _v3(sc, n, J), _bn(lo, n, J), nl.greater_equal)
    nisa.tensor_tensor(bm, bm, am, nl.subtract)

    def count(m, name):
        """[P, n] per-row totals of m on every partition (PSUM)."""
        cb = t((P, n), bf, name + "_c")
        nisa.tensor_reduce(dst=cb, data=_v3(m, n, J), op=nl.add, axis=2)
        ps = nl.ndarray((P, n), dtype=f32, buffer=nl.psum, name=nm(f"{g}_{name}_t"))
        nisa.nc_matmul(dst=ps, stationary=ones, moving=cb, accumulate=False)
        return cb, ps

    def rank(m, name):
        """Exclusive index-order rank of each set entry within its row: [P, n * J] fp32."""
        cb, _ = count(m, name)
        off = nl.ndarray((P, n), dtype=f32, buffer=nl.psum, name=nm(f"{g}_{name}_o"))
        nisa.nc_matmul(dst=off, stationary=ltri, moving=cb, accumulate=False)  # earlier partitions
        offs = t((P, n), f32, name + "_os")
        nisa.tensor_copy(dst=offs, src=off)
        rk = t((P, n * J), f32, name + "_rk")
        nisa.tensor_tensor_scan(dst=rk, data0=keep, data1=m, initial=0.0, op0=nl.multiply, op1=nl.add)
        nisa.tensor_tensor(rk, rk, m, nl.subtract)
        nisa.tensor_tensor(_v3(rk, n, J), _v3(rk, n, J), _bn(offs, n, J), nl.add)
        return rk

    _, ta = count(am, "ca")
    need = t((P, n), f32, "need")
    nisa.tensor_scalar(need, ta, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=float(topk))
    rb = rank(bm, "rb")
    sm = t((P, n * J), f32, "sm")
    nisa.tensor_tensor(_v3(sm, n, J), _v3(rb, n, J), _bn(need, n, J), nl.less)
    nisa.tensor_tensor(sm, sm, bm, nl.multiply)
    nisa.tensor_tensor(sm, sm, am, nl.add)
    rs = rank(sm, "rs")
    # slot of each pick (-1 otherwise), split as a = slot // 32 (-1 for none) and b = slot % 32
    nisa.tensor_scalar(rs, rs, op0=nl.add, operand0=1.0)
    nisa.tensor_tensor(rs, rs, sm, nl.multiply)
    nisa.tensor_scalar(rs, rs, op0=nl.subtract, operand0=1.0)
    ri = t((P, n * J), i32, "ri")
    nisa.tensor_copy(dst=ri, src=rs)
    bi = t((P, n * J), i32, "bi")
    nisa.tensor_scalar(bi, ri, op0=nl.bitwise_and, operand0=NBS - 1)
    nisa.tensor_scalar(ri, ri, op0=nl.bitwise_and, operand0=-NBS)
    af = t((P, n * J), f32, "af")
    nisa.tensor_copy(dst=af, src=ri)
    nisa.tensor_scalar(af, af, op0=nl.multiply, operand0=1.0 / NBS)
    bf_ = t((P, n * J), f32, "bf")
    nisa.tensor_copy(dst=bf_, src=bi)
    groups = [(g0, min(SEL_GROUP, n - g0)) for g0 in range(0, n, SEL_GROUP)]
    acc = [nl.ndarray((gs * NA * 2, gs * NBS), dtype=f32, buffer=nl.psum, name=nm(f"{g}_acc{g0}"))
           for g0, gs in groups]
    W = NA * 2
    for j0 in range(0, J, SEL_JC):
        jn = min(SEL_JC, J - j0)
        # stationary (p, j, (row, a, hi / lo)) and moving (p, j, (row, b)) for this chunk of j
        ea = t((P, jn * n * NA), bf, f"ea{j0}")
        ea4 = ea.ap(pattern=[[jn * n * NA, P], [n * NA, jn], [NA, n], [1, NA]], offset=0)
        nisa.tensor_tensor(ea4, af.ap(pattern=[[n * J, P], [1, jn], [J, n], [0, NA]], offset=j0),
                           aio.ap(pattern=[[NA, P], [0, jn], [0, n], [1, NA]], offset=0), nl.equal)
        st = t((P, jn * n * W), bf, f"st{j0}")
        sth = st.ap(pattern=[[jn * n * W, P], [n * W, jn], [W, n], [2, NA]], offset=0)
        stl = st.ap(pattern=[[jn * n * W, P], [n * W, jn], [W, n], [2, NA]], offset=1)
        nisa.tensor_scalar(sth, ea4, op0=nl.multiply, operand0=row[0:P, 0:1])
        nisa.tensor_tensor(stl, ea4, jc1.ap(pattern=[[J, P], [1, jn], [0, n], [0, NA]], offset=j0), nl.multiply)
        mv = t((P, jn * n * NBS), bf, f"mv{j0}")
        nisa.tensor_tensor(mv.ap(pattern=[[jn * n * NBS, P], [n * NBS, jn], [NBS, n], [1, NBS]], offset=0),
                           bf_.ap(pattern=[[n * J, P], [1, jn], [J, n], [0, NBS]], offset=j0),
                           bio.ap(pattern=[[NBS, P], [0, jn], [0, n], [1, NBS]], offset=0), nl.equal)
        for jj in range(jn):
            for (g0, gs), pa in zip(groups, acc):
                nisa.nc_matmul(dst=pa, stationary=st[0:P, (jj * n + g0) * W:(jj * n + g0 + gs) * W],
                               moving=mv[0:P, (jj * n + g0) * NBS:(jj * n + g0 + gs) * NBS],
                               accumulate=j0 + jj > 0)
    for (g0, gs), pa in zip(groups, acc):
        hs = t((gs * W, gs * NBS), bf, f"hs{g0}")
        nisa.tensor_copy(dst=hs, src=pa)  # p <= 127 and j + 1 <= J: exact in bf16
        cps = nl.ndarray((gs * NA, gs * NBS), dtype=f32, buffer=nl.psum, name=nm(f"{g}_cps{g0}"))
        nisa.nc_matmul(dst=cps, stationary=cmb[0:gs * W, 0:gs * NA], moving=hs, accumulate=False)
        io = t((gs * NA, gs * NBS), i32, f"io{g0}")
        nisa.tensor_scalar(io, cps, op0=nl.subtract, operand0=1.0)  # p * J + j + 1 - 1, or -1
        for il in range(gs):  # row g0 + il: its (a, b) block on the diagonal
            nisa.dma_copy(dst=sel_out.ap(pattern=[[NBS, NA], [1, NBS]], offset=(g0 + il) * topk),
                          src=io[il * NA:(il + 1) * NA, il * NBS:(il + 1) * NBS])


@nki.jit
def ds_index_select_decode(score, pos, cand=None, ratio: int = 2, topk: int = 512, cand_source: bool = False,
                           mask_out: bool = False):
    """score [n, Lc] fp32 (all heads), pos [n] int32, cand [n, Lc] int32 (layers after the candidate
    source) -> idx [n, topk] int32: the top-k positions j < L (and cand != 0) in descending score order,
    -1 where fewer than topk are valid (the reference sorts them ascending: same set).
    mask_out (a prefill chunk): return the selection as a mask [n, Lc] int32 instead (1 = selected: the
    positions the top-k rounds replaced, among the valid ones).
    cand_source: also return the candidate mask [n, Lc]; at 8,192 context every block is kept, so the
    mask is j < L. Rows go in 128-row tiles."""
    n, Lc = score.shape
    assert topk % 8 == 0
    sh = (n, Lc) if mask_out else (n, topk)
    sel_out = nl.ndarray(sh, dtype=nl.int32, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    cand_out = nl.ndarray((n, Lc), dtype=nl.int32, buffer=nl.shared_hbm) if cand_source else None  # hbm-lint: allowed (NEFF entry argument)
    if SEL_ROWS < n <= SEL_BATCH and not mask_out and Lc % P == 0 and Lc // P <= P and topk == 512:
        _select_rows_dmaj(score, pos, cand, n, Lc, ratio, topk, sel_out, cand_out)
        return (sel_out, cand_out) if cand_source else sel_out
    if n <= SEL_ROWS and not mask_out and Lc % P == 0 and Lc // P <= P and topk <= NB:
        c = _SelConsts(Lc // P, topk)
        for r in range(n):
            _select_row_dmaj(c, score, pos, cand, r, n, Lc, ratio, topk, sel_out, cand_out)
        return (sel_out, cand_out) if cand_source else sel_out
    for r0 in range(0, n, P):
        tt = min(P, n - r0)
        g = f"t{r0}"
        sc = nl.ndarray((tt, Lc), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_sc"))
        nisa.dma_copy(dst=sc, src=score[r0:r0 + tt, 0:Lc])
        pp = nl.ndarray((tt, 1), dtype=nl.int32, buffer=nl.sbuf, name=nm(f"{g}_pp"))
        nisa.dma_copy(dst=pp, src=pos.reshape((n, 1))[r0:r0 + tt, 0:1])
        lim = nl.ndarray((tt, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_lim"))
        nisa.tensor_copy(dst=lim, src=pp)
        nisa.tensor_scalar(lim, lim, op0=nl.add, operand0=1.0, op1=nl.multiply, operand1=1.0 / ratio)
        ci = nl.ndarray((tt, Lc), dtype=nl.int32, buffer=nl.sbuf, name=nm(f"{g}_ci"))
        nisa.iota(ci, [[1, Lc]], offset=1, channel_multiplier=0)  # j + 1
        cf = nl.ndarray((tt, Lc), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_cf"))
        nisa.tensor_copy(dst=cf, src=ci)
        ok = nl.ndarray((tt, Lc), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_ok"))
        nisa.tensor_scalar(ok, cf, op0=nl.less_equal, operand0=lim)
        if cand_source:
            cm = nl.ndarray((tt, Lc), dtype=nl.int32, buffer=nl.sbuf, name=nm(f"{g}_cm"))
            nisa.tensor_copy(dst=cm, src=ok)
            nisa.dma_copy(dst=cand_out[r0:r0 + tt, 0:Lc], src=cm)
        if cand is not None:
            cn = nl.ndarray((tt, Lc), dtype=nl.int32, buffer=nl.sbuf, name=nm(f"{g}_cn"))
            nisa.dma_copy(dst=cn, src=cand[r0:r0 + tt, 0:Lc])
            cnf = nl.ndarray((tt, Lc), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_cnf"))
            nisa.tensor_copy(dst=cnf, src=cn)
            nisa.tensor_scalar(cnf, cnf, op0=nl.not_equal, operand0=0.0)
            nisa.tensor_tensor(ok, ok, cnf, nl.multiply)
        # masked = ok ? score : NEG   (score + (ok - 1) * 3e38 overflows; select instead)
        neg = nl.ndarray((tt, Lc), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_neg"))
        nisa.tensor_scalar(neg, ok, op0=nl.subtract, operand0=1.0, op1=nl.multiply, operand1=-NEG)
        nisa.tensor_tensor(sc, sc, ok, nl.multiply)
        nisa.tensor_tensor(sc, sc, neg, nl.add)
        vals = nl.ndarray((tt, topk), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_vals"))
        ids = nl.ndarray((tt, topk), dtype=nl.uint32, buffer=nl.sbuf, name=nm(f"{g}_ids"))
        for k0 in range(0, topk, 8):
            nisa.max8(dst=vals[0:tt, k0:k0 + 8], src=sc)
            nisa.nc_match_replace8(dst=sc, data=sc, vals=vals[0:tt, k0:k0 + 8], imm=NEG, dst_idx=ids[0:tt, k0:k0 + 8])
        if mask_out:  # selected = valid and replaced by a top-k round
            m = nl.ndarray((tt, Lc), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_m"))
            nisa.tensor_scalar(m, sc, op0=nl.less_equal, operand0=NEG * 0.5)
            nisa.tensor_tensor(m, m, ok, nl.multiply)
            mi = nl.ndarray((tt, Lc), dtype=nl.int32, buffer=nl.sbuf, name=nm(f"{g}_mi"))
            nisa.tensor_copy(dst=mi, src=m)
            nisa.dma_copy(dst=sel_out[r0:r0 + tt, 0:Lc], src=mi)
            continue
        # positions whose value is the mask sentinel are not valid: -1
        vf = nl.ndarray((tt, topk), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_vf"))
        nisa.tensor_scalar(vf, vals, op0=nl.greater, operand0=NEG * 0.5)            # 1 valid, 0 not
        idf = nl.ndarray((tt, topk), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_idf"))
        nisa.tensor_copy(dst=idf, src=ids)
        nisa.tensor_scalar(idf, idf, op0=nl.add, operand0=1.0)
        nisa.tensor_tensor(idf, idf, vf, nl.multiply)
        nisa.tensor_scalar(idf, idf, op0=nl.subtract, operand0=1.0)                 # valid: id, else -1
        io = nl.ndarray((tt, topk), dtype=nl.int32, buffer=nl.sbuf, name=nm(f"{g}_io"))
        nisa.tensor_copy(dst=io, src=idf)
        nisa.dma_copy(dst=sel_out[r0:r0 + tt, 0:topk], src=io)
    return (sel_out, cand_out) if cand_source else sel_out
