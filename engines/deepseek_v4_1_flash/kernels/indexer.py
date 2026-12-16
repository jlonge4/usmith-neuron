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
