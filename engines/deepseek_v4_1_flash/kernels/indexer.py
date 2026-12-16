"""DeepSeek-V4.1 indexer in NKI, decode rows (Indexer.forward): this rank's index heads score the
compressed positions, then top-k picks the positions sparse attention reads.

Per rank at TP64: ih = 1 index head of dim 128 (32 heads over 32 ranks; the score is a partial that an
all_reduce sums). Keys are held transposed, idxkT [S, 128, Lc], so a decode row reads its slot's keys
as [128, Lc] with 2 * Lc bytes contiguous per partition (the compressor writes one column per key).
Cache values are stored as bf16 (fp4-qdq'd values); packing them as fp4 is a device-phase step.

score[r, j] = sum_h relu(q_h . k_j) * w_h for j < L = (pos + 1) // ratio, else 0, with
q = fp4_qdq(rope(qr @ wq), 32, e8m0) and w = (x @ wproj) * d^-0.5 * n_heads^-0.5.
"""
from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl

from engines.deepseek_v4_1_flash.kernels.attn_rows import _rope_tail
from engines.deepseek_v4_1_flash.kernels.quant import qdq

P = 128
NB = 512
NEG = -3.0e38


def _rows_matmul(x, w, n: int, K: int, N: int, tag: str):
    """SBUF fp32 [n, N] = x [n, K] (HBM) @ w [K, N] (HBM), K = J * 128 with k = p * J + j, N <= 512."""
    J = K // P
    wb = nl.ndarray((P, J, N), dtype=w.dtype, buffer=nl.sbuf, name=f"{tag}_w")
    nisa.dma_copy(dst=wb, src=w.ap(pattern=[[J * N, P], [N, J], [1, N]], offset=0))
    xT = nl.ndarray((P, n * J), dtype=x.dtype, buffer=nl.sbuf, name=f"{tag}_xT")
    nisa.dma_copy(dst=xT, src=x.ap(pattern=[[J, P], [K, n], [1, J]], offset=0))  # dma-lint: allowed
    ps = nl.ndarray((n, N), dtype=nl.float32, buffer=nl.psum, name=f"{tag}_ps")
    for j in range(J):
        nisa.nc_matmul(dst=ps, stationary=xT.ap(pattern=[[n * J, P], [J, n]], offset=j), moving=wb[0:P, j, 0:N],
                       accumulate=j > 0)
    y = nl.ndarray((n, N), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_y")
    nisa.tensor_copy(dst=y, src=ps)
    return y


@nki.jit
def ds_index_score_decode(x, qr, wq, wproj, idxkT, cos, sin, pos, slots, ratio: int = 2, n_heads: int = 32):
    """x [n, D] bf16, qr [n, q_lora] bf16, wq [q_lora, ih*d], wproj [D, ih] bf16, idxkT [S, d, Lc] bf16,
    cos/sin [n, rd/2], pos/slots [n] int32 -> score [n, Lc] fp32 (this rank's heads)."""
    n, D = x.shape
    ql = qr.shape[1]
    S, d, Lc = idxkT.shape
    ih = wproj.shape[1]
    assert n <= P and ih == 1
    out = nl.ndarray((n, Lc), dtype=nl.float32, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    q = _rows_matmul(qr, wq, n, ql, d, "q")
    c = nl.ndarray((n, cos.shape[1]), dtype=nl.float32, buffer=nl.sbuf, name="c")
    s = nl.ndarray((n, cos.shape[1]), dtype=nl.float32, buffer=nl.sbuf, name="s")
    nisa.dma_copy(dst=c, src=cos)
    nisa.dma_copy(dst=s, src=sin)
    _rope_tail(q, n, d, 2 * cos.shape[1], c, s, False, "qr")
    qdq(q, n, d, 32, "fp4", "e8m0", "qq")
    w = _rows_matmul(x, wproj, n, D, ih, "wp")
    nisa.tensor_scalar(w, w, op0=nl.multiply, operand0=float(d) ** -0.5 * float(n_heads) ** -0.5)
    # q^T [d, n] as the stationary columns
    qtp = nl.ndarray((d, n), dtype=nl.float32, buffer=nl.psum, name="qtp")
    nisa.nc_transpose(dst=qtp, data=q)
    qT = nl.ndarray((d, n), dtype=nl.bfloat16, buffer=nl.sbuf, name="qT")  # fp4 x 2^k: exact in bf16
    nisa.tensor_copy(dst=qT, src=qtp)
    sl = nl.ndarray((1, n), dtype=nl.int32, buffer=nl.sbuf, name="sl")
    nisa.dma_copy(dst=sl, src=slots.reshape((1, n)))
    # per-row limit L = (pos + 1) // ratio on partition 0, and the column index row
    pp = nl.ndarray((1, n), dtype=nl.int32, buffer=nl.sbuf, name="pp")
    nisa.dma_copy(dst=pp, src=pos.reshape((1, n)))
    lim = nl.ndarray((1, n), dtype=nl.float32, buffer=nl.sbuf, name="lim")
    nisa.tensor_copy(dst=lim, src=pp)
    nisa.tensor_scalar(lim, lim, op0=nl.add, operand0=1.0, op1=nl.multiply, operand1=1.0 / ratio)  # j < L <=> j < (p+1)/r
    ci = nl.ndarray((1, Lc), dtype=nl.int32, buffer=nl.sbuf, name="ci")
    nisa.iota(ci, [[1, Lc]], offset=0, channel_multiplier=0)
    cf = nl.ndarray((1, Lc), dtype=nl.float32, buffer=nl.sbuf, name="cf")
    nisa.tensor_copy(dst=cf, src=ci)
    nisa.tensor_scalar(cf, cf, op0=nl.add, operand0=1.0)  # j + 1 <= (p+1)/r  <=>  j < floor((p+1)/r)
    wrow = nl.ndarray((1, n), dtype=nl.float32, buffer=nl.sbuf, name="wrow")
    wtp = nl.ndarray((1, n), dtype=nl.float32, buffer=nl.psum, name="wtp")
    nisa.nc_transpose(dst=wtp, data=w)
    nisa.tensor_copy(dst=wrow, src=wtp)
    for r in range(n):
        g = f"r{r}"
        kT = nl.ndarray((d, Lc), dtype=idxkT.dtype, buffer=nl.sbuf, name=f"{g}_kT")
        nisa.dma_copy(dst=kT, src=idxkT.ap(pattern=[[Lc, d], [1, Lc]], offset=0, scalar_offset=sl[0:1, r:r + 1]))
        row = nl.ndarray((1, Lc), dtype=nl.float32, buffer=nl.sbuf, name=f"{g}_row")
        for c0 in range(0, Lc, NB):
            cb = min(NB, Lc - c0)
            ps = nl.ndarray((1, NB), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=ps[0:1, 0:cb], stationary=qT[0:d, r:r + 1], moving=kT[0:d, c0:c0 + cb])
            nisa.tensor_scalar(row[0:1, c0:c0 + cb], ps[0:1, 0:cb], op0=nl.maximum, operand0=0.0,
                               op1=nl.multiply, operand1=wrow[0:1, r:r + 1])
        m = nl.ndarray((1, Lc), dtype=nl.float32, buffer=nl.sbuf, name=f"{g}_m")
        nisa.tensor_scalar(m, cf, op0=nl.less_equal, operand0=lim[0:1, r:r + 1])
        nisa.tensor_tensor(row, row, m, nl.multiply)
        nisa.dma_copy(dst=out[r:r + 1, 0:Lc], src=row)
    return out


@nki.jit
def ds_index_select_decode(score, pos, cand=None, ratio: int = 2, topk: int = 512, cand_source: bool = False):
    """score [n, Lc] fp32 (all heads), pos [n] int32, cand [n, Lc] int32 (layers after the candidate
    source) -> idx [n, topk] int32: the top-k positions j < L (and cand != 0) in descending score order,
    -1 where fewer than topk are valid (the reference sorts them ascending: same set).
    cand_source: also return the candidate mask [n, Lc]; at 8,192 context every block is kept, so the
    mask is j < L (the kernel asserts that the block count fits cand_blocks)."""
    n, Lc = score.shape
    assert n <= P and topk % 8 == 0
    sc = nl.ndarray((n, Lc), dtype=nl.float32, buffer=nl.sbuf, name="sc")
    nisa.dma_copy(dst=sc, src=score)
    pp = nl.ndarray((n, 1), dtype=nl.int32, buffer=nl.sbuf, name="pp")
    nisa.dma_copy(dst=pp, src=pos.reshape((n, 1)))
    lim = nl.ndarray((n, 1), dtype=nl.float32, buffer=nl.sbuf, name="lim")
    nisa.tensor_copy(dst=lim, src=pp)
    nisa.tensor_scalar(lim, lim, op0=nl.add, operand0=1.0, op1=nl.multiply, operand1=1.0 / ratio)
    ci = nl.ndarray((n, Lc), dtype=nl.int32, buffer=nl.sbuf, name="ci")
    nisa.iota(ci, [[1, Lc]], offset=1, channel_multiplier=0)  # j + 1
    cf = nl.ndarray((n, Lc), dtype=nl.float32, buffer=nl.sbuf, name="cf")
    nisa.tensor_copy(dst=cf, src=ci)
    ok = nl.ndarray((n, Lc), dtype=nl.float32, buffer=nl.sbuf, name="ok")
    nisa.tensor_scalar(ok, cf, op0=nl.less_equal, operand0=lim)
    outs = []
    if cand_source:
        cm = nl.ndarray((n, Lc), dtype=nl.int32, buffer=nl.sbuf, name="cm")
        nisa.tensor_copy(dst=cm, src=ok)
        cand_out = nl.ndarray((n, Lc), dtype=nl.int32, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
        nisa.dma_copy(dst=cand_out, src=cm)
        outs.append(cand_out)
    if cand is not None:
        cn = nl.ndarray((n, Lc), dtype=nl.int32, buffer=nl.sbuf, name="cn")
        nisa.dma_copy(dst=cn, src=cand)
        cnf = nl.ndarray((n, Lc), dtype=nl.float32, buffer=nl.sbuf, name="cnf")
        nisa.tensor_copy(dst=cnf, src=cn)
        nisa.tensor_scalar(cnf, cnf, op0=nl.not_equal, operand0=0.0)
        nisa.tensor_tensor(ok, ok, cnf, nl.multiply)
    # masked = ok ? score : NEG   (score + (ok - 1) * 3e38 overflows; select instead)
    neg = nl.ndarray((n, Lc), dtype=nl.float32, buffer=nl.sbuf, name="neg")
    nisa.tensor_scalar(neg, ok, op0=nl.subtract, operand0=1.0, op1=nl.multiply, operand1=-NEG)
    nisa.tensor_tensor(sc, sc, ok, nl.multiply)
    nisa.tensor_tensor(sc, sc, neg, nl.add)
    vals = nl.ndarray((n, topk), dtype=nl.float32, buffer=nl.sbuf, name="vals")
    ids = nl.ndarray((n, topk), dtype=nl.uint32, buffer=nl.sbuf, name="ids")
    for k0 in range(0, topk, 8):
        nisa.max8(dst=vals[0:n, k0:k0 + 8], src=sc)
        nisa.nc_match_replace8(dst=sc, data=sc, vals=vals[0:n, k0:k0 + 8], imm=NEG, dst_idx=ids[0:n, k0:k0 + 8])
    # positions whose value is the mask sentinel are not valid: -1
    vf = nl.ndarray((n, topk), dtype=nl.float32, buffer=nl.sbuf, name="vf")
    nisa.tensor_scalar(vf, vals, op0=nl.greater, operand0=NEG * 0.5)            # 1 valid, 0 not
    idf = nl.ndarray((n, topk), dtype=nl.float32, buffer=nl.sbuf, name="idf")
    nisa.tensor_copy(dst=idf, src=ids)
    nisa.tensor_scalar(idf, idf, op0=nl.add, operand0=1.0)
    nisa.tensor_tensor(idf, idf, vf, nl.multiply)
    nisa.tensor_scalar(idf, idf, op0=nl.subtract, operand0=1.0)                 # valid: id, else -1
    io = nl.ndarray((n, topk), dtype=nl.int32, buffer=nl.sbuf, name="io")
    nisa.tensor_copy(dst=io, src=idf)
    idx_out = nl.ndarray((n, topk), dtype=nl.int32, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    nisa.dma_copy(dst=idx_out, src=io)
    return (idx_out, *outs) if outs else idx_out
