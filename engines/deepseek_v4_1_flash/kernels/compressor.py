"""DeepSeek-V4.1 cache writes in NKI, decode rows: the window ring write and the compressor
(Compressor.forward + the index-key append of Indexer.forward).

Rows go on partitions (n <= 128, one row per slot). Every store is an indirect DMA with one offset per
row; rows at or past nvalid (padding) get offset bit 30 set (past every cache) and the DMA skips them
(oob_mode.skip), so padded rows are inert.

Compressor, row (slot s, position p), ratio r:
  kv = x @ c_wkv, (r > 1) sc = x @ c_wgate; r = 1: lat = kv;
  r > 1: pool state [s, p % r] <- (kv, sc); lat = sum_i kv_i * softmax_i(sc_i) over the r entries
  (per column). The group completes when (p + 1) % r == 0; the latent is written at j = p // r either
  way: for an incomplete group that is the entry after the last valid one ((p + 1) // r), which no
  reader uses and the completing step overwrites, so the kernel needs no per-row branch.
  lat = rms(lat) * c_norm; rope at position p + 1 - r (cos_c / sin_c from the host);
  ckv[s, j] = fp4_qdq(rope(lat), 16, e4m3); owns_k: idxkT[s, :, j] = fp4_qdq(rope(rms(lat @ i_wk) * i_knorm), 32, e8m0).
Caches are bf16 (fp4-qdq'd values); idxkT is [S, 128, Lc] (kernels/indexer.py).
"""
from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl

from engines.deepseek_v4_1_flash.kernels.attn_rows import _rope_tail
from engines.deepseek_v4_1_flash.kernels.quant import qdq

P = 128
NB = 512


def _log2(v: int) -> int:
    assert v > 0 and v & (v - 1) == 0, f"{v} is not a power of two"
    return v.bit_length() - 1


def _row_offsets(pos, slots, nvalid, n: int, per_slot: int, div: int, mod: int, tag: str, row: bool = False):
    """int32 store offsets (slot << log2 per_slot) | f(p) for rows < nvalid, | 2^30 (out of range) for padding;
    f(p) = p >> log2 div (div > 0) or p & (mod - 1). Integer shifts and ors only, so the offsets stay exact
    past 2^24 (fp32 arithmetic would round them). [n, 1] (one per partition) or, with row, [1, n]."""
    sh = (1, n) if row else (n, 1)
    pi = nl.ndarray(sh, dtype=nl.int32, buffer=nl.sbuf, name=f"{tag}_pi")
    nisa.dma_copy(dst=pi, src=pos.reshape(sh))
    if mod:
        nisa.tensor_scalar(pi, pi, op0=nl.bitwise_and, operand0=mod - 1)
    elif div > 1:
        nisa.tensor_scalar(pi, pi, op0=nl.right_shift, operand0=_log2(div))
    si = nl.ndarray(sh, dtype=nl.int32, buffer=nl.sbuf, name=f"{tag}_si")
    nisa.dma_copy(dst=si, src=slots.reshape(sh))
    nisa.tensor_scalar(si, si, op0=nl.left_shift, operand0=_log2(per_slot))
    nisa.tensor_tensor(pi, pi, si, nl.bitwise_or)
    # padding: row index >= nvalid (small values: exact in fp32) -> set bit 30
    ri = nl.ndarray(sh, dtype=nl.int32, buffer=nl.sbuf, name=f"{tag}_ri")
    nisa.iota(ri, [[1, n]] if row else [[0, 1]], offset=0, channel_multiplier=0 if row else 1)
    rf = nl.ndarray(sh, dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_rf")
    nisa.tensor_copy(dst=rf, src=ri)
    nv = nl.ndarray(sh, dtype=nl.int32, buffer=nl.sbuf, name=f"{tag}_nv")
    nisa.dma_copy(dst=nv, src=nvalid.ap(pattern=[[0, 1], [0, n]] if row else [[0, n], [1, 1]], offset=0))
    nvf = nl.ndarray(sh, dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_nvf")
    nisa.tensor_copy(dst=nvf, src=nv)
    nisa.tensor_tensor(rf, rf, nvf, nl.greater_equal)
    pd = nl.ndarray(sh, dtype=nl.int32, buffer=nl.sbuf, name=f"{tag}_pd")
    nisa.tensor_copy(dst=pd, src=rf)
    nisa.tensor_scalar(pd, pd, op0=nl.left_shift, operand0=30)
    nisa.tensor_tensor(pi, pi, pd, nl.bitwise_or)
    return pi


def _store(dst_flat, tile, offs, n: int, d: int):
    nisa.dma_copy(dst=dst_flat.ap(pattern=[[d, n], [1, d]], offset=0, vector_offset=offs, indirect_dim=0), src=tile,
                  oob_mode=nisa.oob_mode.skip, dge_mode=nisa.dge_mode.swdge)


@nki.jit
def ds_ring_write_decode(kv, pos, slots, nvalid, ring):
    """ring[slot, pos % W] = kv row, for rows < nvalid (decode: one row per slot). Returns ring."""
    n, d = kv.shape
    S, W, _ = ring.shape
    t = nl.ndarray((n, d), dtype=ring.dtype, buffer=nl.sbuf, name="kv")
    nisa.dma_copy(dst=t, src=kv)
    offs = _row_offsets(pos, slots, nvalid, n, W, 0, W, "rw")
    _store(ring.reshape((S * W, d)), t, offs, n, d)
    return ring


def _rms_rows(x, w_hbm, n: int, d: int, eps: float, tag: str):
    sq = nl.ndarray((n, d), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_sq")
    red = nl.ndarray((n, 1), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_red")
    nisa.activation_reduce(sq, op=nl.square, data=x, reduce_op=nl.add, reduce_res=red)
    nisa.activation(red, op=nl.rsqrt, data=red, scale=1.0 / d, bias=eps)
    nisa.tensor_scalar(x, x, op0=nl.multiply, operand0=red)
    w = nl.ndarray((n, d), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_w")
    nisa.dma_copy(dst=w, src=w_hbm.ap(pattern=[[0, n], [1, d]], offset=0))
    nisa.tensor_tensor(x, x, w, nl.multiply)


def _proj(xT, J: int, n: int, w, N: int, tag: str):
    """SBUF fp32 [n, N] = x @ w with xT [128, n * J] (k = p * J + j, x's dtype = w's dtype)."""
    out = nl.ndarray((n, N), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_o")
    for c0 in range(0, N, NB):
        cb = min(NB, N - c0)
        wb = nl.ndarray((P, J, cb), dtype=w.dtype, buffer=nl.sbuf, name=f"{tag}_w{c0}")
        nisa.dma_copy(dst=wb, src=w.ap(pattern=[[J * N, P], [N, J], [1, cb]], offset=c0))
        ps = nl.ndarray((n, cb), dtype=nl.float32, buffer=nl.psum, name=f"{tag}_ps{c0}")
        for j in range(J):
            nisa.nc_matmul(dst=ps, stationary=xT.ap(pattern=[[n * J, P], [J, n]], offset=j), moving=wb[0:P, j, 0:cb],
                           accumulate=j > 0)
        nisa.tensor_copy(dst=out[0:n, c0:c0 + cb], src=ps)
    return out


@nki.jit
def ds_compress_decode(x, wkv, c_norm, pos, slots, nvalid, cos_c, sin_c, ckv, wgate=None, c_kv=None, c_score=None,
                       wk=None, knorm=None, idxkT=None, ratio: int = 2, eps: float = 1e-20):
    """x [n, D] (attn-normed hidden), wkv / wgate [D, d] fp32 (ratio > 1) or bf16, c_norm [d],
    cos_c / sin_c [n, rd/2] at position p + 1 - ratio; caches ckv [S, Lc, d], pool state c_kv / c_score
    [S, r, d] fp32 (ratio > 1), index keys idxkT [S, di, Lc] with wk [d, di] bf16, knorm [di] (owns_k).
    Updates the caches in place and returns them (ckv, [idxkT], [c_kv, c_score])."""
    n, D = x.shape
    d = wkv.shape[1]
    S, Lc, _ = ckv.shape
    J = D // P
    h = cos_c.shape[1]
    owns = idxkT is not None
    assert n <= P and (ratio == 1 or ratio & (ratio - 1) == 0)
    xT = nl.ndarray((P, n * J), dtype=x.dtype, buffer=nl.sbuf, name="xT")
    nisa.dma_copy(dst=xT, src=x.ap(pattern=[[J, P], [D, n], [1, J]], offset=0))  # dma-lint: allowed
    if wkv.dtype != x.dtype:  # ratio > 1: fp32 projections (Compressor.wkv / wgate are fp32)
        xc = nl.ndarray((P, n * J), dtype=wkv.dtype, buffer=nl.sbuf, name="xTc")
        nisa.tensor_copy(dst=xc, src=xT)
        xT = xc
    kv = _proj(xT, J, n, wkv, d, "kv")
    if ratio == 1:
        lat = kv
    else:
        sc = _proj(xT, J, n, wgate, d, "sg")
        # pool state: store this row at p % r, then pool the r entries with this row in its place
        so = _row_offsets(pos, slots, nvalid, n, ratio, 0, ratio, "ps")
        _store(c_kv.reshape((S * ratio, d)), kv, so, n, d)
        _store(c_score.reshape((S * ratio, d)), sc, so, n, d)
        pm = nl.ndarray((n, 1), dtype=nl.int32, buffer=nl.sbuf, name="pm")
        nisa.dma_copy(dst=pm, src=pos.reshape((n, 1)))
        nisa.tensor_scalar(pm, pm, op0=nl.bitwise_and, operand0=ratio - 1)
        pmf = nl.ndarray((n, 1), dtype=nl.float32, buffer=nl.sbuf, name="pmf")
        nisa.tensor_copy(dst=pmf, src=pm)
        si = nl.ndarray((n, 1), dtype=nl.int32, buffer=nl.sbuf, name="si")
        nisa.dma_copy(dst=si, src=slots.reshape((n, 1)))
        ks, ss = [], []
        for i in range(ratio):
            ko = nl.ndarray((n, d), dtype=nl.float32, buffer=nl.sbuf, name=f"ko{i}")
            so_ = nl.ndarray((n, d), dtype=nl.float32, buffer=nl.sbuf, name=f"so{i}")
            gi = nl.ndarray((n, 1), dtype=nl.int32, buffer=nl.sbuf, name=f"gi{i}")
            nisa.tensor_scalar(gi, si, op0=nl.multiply, operand0=ratio, op1=nl.add, operand1=i)
            nisa.dma_copy(dst=ko, src=c_kv.reshape((S * ratio, d)).ap(pattern=[[d, n], [1, d]], offset=0,
                          vector_offset=gi, indirect_dim=0), dge_mode=nisa.dge_mode.swdge)
            nisa.dma_copy(dst=so_, src=c_score.reshape((S * ratio, d)).ap(pattern=[[d, n], [1, d]], offset=0,
                          vector_offset=gi, indirect_dim=0), dge_mode=nisa.dge_mode.swdge)
            # entry i is this row's when p % r == i (old state may predate this step's store)
            mi = nl.ndarray((n, 1), dtype=nl.float32, buffer=nl.sbuf, name=f"mi{i}")
            nisa.tensor_scalar(mi, pmf, op0=nl.equal, operand0=float(i))
            for old, new in ((ko, kv), (so_, sc)):
                dif = nl.ndarray((n, d), dtype=nl.float32, buffer=nl.sbuf, name=f"df{i}_{len(ks)}{len(ss)}{id(old) % 7}")
                nisa.tensor_tensor(dif, new, old, nl.subtract)
                nisa.scalar_tensor_tensor(dst=old, data=dif, op0=nl.multiply, operand0=mi, op1=nl.add, operand1=old)
            ks.append(ko)
            ss.append(so_)
        mx = nl.ndarray((n, d), dtype=nl.float32, buffer=nl.sbuf, name="mx")
        nisa.tensor_tensor(mx, ss[0], ss[1], nl.maximum)
        for i in range(2, ratio):
            nisa.tensor_tensor(mx, mx, ss[i], nl.maximum)
        den = nl.ndarray((n, d), dtype=nl.float32, buffer=nl.sbuf, name="den")
        lat = nl.ndarray((n, d), dtype=nl.float32, buffer=nl.sbuf, name="lat")
        for i in range(ratio):
            nisa.tensor_tensor(ss[i], ss[i], mx, nl.subtract)
            nisa.activation(ss[i], op=nl.exp, data=ss[i])
            if i == 0:
                nisa.tensor_copy(dst=den, src=ss[0])
                nisa.tensor_tensor(lat, ks[0], ss[0], nl.multiply)
            else:
                nisa.tensor_tensor(den, den, ss[i], nl.add)
                nisa.tensor_tensor(ks[i], ks[i], ss[i], nl.multiply)
                nisa.tensor_tensor(lat, lat, ks[i], nl.add)
        nisa.reciprocal(dst=den, data=den)
        nisa.tensor_tensor(lat, lat, den, nl.multiply)
    _rms_rows(lat, c_norm, n, d, eps, "cn")
    c = nl.ndarray((n, h), dtype=nl.float32, buffer=nl.sbuf, name="c")
    s = nl.ndarray((n, h), dtype=nl.float32, buffer=nl.sbuf, name="s")
    nisa.dma_copy(dst=c, src=cos_c)
    nisa.dma_copy(dst=s, src=sin_c)
    jo = _row_offsets(pos, slots, nvalid, n, Lc, ratio, 0, "jo")  # slot * Lc + p // r
    outs = [ckv]
    if owns:
        di = wk.shape[1]
        # lat^T (bf16) as the stationary of lat @ wk
        latb = nl.ndarray((n, d), dtype=nl.bfloat16, buffer=nl.sbuf, name="latb")
        nisa.tensor_copy(dst=latb, src=lat)
        JD = d // P
        lT = nl.ndarray((P, JD * n), dtype=nl.bfloat16, buffer=nl.sbuf, name="lT")
        for t in range(JD):
            tp = nl.ndarray((P, n), dtype=nl.bfloat16, buffer=nl.psum)
            nisa.nc_transpose(dst=tp, data=latb[0:n, t * P:(t + 1) * P])
            nisa.tensor_copy(dst=lT[0:P, t * n:(t + 1) * n], src=tp)
        wkb = nl.ndarray((P, JD, di), dtype=wk.dtype, buffer=nl.sbuf, name="wk")
        nisa.dma_copy(dst=wkb, src=wk.ap(pattern=[[di, P], [P * di, JD], [1, di]], offset=0))  # k = t * 128 + p
        kps = nl.ndarray((n, di), dtype=nl.float32, buffer=nl.psum, name="kps")
        for t in range(JD):
            nisa.nc_matmul(dst=kps, stationary=lT[0:P, t * n:(t + 1) * n], moving=wkb[0:P, t, 0:di], accumulate=t > 0)
        kk = nl.ndarray((n, di), dtype=nl.float32, buffer=nl.sbuf, name="kk")
        nisa.tensor_copy(dst=kk, src=kps)
        _rms_rows(kk, knorm, n, di, eps, "kn")
        _rope_tail(kk, n, di, 2 * h, c, s, False, "kr")
        qdq(kk, n, di, 32, "fp4", "e8m0", "kq")
        # column store: idxkT[s, :, j] for each valid row (offset s * di * Lc + j, stride Lc)
        kkb = nl.ndarray((n, di), dtype=idxkT.dtype, buffer=nl.sbuf, name="kkb")
        nisa.tensor_copy(dst=kkb, src=kk)
        ktp = nl.ndarray((di, n), dtype=idxkT.dtype, buffer=nl.psum, name="ktp")
        nisa.nc_transpose(dst=ktp, data=kkb)
        kT = nl.ndarray((di, n), dtype=idxkT.dtype, buffer=nl.sbuf, name="kT")
        nisa.tensor_copy(dst=kT, src=ktp)
        otp = _row_offsets(pos, slots, nvalid, n, di * Lc, ratio, 0, "ko", row=True)  # (s << log2(di Lc)) | p // r
        flat = idxkT.reshape((S * di * Lc,))
        for r in range(n):
            nisa.dma_copy(dst=flat.ap(pattern=[[Lc, di], [1, 1]], offset=0, scalar_offset=otp[0:1, r:r + 1]),
                          src=kT[0:di, r:r + 1], oob_mode=nisa.oob_mode.skip)  # dma-lint: budget=32 (one per row)
        outs.append(idxkT)
    _rope_tail(lat, n, d, 2 * h, c, s, False, "lr")
    qdq(lat, n, d, 16, "fp4", "e4m3", "lq")
    lo = nl.ndarray((n, d), dtype=ckv.dtype, buffer=nl.sbuf, name="lo")
    nisa.tensor_copy(dst=lo, src=lat)
    _store(ckv.reshape((S * Lc, d)), lo, jo, n, d)
    if ratio > 1:
        outs += [c_kv, c_score]
    return tuple(outs)
