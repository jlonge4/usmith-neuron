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
  ckv[s, j] = fp4_qdq(rope(lat), 16, e4m3); owns_k: idxk[s, j] = fp4_qdq(rope(rms(lat @ i_wk) * i_knorm), 32, e8m0).
Caches are bf16 (fp4-qdq'd values); idxk is [S, Lc, 128] (kernels/indexer.py).
"""
from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl

from engines.deepseek_v4_1_flash.kernels.attn_rows import _rope_tail
from engines.deepseek_v4_1_flash.kernels.quant import qdq
from engines.deepseek_v4_1_flash.kernels.scope import nm

P = 128
NB = 512


def _log2(v: int) -> int:
    assert v > 0 and v & (v - 1) == 0, f"{v} is not a power of two"
    return v.bit_length() - 1


def _row_offsets(pos, slots, nvalid, n: int, per_slot: int, div: int, mod: int, tag: str, row: bool = False,
                 r0: int = 0, tt: int = 0, keep_last: int = 0):
    """int32 store offsets (slot << log2 per_slot) | f(p) for rows < nvalid, | 2^30 (out of range) for padding;
    f(p) = p >> log2 div (div > 0) or p & (mod - 1). Integer shifts and ors only, so the offsets stay exact
    past 2^24 (fp32 arithmetic would round them). [n, 1] (one per partition) or, with row, [1, n].
    r0 / tt: rows r0 .. r0 + tt of n (one partition each). keep_last: rows before nvalid - keep_last are
    skipped too (a prefill chunk's ring write keeps only the rows the ring holds afterwards)."""
    tt = tt or n
    assert not row or (r0 == 0 and tt == n)
    sh = (1, n) if row else (tt, 1)
    pi = nl.ndarray(sh, dtype=nl.int32, buffer=nl.sbuf, name=nm(f"{tag}_pi"))
    nisa.dma_copy(dst=pi, src=pos.reshape(sh) if row else pos.reshape((n, 1))[r0:r0 + tt, 0:1])
    if mod:
        nisa.tensor_scalar(pi, pi, op0=nl.bitwise_and, operand0=mod - 1)
    elif div > 1:
        nisa.tensor_scalar(pi, pi, op0=nl.right_shift, operand0=_log2(div))
    si = nl.ndarray(sh, dtype=nl.int32, buffer=nl.sbuf, name=nm(f"{tag}_si"))
    nisa.dma_copy(dst=si, src=slots.reshape(sh) if row else slots.reshape((n, 1))[r0:r0 + tt, 0:1])
    nisa.tensor_scalar(si, si, op0=nl.left_shift, operand0=_log2(per_slot))
    nisa.tensor_tensor(pi, pi, si, nl.bitwise_or)
    # padding: row index >= nvalid (small values: exact in fp32) -> set bit 30
    ri = nl.ndarray(sh, dtype=nl.int32, buffer=nl.sbuf, name=nm(f"{tag}_ri"))
    nisa.iota(ri, [[1, n]] if row else [[0, 1]], offset=r0, channel_multiplier=0 if row else 1)
    rf = nl.ndarray(sh, dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_rf"))
    nisa.tensor_copy(dst=rf, src=ri)
    nv = nl.ndarray(sh, dtype=nl.int32, buffer=nl.sbuf, name=nm(f"{tag}_nv"))
    nisa.dma_copy(dst=nv, src=nvalid.ap(pattern=[[0, 1], [0, n]] if row else [[0, tt], [1, 1]], offset=0))
    nvf = nl.ndarray(sh, dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_nvf"))
    nisa.tensor_copy(dst=nvf, src=nv)
    if keep_last:  # skip = (r >= nv) + (r < nv - keep_last)  (at most one is 1)
        lo = nl.ndarray(sh, dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_lo"))
        nisa.tensor_scalar(lo, nvf, op0=nl.subtract, operand0=float(keep_last))
        nisa.tensor_tensor(lo, rf, lo, nl.less)
    nisa.tensor_tensor(rf, rf, nvf, nl.greater_equal)
    if keep_last:
        nisa.tensor_tensor(rf, rf, lo, nl.add)
    pd = nl.ndarray(sh, dtype=nl.int32, buffer=nl.sbuf, name=nm(f"{tag}_pd"))
    nisa.tensor_copy(dst=pd, src=rf)
    nisa.tensor_scalar(pd, pd, op0=nl.left_shift, operand0=30)
    nisa.tensor_tensor(pi, pi, pd, nl.bitwise_or)
    return pi


def _store(dst_flat, tile, offs, n: int, d: int):
    nisa.dma_copy(dst=dst_flat.ap(pattern=[[d, n], [1, d]], offset=0, vector_offset=offs, indirect_dim=0), src=tile,
                  oob_mode=nisa.oob_mode.skip, dge_mode=nisa.dge_mode.swdge)


@nki.jit
def ds_ring_write_decode(kv, pos, slots, nvalid, ring, chunk: bool = False):
    """ring[slot, pos % W] = kv row, for rows < nvalid. Decode: one row per slot, n <= 128.
    chunk (a prefill chunk: one slot, consecutive positions): rows go in 128-row tiles and only the last W
    valid rows are stored, so no ring entry is written twice. Returns ring."""
    n, d = kv.shape
    S, W, _ = ring.shape
    assert chunk or n <= P
    for r0 in range(0, n, P):
        tt = min(P, n - r0)
        t = nl.ndarray((tt, d), dtype=ring.dtype, buffer=nl.sbuf, name=nm(f"kv{r0}"))
        nisa.dma_copy(dst=t, src=kv[r0:r0 + tt, 0:d])
        offs = _row_offsets(pos, slots, nvalid, n, W, 0, W, f"rw{r0}", r0=r0, tt=tt, keep_last=W if chunk else 0)
        _store(ring.reshape((S * W, d)), t, offs, tt, d)
    return ring


def _rms_rows(x, w_hbm, n: int, d: int, eps: float, tag: str):
    sq = nl.ndarray((n, d), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_sq"))
    red = nl.ndarray((n, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_red"))
    nisa.activation_reduce(sq, op=nl.square, data=x, reduce_op=nl.add, reduce_res=red)
    nisa.activation(red, op=nl.rsqrt, data=red, scale=1.0 / d, bias=eps)
    nisa.tensor_scalar(x, x, op0=nl.multiply, operand0=red)
    w = nl.ndarray((n, d), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_w"))
    nisa.dma_copy(dst=w, src=w_hbm.ap(pattern=[[0, n], [1, d]], offset=0))
    nisa.tensor_tensor(x, x, w, nl.multiply)


def _proj(xT, J: int, n: int, w, N: int, tag: str):
    """SBUF fp32 [n, N] = x @ w with xT [128, n * J] (k = p * J + j, x's dtype = w's dtype)."""
    out = nl.ndarray((n, N), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_o"))
    for c0 in range(0, N, NB):
        cb = min(NB, N - c0)
        wb = nl.ndarray((P, J, cb), dtype=w.dtype, buffer=nl.sbuf, name=nm(f"{tag}_w{c0}"))
        nisa.dma_copy(dst=wb, src=w.ap(pattern=[[J * N, P], [N, J], [1, cb]], offset=c0))
        ps = nl.ndarray((n, cb), dtype=nl.float32, buffer=nl.psum, name=nm(f"{tag}_ps{c0}"))
        for j in range(J):
            nisa.nc_matmul(dst=ps, stationary=xT.ap(pattern=[[n * J, P], [J, n]], offset=j), moving=wb[0:P, j, 0:cb],
                           accumulate=j > 0)
        nisa.tensor_copy(dst=out[0:n, c0:c0 + cb], src=ps)
    return out


@nki.jit
def ds_compress_decode(x, wkv, c_norm, pos, slots, nvalid, cos_c, sin_c, ckv, wgate=None, c_kv=None, c_score=None,
                       wk=None, knorm=None, idxk=None, ratio: int = 2, eps: float = 1e-20):
    """x [n, D] (attn-normed hidden), wkv / wgate [D, d] fp32 (ratio > 1) or bf16, c_norm [d],
    cos_c / sin_c [n, rd/2] at position p + 1 - ratio; caches ckv [S, Lc, d], pool state c_kv / c_score
    [S, r, d] fp32 (ratio > 1), index keys idxk [S, Lc, di] with wk [d, di] bf16, knorm [di] (owns_k).
    Updates the caches in place and returns them (ckv, [idxk], [c_kv, c_score])."""
    n, D = x.shape
    d = wkv.shape[1]
    S, Lc, _ = ckv.shape
    J = D // P
    h = cos_c.shape[1]
    owns = idxk is not None
    assert n <= P and (ratio == 1 or ratio & (ratio - 1) == 0)
    xT = nl.ndarray((P, n * J), dtype=x.dtype, buffer=nl.sbuf, name=nm("xT"))
    nisa.dma_copy(dst=xT, src=x.ap(pattern=[[J, P], [D, n], [1, J]], offset=0))  # dma-lint: allowed
    if wkv.dtype != x.dtype:  # ratio > 1: fp32 projections (Compressor.wkv / wgate are fp32)
        xc = nl.ndarray((P, n * J), dtype=wkv.dtype, buffer=nl.sbuf, name=nm("xTc"))
        nisa.tensor_copy(dst=xc, src=xT)
        xT = xc
    kv = _proj(xT, J, n, wkv, d, "kv")
    if ratio == 1:
        lat = kv
    else:
        sc = _proj(xT, J, n, wgate, d, "sg")
        # pool state: store this row at p % r, then pool the r entries with this row in its place
        so = _row_offsets(pos, slots, nvalid, n, ratio, 0, ratio, "ps")
        _store(c_kv.reshape((S * ratio, d)), kv, so, n, d)  # ty: ignore[missing-union-attribute]
        _store(c_score.reshape((S * ratio, d)), sc, so, n, d)  # ty: ignore[missing-union-attribute]
        pm = nl.ndarray((n, 1), dtype=nl.int32, buffer=nl.sbuf, name=nm("pm"))
        nisa.dma_copy(dst=pm, src=pos.reshape((n, 1)))
        nisa.tensor_scalar(pm, pm, op0=nl.bitwise_and, operand0=ratio - 1)
        pmf = nl.ndarray((n, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm("pmf"))
        nisa.tensor_copy(dst=pmf, src=pm)
        si = nl.ndarray((n, 1), dtype=nl.int32, buffer=nl.sbuf, name=nm("si"))
        nisa.dma_copy(dst=si, src=slots.reshape((n, 1)))
        ks, ss = [], []
        for i in range(ratio):
            ko = nl.ndarray((n, d), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"ko{i}"))
            so_ = nl.ndarray((n, d), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"so{i}"))
            gi = nl.ndarray((n, 1), dtype=nl.int32, buffer=nl.sbuf, name=nm(f"gi{i}"))
            nisa.tensor_scalar(gi, si, op0=nl.multiply, operand0=ratio, op1=nl.add, operand1=i)
            nisa.dma_copy(dst=ko, src=c_kv.reshape((S * ratio, d)).ap(pattern=[[d, n], [1, d]], offset=0,  # ty: ignore[missing-union-attribute]
                          vector_offset=gi, indirect_dim=0), dge_mode=nisa.dge_mode.swdge)
            nisa.dma_copy(dst=so_, src=c_score.reshape((S * ratio, d)).ap(pattern=[[d, n], [1, d]], offset=0,  # ty: ignore[missing-union-attribute]
                          vector_offset=gi, indirect_dim=0), dge_mode=nisa.dge_mode.swdge)
            # entry i is this row's when p % r == i (old state may predate this step's store)
            mi = nl.ndarray((n, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"mi{i}"))
            nisa.tensor_scalar(mi, pmf, op0=nl.equal, operand0=float(i))
            for w_, (old, new) in enumerate(((ko, kv), (so_, sc))):
                dif = nl.ndarray((n, d), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"df{i}_{w_}"))
                nisa.tensor_tensor(dif, new, old, nl.subtract)
                nisa.scalar_tensor_tensor(dst=old, data=dif, op0=nl.multiply, operand0=mi, op1=nl.add, operand1=old)
            ks.append(ko)
            ss.append(so_)
        mx = nl.ndarray((n, d), dtype=nl.float32, buffer=nl.sbuf, name=nm("mx"))
        nisa.tensor_tensor(mx, ss[0], ss[1], nl.maximum)
        for i in range(2, ratio):
            nisa.tensor_tensor(mx, mx, ss[i], nl.maximum)
        den = nl.ndarray((n, d), dtype=nl.float32, buffer=nl.sbuf, name=nm("den"))
        lat = nl.ndarray((n, d), dtype=nl.float32, buffer=nl.sbuf, name=nm("lat"))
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
    c = nl.ndarray((n, h), dtype=nl.float32, buffer=nl.sbuf, name=nm("c"))
    s = nl.ndarray((n, h), dtype=nl.float32, buffer=nl.sbuf, name=nm("s"))
    nisa.dma_copy(dst=c, src=cos_c)
    nisa.dma_copy(dst=s, src=sin_c)
    jo = _row_offsets(pos, slots, nvalid, n, Lc, ratio, 0, "jo")  # slot * Lc + p // r
    outs = [ckv]
    if owns:
        di = wk.shape[1]  # ty: ignore[missing-union-attribute]
        # lat^T (bf16) as the stationary of lat @ wk
        latb = nl.ndarray((n, d), dtype=nl.bfloat16, buffer=nl.sbuf, name=nm("latb"))
        nisa.tensor_copy(dst=latb, src=lat)
        JD = d // P
        lT = nl.ndarray((P, JD * n), dtype=nl.bfloat16, buffer=nl.sbuf, name=nm("lT"))
        for t in range(JD):
            tp = nl.ndarray((P, n), dtype=nl.bfloat16, buffer=nl.psum)
            nisa.nc_transpose(dst=tp, data=latb[0:n, t * P:(t + 1) * P])
            nisa.tensor_copy(dst=lT[0:P, t * n:(t + 1) * n], src=tp)
        wkb = nl.ndarray((P, JD, di), dtype=wk.dtype, buffer=nl.sbuf, name=nm("wk"))  # ty: ignore[missing-union-attribute]
        nisa.dma_copy(dst=wkb, src=wk.ap(pattern=[[di, P], [P * di, JD], [1, di]], offset=0))  # ty: ignore[missing-union-attribute]  # k = t * 128 + p
        kps = nl.ndarray((n, di), dtype=nl.float32, buffer=nl.psum, name=nm("kps"))
        for t in range(JD):
            nisa.nc_matmul(dst=kps, stationary=lT[0:P, t * n:(t + 1) * n], moving=wkb[0:P, t, 0:di], accumulate=t > 0)
        kk = nl.ndarray((n, di), dtype=nl.float32, buffer=nl.sbuf, name=nm("kk"))
        nisa.tensor_copy(dst=kk, src=kps)
        _rms_rows(kk, knorm, n, di, eps, "kn")
        _rope_tail(kk, n, di, 2 * h, c, s, False, "kr")
        qdq(kk, n, di, 32, "fp4", "e8m0", "kq")
        kkb = nl.ndarray((n, di), dtype=idxk.dtype, buffer=nl.sbuf, name=nm("kkb"))
        nisa.tensor_copy(dst=kkb, src=kk)
        _store(idxk.reshape((S * Lc, di)), kkb, jo, n, di)
        outs.append(idxk)
    _rope_tail(lat, n, d, 2 * h, c, s, False, "lr")
    qdq(lat, n, d, 16, "fp4", "e4m3", "lq")
    lo = nl.ndarray((n, d), dtype=ckv.dtype, buffer=nl.sbuf, name=nm("lo"))
    nisa.tensor_copy(dst=lo, src=lat)
    _store(ckv.reshape((S * Lc, d)), lo, jo, n, d)
    if ratio > 1:
        outs += [c_kv, c_score]
    return tuple(outs)


def _iota_col(tt: int, offset: int, tag: str):
    """fp32 [tt, 1] = offset + partition index."""
    ii = nl.ndarray((tt, 1), dtype=nl.int32, buffer=nl.sbuf, name=nm(f"{tag}_ii"))
    nisa.iota(ii, [[0, 1]], offset=offset, channel_multiplier=1)
    fi = nl.ndarray((tt, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_fi"))
    nisa.tensor_copy(dst=fi, src=ii)
    return fi


def _gather_rows(src2d, offs, tt: int, d: int, tag: str):
    t = nl.ndarray((tt, d), dtype=nl.float32, buffer=nl.sbuf, name=nm(tag))
    nisa.dma_copy(dst=t, src=src2d.ap(pattern=[[d, tt], [1, d]], offset=0, vector_offset=offs, indirect_dim=0),
                  dge_mode=nisa.dge_mode.swdge)
    return t


@nki.jit
def ds_compress_chunk(x, wkv, c_norm, pos, slots, nvalid, cos_c, sin_c, ckv, wgate=None, c_kv=None, c_score=None,
                      wk=None, knorm=None, idxk=None, ratio: int = 2, eps: float = 1e-20):
    """The compressor over a prefill chunk (one slot, consecutive positions p0 .., back-padded), rows in
    128-row tiles; same arguments and results as ds_compress_decode.

    ratio > 1: the projections go to an HBM row buffer ext [r + n, d] whose first r rows are the old pool
    state rolled into position order (ext[k] = state[s, (p0 + k) % r], the positions p0 - r + k), so row
    t's group entry i (position p - p % r + i) is ext[r + t - p % r + i]; entries after p are clamped to
    the row itself (they only feed open groups, which store nothing). Only rows that complete a group
    store a latent (at j = p // r), and the pool state keeps the last r valid rows, so no cache entry is
    written twice."""
    n, D = x.shape
    d = wkv.shape[1]
    S, Lc, _ = ckv.shape
    J = D // P
    h = cos_c.shape[1]
    owns = idxk is not None
    assert ratio == 1 or ratio & (ratio - 1) == 0
    if ratio > 1:
        ext = [nl.ndarray((ratio + n, d), dtype=nl.float32, buffer=nl.hbm, name=nm(f"ext{w_}")) for w_ in range(2)]
        # old state rows, rolled: offsets slot * r + (p0 + k) & (r - 1) on partitions k < r
        go = nl.ndarray((ratio, 1), dtype=nl.int32, buffer=nl.sbuf, name=nm("go"))
        nisa.dma_copy(dst=go, src=pos.ap(pattern=[[0, ratio], [1, 1]], offset=0))
        gk = nl.ndarray((ratio, 1), dtype=nl.int32, buffer=nl.sbuf, name=nm("gk"))
        nisa.iota(gk, [[0, 1]], offset=0, channel_multiplier=1)
        nisa.tensor_tensor(go, go, gk, nl.add)
        nisa.tensor_scalar(go, go, op0=nl.bitwise_and, operand0=ratio - 1)
        gs = nl.ndarray((ratio, 1), dtype=nl.int32, buffer=nl.sbuf, name=nm("gs"))
        nisa.dma_copy(dst=gs, src=slots.ap(pattern=[[0, ratio], [1, 1]], offset=0))
        nisa.tensor_scalar(gs, gs, op0=nl.left_shift, operand0=_log2(ratio))
        nisa.tensor_tensor(go, go, gs, nl.bitwise_or)
        for w_, st in enumerate((c_kv, c_score)):
            old = _gather_rows(st.reshape((S * ratio, d)), go, ratio, d, f"old{w_}")  # ty: ignore[missing-union-attribute]
            nisa.dma_copy(dst=ext[w_][0:ratio, 0:d], src=old)
    outs = [ckv] + ([idxk] if owns else []) + ([c_kv, c_score] if ratio > 1 else [])
    for r0 in range(0, n, P):
        tt = min(P, n - r0)
        g = f"t{r0}"
        xT = nl.ndarray((P, tt * J), dtype=x.dtype, buffer=nl.sbuf, name=nm(f"{g}_xT"))
        nisa.dma_copy(dst=xT, src=x.ap(pattern=[[J, P], [D, tt], [1, J]], offset=r0 * D))  # dma-lint: allowed
        if wkv.dtype != x.dtype:
            xc = nl.ndarray((P, tt * J), dtype=wkv.dtype, buffer=nl.sbuf, name=nm(f"{g}_xTc"))
            nisa.tensor_copy(dst=xc, src=xT)
            xT = xc
        kv = _proj(xT, J, tt, wkv, d, f"{g}_kv")
        pm = nl.ndarray((tt, 1), dtype=nl.int32, buffer=nl.sbuf, name=nm(f"{g}_pm"))
        nisa.dma_copy(dst=pm, src=pos.reshape((n, 1))[r0:r0 + tt, 0:1])
        nisa.tensor_scalar(pm, pm, op0=nl.bitwise_and, operand0=ratio - 1)
        pmf = nl.ndarray((tt, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_pmf"))
        nisa.tensor_copy(dst=pmf, src=pm)
        if ratio == 1:
            lat = kv
        else:
            sc = _proj(xT, J, tt, wgate, d, f"{g}_sg")
            for w_, v in enumerate((kv, sc)):
                nisa.dma_copy(dst=ext[w_][ratio + r0:ratio + r0 + tt, 0:d], src=v)
            # pool state: the last r valid rows (entry p % r)
            so = _row_offsets(pos, slots, nvalid, n, ratio, 0, ratio, f"{g}_ps", r0=r0, tt=tt, keep_last=ratio)
            _store(c_kv.reshape((S * ratio, d)), kv, so, tt, d)  # ty: ignore[missing-union-attribute]
            _store(c_score.reshape((S * ratio, d)), sc, so, tt, d)  # ty: ignore[missing-union-attribute]
            base = _iota_col(tt, ratio + r0, f"{g}_b")  # ext row of this row
            ks, ss = [], []
            for i in range(ratio):
                gf = nl.ndarray((tt, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_gf{i}"))
                nisa.tensor_scalar(gf, pmf, op0=nl.subtract, operand0=float(i), op1=nl.maximum, operand1=0.0)
                nisa.tensor_tensor(gf, base, gf, nl.subtract)  # r + t - max(p % r - i, 0)
                gi = nl.ndarray((tt, 1), dtype=nl.int32, buffer=nl.sbuf, name=nm(f"{g}_gi{i}"))
                nisa.tensor_copy(dst=gi, src=gf)
                ks.append(_gather_rows(ext[0], gi, tt, d, f"{g}_ko{i}"))
                ss.append(_gather_rows(ext[1], gi, tt, d, f"{g}_so{i}"))
            mx = nl.ndarray((tt, d), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_mx"))
            nisa.tensor_tensor(mx, ss[0], ss[1], nl.maximum)
            for i in range(2, ratio):
                nisa.tensor_tensor(mx, mx, ss[i], nl.maximum)
            den = nl.ndarray((tt, d), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_den"))
            lat = nl.ndarray((tt, d), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_lat"))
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
        _rms_rows(lat, c_norm, tt, d, eps, f"{g}_cn")
        c = nl.ndarray((tt, h), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_c"))
        s_ = nl.ndarray((tt, h), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_s"))
        nisa.dma_copy(dst=c, src=cos_c[r0:r0 + tt, 0:h])
        nisa.dma_copy(dst=s_, src=sin_c[r0:r0 + tt, 0:h])
        jo = _row_offsets(pos, slots, nvalid, n, Lc, ratio, 0, f"{g}_jo", r0=r0, tt=tt)
        if ratio > 1:  # open groups store nothing: | 2^30 where p % r != r - 1
            op_ = nl.ndarray((tt, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_op"))
            nisa.tensor_scalar(op_, pmf, op0=nl.not_equal, operand0=float(ratio - 1))
            oi = nl.ndarray((tt, 1), dtype=nl.int32, buffer=nl.sbuf, name=nm(f"{g}_oi"))
            nisa.tensor_copy(dst=oi, src=op_)
            nisa.tensor_scalar(oi, oi, op0=nl.left_shift, operand0=30)
            nisa.tensor_tensor(jo, jo, oi, nl.bitwise_or)
        if owns:
            di = wk.shape[1]  # ty: ignore[missing-union-attribute]
            latb = nl.ndarray((tt, d), dtype=nl.bfloat16, buffer=nl.sbuf, name=nm(f"{g}_latb"))
            nisa.tensor_copy(dst=latb, src=lat)
            JD = d // P
            lT = nl.ndarray((P, JD * tt), dtype=nl.bfloat16, buffer=nl.sbuf, name=nm(f"{g}_lT"))
            for t in range(JD):
                tp = nl.ndarray((P, tt), dtype=nl.bfloat16, buffer=nl.psum, name=nm(f"{g}_tp{t}"))
                nisa.nc_transpose(dst=tp, data=latb[0:tt, t * P:(t + 1) * P])
                nisa.tensor_copy(dst=lT[0:P, t * tt:(t + 1) * tt], src=tp)
            wkb = nl.ndarray((P, JD, di), dtype=wk.dtype, buffer=nl.sbuf, name=nm(f"{g}_wk"))  # ty: ignore[missing-union-attribute]
            nisa.dma_copy(dst=wkb, src=wk.ap(pattern=[[di, P], [P * di, JD], [1, di]], offset=0))  # ty: ignore[missing-union-attribute]
            kps = nl.ndarray((tt, di), dtype=nl.float32, buffer=nl.psum, name=nm(f"{g}_kps"))
            for t in range(JD):
                nisa.nc_matmul(dst=kps, stationary=lT[0:P, t * tt:(t + 1) * tt], moving=wkb[0:P, t, 0:di],
                               accumulate=t > 0)
            kk = nl.ndarray((tt, di), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_kk"))
            nisa.tensor_copy(dst=kk, src=kps)
            _rms_rows(kk, knorm, tt, di, eps, f"{g}_kn")
            _rope_tail(kk, tt, di, 2 * h, c, s_, False, f"{g}_kr")
            qdq(kk, tt, di, 32, "fp4", "e8m0", f"{g}_kq")
            kkb = nl.ndarray((tt, di), dtype=idxk.dtype, buffer=nl.sbuf, name=nm(f"{g}_kkb"))
            nisa.tensor_copy(dst=kkb, src=kk)
            _store(idxk.reshape((S * Lc, di)), kkb, jo, tt, di)
        _rope_tail(lat, tt, d, 2 * h, c, s_, False, f"{g}_lr")
        qdq(lat, tt, d, 16, "fp4", "e4m3", f"{g}_lq")
        lo = nl.ndarray((tt, d), dtype=ckv.dtype, buffer=nl.sbuf, name=nm(f"{g}_lo"))
        nisa.tensor_copy(dst=lo, src=lat)
        _store(ckv.reshape((S * Lc, d)), lo, jo, tt, d)
    return tuple(outs)
