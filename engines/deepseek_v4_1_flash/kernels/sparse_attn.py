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

from engines.deepseek_v4_1_flash.kernels.scope import into, nm

P = 128


def _odt(out):
    return out.dtype if out is not None and out.dtype in (nl.bfloat16, nl.float32) else nl.float32
NEG = -30000.0


def _col_scores(keys, qb, d: int, tag: str):
    """keys [128, d] fp32, qb [128, d] fp32 (q broadcast) -> [128, 1] dot products."""
    pr = nl.ndarray((P, d), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_pr"))
    sc = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_sc"))
    nisa.tensor_tensor(pr, keys, qb, nl.multiply)
    nisa.tensor_reduce(dst=sc, data=pr, op=nl.add, axis=1)
    return sc


@nki.jit
def ds_sparse_attn_decode(q, kv_new, ring, sink, pos, slots, ckv=None, idx=None, out=None):  # dma-lint: budget=384 (about 11 per decode row, n <= 32)
    """q [n, 1, d] bf16, kv_new [n, d] bf16, ring [S, W, d] bf16, sink [1] fp32, pos / slots [n] int32,
    ckv [S, C, d] bf16 and idx [n, K] int32 for compressed layers -> [n, 1, d] fp32."""
    n, hq, d = q.shape
    S, W, _ = ring.shape
    assert hq == 1 and W == P
    comp = ckv is not None
    K = idx.shape[1] if comp else 0  # ty: ignore[missing-union-attribute]
    C = ckv.shape[1] if comp else 0
    NT = 1 + K // P  # key tiles: ring, then compressed
    scale = float(d) ** -0.5
    out = into(out, (n, hq, d), _odt(out))  # the caller's bf16 / fp32 tensor, cast on the last multiply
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
            nisa.dma_copy(dst=ixa, src=idx.ap(pattern=[[KT, P], [1, KT]], offset=r * K))  # ty: ignore[missing-union-attribute]  # dma-lint: budget=32 (one per row)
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
            kc = nl.ndarray((P, d), dtype=ckv.dtype, buffer=nl.sbuf, name=nm(f"{g}_kc{t}"))  # ty: ignore[missing-union-attribute]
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
        o = nl.ndarray((1, d), dtype=out.dtype, buffer=nl.sbuf, name=nm(f"{g}_o"))
        nisa.tensor_scalar(o, ps, op0=nl.multiply, operand0=den)
        nisa.dma_copy(dst=out.reshape((n, d))[r:r + 1, 0:d], src=o)
    return out


def _col_scores_1(kn, qb, d: int, tag: str):
    pr = nl.ndarray((1, d), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_pr"))
    sc = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_sc"))
    nisa.tensor_tensor(pr, kn, qb[0:1, 0:d], nl.multiply)
    nisa.tensor_reduce(dst=sc, data=pr, op=nl.add, axis=1)
    return sc


def _kT_blocks(src_rows, nrows: int, d: int, dst, c0: int, tag: str):
    """dst [128, d / 128, *] bf16 (d chunk c at [:, c, :]) columns c0 .. c0 + nrows <- the transpose of
    src_rows [nrows <= 128, d] fp32 (SBUF), by PE transposes of 128 x 128 blocks."""
    for c in range(d // P):
        tp = nl.ndarray((P, nrows), dtype=nl.float32, buffer=nl.psum, name=nm(f"{tag}_t{c}"))
        nisa.nc_transpose(dst=tp, data=src_rows[0:nrows, c * P:(c + 1) * P])
        nisa.tensor_copy(dst=dst[0:P, c, c0:c0 + nrows], src=tp)


@nki.jit
def ds_sparse_attn_chunk(q, kv_new, ring, sink, pos, slots, nvalid, ckv=None, sel=None, out=None):  # dma-lint: budget=4096 (key blocks of one chunk)
    """A prefill chunk (one slot s, positions p0 + t, back-padded at nvalid): q [n, 1, d] bf16, kv_new
    [n, d] bf16 (this chunk's rows), ring [S, W, d] (the window before the chunk), sink [1], pos / slots
    [n], nvalid [1], ckv [S, Lc, d] and the selection mask sel [n, Lc] int32 (1 = attend) for compressed
    layers -> [n, 1, d] fp32; padded rows are 0.

    Row t attends to ring entries holding positions in (p - W, p0) (entry i holds p0 - 1 - ((p0 - 1 - i)
    mod W)), chunk rows j in (t - W, t] below nvalid, and the selected compressed latents, plus the sink.
    All of a row tile's keys go in one softmax row [128, W + 256 + Lc] (fp32); scores q K^T on the PE in
    bf16 (inputs are bf16) with K^T built once per kernel; P V in fp32 with P^T by PE transposes."""
    n, hq, d = q.shape
    _S, W, _ = ring.shape
    assert hq == 1 and W == P and d % P == 0
    comp = ckv is not None
    Lc = ckv.shape[1] if comp else 0
    DC = d // P
    scale = float(d) ** -0.5
    out = into(out, (n, hq, d), _odt(out))  # the caller's bf16 / fp32 tensor, cast on the last multiply
    q2 = q.reshape((n, d))
    sl = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf, name=nm("sl"))
    nisa.dma_copy(dst=sl, src=slots.reshape((1, n))[0:1, 0:1])
    snk = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm("snk"))
    nisa.dma_copy(dst=snk, src=sink.ap(pattern=[[0, P], [1, 1]], offset=0))
    p0i = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf, name=nm("p0i"))
    nisa.dma_copy(dst=p0i, src=pos.ap(pattern=[[0, P], [1, 1]], offset=0))
    p0 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm("p0"))
    nisa.tensor_copy(dst=p0, src=p0i)
    nvi = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf, name=nm("nvi"))
    nisa.dma_copy(dst=nvi, src=nvalid.ap(pattern=[[0, P], [1, 1]], offset=0))
    nvf = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm("nvf"))
    nisa.tensor_copy(dst=nvf, src=nvi)
    # ---- ring: natural (fp32, for P V) and K^T; a_i = W - 1 - ((p0 - 1 - i) & (W - 1)) (entry i's position - p0 + W)
    kr = nl.ndarray((W, d), dtype=nl.float32, buffer=nl.sbuf, name=nm("kr"))
    nisa.dma_copy(dst=kr, src=ring.ap(pattern=[[d, W], [1, d]], offset=0, scalar_offset=sl[0:1, 0:1]))
    rT = nl.ndarray((P, DC, W), dtype=nl.bfloat16, buffer=nl.sbuf, name=nm("rT"))
    _kT_blocks(kr, W, d, rT, 0, "rT")
    ai = nl.ndarray((P, W), dtype=nl.int32, buffer=nl.sbuf, name=nm("ai"))
    nisa.iota(ai, [[-1, W]], offset=-1, channel_multiplier=0)  # -1 - i
    nisa.tensor_tensor(ai, ai, p0i.ap(pattern=[[1, P], [0, W]], offset=0), nl.add)  # p0 - 1 - i
    nisa.tensor_scalar(ai, ai, op0=nl.bitwise_and, operand0=W - 1)
    af = nl.ndarray((P, W), dtype=nl.float32, buffer=nl.sbuf, name=nm("af"))
    nisa.tensor_copy(dst=af, src=ai)
    nisa.tensor_scalar(af, af, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=float(W - 1))
    # entry position >= 0: a_i >= W - p0
    a_ok = nl.ndarray((P, W), dtype=nl.float32, buffer=nl.sbuf, name=nm("a_ok"))
    wmp = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm("wmp"))
    nisa.tensor_scalar(wmp, p0, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=float(W))
    nisa.tensor_scalar(a_ok, af, op0=nl.greater_equal, operand0=wmp)
    # ---- the chunk's rows: K^T
    kvT = nl.ndarray((P, DC, n), dtype=nl.bfloat16, buffer=nl.sbuf, name=nm("kvT"))
    for j0 in range(0, n, P):
        jt = min(P, n - j0)
        kb = nl.ndarray((jt, d), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"kb{j0}"))
        nisa.dma_copy(dst=kb, src=kv_new[j0:j0 + jt, 0:d])
        _kT_blocks(kb, jt, d, kvT, j0, f"kvT{j0}")
    # ---- compressed latents: K^T [128, DC, Lc]
    if comp:
        cT = nl.ndarray((P, DC, Lc), dtype=nl.bfloat16, buffer=nl.sbuf, name=nm("cT"))
        for k0 in range(0, Lc, P):
            cb = nl.ndarray((P, d), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"cb{k0}"))
            nisa.dma_copy(dst=cb, src=ckv.ap(pattern=[[d, P], [1, d]], offset=k0 * d, scalar_offset=sl[0:1, 0:1]))
            _kT_blocks(cb, P, d, cT, k0, f"cT{k0}")
    for r0 in range(0, n, P):
        tt = min(P, n - r0)
        g = f"t{r0}"
        tf = nl.ndarray((tt, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_tf"))
        ti = nl.ndarray((tt, 1), dtype=nl.int32, buffer=nl.sbuf, name=nm(f"{g}_ti"))
        nisa.iota(ti, [[0, 1]], offset=r0, channel_multiplier=1)
        nisa.tensor_copy(dst=tf, src=ti)
        # q^T [128, DC, tt] bf16
        qb = nl.ndarray((tt, d), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_q"))
        nisa.dma_copy(dst=qb, src=q2[r0:r0 + tt, 0:d])
        qT = nl.ndarray((P, DC, tt), dtype=nl.bfloat16, buffer=nl.sbuf, name=nm(f"{g}_qT"))
        _kT_blocks(qb, tt, d, qT, 0, f"{g}_qT")
        # key segments: (K^T tile, column start, width, kind, natural-row source)
        jlo = max(0, r0 - W + 1)
        segs = [("ring", rT, 0, W)]
        for j0 in range(jlo - jlo % P, r0 + tt, P):
            segs.append(("rows", kvT, j0, min(P, n - j0)))
        if comp:
            for k0 in range(0, Lc, 4 * P):
                segs.append(("comp", cT, k0, min(4 * P, Lc - k0)))
        NK = sum(w for *_, w in segs)
        row = nl.ndarray((tt, NK), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_row"))
        c0 = 0
        for si, (kind, kT, k0, wdt) in enumerate(segs):
            ps = nl.ndarray((tt, wdt), dtype=nl.float32, buffer=nl.psum, name=nm(f"{g}_ps{si}"))
            for c in range(DC):
                nisa.nc_matmul(dst=ps, stationary=qT[0:P, c, 0:tt], moving=kT[0:P, c, k0:k0 + wdt], accumulate=c > 0)
            ok = nl.ndarray((tt, wdt), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_ok{si}"))
            if kind == "ring":  # a_i > t
                nisa.tensor_scalar(ok, af[0:tt, 0:W], op0=nl.greater, operand0=tf)
                nisa.tensor_tensor(ok, ok, a_ok[0:tt, 0:W], nl.multiply)
            elif kind == "rows":  # t - W < j <= t, j < nvalid
                ji = nl.ndarray((tt, wdt), dtype=nl.int32, buffer=nl.sbuf, name=nm(f"{g}_ji{si}"))
                nisa.iota(ji, [[1, wdt]], offset=k0, channel_multiplier=0)
                jf = nl.ndarray((tt, wdt), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_jf{si}"))
                nisa.tensor_copy(dst=jf, src=ji)
                nisa.tensor_scalar(ok, jf, op0=nl.less_equal, operand0=tf)
                lo = nl.ndarray((tt, wdt), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_lo{si}"))
                nisa.tensor_scalar(lo, jf, op0=nl.subtract, operand0=tf, op1=nl.greater, operand1=-float(W))
                nisa.tensor_tensor(ok, ok, lo, nl.multiply)
                nisa.tensor_scalar(lo, jf, op0=nl.less, operand0=nvf[0:tt, 0:1])
                nisa.tensor_tensor(ok, ok, lo, nl.multiply)
            else:
                mi = nl.ndarray((tt, wdt), dtype=nl.int32, buffer=nl.sbuf, name=nm(f"{g}_mi{si}"))
                nisa.dma_copy(dst=mi, src=sel[r0:r0 + tt, k0:k0 + wdt])  # ty: ignore[not-subscriptable]
                nisa.tensor_copy(dst=ok, src=mi)
            # masked = score * scale + (ok - 1) * 30000
            nisa.tensor_scalar(ok, ok, op0=nl.subtract, operand0=1.0, op1=nl.multiply, operand1=-NEG)
            nisa.scalar_tensor_tensor(dst=row[0:tt, c0:c0 + wdt], data=ps, op0=nl.multiply, operand0=scale,
                                      op1=nl.add, operand1=ok)
            c0 += wdt
        mx = nl.ndarray((tt, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_mx"))
        nisa.tensor_reduce(dst=mx, data=row, op=nl.maximum, axis=1)
        nmx = nl.ndarray((tt, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_nmx"))
        nisa.tensor_scalar(nmx, mx, op0=nl.multiply, operand0=-1.0)
        den = nl.ndarray((tt, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_den"))
        nisa.activation_reduce(row, op=nl.exp, data=row, bias=nmx, reduce_op=nl.add, reduce_res=den)
        es = nl.ndarray((tt, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_es"))
        nisa.activation(es, op=nl.exp, data=snk[0:tt, 0:1], bias=nmx)
        nisa.tensor_tensor(den, den, es, nl.add)
        nisa.reciprocal(dst=den, data=den)
        # padded rows: 0
        rv = nl.ndarray((tt, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_rv"))
        nisa.tensor_tensor(rv, tf, nvf[0:tt, 0:1], nl.less)
        nisa.tensor_tensor(den, den, rv, nl.multiply)
        # ---- P V: per 128-key block, P^T [keys, tt] (stationary) x keys [keys, d] fp32 (moving)
        po = nl.ndarray((tt, d), dtype=nl.float32, buffer=nl.psum, name=nm(f"{g}_po"))
        c0, first = 0, True
        for si, (kind, kT, k0, wdt) in enumerate(segs):
            for b0 in range(0, wdt, P):
                bw = min(P, wdt - b0)
                if kind == "ring":
                    kn = kr
                else:
                    kn = nl.ndarray((bw, d), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_kn{si}_{b0}"))
                    src = kv_new[k0 + b0:k0 + b0 + bw, 0:d] if kind == "rows" else \
                        ckv.ap(pattern=[[d, bw], [1, d]], offset=(k0 + b0) * d, scalar_offset=sl[0:1, 0:1])  # ty: ignore[missing-union-attribute]
                    nisa.dma_copy(dst=kn, src=src)
                pt = nl.ndarray((bw, tt), dtype=nl.float32, buffer=nl.psum, name=nm(f"{g}_pt{si}_{b0}"))
                nisa.nc_transpose(dst=pt, data=row[0:tt, c0 + b0:c0 + b0 + bw])
                pc = nl.ndarray((bw, tt), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_pc{si}_{b0}"))
                nisa.tensor_copy(dst=pc, src=pt)
                nisa.nc_matmul(dst=po, stationary=pc, moving=kn[0:bw, 0:d], accumulate=not first)
                first = False
            c0 += wdt
        o = nl.ndarray((tt, d), dtype=out.dtype, buffer=nl.sbuf, name=nm(f"{g}_o"))
        nisa.tensor_scalar(o, po, op0=nl.multiply, operand0=den)
        nisa.dma_copy(dst=out.reshape((n, d))[r0:r0 + tt, 0:d], src=o)
    return out
