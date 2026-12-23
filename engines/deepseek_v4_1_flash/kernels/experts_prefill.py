"""DeepSeek-V4.1 routed experts for a prefill chunk in NKI: on-device block metadata, then blockwise experts.

The design is engines/qwen3_6_35b_a3b/kernels/moe_prefill.py (T008 there): tokens are grouped into
128-token blocks by expert, so each expert's weights stream once per block instead of once per token
tile, and the metadata is built on device from the router's top-k indices without a sort:

* ``M[t, e]`` = 1 if token t picked expert e; ``rank[t, e]`` = earlier tokens that picked e (a strictly
  lower-triangular ones matmul over tokens, exact in fp32 PSUM); ``nb[e]`` = ceil(count / 128) and
  ``start[e]`` = blocks of the earlier experts (triangular matmuls over experts).
* Assignment (t, j), e = idx[t, j], lands in block ``start[e] + rank // 128`` at row ``rank % 128``. The
  slot id of the assignment is ``t * KS + j`` with KS = 8 >= K = 6 (a power of two, so the token is
  ``slot >> 3``); unused rows keep slot ``T * KS`` (out of range: gathers and stores skip them).
* ``block_to_expert[n]`` = experts whose blocks end at or before n; unused blocks get E (weight loads skip).

Differences from the qwen kernel: K = 6 routes padded to 8 slots per token, the clamped SwiGLU of
DeepSeek-V4 (gate min(., limit), up clipped to +-limit), the router weights as the per-token scale, no
shared expert (the program runs it as a separate linear), and LNC2 TP64 shapes (E = 384 experts of
inter 36 per rank, H = 5120). Returns this rank's routed partial [T, H] fp32.
"""
from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl

from engines.deepseek_v4_1_flash.kernels.scope import into, nm

P = 128
KS = 8  # slots per token


def _iota_f(shape, pattern, offset, cm, name):
    ti = nl.ndarray(shape, dtype=nl.int32, buffer=nl.sbuf, name=nm(f"{name}_i"))
    nisa.iota(ti, pattern, offset=offset, channel_multiplier=cm)
    tf = nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf, name=nm(name))
    nisa.tensor_copy(dst=tf, src=ti)
    return tf


def routing_metadata(idx, aff_k, T: int, K: int, E: int, tag: str = "md"):
    """idx [T, K] int32, aff_k [T, K] f32 (HBM) -> SBUF (slot_T [128, N], tok_T [128, N] int32,
    aff_T [128, N] f32, b2e [1, N] int32), N = T * K / 128 + E (column n = block n)."""
    assert T % P == 0 and E % P == 0 and (T * K) % P == 0 and K <= KS
    QT, QE = T // P, E // P
    N = T * K // P + E
    f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
    io_e = _iota_f((P, E), [[1, E]], 0, 0, f"{tag}_ioe")
    d_f = _iota_f((P, P), [[1, P]], 0, -1, f"{tag}_df")
    tri = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf, name=nm(f"{tag}_tri"))
    nisa.tensor_scalar(tri, d_f, op0=nl.greater, operand0=0.0)
    ones = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf, name=nm(f"{tag}_one"))
    nisa.memset(dst=ones, value=1.0)

    idx_f, aff_t, m_tiles = [], [], []
    for q in range(QT):
        ii = nl.ndarray((P, K), dtype=i32, buffer=nl.sbuf, name=nm(f"{tag}_ii{q}"))
        nisa.dma_copy(dst=ii, src=idx[q * P:(q + 1) * P, 0:K])
        fi = nl.ndarray((P, K), dtype=f32, buffer=nl.sbuf, name=nm(f"{tag}_if{q}"))
        nisa.tensor_copy(dst=fi, src=ii)
        idx_f.append(fi)
        af = nl.ndarray((P, K), dtype=f32, buffer=nl.sbuf, name=nm(f"{tag}_af{q}"))
        nisa.dma_copy(dst=af, src=aff_k[q * P:(q + 1) * P, 0:K])
        aff_t.append(af)
        m = nl.ndarray((P, E), dtype=f32, buffer=nl.sbuf, name=nm(f"{tag}_m{q}"))
        nisa.tensor_scalar(m, io_e, op0=nl.equal, operand0=fi[0:P, 0:1])
        for j in range(1, K):
            oh = nl.ndarray((P, E), dtype=f32, buffer=nl.sbuf, name=nm(f"{tag}_oh{q}_{j}"))
            nisa.tensor_scalar(oh, io_e, op0=nl.equal, operand0=fi[0:P, j:j + 1])
            nisa.tensor_tensor(m, m, oh, nl.add)
        mb = nl.ndarray((P, E), dtype=bf16, buffer=nl.sbuf, name=nm(f"{tag}_mb{q}"))
        nisa.tensor_copy(dst=mb, src=m)
        m_tiles.append(mb)

    nb_col, nb_bcast = [], []
    for qe in range(QE):
        ps = nl.ndarray((P, 1), dtype=f32, buffer=nl.psum)
        for q in range(QT):
            nisa.nc_matmul(dst=ps, stationary=m_tiles[q][0:P, qe * P:(qe + 1) * P], moving=ones[0:P, 0:1],
                           accumulate=q > 0)
        c = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf, name=nm(f"{tag}_c{qe}"))
        nisa.tensor_copy(dst=c, src=ps)
        nb = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf, name=nm(f"{tag}_nb{qe}"))
        nisa.tensor_scalar(nb, c, op0=nl.greater, operand0=0.0)
        for mth in range(1, QT):
            g = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf, name=nm(f"{tag}_g{qe}_{mth}"))
            nisa.tensor_scalar(g, c, op0=nl.greater, operand0=float(mth * P))
            nisa.tensor_tensor(nb, nb, g, nl.add)
        nbc = nl.ndarray((P, 1), dtype=bf16, buffer=nl.sbuf, name=nm(f"{tag}_nbc{qe}"))
        nisa.tensor_copy(dst=nbc, src=nb)
        nb_col.append(nbc)
        nbb = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf, name=nm(f"{tag}_nbb{qe}"))
        nisa.tensor_scalar(nbb, ones, op0=nl.multiply, operand0=nb)
        nb_bcast.append(nbb)

    starts = nl.ndarray((P, E), dtype=f32, buffer=nl.sbuf, name=nm(f"{tag}_st"))
    for e0 in range(0, E, 512):
        ne = min(512, E - e0)
        ps = nl.ndarray((P, ne), dtype=f32, buffer=nl.psum)
        for qe in range(QE):
            uf = _iota_f((P, ne), [[1, ne]], e0 - qe * P, -1, f"{tag}_u{e0}_{qe}")
            ub = nl.ndarray((P, ne), dtype=bf16, buffer=nl.sbuf, name=nm(f"{tag}_ub{e0}_{qe}"))
            nisa.tensor_scalar(ub, uf, op0=nl.greater, operand0=0.0)
            nisa.nc_matmul(dst=ps, stationary=nb_bcast[qe], moving=ub, accumulate=qe > 0)
        nisa.tensor_copy(dst=starts[0:P, e0:e0 + ne], src=ps)

    io_n = _iota_f((P, N), [[1, N]], 0, 0, f"{tag}_ion")
    le_tiles = []
    for qe in range(QE):
        ps = nl.ndarray((P, 1), dtype=f32, buffer=nl.psum)
        for qe2 in range(QE):
            lf = _iota_f((P, P), [[1, P]], (qe - qe2) * P, -1, f"{tag}_l{qe}_{qe2}")
            lb = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf, name=nm(f"{tag}_lb{qe}_{qe2}"))
            nisa.tensor_scalar(lb, lf, op0=nl.greater_equal, operand0=0.0)
            nisa.nc_matmul(dst=ps, stationary=lb, moving=nb_col[qe2], accumulate=qe2 > 0)
        end = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf, name=nm(f"{tag}_end{qe}"))
        nisa.tensor_copy(dst=end, src=ps)
        le = nl.ndarray((P, N), dtype=bf16, buffer=nl.sbuf, name=nm(f"{tag}_le{qe}"))
        nisa.tensor_scalar(le, io_n, op0=nl.greater_equal, operand0=end)
        le_tiles.append(le)
    b2e = nl.ndarray((1, N), dtype=i32, buffer=nl.sbuf, name=nm(f"{tag}_b2e"))
    for n0 in range(0, N, 512):
        nn = min(512, N - n0)
        ps = nl.ndarray((1, nn), dtype=f32, buffer=nl.psum)
        for qe in range(QE):
            nisa.nc_matmul(dst=ps, stationary=ones[0:P, 0:1], moving=le_tiles[qe][0:P, n0:n0 + nn],
                           accumulate=qe > 0)
        nisa.tensor_copy(dst=b2e[0:1, n0:n0 + nn], src=ps)

    slot_h = nl.ndarray((P * N, 1), dtype=i32, buffer=nl.hbm, name=nm(f"{tag}_sh"))
    aff_h = nl.ndarray((P * N, 1), dtype=f32, buffer=nl.hbm, name=nm(f"{tag}_ah"))
    pad_s = nl.ndarray((P, N), dtype=i32, buffer=nl.sbuf, name=nm(f"{tag}_ps"))
    nisa.memset(dst=pad_s, value=T * KS)
    nisa.dma_copy(dst=slot_h.reshape((P, N)), src=pad_s)
    pad_a = nl.ndarray((P, N), dtype=f32, buffer=nl.sbuf, name=nm(f"{tag}_pa"))
    nisa.memset(dst=pad_a, value=0.0)
    nisa.dma_copy(dst=aff_h.reshape((P, N)), src=pad_a)
    for q in range(QT):
        ps = nl.ndarray((P, E), dtype=f32, buffer=nl.psum)
        for kq in range(q + 1):
            nisa.nc_matmul(dst=ps, stationary=tri if kq == q else ones, moving=m_tiles[kq], accumulate=kq > 0)
        rank = nl.ndarray((P, E), dtype=f32, buffer=nl.sbuf, name=nm(f"{tag}_rk{q}"))
        nisa.tensor_copy(dst=rank, src=ps)
        rq = nl.ndarray((P, E), dtype=f32, buffer=nl.sbuf, name=nm(f"{tag}_rq{q}"))
        nisa.memset(dst=rq, value=0.0)
        for mth in range(1, q + 1):
            g = nl.ndarray((P, E), dtype=f32, buffer=nl.sbuf, name=nm(f"{tag}_rg{q}_{mth}"))
            nisa.tensor_scalar(g, rank, op0=nl.greater_equal, operand0=float(mth * P))
            nisa.tensor_tensor(rq, rq, g, nl.add)
        dest = nl.ndarray((P, E), dtype=f32, buffer=nl.sbuf, name=nm(f"{tag}_ds{q}"))
        nisa.tensor_scalar(dest, rq, op0=nl.multiply, operand0=float(-P))
        nisa.tensor_tensor(dest, dest, rank, nl.add)
        nisa.tensor_scalar(dest, dest, op0=nl.multiply, operand0=float(N))
        nisa.tensor_tensor(dest, dest, starts, nl.add)
        nisa.tensor_tensor(dest, dest, rq, nl.add)
        for j in range(K):
            oh = nl.ndarray((P, E), dtype=f32, buffer=nl.sbuf, name=nm(f"{tag}_so{q}_{j}"))
            nisa.tensor_scalar(oh, io_e, op0=nl.equal, operand0=idx_f[q][0:P, j:j + 1])
            nisa.tensor_tensor(oh, oh, dest, nl.multiply)
            dj = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf, name=nm(f"{tag}_dj{q}_{j}"))
            nisa.tensor_reduce(dst=dj, op=nl.add, data=oh, axis=1)
            di = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf, name=nm(f"{tag}_d{q}_{j}"))
            nisa.tensor_copy(dst=di, src=dj)
            sl = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf, name=nm(f"{tag}_sl{q}_{j}"))
            nisa.iota(sl, [[0, 1]], offset=q * P * KS + j, channel_multiplier=KS)
            nisa.dma_copy(dst=slot_h.ap(pattern=[[1, P], [1, 1]], offset=0, vector_offset=di, indirect_dim=0),  # dma-lint: allowed
                          src=sl)
            nisa.dma_copy(dst=aff_h.ap(pattern=[[1, P], [1, 1]], offset=0, vector_offset=di, indirect_dim=0),  # dma-lint: allowed
                          src=aff_t[q][0:P, j:j + 1])

    slot_T = nl.ndarray((P, N), dtype=i32, buffer=nl.sbuf, name=nm(f"{tag}_sT"))
    nisa.dma_copy(dst=slot_T, src=slot_h.reshape((P, N)))
    aff_T = nl.ndarray((P, N), dtype=f32, buffer=nl.sbuf, name=nm(f"{tag}_aT"))
    nisa.dma_copy(dst=aff_T, src=aff_h.reshape((P, N)))
    tok_T = nl.ndarray((P, N), dtype=i32, buffer=nl.sbuf, name=nm(f"{tag}_tT"))
    nisa.tensor_scalar(tok_T, slot_T, op0=nl.right_shift, operand0=KS.bit_length() - 1)
    return slot_T, tok_T, aff_T, b2e


def _expert_tile(xT, wgu, wd, scale, I: int, H: int, limit: float, tag, sg=None, sd=None):
    """One expert on P tokens: (scale * silu(min(g, limit)) * clip(u, +-limit)) @ d, as [P, H] fp32 SBUF.
    xT [P, J * P] (column j * P + r: x[tok_r, h = j * P + p]); wgu [P, J * 2I] (h = j * P + p); wd [I, H]."""
    J = H // P
    gu = nl.ndarray((P, 2 * I), dtype=nl.float32, buffer=nl.psum)
    for j in range(J):
        nisa.nc_matmul(dst=gu, stationary=xT[0:P, j * P:(j + 1) * P], moving=wgu[0:P, j * 2 * I:(j + 1) * 2 * I],
                       accumulate=j > 0)
    if sg is not None:  # per-output-channel scales [P, 2I] (rows broadcast)
        gsc = nl.ndarray((P, 2 * I), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_gsc"))
        nisa.tensor_tensor(gsc, gu, sg, nl.multiply)
        gu = gsc
    gs = nl.ndarray((P, I), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_gs"))
    nisa.tensor_scalar(gs, gu[0:P, 0:I], op0=nl.minimum, operand0=limit)
    nisa.activation(gs, op=nl.silu, data=gs)
    nisa.tensor_scalar(gs, gs, op0=nl.multiply, operand0=scale)
    up = nl.ndarray((P, I), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_up"))
    nisa.tensor_scalar(up, gu[0:P, I:2 * I], op0=nl.minimum, operand0=limit, op1=nl.maximum, operand1=-limit)
    act = nl.ndarray((P, I), dtype=nl.bfloat16, buffer=nl.sbuf, name=nm(f"{tag}_act"))
    nisa.tensor_tensor(act, gs, up, nl.multiply)
    tp = nl.ndarray((I, P), dtype=nl.bfloat16, buffer=nl.psum)
    nisa.nc_transpose(dst=tp, data=act)
    actT = nl.ndarray((I, P), dtype=wd.dtype if wd.dtype == nl.bfloat16 else nl.bfloat16, buffer=nl.sbuf,
                      name=nm(f"{tag}_aT"))
    nisa.tensor_copy(dst=actT, src=tp)
    out = nl.ndarray((P, H), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_o"))
    for g0 in range(0, H, 4 * 512):
        blocks = [(h0, min(512, H - h0)) for h0 in range(g0, min(H, g0 + 4 * 512), 512)]
        pss = [nl.ndarray((P, w), dtype=nl.float32, buffer=nl.psum) for _, w in blocks]
        for (h0, w), ps in zip(blocks, pss):
            nisa.nc_matmul(dst=ps, stationary=actT, moving=wd[0:I, h0:h0 + w], accumulate=False)
        for (h0, w), ps in zip(blocks, pss):
            if sd is None:
                nisa.tensor_copy(dst=out[0:P, h0:h0 + w], src=ps)
            else:
                nisa.tensor_tensor(out[0:P, h0:h0 + w], ps, sd[0:P, h0:h0 + w], nl.multiply)
    return out


@nki.jit
def ds_experts_prefill(x, idx, wt, w13, w2, limit: float = 10.0, s13=None, s2=None, out=None):
    """x [T, H] bf16 (post-norm), idx [T, K] int32, wt [T, K] fp32 (routing weights), w13 [E, H, 2I]
    ([gate I | up I] per row), w2 [E, I, H] -> this rank's routed partial [T, H] fp32, or written into
    the caller's bf16 / fp32 ``out``. T % 128 == 0.
    s13 [E, 2I] / s2 [E, H] fp32 (optional): per-output-channel scales, applied to each matmul result."""
    T, H = x.shape
    K = idx.shape[1]
    E, _, I2 = w13.shape
    I = I2 // 2
    J = H // P
    tag = "xp"
    slot_T, tok_T, aff_T, b2e = routing_metadata(idx, wt, T, K, E, f"{tag}_md")
    N = b2e.shape[1]
    routed = nl.ndarray((T * KS, H), dtype=nl.float32, buffer=nl.hbm, name=nm(f"{tag}_routed"))
    skip = nisa.oob_mode.skip
    # pads gather row T - 1 (finite data, weight 0; their stores are skipped by slot)
    tok_c = nl.ndarray((P, N), dtype=nl.int32, buffer=nl.sbuf, name=nm(f"{tag}_tokc"))
    nisa.tensor_scalar(tok_c, tok_T, op0=nl.minimum, operand0=T - 1)
    for n in range(N):
        t = f"{tag}_b{n}"
        e_sb = b2e[0:1, n:n + 1]
        wgu = nl.ndarray((P, J * I2), dtype=w13.dtype, buffer=nl.sbuf, name=nm(f"{t}_wgu"))
        nisa.dma_copy(dst=wgu, src=w13.ap(pattern=[[I2, P], [P * I2, J], [1, I2]], offset=0,  # dma-lint: allowed
                                          scalar_offset=e_sb), oob_mode=skip)
        wd = nl.ndarray((I, H), dtype=w2.dtype, buffer=nl.sbuf, name=nm(f"{t}_wd"))
        nisa.dma_copy(dst=wd, src=w2.ap(pattern=[[H, I], [1, H]], offset=0, scalar_offset=e_sb),  # dma-lint: allowed
                      oob_mode=skip)
        xg = nl.ndarray((P, H), dtype=x.dtype, buffer=nl.sbuf, name=nm(f"{t}_xg"))
        nisa.dma_copy(dst=xg, src=x.ap(pattern=[[H, P], [1, H]], offset=0, vector_offset=tok_c[0:P, n:n + 1],  # dma-lint: allowed
                                       indirect_dim=0), dge_mode=nisa.dge_mode.swdge)
        xT = nl.ndarray((P, J * P), dtype=x.dtype, buffer=nl.sbuf, name=nm(f"{t}_xT"))
        for j in range(J):  # column block j: h = j * P + p
            tp = nl.ndarray((P, P), dtype=x.dtype, buffer=nl.psum)
            nisa.nc_transpose(dst=tp, data=xg[0:P, j * P:(j + 1) * P])
            nisa.tensor_copy(dst=xT[0:P, j * P:(j + 1) * P], src=tp)
        sg = sd = None
        if s13 is not None:  # this block's expert's scales, broadcast over the 128 token partitions
            sg = nl.ndarray((P, I2), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{t}_sg"))
            nisa.dma_copy(dst=sg, src=s13.ap(pattern=[[0, P], [1, I2]], offset=0, scalar_offset=e_sb),  # dma-lint: allowed
                          oob_mode=skip)
            sd = nl.ndarray((P, H), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{t}_sd"))
            nisa.dma_copy(dst=sd, src=s2.ap(pattern=[[0, P], [1, H]], offset=0, scalar_offset=e_sb),  # ty: ignore[missing-union-attribute]  # dma-lint: allowed
                          oob_mode=skip)
        o = _expert_tile(xT, wgu, wd, aff_T[0:P, n:n + 1], I, H, limit, t, sg=sg, sd=sd)
        nisa.dma_copy(dst=routed.ap(pattern=[[H, P], [1, H]], offset=0, vector_offset=slot_T[0:P, n:n + 1],  # dma-lint: allowed
                                    indirect_dim=0), src=o, oob_mode=skip)
    y = into(out, (T, H), out.dtype if out is not None and out.dtype in (nl.bfloat16, nl.float32) else nl.float32)
    for q in range(T // P):
        t = f"{tag}_s{q}"
        acc = nl.ndarray((P, H), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{t}_acc"))
        nisa.dma_copy(dst=acc, src=routed.ap(pattern=[[KS * H, P], [1, H]], offset=q * P * KS * H))  # dma-lint: allowed
        for j in range(1, K):
            rr = nl.ndarray((P, H), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{t}_rr{j}"))
            nisa.dma_copy(dst=rr, src=routed.ap(pattern=[[KS * H, P], [1, H]], offset=(q * P * KS + j) * H))  # dma-lint: allowed
            nisa.tensor_tensor(acc, acc, rr, nl.add)
        if y.dtype != nl.float32:  # a bf16 program tensor: cast once in SBUF instead of an HBM copy after the kernel
            ob = nl.ndarray((P, H), dtype=y.dtype, buffer=nl.sbuf, name=nm(f"{t}_accb"))
            nisa.tensor_copy(dst=ob, src=acc)
            acc = ob
        nisa.dma_copy(dst=y[q * P:(q + 1) * P, 0:H], src=acc)  # dma-lint: allowed
    return y
