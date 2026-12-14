"""Qwen3.6-35B-A3B prefill MoE at TP8 / LNC1: router -> on-device block metadata -> blockwise experts.

Why not nkilib's ``moe_cte``: every TRN2 variant assumes two cores per program (LNC2). ``shard_on_block``
reads ``block_to_expert`` with stride 2 (``shard_id + 2 * i``) and ``shard_on_i`` exchanges partial
outputs with ``sendrecv(1 - shard_id)``, so at LNC1 the first skips half the blocks and the second has no
peer. This kernel keeps ``moe_cte``'s weight layout (``w_gu [E, H, 2, I]``, ``w_d [E, I, H]``, the export
layout the decode step already uses) and its metadata idea: tokens grouped into 128-token blocks by
expert, so each expert's weights are streamed once per chunk instead of once per 128-token tile (T008).

Metadata (built on device from the router's top-k indices and affinities, no sort):

* ``M[t, e]`` = 1 if token t picked expert e (K compares against an iota row).
* ``rank[t, e]`` = number of earlier tokens that picked e: a strictly-lower-triangular ones matmul
  over the token axis (exact: 0/1 bf16 operands, fp32 PSUM).
* ``nb[e]`` = ceil(count[e] / 128), ``start[e]`` = sum of nb over earlier experts (triangular matmuls).
* Assignment (t, j) with expert e = idx[t, j] lands in block ``n = start[e] + rank // 128`` at row
  ``p = rank % 128``. The tables are stored block-transposed, ``[128, N]`` (column n = block n), so
  each loads in one DMA with N * 4 B rows and a block reads its column from SBUF: no per-block 4-byte
  loads. Two indirect scatters (one per assignment column j) write the slot id ``t * K + j`` and the
  affinity; unused rows keep slot ``T * K`` (token ``T``: out of range, so gathers and stores skip it)
  and affinity 0. The token id is ``slot >> log2(K)``.
* ``block_to_expert[n]`` = number of experts whose blocks end at or before n (a ones matmul over
  experts), i.e. the expert owning block n; blocks past the last real one get ``E`` (out of range: the
  weight loads skip them).

The block count is the static bound ``N = T * K / 128 + E`` (sum of ceil(c_e / 128) < T*K/128 + E).
"""
from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl

P = 128


def _iota_f(shape, pattern, offset, cm, name):
    """f32 SBUF iota (via int32): offset + cm * partition + pattern over the free axis."""
    ti = nl.ndarray(shape, dtype=nl.int32, buffer=nl.sbuf, name=f"{name}_i")
    nisa.iota(ti, pattern, offset=offset, channel_multiplier=cm)
    tf = nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf, name=name)
    nisa.tensor_copy(dst=tf, src=ti)
    return tf


def routing_metadata(idx, aff_k, T: int, K: int, E: int, tag: str = "md"):
    """idx [T, K] int32, aff_k [T, K] f32 (HBM) -> SBUF tables
    (slot_T [128, N] int32, tok_T [128, N] int32, aff_T [128, N] f32, b2e [1, N] int32), N = T*K/128 + E.
    Column n of a table is block n; b2e[0, n] is its expert (E for an unused block)."""
    assert T % P == 0 and E % P == 0 and (T * K) % P == 0 and K & (K - 1) == 0
    QT, QE = T // P, E // P
    N = T * K // P + E
    f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32

    io_e = _iota_f((P, E), [[1, E]], 0, 0, f"{tag}_ioe")
    d_f = _iota_f((P, P), [[1, P]], 0, -1, f"{tag}_df")                    # c - p
    tri = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf, name=f"{tag}_tri")  # token p before token c
    nisa.tensor_scalar(tri, d_f, op0=nl.greater, operand0=0.0)
    ones = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf, name=f"{tag}_one")
    nisa.memset(dst=ones, value=1.0)

    # ---- per token tile: indices, affinities, one-hot rows M_q [P, E]
    idx_f, aff_t, m_tiles = [], [], []
    for q in range(QT):
        ii = nl.ndarray((P, K), dtype=i32, buffer=nl.sbuf, name=f"{tag}_ii{q}")
        nisa.dma_copy(dst=ii, src=idx[q * P:(q + 1) * P, 0:K])
        fi = nl.ndarray((P, K), dtype=f32, buffer=nl.sbuf, name=f"{tag}_if{q}")
        nisa.tensor_copy(dst=fi, src=ii)
        idx_f.append(fi)
        af = nl.ndarray((P, K), dtype=f32, buffer=nl.sbuf, name=f"{tag}_af{q}")
        nisa.dma_copy(dst=af, src=aff_k[q * P:(q + 1) * P, 0:K])
        aff_t.append(af)
        m = nl.ndarray((P, E), dtype=f32, buffer=nl.sbuf, name=f"{tag}_m{q}")
        nisa.tensor_scalar(m, io_e, op0=nl.equal, operand0=fi[0:P, 0:1])
        for j in range(1, K):
            oh = nl.ndarray((P, E), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(oh, io_e, op0=nl.equal, operand0=fi[0:P, j:j + 1])
            nisa.tensor_tensor(m, m, oh, nl.add)
        mb = nl.ndarray((P, E), dtype=bf16, buffer=nl.sbuf, name=f"{tag}_mb{q}")
        nisa.tensor_copy(dst=mb, src=m)
        m_tiles.append(mb)

    # ---- per expert tile (experts on partitions): count -> nb = ceil(c / 128) = #{m: c > 128 m}
    nb_col, nb_bcast = [], []
    for qe in range(QE):
        ps = nl.ndarray((P, 1), dtype=f32, buffer=nl.psum)
        for q in range(QT):
            nisa.nc_matmul(dst=ps, stationary=m_tiles[q][0:P, qe * P:(qe + 1) * P], moving=ones[0:P, 0:1],
                           accumulate=q > 0)
        c = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf, name=f"{tag}_c{qe}")
        nisa.tensor_copy(dst=c, src=ps)
        nb = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf, name=f"{tag}_nb{qe}")
        nisa.tensor_scalar(nb, c, op0=nl.greater, operand0=0.0)
        for mth in range(1, QT):
            g = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(g, c, op0=nl.greater, operand0=float(mth * P))
            nisa.tensor_tensor(nb, nb, g, nl.add)
        nbc = nl.ndarray((P, 1), dtype=bf16, buffer=nl.sbuf, name=f"{tag}_nbc{qe}")
        nisa.tensor_copy(dst=nbc, src=nb)
        nb_col.append(nbc)
        nbb = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf, name=f"{tag}_nbb{qe}")  # every column = nb
        nisa.tensor_scalar(nbb, ones, op0=nl.multiply, operand0=nb)
        nb_bcast.append(nbb)

    # ---- start[e] (exclusive prefix over experts), broadcast to every token row: [P, E]
    starts = nl.ndarray((P, E), dtype=f32, buffer=nl.sbuf, name=f"{tag}_st")
    for e0 in range(0, E, 512):
        ne = min(512, E - e0)
        ps = nl.ndarray((P, ne), dtype=f32, buffer=nl.psum)
        for qe in range(QE):
            uf = _iota_f((P, ne), [[1, ne]], e0 - qe * P, -1, f"{tag}_u{e0}_{qe}")  # e - e'
            ub = nl.ndarray((P, ne), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_scalar(ub, uf, op0=nl.greater, operand0=0.0)
            nisa.nc_matmul(dst=ps, stationary=nb_bcast[qe], moving=ub, accumulate=qe > 0)
        nisa.tensor_copy(dst=starts[0:P, e0:e0 + ne], src=ps)

    # ---- block_to_expert as a row: b2e[n] = #{e: end[e] <= n}, end = start + nb, experts on partitions
    io_n = _iota_f((P, N), [[1, N]], 0, 0, f"{tag}_ion")
    le_tiles = []
    for qe in range(QE):
        ps = nl.ndarray((P, 1), dtype=f32, buffer=nl.psum)
        for qe2 in range(QE):  # end[e] = sum over e' <= e of nb[e'], e = qe*P + p (output partition)
            lf = _iota_f((P, P), [[1, P]], (qe - qe2) * P, -1, f"{tag}_l{qe}_{qe2}")  # e - e'
            lb = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_scalar(lb, lf, op0=nl.greater_equal, operand0=0.0)
            nisa.nc_matmul(dst=ps, stationary=lb, moving=nb_col[qe2], accumulate=qe2 > 0)
        end = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf, name=f"{tag}_end{qe}")
        nisa.tensor_copy(dst=end, src=ps)
        le = nl.ndarray((P, N), dtype=bf16, buffer=nl.sbuf, name=f"{tag}_le{qe}")
        nisa.tensor_scalar(le, io_n, op0=nl.greater_equal, operand0=end)
        le_tiles.append(le)
    b2e = nl.ndarray((1, N), dtype=i32, buffer=nl.sbuf, name=f"{tag}_b2e")
    for n0 in range(0, N, 512):
        nn = min(512, N - n0)
        ps = nl.ndarray((1, nn), dtype=f32, buffer=nl.psum)
        for qe in range(QE):
            nisa.nc_matmul(dst=ps, stationary=ones[0:P, 0:1], moving=le_tiles[qe][0:P, n0:n0 + nn],
                           accumulate=qe > 0)
        nisa.tensor_copy(dst=b2e[0:1, n0:n0 + nn], src=ps)

    # ---- scatter slot ids and affinities into the block-transposed tables (flat index p * N + n)
    slot_h = nl.ndarray((P * N, 1), dtype=i32, buffer=nl.hbm, name=f"{tag}_sh")
    aff_h = nl.ndarray((P * N, 1), dtype=f32, buffer=nl.hbm, name=f"{tag}_ah")
    pad_s = nl.ndarray((P, N), dtype=i32, buffer=nl.sbuf, name=f"{tag}_ps")
    nisa.memset(dst=pad_s, value=T * K)
    nisa.dma_copy(dst=slot_h.reshape((P, N)), src=pad_s)
    pad_a = nl.ndarray((P, N), dtype=f32, buffer=nl.sbuf, name=f"{tag}_pa")
    nisa.memset(dst=pad_a, value=0.0)
    nisa.dma_copy(dst=aff_h.reshape((P, N)), src=pad_a)
    for q in range(QT):
        ps = nl.ndarray((P, E), dtype=f32, buffer=nl.psum)
        for kq in range(q + 1):
            nisa.nc_matmul(dst=ps, stationary=tri if kq == q else ones, moving=m_tiles[kq], accumulate=kq > 0)
        rank = nl.ndarray((P, E), dtype=f32, buffer=nl.sbuf, name=f"{tag}_rk{q}")
        nisa.tensor_copy(dst=rank, src=ps)
        rq = nl.ndarray((P, E), dtype=f32, buffer=nl.sbuf, name=f"{tag}_rq{q}")  # rank // 128
        nisa.memset(dst=rq, value=0.0)
        for mth in range(1, q + 1):  # rank < (q + 1) * 128 in token tile q
            g = nl.ndarray((P, E), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(g, rank, op0=nl.greater_equal, operand0=float(mth * P))
            nisa.tensor_tensor(rq, rq, g, nl.add)
        # dest = (rank - 128 rq) * N + start + rq
        dest = nl.ndarray((P, E), dtype=f32, buffer=nl.sbuf, name=f"{tag}_ds{q}")
        nisa.tensor_scalar(dest, rq, op0=nl.multiply, operand0=float(-P))
        nisa.tensor_tensor(dest, dest, rank, nl.add)
        nisa.tensor_scalar(dest, dest, op0=nl.multiply, operand0=float(N))
        nisa.tensor_tensor(dest, dest, starts, nl.add)
        nisa.tensor_tensor(dest, dest, rq, nl.add)
        for j in range(K):
            oh = nl.ndarray((P, E), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(oh, io_e, op0=nl.equal, operand0=idx_f[q][0:P, j:j + 1])
            nisa.tensor_tensor(oh, oh, dest, nl.multiply)
            dj = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=dj, op=nl.add, data=oh, axis=1)
            di = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf, name=f"{tag}_d{q}_{j}")
            nisa.tensor_copy(dst=di, src=dj)
            sl = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf, name=f"{tag}_sl{q}_{j}")
            nisa.iota(sl, [[0, 1]], offset=q * P * K + j, channel_multiplier=K)
            # one 4-byte element per partition: inherent to a scatter, 2 * T*K/128 of them per chunk
            nisa.dma_copy(dst=slot_h.ap(pattern=[[1, P], [1, 1]], offset=0, vector_offset=di, indirect_dim=0),  # dma-lint: allowed
                          src=sl)
            nisa.dma_copy(dst=aff_h.ap(pattern=[[1, P], [1, 1]], offset=0, vector_offset=di, indirect_dim=0),  # dma-lint: allowed
                          src=aff_t[q][0:P, j:j + 1])

    slot_T = nl.ndarray((P, N), dtype=i32, buffer=nl.sbuf, name=f"{tag}_sT")
    nisa.dma_copy(dst=slot_T, src=slot_h.reshape((P, N)))
    aff_T = nl.ndarray((P, N), dtype=f32, buffer=nl.sbuf, name=f"{tag}_aT")
    nisa.dma_copy(dst=aff_T, src=aff_h.reshape((P, N)))
    tok_T = nl.ndarray((P, N), dtype=i32, buffer=nl.sbuf, name=f"{tag}_tT")
    nisa.tensor_scalar(tok_T, slot_T, op0=nl.right_shift, operand0=K.bit_length() - 1)
    return slot_T, tok_T, aff_T, b2e


def _xT_chunk(x, T: int, H: int, tag):
    """x [T, H] bf16 HBM -> SBUF [P, J * T]: column j * T + t holds x[t, h = p * J + j] (``_xT``'s
    order, every token of the chunk). 16 PE transposes per 128 tokens, once per chunk."""
    J = H // P
    xT = nl.ndarray((P, J * T), dtype=x.dtype, buffer=nl.sbuf, name=f"{tag}_xTc")
    for q in range(T // P):
        xs = nl.ndarray((P, H), dtype=x.dtype, buffer=nl.sbuf, name=f"{tag}_xc{q}")
        nisa.dma_copy(dst=xs, src=x[q * P:(q + 1) * P, 0:H])  # dma-lint: allowed (T / 128 loads of 512 KB)
        for j in range(J):
            tp = nl.ndarray((P, P), dtype=x.dtype, buffer=nl.psum)
            nisa.nc_transpose(dst=tp, data=xs.ap(pattern=[[H, P], [J, P]], offset=j))
            nisa.tensor_copy(dst=xT[0:P, j * T + q * P:j * T + (q + 1) * P], src=tp)
    return xT


def _block_xT(xT_all, tok_f, n: int, ones_f, ident_f, T: int, J: int, tag):
    """Block n's x^T [P, J * P] gathered from the chunk's x^T in SBUF (GpSimd, no DMA, no transposes):
    column j * P + r = xT_all column j * T + tok[r]. tok[r] is row r of block n (pads clamped to a
    valid token: their affinity is 0 and their store is skipped). The token ids reach every partition
    by one fp32 matmul: ones^T @ diag(tok) (exact for ids < 2^24)."""
    dg = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_dg")
    nisa.tensor_scalar(dg, ident_f, op0=nl.multiply, operand0=tok_f[0:P, n:n + 1])
    tb = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=tb, stationary=ones_f, moving=dg)
    gi = nl.ndarray((P, J * P), dtype=nl.uint32, buffer=nl.sbuf, name=f"{tag}_gi")
    for j in range(J):
        nisa.tensor_scalar(gi[0:P, j * P:(j + 1) * P], tb, op0=nl.add, operand0=float(j * T))
    xT = nl.ndarray((P, J * P), dtype=xT_all.dtype, buffer=nl.sbuf, name=f"{tag}_xT")
    nisa.nc_n_gather(dst=xT, data=xT_all, indices=gi)
    return xT


def _expert_tile(xT, wgu, wd, scale, I: int, H: int, tag, xs: int = P, xo: int = 0):
    """One expert on P tokens: (scale * silu(x @ g) * (x @ u)) @ d.
    xT [P, J * P] (``_xT``); wgu [P, J * 2I] SBUF (partition p: rows h = p * J + j, each [gate I | up I]);
    wd [I, H] SBUF; scale [P, 1] f32 per token. x^T is the stationary operand and the weights move, so
    gate and up land side by side in one PSUM tile (J matmuls per expert, not 2J). Returns [P, H] bf16."""
    J = H // P
    gu = nl.ndarray((P, 2 * I), dtype=nl.float32, buffer=nl.psum)
    for j in range(J):
        nisa.nc_matmul(dst=gu, stationary=xT[0:P, j * xs + xo:j * xs + xo + P], moving=wgu[0:P, j * 2 * I:(j + 1) * 2 * I],
                       accumulate=j > 0)
    gs = nl.ndarray((P, I), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_gs")
    nisa.activation(gs, op=nl.silu, data=gu[0:P, 0:I])
    nisa.tensor_scalar(gs, gs, op0=nl.multiply, operand0=scale)
    act = nl.ndarray((P, I), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"{tag}_act")
    nisa.tensor_tensor(act, gs, gu[0:P, I:2 * I], nl.multiply)
    tp = nl.ndarray((I, P), dtype=nl.bfloat16, buffer=nl.psum)
    nisa.nc_transpose(dst=tp, data=act)
    actT = nl.ndarray((I, P), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"{tag}_aT")
    nisa.tensor_copy(dst=actT, src=tp)
    out = nl.ndarray((P, H), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"{tag}_o")
    for h0 in range(0, H, 512):
        ps = nl.ndarray((P, 512), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=ps, stationary=actT, moving=wd[0:I, h0:h0 + 512])
        nisa.tensor_copy(dst=out[0:P, h0:h0 + 512], src=ps)
    return out


def moe_prefill_experts(x, idx, aff_k, w_gu, w_d, w_sgu, w_sd, w_sgate, tag: str = "mp"):
    """Routed top-K experts (blockwise, each expert's weights read once per block) + the gated shared
    expert, for a chunk of T tokens. Returns this rank's partial [T, H] bf16 (private HBM).

    x [T, H] bf16 (post-norm), idx [T, K] int32, aff_k [T, K] f32 (renormalised top-K affinities),
    w_gu [E, H, 2, I], w_d [E, I, H], w_sgu [H, 2I] (gate | up), w_sd [I, H], w_sgate [1, H] f32."""
    T, H = x.shape
    K = idx.shape[1]
    E, _, _, I = w_gu.shape
    J = H // P
    slot_T, tok_T, aff_T, b2e = routing_metadata(idx, aff_k, T, K, E, f"{tag}_md")
    N = b2e.shape[1]
    routed = nl.ndarray((T * K, H), dtype=nl.bfloat16, buffer=nl.hbm, name=f"{tag}_routed")
    skip = nisa.oob_mode.skip

    # Per block: the expert's weights (the floor bytes; 4 KB / partition), its tokens' rows (4 KB each,
    # pads skipped) and the store of its rows (4 KB each). Four large DMAs per block are inherent to a
    # blockwise MoE; everything per-block that is small comes from the SBUF tables.
    # x^T for the whole chunk once (SBUF), token ids as clamped fp32, and the broadcast-matmul constants
    xT_all = _xT_chunk(x, T, H, tag)
    tok_f = nl.ndarray((P, N), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_tokf")
    nisa.tensor_copy(dst=tok_f, src=tok_T)
    nisa.tensor_scalar(tok_f, tok_f, op0=nl.minimum, operand0=float(T - 1))
    ones_f = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_onef")
    nisa.memset(dst=ones_f, value=1.0)
    d_f = _iota_f((P, P), [[1, P]], 0, -1, f"{tag}_idf")  # c - p
    ident_f = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_idn")
    nisa.tensor_scalar(ident_f, d_f, op0=nl.equal, operand0=0.0)

    for n in range(N):
        t = f"{tag}_b{n}"
        e_sb = b2e[0:1, n:n + 1]
        wgu = nl.ndarray((P, J * 2 * I), dtype=w_gu.dtype, buffer=nl.sbuf, name=f"{t}_wgu")
        nisa.dma_copy(dst=wgu, src=w_gu.ap(pattern=[[J * 2 * I, P], [1, J * 2 * I]], offset=0,  # dma-lint: allowed
                                           scalar_offset=e_sb), oob_mode=skip)
        wd = nl.ndarray((I, H), dtype=w_d.dtype, buffer=nl.sbuf, name=f"{t}_wd")
        nisa.dma_copy(dst=wd, src=w_d.ap(pattern=[[H, I], [1, H]], offset=0, scalar_offset=e_sb),  # dma-lint: allowed
                      oob_mode=skip)
        xTb = _block_xT(xT_all, tok_f, n, ones_f, ident_f, T, J, t)
        o = _expert_tile(xTb, wgu, wd, aff_T[0:P, n:n + 1], I, H, t)
        nisa.dma_copy(dst=routed.ap(pattern=[[H, P], [1, H]], offset=0, vector_offset=slot_T[0:P, n:n + 1],  # dma-lint: allowed
                                    indirect_dim=0), src=o, oob_mode=skip)

    # shared expert (dense, gated) + combine with the K routed rows of each token
    wsgu = nl.ndarray((P, J * 2 * I), dtype=w_sgu.dtype, buffer=nl.sbuf, name=f"{tag}_wsgu")
    nisa.dma_copy(dst=wsgu, src=w_sgu.reshape((P, J * 2 * I)))
    wsd = nl.ndarray((I, H), dtype=w_sd.dtype, buffer=nl.sbuf, name=f"{tag}_wsd")
    nisa.dma_copy(dst=wsd, src=w_sd)
    wsg = nl.ndarray((P, H), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_wsg")
    nisa.dma_copy(dst=wsg, src=w_sgate.ap(pattern=[[0, P], [1, H]], offset=0))
    y = nl.ndarray((T, H), dtype=nl.bfloat16, buffer=nl.hbm, name=f"{tag}_y")
    for q in range(T // P):  # 3 DMAs per 128 tokens, rows of 4-32 KB
        t = f"{tag}_s{q}"
        xs = nl.ndarray((P, H), dtype=x.dtype, buffer=nl.sbuf, name=f"{t}_x")
        nisa.dma_copy(dst=xs, src=x[q * P:(q + 1) * P, 0:H])  # dma-lint: allowed
        xf = nl.ndarray((P, H), dtype=nl.float32, buffer=nl.sbuf, name=f"{t}_xf")
        nisa.tensor_tensor(xf, xs, wsg, nl.multiply)
        sg = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf, name=f"{t}_sg")
        nisa.tensor_reduce(dst=sg, op=nl.add, data=xf, axis=1)
        nisa.activation(sg, op=nl.sigmoid, data=sg)
        sh = _expert_tile(xT_all, wsgu, wsd, sg, I, H, t, xs=T, xo=q * P)
        rr = nl.ndarray((P, K * H), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"{t}_rr")
        nisa.dma_copy(dst=rr, src=routed.reshape((T, K * H))[q * P:(q + 1) * P, 0:K * H])  # dma-lint: allowed
        acc = nl.ndarray((P, H), dtype=nl.float32, buffer=nl.sbuf, name=f"{t}_acc")
        nisa.tensor_copy(dst=acc, src=sh)
        for j in range(K):
            nisa.tensor_tensor(acc, acc, rr[0:P, j * H:(j + 1) * H], nl.add)
        yo = nl.ndarray((P, H), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"{t}_y")
        nisa.tensor_copy(dst=yo, src=acc)
        nisa.dma_copy(dst=y[q * P:(q + 1) * P, 0:H], src=yo)  # dma-lint: allowed
    return y


def moe_prefill(x, router_w, router_b, w_gu, w_d, w_sgu, w_sd, w_sgate, top_k: int = 8, tag: str = "mp"):
    """Router (softmax, top-k, renormalised; nkilib router_topk with the [T, k] affinities stored
    directly) + ``moe_prefill_experts``. x [T, H] bf16 post-norm. Returns the [T, H] bf16 rank partial."""
    from nkilib.core.router_topk.router_topk import router_topk
    from nkilib.core.utils.common_types import RouterActFnType

    from usmith.kernels.nki_utils import private_shared_hbm, sbuf_name_scope

    T = x.shape[0]
    E = router_w.shape[1]
    logits = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.hbm, name=f"{tag}_rl")
    aff = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.hbm, name=f"{tag}_ra")
    idx = nl.ndarray((T, top_k), dtype=nl.int32, buffer=nl.hbm, name=f"{tag}_ri")
    aff_k = nl.ndarray((T, top_k), dtype=nl.float32, buffer=nl.hbm, name=f"{tag}_rk")
    with private_shared_hbm(), sbuf_name_scope(f"{tag}_rt_"):
        router_topk(x=x, w=router_w, w_bias=router_b, router_logits=logits, expert_affinities=aff,
                    expert_index=idx, act_fn=RouterActFnType.SOFTMAX, k=top_k, x_hbm_layout=1, x_sb_layout=0,
                    router_pre_norm=True, norm_topk_prob=True, return_eager_affi=True,
                    expert_affinities_eager_out=aff_k, skip_store_expert_affinities=True,
                    skip_store_router_logits=True)
    return moe_prefill_experts(x, idx, aff_k, w_gu, w_d, w_sgu, w_sd, w_sgate, tag), idx


@nki.jit
def moe_prefill_kernel(x, router_w, router_b, w_gu, w_d, w_sgu, w_sd, w_sgate, top_k: int):
    """NEFF entry for the prefill-only MoE block: returns (y [T, H] bf16, idx [T, k] int32)."""
    T, H = x.shape
    y, idx = moe_prefill(x, router_w, router_b, w_gu, w_d, w_sgu, w_sd, w_sgate, top_k)
    y_out = nl.ndarray((T, H), dtype=nl.bfloat16, buffer=nl.shared_hbm, name="y_out")  # hbm-lint: allowed (NEFF entry argument)
    i_out = nl.ndarray((T, top_k), dtype=nl.int32, buffer=nl.shared_hbm, name="i_out")  # hbm-lint: allowed (NEFF entry argument)
    for q in range(T // P):
        s = nl.ndarray((P, H), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"yo{q}")
        nisa.dma_copy(dst=s, src=y[q * P:(q + 1) * P, 0:H])
        nisa.dma_copy(dst=y_out[q * P:(q + 1) * P, 0:H], src=s)
        si = nl.ndarray((P, top_k), dtype=nl.int32, buffer=nl.sbuf, name=f"io{q}")
        nisa.dma_copy(dst=si, src=idx[q * P:(q + 1) * P, 0:top_k])
        nisa.dma_copy(dst=i_out[q * P:(q + 1) * P, 0:top_k], src=si)
    return y_out, i_out
