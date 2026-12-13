"""Qwen3.6-35B-A3B prefill MoE at TP8 / LNC1: router -> on-device block metadata -> blockwise experts.

Why not nkilib's ``moe_cte``: every TRN2 variant assumes two cores per program (LNC2). ``shard_on_block``
reads ``block_to_expert`` with stride 2 (``shard_id + 2 * i``) and ``shard_on_i`` exchanges partial
outputs with ``sendrecv(1 - shard_id)``, so at LNC1 the first skips half the blocks and the second has no
peer. This kernel keeps ``moe_cte``'s weight layout (``w_gu [E, H, 2, I]``, ``w_d [E, I, H]``, the export
layout the decode step already uses) and its metadata idea: tokens grouped into B-token blocks by
expert, so each expert's weights are streamed once per chunk instead of once per 128-token tile (T008).

Metadata (built on device from the router's top-k indices, no sort):

* ``M[t, e]`` = 1 if token t picked expert e (K compares against an iota row).
* ``rank[t, e]`` = number of earlier tokens that picked e: a strictly-lower-triangular ones matmul
  over the token axis (exact: 0/1 bf16 operands, fp32 PSUM).
* ``nb[e]`` = ceil(count[e] / B), ``start[e]`` = sum of nb over earlier experts (a triangular matmul).
* Assignment (t, j) with expert e = idx[t, j] goes to position ``start[e] * B + rank[t, e]``. Two
  indirect scatters write its slot id ``t * K + j`` and token id ``t`` there; unused positions keep the
  pad value (``T * K`` / ``T``, out of range, so the gathers skip them).
* ``block_to_expert[n]`` = number of experts whose block range ends at or before n, i.e. the expert
  owning block n; blocks past the last real one get ``E`` (out of range: the weight loads skip them).

The block count is the static bound ``N = T * K / B + E`` (sum of ceil(c_e / B) < T*K/B + E).
"""
from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl

P = 128


def routing_metadata(idx, T: int, K: int, E: int, B: int, tag: str = "md"):
    """idx [T, K] int32 (HBM) -> (slot_of_pos [N*B, 1], tok_of_pos [N*B, 1], block_to_expert [N, 1])
    int32 private HBM, N = T*K/B + E. B must be 128 (one partition tile per block)."""
    assert T % P == 0 and E % P == 0 and B == P and (T * K) % B == 0
    QT, QE = T // P, E // P
    N = T * K // B + E
    NB = N * B
    f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32

    # ---- constants: iota over experts (free axis), the token-axis triangles, the expert-axis triangles
    io_e = nl.ndarray((P, E), dtype=f32, buffer=nl.sbuf, name=f"{tag}_ioe")
    tmp_i = nl.ndarray((P, E), dtype=i32, buffer=nl.sbuf, name=f"{tag}_ioei")
    nisa.iota(tmp_i, [[1, E]], offset=0, channel_multiplier=0)
    nisa.tensor_copy(dst=io_e, src=tmp_i)
    # d[p, c] = c - p; strict lower (token t' = p before t = c) is d > 0
    d_i = nl.ndarray((P, P), dtype=i32, buffer=nl.sbuf, name=f"{tag}_di")
    nisa.iota(d_i, [[1, P]], offset=0, channel_multiplier=-1)
    d_f = nl.ndarray((P, P), dtype=f32, buffer=nl.sbuf, name=f"{tag}_df")
    nisa.tensor_copy(dst=d_f, src=d_i)
    tri = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf, name=f"{tag}_tri")
    nisa.tensor_scalar(tri, d_f, op0=nl.greater, operand0=0.0)
    ones = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf, name=f"{tag}_one")
    nisa.memset(dst=ones, value=1.0)

    # ---- one-hot rows per token tile: M_q [P, E] (bf16 0/1), and the per-j one-hots kept for the select
    idx_f = []
    m_tiles = []
    for q in range(QT):
        ii = nl.ndarray((P, K), dtype=i32, buffer=nl.sbuf, name=f"{tag}_ii{q}")
        nisa.dma_copy(dst=ii, src=idx[q * P:(q + 1) * P, 0:K])
        fi = nl.ndarray((P, K), dtype=f32, buffer=nl.sbuf, name=f"{tag}_if{q}")
        nisa.tensor_copy(dst=fi, src=ii)
        idx_f.append(fi)
        m = nl.ndarray((P, E), dtype=f32, buffer=nl.sbuf, name=f"{tag}_m{q}")
        nisa.tensor_scalar(m, io_e, op0=nl.equal, operand0=fi[0:P, 0:1])
        for j in range(1, K):
            oh = nl.ndarray((P, E), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(oh, io_e, op0=nl.equal, operand0=fi[0:P, j:j + 1])
            nisa.tensor_tensor(m, m, oh, nl.add)
        mb = nl.ndarray((P, E), dtype=bf16, buffer=nl.sbuf, name=f"{tag}_mb{q}")
        nisa.tensor_copy(dst=mb, src=m)
        m_tiles.append(mb)

    # ---- per-expert counts as columns [P, 1] per expert tile, then nb = ceil(c / B) = #{m: c > m*B}
    nb_cols = []
    for qe in range(QE):
        ps = nl.ndarray((P, 1), dtype=f32, buffer=nl.psum)
        for q in range(QT):
            nisa.nc_matmul(dst=ps, stationary=m_tiles[q][0:P, qe * P:(qe + 1) * P], moving=ones[0:P, 0:1],
                           accumulate=q > 0)
        c = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf, name=f"{tag}_c{qe}")
        nisa.tensor_copy(dst=c, src=ps)
        nb = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf, name=f"{tag}_nb{qe}")
        nisa.tensor_scalar(nb, c, op0=nl.greater, operand0=0.0)
        for mth in range(1, T // B):
            g = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(g, c, op0=nl.greater, operand0=float(mth * B))
            nisa.tensor_tensor(nb, nb, g, nl.add)
        # stationary for the start matmul: every column = nb (so every output row gets start[e])
        nbb = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf, name=f"{tag}_nbb{qe}")
        nisa.tensor_scalar(nbb, ones, op0=nl.multiply, operand0=nb)
        nb_cols.append(nbb)

    # ---- start[e] (exclusive) and end[e] (inclusive) broadcast to all P rows: [P, E]
    # U[e', e] = e' < e (strict) / e' <= e; e' = qe * P + p
    starts = nl.ndarray((P, E), dtype=f32, buffer=nl.sbuf, name=f"{tag}_st")
    ends = nl.ndarray((P, E), dtype=f32, buffer=nl.sbuf, name=f"{tag}_en")
    for incl, dst in ((False, starts), (True, ends)):
        for e0 in range(0, E, 512):
            ne = min(512, E - e0)
            ps = nl.ndarray((P, ne), dtype=f32, buffer=nl.psum)
            for qe in range(QE):
                ui = nl.ndarray((P, ne), dtype=i32, buffer=nl.sbuf)
                nisa.iota(ui, [[1, ne]], offset=e0 - qe * P, channel_multiplier=-1)  # e - e'
                uf = nl.ndarray((P, ne), dtype=f32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=uf, src=ui)
                ub = nl.ndarray((P, ne), dtype=bf16, buffer=nl.sbuf)
                nisa.tensor_scalar(ub, uf, op0=nl.greater_equal if incl else nl.greater, operand0=0.0)
                nisa.nc_matmul(dst=ps, stationary=nb_cols[qe], moving=ub, accumulate=qe > 0)
            nisa.tensor_copy(dst=dst[0:P, e0:e0 + ne], src=ps)

    # ---- pads, then the scatters: position = start[e] * B + rank[t, e]
    pad_s = nl.ndarray((P, NB // P), dtype=i32, buffer=nl.sbuf, name=f"{tag}_ps")
    nisa.memset(dst=pad_s, value=T * K)
    pad_t = nl.ndarray((P, NB // P), dtype=i32, buffer=nl.sbuf, name=f"{tag}_pt")
    nisa.memset(dst=pad_t, value=T)
    slot_of_pos = nl.ndarray((NB, 1), dtype=i32, buffer=nl.hbm, name=f"{tag}_sop")
    tok_of_pos = nl.ndarray((NB, 1), dtype=i32, buffer=nl.hbm, name=f"{tag}_top")
    nisa.dma_copy(dst=slot_of_pos.reshape((P, NB // P)), src=pad_s)
    nisa.dma_copy(dst=tok_of_pos.reshape((P, NB // P)), src=pad_t)

    for q in range(QT):
        ps = nl.ndarray((P, E), dtype=f32, buffer=nl.psum)
        for kq in range(q + 1):
            nisa.nc_matmul(dst=ps, stationary=tri if kq == q else ones, moving=m_tiles[kq], accumulate=kq > 0)
        pos = nl.ndarray((P, E), dtype=f32, buffer=nl.sbuf, name=f"{tag}_pos{q}")
        nisa.tensor_scalar(pos, starts, op0=nl.multiply, operand0=float(B))
        nisa.tensor_tensor(pos, pos, ps, nl.add)
        tok_i = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf, name=f"{tag}_tk{q}")
        nisa.iota(tok_i, [[0, 1]], offset=q * P, channel_multiplier=1)
        for j in range(K):
            oh = nl.ndarray((P, E), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(oh, io_e, op0=nl.equal, operand0=idx_f[q][0:P, j:j + 1])
            nisa.tensor_tensor(oh, oh, pos, nl.multiply)
            dj = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=dj, op=nl.add, data=oh, axis=1)
            di = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf, name=f"{tag}_d{q}_{j}")
            nisa.tensor_copy(dst=di, src=dj)
            sl = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf, name=f"{tag}_sl{q}_{j}")
            nisa.iota(sl, [[0, 1]], offset=q * P * K + j, channel_multiplier=K)
            nisa.dma_copy(dst=slot_of_pos.ap(pattern=[[1, P], [1, 1]], offset=0, vector_offset=di, indirect_dim=0),
                          src=sl)
            nisa.dma_copy(dst=tok_of_pos.ap(pattern=[[1, P], [1, 1]], offset=0, vector_offset=di, indirect_dim=0),
                          src=tok_i)

    # ---- block_to_expert[n] = #{e: end[e] <= n}
    b2e = nl.ndarray((N, 1), dtype=i32, buffer=nl.hbm, name=f"{tag}_b2e")
    for n0 in range(0, N, P):
        nn = min(P, N - n0)
        ni = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf)
        nisa.iota(ni, [[0, 1]], offset=n0, channel_multiplier=1)
        nf = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=nf, src=ni)
        le = nl.ndarray((P, E), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(le, ends, op0=nl.less_equal, operand0=nf)
        cnt = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=cnt, op=nl.add, data=le, axis=1)
        ci = nl.ndarray((P, 1), dtype=i32, buffer=nl.sbuf, name=f"{tag}_b{n0}")
        nisa.tensor_copy(dst=ci, src=cnt)
        nisa.dma_copy(dst=b2e[n0:n0 + nn, 0:1], src=ci[0:nn, 0:1])
    return slot_of_pos, tok_of_pos, b2e


def _xT(xg, tag):
    """xg [P tok, H] bf16 SBUF -> x^T [P, 16 * P]: column block j holds h = p * 16 + j (the gate-up
    weight rows each partition reads contiguously, 4 KB per partition per expert)."""
    H = xg.shape[1]
    J = H // P
    xT = nl.ndarray((P, J * P), dtype=xg.dtype, buffer=nl.sbuf, name=f"{tag}_xT")
    for j in range(J):
        tp = nl.ndarray((P, P), dtype=xg.dtype, buffer=nl.psum)
        nisa.nc_transpose(dst=tp, data=xg.ap(pattern=[[H, P], [J, P]], offset=j))
        nisa.tensor_copy(dst=xT[0:P, j * P:(j + 1) * P], src=tp)
    return xT


def _expert_tile(xT, wgu, wd, scale, I: int, H: int, tag):
    """One expert on P tokens: (scale * silu(x @ g) * (x @ u)) @ d.
    xT [P, J * P] (``_xT``); wgu [P, J * 2I] SBUF (partition p: rows h = p * J + j, each [gate I | up I]);
    wd [I, H] SBUF; scale [P, 1] f32 per token. x^T is the stationary operand and the weights move, so
    gate and up land side by side in one PSUM tile (J matmuls per expert, not 2J). Returns [P, H] bf16."""
    J = H // P
    gu = nl.ndarray((P, 2 * I), dtype=nl.float32, buffer=nl.psum)
    for j in range(J):
        nisa.nc_matmul(dst=gu, stationary=xT[0:P, j * P:(j + 1) * P], moving=wgu[0:P, j * 2 * I:(j + 1) * 2 * I],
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
    B = P
    slot_of_pos, tok_of_pos, b2e = routing_metadata(idx, T, K, E, B, f"{tag}_md")
    N = b2e.shape[0]
    aff_flat = aff_k.reshape((T * K, 1))
    routed = nl.ndarray((T * K, H), dtype=nl.bfloat16, buffer=nl.hbm, name=f"{tag}_routed")
    skip = nisa.oob_mode.skip

    for n in range(N):
        t = f"{tag}_b{n}"
        e_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf, name=f"{t}_e")
        nisa.dma_copy(dst=e_sb, src=b2e[n:n + 1, 0:1])
        sl = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf, name=f"{t}_sl")
        nisa.dma_copy(dst=sl, src=slot_of_pos[n * B:(n + 1) * B, 0:1])
        tk = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf, name=f"{t}_tk")
        nisa.dma_copy(dst=tk, src=tok_of_pos[n * B:(n + 1) * B, 0:1])
        # expert weights: one DMA each, 4 KB contiguous per partition; a pad block (e = E) is skipped
        wgu = nl.ndarray((P, J * 2 * I), dtype=w_gu.dtype, buffer=nl.sbuf, name=f"{t}_wgu")
        nisa.dma_copy(dst=wgu, src=w_gu.ap(pattern=[[J * 2 * I, P], [1, J * 2 * I]], offset=0, scalar_offset=e_sb),
                      oob_mode=skip)
        wd = nl.ndarray((I, H), dtype=w_d.dtype, buffer=nl.sbuf, name=f"{t}_wd")
        nisa.dma_copy(dst=wd, src=w_d.ap(pattern=[[H, I], [1, H]], offset=0, scalar_offset=e_sb), oob_mode=skip)
        # tokens and affinities; pad positions (token T, slot T*K) are out of range and skipped
        xg = nl.ndarray((P, H), dtype=x.dtype, buffer=nl.sbuf, name=f"{t}_x")
        nisa.dma_copy(dst=xg, src=x.ap(pattern=[[H, P], [1, H]], offset=0, vector_offset=tk, indirect_dim=0),
                      oob_mode=skip)
        af = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf, name=f"{t}_af")
        nisa.dma_copy(dst=af, src=aff_flat.ap(pattern=[[1, P], [1, 1]], offset=0, vector_offset=sl, indirect_dim=0),
                      oob_mode=skip)
        o = _expert_tile(_xT(xg, t), wgu, wd, af, I, H, t)
        nisa.dma_copy(dst=routed.ap(pattern=[[H, P], [1, H]], offset=0, vector_offset=sl, indirect_dim=0), src=o,
                      oob_mode=skip)

    # shared expert (dense, gated) + combine with the K routed rows of each token
    wsgu = nl.ndarray((P, J * 2 * I), dtype=w_sgu.dtype, buffer=nl.sbuf, name=f"{tag}_wsgu")
    nisa.dma_copy(dst=wsgu, src=w_sgu.reshape((P, J * 2 * I)))
    wsd = nl.ndarray((I, H), dtype=w_sd.dtype, buffer=nl.sbuf, name=f"{tag}_wsd")
    nisa.dma_copy(dst=wsd, src=w_sd)
    wsg = nl.ndarray((P, H), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_wsg")
    nisa.dma_copy(dst=wsg, src=w_sgate.ap(pattern=[[0, P], [1, H]], offset=0))
    y = nl.ndarray((T, H), dtype=nl.bfloat16, buffer=nl.hbm, name=f"{tag}_y")
    for q in range(T // P):
        t = f"{tag}_s{q}"
        xs = nl.ndarray((P, H), dtype=x.dtype, buffer=nl.sbuf, name=f"{t}_x")
        nisa.dma_copy(dst=xs, src=x[q * P:(q + 1) * P, 0:H])
        xf = nl.ndarray((P, H), dtype=nl.float32, buffer=nl.sbuf, name=f"{t}_xf")
        nisa.tensor_tensor(xf, xs, wsg, nl.multiply)
        sg = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf, name=f"{t}_sg")
        nisa.tensor_reduce(dst=sg, op=nl.add, data=xf, axis=1)
        nisa.activation(sg, op=nl.sigmoid, data=sg)
        sh = _expert_tile(_xT(xs, t), wsgu, wsd, sg, I, H, t)
        rr = nl.ndarray((P, K * H), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"{t}_rr")
        nisa.dma_copy(dst=rr, src=routed.reshape((T, K * H))[q * P:(q + 1) * P, 0:K * H])
        acc = nl.ndarray((P, H), dtype=nl.float32, buffer=nl.sbuf, name=f"{t}_acc")
        nisa.tensor_copy(dst=acc, src=sh)
        for j in range(K):
            nisa.tensor_tensor(acc, acc, rr[0:P, j * H:(j + 1) * H], nl.add)
        yo = nl.ndarray((P, H), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"{t}_y")
        nisa.tensor_copy(dst=yo, src=acc)
        nisa.dma_copy(dst=y[q * P:(q + 1) * P, 0:H], src=yo)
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
