# SPDX-License-Identifier: Apache-2.0
"""Ragged paged attention for a mixed step: the prefill chunk and the decode rows in one loop.

Ported from the vllm-neuron fork (jlonge4/vllm-neuron, branch ``mixed-fused-attn``,
``vllm_neuron/functional/attention/ragged_attention.py`` at e9561ca), where it runs the Llama mixed
step. The tiling, the fold structure, the masks and the interleaved chunk/decode streams are that
kernel's. Changes for Qwen3.6-35B-A3B at TP8 / LNC1:

* head_dim 256: every ``[D, ...]`` operand with D on partitions (Q^T, K^T, O^T, the V transposes) is
  two 128-partition halves; QK accumulates over the halves in PSUM, PV writes one O^T half per bank.
* one kv head per rank, page size 32: the cache ``[rows, D]`` viewed as ``[rows / 32, 32 * D]`` is the
  block view, and a block id is the engine's page id (no ``* Nkv + kv_head``).
* LNC1: no two-core split (the fork's ``my_qbs`` / alternate tiles).
* static row layout instead of indirect Q gathers: chunk rows are ``q_c [C, Hq * D]`` (token t, head h at
  columns h * D); decode items are packed by the caller into 128-row tiles (``pack_decode_q``), item b's
  Hq heads at rows ``b * r .. b * r + Hq`` (r = 128 / G), every other row zero.
* the softmax scale is applied when Q^T leaves PSUM (the caller passes unscaled q).

The work tables (page ids per fold, row positions) are built once per step on device by
``ragged_tables`` from the engine's own inputs (``block_table`` of the chunk's sequence,
``block_tables`` of the decode rows, ``positions_c`` / ``positions_d``) and shared by every attention
layer of the step.

Every query row sees the keys at positions ``<= its own position`` of its own sequence, read from the
cache through the sequence's page table: the caller writes every new K/V row (chunk and decode) into
the cache before the call.
"""
from __future__ import annotations

import nki.isa as nisa
import nki.language as nl

NEG = -30000.0
MAX_NBF = 128  # KV blocks per fold at most (one block per partition)
SC = 512  # score columns per QK matmul (one PSUM bank of fp32)
P_ROWS = 128  # query rows per tile
HP = 128  # partitions per head_dim half
DEC_FOLD_KEYS = 3072  # keys per decode fold at most (fp32 scores leave PSUM banks free)
KT_MAX = 24  # 128-key tiles per chunk fold at most (fp32 scores fit 12 KB of SBUF per row)
BIG = float(1 << 24)  # position of an unused decode row: sees every key; its output is discarded


# ------------------------------------------------------------------ static plan (host side, traced ints)
def fold_shape(nblocks: int, max_nbf: int = MAX_NBF):
    """Fewest folds of at most ``max_nbf`` blocks; fold size a multiple of 16 (at least 16)."""
    nblocks = max(1, nblocks)
    nf = max(1, -(-nblocks // max_nbf))
    per = -(-nblocks // nf)  # blocks per fold
    return nf, -(-per // 16) * 16


def dec_max_nbf(block_size: int) -> int:
    """KV blocks per decode fold at most: a multiple of 16, at most ``MAX_NBF``."""
    return max(16, min(MAX_NBF, DEC_FOLD_KEYS // block_size) // 16 * 16)


def dec_groups_for(bsz: int, hq: int) -> int:
    """Decode items per 128-row tile: the smallest power of two >= B (at most 128 / Hq), so a step with
    few decode rows does not load KV for empty groups."""
    g = 1
    while g < bsz and g * 2 * hq <= P_ROWS:
        g *= 2
    return g


def plan(chunk: int, prior_bucket: int, bsz: int, dec_ctx: int, hq: int, block_size: int):
    """The kernel's static ints for a C-row chunk after at most ``prior_bucket`` cached tokens and B decode
    rows whose positions stay below ``dec_ctx``."""
    assert chunk % P_ROWS == 0 and chunk > 0 and bsz >= 1
    chunk_folds, chunk_nbf = fold_shape(-(-(prior_bucket + chunk) // block_size))
    G = dec_groups_for(bsz, hq)
    assert P_ROWS // G >= hq and (P_ROWS // G) % hq == 0, "a decode group holds the q heads of one kv head"
    dec_folds, dec_nbf = fold_shape(-(-dec_ctx // block_size), dec_max_nbf(block_size))
    return {"chunk": chunk, "chunk_prior": prior_bucket, "chunk_folds": chunk_folds, "chunk_nbf": chunk_nbf,
            "bsz": bsz, "n_dec_tiles": -(-bsz // G), "dec_groups": G, "dec_folds": dec_folds, "dec_nbf": dec_nbf}


# ------------------------------------------------------------------ decode tiles
def _dec_tile_steps(w, G, nfolds, NBF, q_dec, k_blk, v_blk, qpos, kvblk, out_dec, keypos, scale):
    """Attention of decode tile ``w``: ``G`` items of ``128 / G`` rows (a generator; the fork's
    ``_tile_steps`` with S = 1). Group ``g`` attends to its own pages: ``kvblk`` row ``w * NBF + b``,
    column ``g * nfolds + fold`` is page ``fold * NBF + b`` of item g's table. Keys of a fold are in
    (offset-in-page, page) order: free index ``f = t * NBF + b`` is key ``(fold * NBF + b) * BS + t``.
    QK: a group's Q^T columns (zero elsewhere) against its K^T, accumulated over the groups and the two
    head_dim halves into one score tile. Softmax and PV per fold (split-K), folds combined at the end."""
    D = q_dec.shape[1]
    DH = D // HP
    BS = k_blk.shape[1] // D
    FK = BS * NBF
    W = P_ROWS
    r = P_ROWS // G
    rows = w * P_ROWS
    q_sb = nl.ndarray((P_ROWS, D), dtype=q_dec.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=q_sb, src=q_dec[rows:rows + P_ROWS, 0:D])
    pp = nl.ndarray((P_ROWS, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=pp, src=qpos[rows:rows + P_ROWS, 0:1])
    qt = []  # per half: [HP, G * 128], group g's rows at columns g * 128 + g * r .. + r, zero elsewhere
    for h in range(DH):
        qT_ps = nl.ndarray((HP, P_ROWS), dtype=q_dec.dtype, buffer=nl.psum)
        nisa.nc_transpose(dst=qT_ps, data=q_sb[0:P_ROWS, h * HP:(h + 1) * HP])
        t = nl.ndarray((HP, G * P_ROWS), dtype=q_dec.dtype, buffer=nl.sbuf)
        if G > 1:
            nisa.memset(dst=t, value=0.0)
        for g in range(G):
            nisa.activation(dst=t[0:HP, g * P_ROWS + g * r:g * P_ROWS + (g + 1) * r], op=nl.copy,
                            data=qT_ps[0:HP, g * r:(g + 1) * r], scale=scale)
        qt.append(t)

    ids = nl.ndarray((NBF, G * nfolds), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=ids, src=kvblk[w * NBF:(w + 1) * NBF, 0:G * nfolds])

    def blocks(g, fo):
        return ids[0:NBF, g * nfolds + fo:g * nfolds + fo + 1]

    def k_fold(g, fo):
        """K^T of group g's fold, per head_dim half: [HP, FK] in (offset, page) key order."""
        bidx = blocks(g, fo).view(nl.uint32)
        halves = []
        for h in range(DH):
            kT = nl.ndarray((HP, 1, BS, NBF), dtype=k_blk.dtype, buffer=nl.sbuf)
            nisa.dma_transpose(
                dst=kT,
                src=k_blk.ap(pattern=[[BS * D, NBF], [1, 1], [D, BS], [1, HP]], offset=h * HP,
                             vector_offset=bidx, indirect_dim=0),
                axes=(3, 1, 2, 0), dge_mode=nisa.dge_mode.swdge,
            )
            halves.append(kT.reshape((HP, FK)))
        return halves

    m_all = nl.ndarray((P_ROWS, nfolds), dtype=nl.float32, buffer=nl.sbuf)
    l_all = nl.ndarray((P_ROWS, nfolds), dtype=nl.float32, buffer=nl.sbuf)
    oT_all = [nl.ndarray((HP, nfolds * W), dtype=nl.float32, buffer=nl.sbuf) for _ in range(DH)]
    TB = SC // P_ROWS  # P^T transposes per PSUM tile
    for fo in range(nfolds):  # dma-lint: allowed (per-fold page gathers, 8 KB+ rows)
        qrel = nl.ndarray((P_ROWS, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=qrel, data=pp, op0=nl.subtract, operand0=float(fo * FK))
        bias = nl.ndarray((P_ROWS, FK), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=bias, data=keypos, op0=nl.greater, operand0=qrel, op1=nl.multiply, operand1=NEG)
        # one PSUM tile per 512-column bank: accumulate=False starts a group for its whole tensor, so a
        # tile shared by the banks would restart bank 0's group when bank 1 starts (UB on trn2)
        s_ps = [nl.ndarray((P_ROWS, SC), dtype=nl.float32, buffer=nl.psum) for _ in range(FK // SC)]
        for g in range(G):
            kT = k_fold(g, fo)
            for h in range(DH):
                for c in range(FK // SC):
                    nisa.nc_matmul(dst=s_ps[c], stationary=qt[h][0:HP, g * P_ROWS:(g + 1) * P_ROWS],
                                   moving=kT[h][0:HP, c * SC:(c + 1) * SC], accumulate=(g > 0 or h > 0))
        sm = nl.ndarray((P_ROWS, FK), dtype=nl.float32, buffer=nl.sbuf)
        for c in range(FK // SC):
            nisa.tensor_tensor(dst=sm[0:P_ROWS, c * SC:(c + 1) * SC], data1=s_ps[c],
                               data2=bias[0:P_ROWS, c * SC:(c + 1) * SC], op=nl.add)
        nisa.tensor_reduce(dst=m_all[0:P_ROWS, fo:fo + 1], op=nl.maximum, data=sm, axis=(1,))
        negm = nl.ndarray((P_ROWS, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=negm, data=m_all[0:P_ROWS, fo:fo + 1], op0=nl.multiply, operand0=-1.0)
        p = nl.ndarray((P_ROWS, FK), dtype=v_blk.dtype, buffer=nl.sbuf)
        nisa.activation_reduce(dst=p, op=nl.exp, data=sm, reduce_op=nl.add,
                               reduce_res=l_all[0:P_ROWS, fo:fo + 1], bias=negm)
        yield

        # pT column t * W + row: P^T of offset t; TB transposes share one PSUM tile and one copy.
        pT = nl.ndarray((NBF, BS * W), dtype=v_blk.dtype, buffer=nl.sbuf)
        for j0 in range(0, BS, TB):
            pT_ps = nl.ndarray((NBF, TB * P_ROWS), dtype=v_blk.dtype, buffer=nl.psum)
            for jj in range(TB):
                t = j0 + jj
                nisa.nc_transpose(dst=pT_ps[0:NBF, jj * P_ROWS:(jj + 1) * P_ROWS],
                                  data=p[0:P_ROWS, t * NBF:(t + 1) * NBF])
            nisa.tensor_copy(dst=pT[0:NBF, j0 * P_ROWS:(j0 + TB) * P_ROWS], src=pT_ps)
            yield
        # PV, transposed per head_dim half: O^T_h[:, group cols] = V_g[:, t, half h] x P^T[:, t, group cols].
        o_ps = [nl.ndarray((HP, W), dtype=nl.float32, buffer=nl.psum) for _ in range(DH)]
        for g in range(G):  # dma-lint: allowed (one K/V page gather per decode item per fold)
            bidx = blocks(g, fo)
            v_sb = nl.ndarray((NBF, BS * D), dtype=v_blk.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=v_sb, src=v_blk.ap(pattern=[[BS * D, NBF], [1, BS * D]], offset=0,
                                                 vector_offset=bidx, indirect_dim=0))
            for h in range(DH):
                for t in range(BS):
                    nisa.nc_matmul(dst=o_ps[h][0:HP, g * r:(g + 1) * r],
                                   stationary=v_sb[0:NBF, t * D + h * HP:t * D + (h + 1) * HP],
                                   moving=pT[0:NBF, t * W + g * r:t * W + (g + 1) * r], accumulate=(t > 0))
            yield
        for h in range(DH):
            nisa.tensor_copy(dst=oT_all[h][0:HP, fo * W:(fo + 1) * W], src=o_ps[h])

    o = nl.ndarray((P_ROWS, D), dtype=out_dec.dtype, buffer=nl.sbuf)
    _combine(nfolds, W, 0, D, m_all, l_all, oT_all, o, 0)
    nisa.dma_copy(dst=out_dec[rows:rows + P_ROWS, 0:D], src=o)
    yield


def _dec_n_steps(G, nfolds, BS):
    return nfolds * (1 + BS // (SC // P_ROWS) + G) + 1


# ------------------------------------------------------------------ chunk tiles
def _chunk_kv_steps(nfolds, NBF, k_blk, v_blk, kvblk, D, out):
    """Load the chunk sequence's KV once, in key order (a generator). ``out["KT"]``: K^T per half
    ``[HP, keys]``; ``out["V"]``: V token-major, key tile ``k`` at columns ``k * D`` of
    ``[128, keys / 128 * D]``. Gathered per fold of ``NBF`` pages in (offset, page) order by DMA
    transposes, put in key order by one strided copy; V is then transposed back per 128 keys."""
    DH = D // HP
    BS = k_blk.shape[1] // D
    FK = BS * NBF
    KT = [nl.ndarray((HP, nfolds * FK), dtype=k_blk.dtype, buffer=nl.sbuf) for _ in range(DH)]
    VT = nl.ndarray((P_ROWS, nfolds * FK // P_ROWS * D), dtype=v_blk.dtype, buffer=nl.sbuf)
    ids = nl.ndarray((NBF, nfolds), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=ids, src=kvblk[0:NBF, 0:nfolds])
    for fo in range(nfolds):  # dma-lint: allowed (per-fold page gathers, 8 KB+ rows)
        bidx = ids[0:NBF, fo:fo + 1].view(nl.uint32)
        vT = []
        for src_blk, is_k in ((k_blk, True), (v_blk, False)):  # dma-lint: allowed (K and V, 8 KB rows)
            for h in range(DH):  # dma-lint: allowed (two head_dim halves)
                g = nl.ndarray((HP, 1, BS, NBF), dtype=src_blk.dtype, buffer=nl.sbuf)
                nisa.dma_transpose(
                    dst=g,
                    src=src_blk.ap(pattern=[[BS * D, NBF], [1, 1], [D, BS], [1, HP]], offset=h * HP,
                                   vector_offset=bidx, indirect_dim=0),
                    axes=(3, 1, 2, 0), dge_mode=nisa.dge_mode.swdge,
                )
                # (offset t, page b) -> key order b * BS + t
                src_ko = g.reshape((HP, FK)).ap(pattern=[[FK, HP], [1, NBF], [NBF, BS]], offset=0)
                if is_k:
                    nisa.tensor_copy(dst=KT[h][0:HP, fo * FK:(fo + 1) * FK], src=src_ko)
                else:
                    t = nl.ndarray((HP, FK), dtype=v_blk.dtype, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=t, src=src_ko)
                    vT.append(t)
        for k in range(FK // P_ROWS):
            v_ps = nl.ndarray((P_ROWS, D), dtype=v_blk.dtype, buffer=nl.psum)
            for h in range(DH):
                nisa.nc_transpose(dst=v_ps[0:P_ROWS, h * HP:(h + 1) * HP], data=vT[h][0:HP, k * P_ROWS:(k + 1) * P_ROWS])
            kt = fo * FK // P_ROWS + k
            nisa.tensor_copy(dst=VT[0:P_ROWS, kt * D:(kt + 1) * D], src=v_ps)
        yield
    out["KT"], out["V"] = KT, VT


def chunk_folds_of(prior: int, C: int, qb: int):
    """Key-tile folds ``(a, b)`` of chunk query block ``qb`` (causal: up to its last position for a
    ``prior``-token prefix, ``prior`` the static bucket)."""
    q1 = min(prior + (qb + 1) * P_ROWS, prior + C) - 1
    kt_end = q1 // P_ROWS + 1
    nf = -(-kt_end // KT_MAX)
    folds, a = [], 0
    for f in range(nf):
        n = kt_end // nf + (1 if f < kt_end % nf else 0)
        folds.append((a, a + n))
        a += n
    return folds


def _chunk_tile_steps(qb, S, prior, C, q_c, qpos, kv, out_c, zero, p_dma, scale):
    """Causal flash attention of chunk query block ``qb`` (128 tokens, all ``S`` q heads) over the
    key-ordered KV ``kv`` (a generator). Key tiles past the block's last position for the static prior
    bucket are skipped; the runtime prior enters only through the row positions ``qpos``: every key tile
    is masked to ``key <= position`` by ``range_select`` in the same Vector pass as the row max."""
    D = q_c.shape[1] // S
    DH = D // HP
    W = S * P_ROWS
    folds = chunk_folds_of(prior, C, qb)
    nact = len(folds)
    r0 = qb * P_ROWS
    q4 = nl.ndarray((P_ROWS, S * D), dtype=q_c.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=q4, src=q_c[r0:r0 + P_ROWS, 0:S * D])
    qp0 = nl.ndarray((P_ROWS, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=qp0, src=qpos[r0:r0 + P_ROWS, 0:1])
    qT = []  # [s][h]: [HP, 128]
    for s in range(S):
        halves = []
        for h in range(DH):
            qT_ps = nl.ndarray((HP, P_ROWS), dtype=q_c.dtype, buffer=nl.psum)
            nisa.nc_transpose(dst=qT_ps, data=q4[0:P_ROWS, s * D + h * HP:s * D + (h + 1) * HP])
            t = nl.ndarray((HP, P_ROWS), dtype=q_c.dtype, buffer=nl.sbuf)
            nisa.activation(dst=t, op=nl.copy, data=qT_ps, scale=scale)
            halves.append(t)
        qT.append(halves)
    KT, VT = kv["KT"], kv["V"]
    m_all = [nl.ndarray((P_ROWS, nact), dtype=nl.float32, buffer=nl.sbuf) for _ in range(S)]
    l_all = [nl.ndarray((P_ROWS, nact), dtype=nl.float32, buffer=nl.sbuf) for _ in range(S)]
    oT_all = [nl.ndarray((HP, nact * W), dtype=nl.float32, buffer=nl.sbuf) for _ in range(DH)]
    for j, (a, b) in enumerate(folds):  # dma-lint: allowed (per key-tile fold, static)
        FKf = (b - a) * P_ROWS
        nkt = b - a
        pTb = nl.ndarray((P_ROWS, nkt * W), dtype=q_c.dtype, buffer=nl.sbuf)  # key tile k, sub-tile s: k * W + s * 128
        p = []
        for s in range(S):  # dma-lint: allowed (2 q heads)
            nch = -(-FKf // SC)
            mpart = nl.ndarray((P_ROWS, nch), dtype=nl.float32, buffer=nl.sbuf)
            sm = nl.ndarray((P_ROWS, FKf), dtype=nl.float32, buffer=nl.sbuf)
            for ci in range(nch):
                c = ci * SC
                n = min(SC, FKf - c)
                s_ps = nl.ndarray((P_ROWS, SC), dtype=nl.float32, buffer=nl.psum)
                for h in range(DH):
                    nisa.nc_matmul(dst=s_ps[0:P_ROWS, 0:n], stationary=qT[s][h],
                                   moving=KT[h][0:HP, a * P_ROWS + c:a * P_ROWS + c + n], accumulate=(h > 0))
                nisa.range_select(
                    dst=sm[0:P_ROWS, c:c + n], on_true_tile=s_ps[0:P_ROWS, 0:n],
                    comp_op0=nl.greater_equal, comp_op1=nl.less_equal, bound0=zero, bound1=qp0,
                    reduce_op=nl.maximum, reduce_res=mpart[0:P_ROWS, ci:ci + 1], range_start=a * P_ROWS + c,
                )
            nisa.tensor_reduce(dst=m_all[s][0:P_ROWS, j:j + 1], op=nl.maximum, data=mpart, axis=(1,))
            negm = nl.ndarray((P_ROWS, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=negm, data=m_all[s][0:P_ROWS, j:j + 1], op0=nl.multiply, operand0=-1.0)
            ps = nl.ndarray((P_ROWS, FKf), dtype=q_c.dtype, buffer=nl.sbuf)
            nisa.activation_reduce(dst=ps, op=nl.exp, data=sm, reduce_op=nl.add,
                                   reduce_res=l_all[s][0:P_ROWS, j:j + 1], bias=negm)
            if p_dma:  # P^T by DMA transpose in 512-key pieces (as nkilib CTE): no PE transposes or PSUM copies
                for c4 in range(0, nkt, SC // P_ROWS):  # dma-lint: allowed (P^T DMA transposes, 512-key pieces)
                    m4 = min(SC // P_ROWS, nkt - c4)
                    nisa.dma_transpose(
                        dst=pTb.ap([[nkt * W, P_ROWS], [1, 1], [W, m4], [1, P_ROWS]], offset=c4 * W + s * P_ROWS),
                        src=ps.ap([[FKf, P_ROWS], [1, 1], [P_ROWS, m4], [1, P_ROWS]], offset=c4 * P_ROWS),
                    )
            p.append(ps)
            yield
        # PV, transposed per half: O^T_h[:, all sub-tiles] += V_k[:, half h]^T x P^T_k, per key tile
        o_ps = [nl.ndarray((HP, W), dtype=nl.float32, buffer=nl.psum) for _ in range(DH)]
        for k in range(nkt):
            kt = a + k
            if not p_dma:
                pT_ps = nl.ndarray((P_ROWS, W), dtype=q_c.dtype, buffer=nl.psum)
                for s in range(S):
                    nisa.nc_transpose(dst=pT_ps[0:P_ROWS, s * P_ROWS:(s + 1) * P_ROWS],
                                      data=p[s][0:P_ROWS, k * P_ROWS:(k + 1) * P_ROWS])
                nisa.tensor_copy(dst=pTb[0:P_ROWS, k * W:(k + 1) * W], src=pT_ps)
            for h in range(DH):
                nisa.nc_matmul(dst=o_ps[h], stationary=VT[0:P_ROWS, kt * D + h * HP:kt * D + (h + 1) * HP],
                               moving=pTb[0:P_ROWS, k * W:(k + 1) * W], accumulate=(k > 0))
            yield
        for h in range(DH):
            nisa.tensor_copy(dst=oT_all[h][0:HP, j * W:(j + 1) * W], src=o_ps[h])
    o4 = nl.ndarray((P_ROWS, S * D), dtype=out_c.dtype, buffer=nl.sbuf)
    for s in range(S):
        _combine(nact, W, s, D, m_all[s], l_all[s], oT_all, o4, s * D)
        yield
    nisa.dma_copy(dst=out_c[r0:r0 + P_ROWS, 0:S * D], src=o4)


def _chunk_n_steps(S, prior, C, qb):
    return sum(S + b - a for a, b in chunk_folds_of(prior, C, qb)) + S


def _combine(nact, W, s, D, m_all, l_all, oT_all, o_sb, col0):
    """o_sb[:, col0:col0 + D] = sum_f O_f exp(m_f - M) / sum_f l_f exp(m_f - M) for sub-tile ``s``."""
    mx = nl.ndarray((P_ROWS, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=mx, op=nl.maximum, data=m_all, axis=(1,))
    negm = nl.ndarray((P_ROWS, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=negm, data=mx, op0=nl.multiply, operand0=-1.0)
    wf = nl.ndarray((P_ROWS, nact), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=wf, op=nl.exp, data=m_all, bias=negm)
    lw = nl.ndarray((P_ROWS, nact), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=lw, data1=l_all, data2=wf, op=nl.multiply)
    L = nl.ndarray((P_ROWS, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=L, op=nl.add, data=lw, axis=(1,))
    inv = nl.ndarray((P_ROWS, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.reciprocal(dst=inv, data=L)
    cf = nl.ndarray((P_ROWS, nact), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=cf, data=wf, op0=nl.multiply, operand0=inv)
    acc = nl.ndarray((P_ROWS, D), dtype=nl.float32, buffer=nl.sbuf)
    for f in range(nact):
        o_ps2 = nl.ndarray((P_ROWS, D), dtype=nl.float32, buffer=nl.psum)
        c0 = f * W + s * P_ROWS
        for h in range(D // HP):
            nisa.nc_transpose(dst=o_ps2[0:P_ROWS, h * HP:(h + 1) * HP], data=oT_all[h][0:HP, c0:c0 + P_ROWS])
        if f == 0:
            nisa.tensor_scalar(dst=acc, data=o_ps2, op0=nl.multiply, operand0=cf[0:P_ROWS, 0:1])
        else:
            term = nl.ndarray((P_ROWS, D), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=term, data=o_ps2, op0=nl.multiply, operand0=cf[0:P_ROWS, f:f + 1])
            nisa.tensor_tensor(dst=acc, data1=acc, data2=term, op=nl.add)
    nisa.tensor_copy(dst=o_sb[0:P_ROWS, col0:col0 + D], src=acc)


# ------------------------------------------------------------------ body
def ragged_attention_body(q_c, q_dec, k_cache, v_cache, chunk_qpos, chunk_ids, dec_qpos, dec_ids, out_c, out_dec,
                          *, chunk: int, chunk_prior: int, chunk_folds: int, chunk_nbf: int, bsz: int,
                          n_dec_tiles: int, dec_groups: int, dec_folds: int, dec_nbf: int,
                          block_size: int = 32, p_dma: bool | None = None):
    """Attention of every row of a mixed step (a traced body; ``plan`` gives the static ints).

    Args:
        q_c: ``[C, Hq * D]`` chunk queries (qk-normed, rotated, unscaled); token t, head h at h * D.
        q_dec: ``[n_dec_tiles * 128, D]`` decode queries packed by ``pack_decode_q``.
        k_cache, v_cache: ``[rows, D]`` (rows = pages * block_size), already holding every new K/V row.
        chunk_qpos: ``[C, 1]`` fp32 position of each chunk row; chunk_ids: ``[chunk_nbf, chunk_folds]``
            int32, row b column fo = page ``fo * chunk_nbf + b`` of the chunk's sequence.
        dec_qpos: ``[n_dec_tiles * 128, 1]`` fp32; dec_ids: ``[n_dec_tiles * dec_nbf, G * dec_folds]``.
        out_c: ``[C, Hq * D]``; out_dec: ``[n_dec_tiles * 128, D]`` (rows as q_dec).
        p_dma: chunk P^T by DMA transpose (True) or PE (False); default as the fork (P bytes vs decode KV bytes).
    """
    C = chunk
    D = k_cache.shape[1]
    S = q_c.shape[1] // D
    assert D % HP == 0 and C % P_ROWS == 0 and k_cache.shape[0] % block_size == 0
    scale = D ** -0.5
    k_blk = k_cache.reshape((k_cache.shape[0] // block_size, block_size * D))
    v_blk = v_cache.reshape((v_cache.shape[0] // block_size, block_size * D))
    bs = block_size
    nqb = C // P_ROWS
    zero = nl.ndarray((P_ROWS, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=zero, value=0.0)
    keypos = nl.ndarray((P_ROWS, bs * dec_nbf), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(dst=keypos, pattern=[[1, bs], [bs, dec_nbf]], offset=0, channel_multiplier=0)
    if p_dma is None:
        p_bytes = S * sum(P_ROWS * (chunk_prior + (qb + 1) * P_ROWS) for qb in range(nqb)) * 2
        dec_bytes = n_dec_tiles * dec_groups * dec_folds * dec_nbf * bs * D * 2 * 2
        p_dma = p_bytes > dec_bytes
    # Two streams, chunk and decode, advanced in proportion so decode KV DMA runs under chunk compute.
    streams = [[], []]
    kv = {}
    streams[0].append((_chunk_kv_steps(chunk_folds, chunk_nbf, k_blk, v_blk, chunk_ids, D, kv), chunk_folds))
    for qb in range(nqb):
        streams[0].append((_chunk_tile_steps(qb, S, chunk_prior, C, q_c, chunk_qpos, kv, out_c, zero, p_dma, scale),
                           _chunk_n_steps(S, chunk_prior, C, qb)))
    for w in range(n_dec_tiles):
        streams[1].append((_dec_tile_steps(w, dec_groups, dec_folds, dec_nbf, q_dec, k_blk, v_blk, dec_qpos, dec_ids,
                                           out_dec, keypos, scale), _dec_n_steps(dec_groups, dec_folds, bs)))
    total = [max(1, sum(n for _, n in st)) for st in streams]
    done = [0, 0]
    while any(streams):
        live = [k for k in (0, 1) if streams[k]]
        k = min(live, key=lambda k: done[k] / total[k])
        gen, _ = streams[k][0]
        try:
            next(gen)
            done[k] += 1
        except StopIteration:
            streams[k].pop(0)
    return out_c, out_dec


# ------------------------------------------------------------------ per-step tables and per-layer packing
def ragged_tables(block_table, block_tables, positions_c, positions_d, *, chunk: int, chunk_folds: int,
                  chunk_nbf: int, bsz: int, n_dec_tiles: int, dec_groups: int, dec_folds: int, dec_nbf: int,
                  hq: int, tag: str = "rg", **_):
    """The kernel's tables from the engine's inputs, once per step (private HBM, shared by every layer).

    block_table: the chunk sequence's page table (``W`` entries); block_tables: ``[B, W_d]`` the decode
    rows' tables; positions_c ``[C]``, positions_d ``[B]`` int32. Pages past a table's width are page 0
    (the scratch page): their keys lie past every row's position, so the mask hides them."""
    W = 1
    for s in block_table.shape:
        W *= s
    Wd = block_tables.shape[-1]
    G = dec_groups
    r = P_ROWS // G

    cid = nl.ndarray((chunk_nbf, chunk_folds), dtype=nl.int32, buffer=nl.sbuf, name=f"{tag}_cid")
    nisa.memset(dst=cid, value=0)
    for fo in range(chunk_folds):
        n = min(chunk_nbf, W - fo * chunk_nbf)
        if n > 0:
            nisa.dma_copy(dst=cid[0:n, fo:fo + 1], src=block_table.ap(pattern=[[1, n], [1, 1]], offset=fo * chunk_nbf))  # dma-lint: allowed (page ids, once per step)
    chunk_ids = nl.ndarray((chunk_nbf, chunk_folds), dtype=nl.int32, buffer=nl.hbm, name=f"{tag}_cidh")
    nisa.dma_copy(dst=chunk_ids, src=cid)

    did = nl.ndarray((n_dec_tiles * dec_nbf, G * dec_folds), dtype=nl.int32, buffer=nl.hbm, name=f"{tag}_didh")
    for w in range(n_dec_tiles):  # dma-lint: allowed (one 128-row tile per 64 decode rows)
        t = nl.ndarray((dec_nbf, G * dec_folds), dtype=nl.int32, buffer=nl.sbuf, name=f"{tag}_did{w}")
        nisa.memset(dst=t, value=0)
        for gi in range(G):  # dma-lint: allowed (page ids, once per step)
            b = w * G + gi
            if b >= bsz:
                break
            for fo in range(dec_folds):  # dma-lint: allowed (page ids, once per step)
                n = min(dec_nbf, Wd - fo * dec_nbf)
                if n > 0:
                    nisa.dma_copy(dst=t[0:n, gi * dec_folds + fo:gi * dec_folds + fo + 1],
                                  src=block_tables.ap(pattern=[[1, n], [1, 1]], offset=b * Wd + fo * dec_nbf))  # dma-lint: allowed (page ids, once per step)
        nisa.dma_copy(dst=did[w * dec_nbf:(w + 1) * dec_nbf, 0:G * dec_folds], src=t)

    nq = chunk // P_ROWS
    pci = nl.ndarray((P_ROWS, nq), dtype=nl.int32, buffer=nl.sbuf, name=f"{tag}_pci")
    nisa.dma_copy(dst=pci, src=positions_c.ap(pattern=[[1, P_ROWS], [P_ROWS, nq]], offset=0))
    pcf = nl.ndarray((P_ROWS, nq), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_pcf")
    nisa.tensor_copy(dst=pcf, src=pci)
    chunk_qpos = nl.ndarray((chunk, 1), dtype=nl.float32, buffer=nl.hbm, name=f"{tag}_cqp")
    nisa.dma_copy(dst=chunk_qpos.ap(pattern=[[1, P_ROWS], [P_ROWS, nq]], offset=0), src=pcf)

    # decode row positions: item b's Hq rows (b * r .. b * r + Hq) hold positions_d[b], every other row BIG
    dec_qpos = nl.ndarray((n_dec_tiles * P_ROWS, 1), dtype=nl.float32, buffer=nl.hbm, name=f"{tag}_dqp")
    big = nl.ndarray((P_ROWS, n_dec_tiles), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_big")
    nisa.memset(dst=big, value=BIG)
    nisa.dma_copy(dst=dec_qpos.ap(pattern=[[1, P_ROWS], [P_ROWS, n_dec_tiles]], offset=0), src=big)
    pdi = nl.ndarray((bsz, 1), dtype=nl.int32, buffer=nl.sbuf, name=f"{tag}_pdi")
    nisa.dma_copy(dst=pdi, src=positions_d.ap(pattern=[[1, bsz], [1, 1]], offset=0))
    pdf = nl.ndarray((bsz, 1), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_pdf")
    nisa.tensor_copy(dst=pdf, src=pdi)
    for i in range(hq):  # dma-lint: allowed (2 heads, once per step)
        nisa.dma_copy(dst=dec_qpos.ap(pattern=[[r, bsz], [1, 1]], offset=i), src=pdf)
    return chunk_ids, did, chunk_qpos, dec_qpos


def pack_decode_q(q_d, *, bsz: int, n_dec_tiles: int, dec_groups: int, hq: int, tag: str, **_):
    """q_d ``[B, Hq * D]`` -> ``[n_dec_tiles * 128, D]`` private HBM: item b's heads at rows b * r + h,
    every other row zero (r = 128 / G)."""
    D = q_d.shape[1] // hq
    r = P_ROWS // dec_groups
    qd = nl.ndarray((n_dec_tiles * P_ROWS, D), dtype=q_d.dtype, buffer=nl.hbm, name=f"{tag}_qdec")
    z = nl.ndarray((P_ROWS, D), dtype=q_d.dtype, buffer=nl.sbuf, name=f"{tag}_qz")
    nisa.memset(dst=z, value=0.0)
    for w in range(n_dec_tiles):  # dma-lint: allowed (one 128-row tile per 64 decode rows)
        nisa.dma_copy(dst=qd[w * P_ROWS:(w + 1) * P_ROWS, 0:D], src=z)
    t = nl.ndarray((bsz, hq * D), dtype=q_d.dtype, buffer=nl.sbuf, name=f"{tag}_qd")
    nisa.dma_copy(dst=t, src=q_d[0:bsz, 0:hq * D])
    nisa.dma_copy(dst=qd.ap(pattern=[[r * D, bsz], [1, hq * D]], offset=0), src=t)
    return qd


def unpack_decode_rows(out_dec, *, bsz: int, dec_groups: int, hq: int, tag: str, **_):
    """``pack_decode_q``'s inverse on the output: ``[B, Hq * D]`` private HBM."""
    D = out_dec.shape[1]
    r = P_ROWS // dec_groups
    t = nl.ndarray((bsz, hq * D), dtype=out_dec.dtype, buffer=nl.sbuf, name=f"{tag}_od")
    nisa.dma_copy(dst=t, src=out_dec.ap(pattern=[[r * D, bsz], [1, hq * D]], offset=0))
    y = nl.ndarray((bsz, hq * D), dtype=out_dec.dtype, buffer=nl.hbm, name=f"{tag}_ody")
    nisa.dma_copy(dst=y, src=t)
    return y
