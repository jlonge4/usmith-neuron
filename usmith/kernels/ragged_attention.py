# SPDX-License-Identifier: Apache-2.0
"""Ragged paged attention for a mixed step: one prefill chunk and B decode rows in one NKI kernel.

Model-agnostic: every model dimension is an argument, nothing here is one model's number.

* any GQA ratio (MHA, GQA, MQA): ``q_heads`` per rank, a multiple of ``kv_heads``; q head ``h`` reads
  kv head ``h // (q_heads / kv_heads)`` (the HF ``repeat_kv`` order);
* any head_dim up to 512: operands with head_dim on partitions are cut into slices of at most 128;
* paged KV caches in either layout (``kv_layout``): ``"token"`` = ``[pages * block, kv_heads, D]`` (a
  token's heads side by side) or ``"head"`` = ``[pages, kv_heads, block, D]`` (a page holds each head's
  block contiguously); any block size that is a multiple of 8;
* softmax ``scale`` (default ``D ** -0.5``) and an optional sliding ``window``: a row at position p sees
  keys ``p - window < key <= p`` (``window`` keys including its own); 0 = full causal.

Not covered: logit soft-capping, ALiBi, attention sinks, MLA / compressed KV, cross attention.

Ported from the vllm-neuron fork (jlonge4/vllm-neuron, branch ``mixed-fused-attn``,
``vllm_neuron/functional/attention/ragged_attention.py`` at e9561ca), where it runs the Llama mixed
step: the tiling, the fold structure (split-K over KV pages, combined by online softmax), the masks and
the interleaved chunk / decode streams are that kernel's. Differences: LNC1 (no two-core split), static
chunk rows instead of indirect Q gathers, decode items packed by the caller (``pack_decode_q``), the
scale applied as Q^T leaves PSUM, one PSUM tile per 512-column score bank, and the generality above.

Rows. Chunk rows are ``q_c [C, Hq * D]`` (token t, q head h at columns h * D). Decode rows are packed
in 128-row tiles of ``G`` items: one item = one (decode row b, kv head j) pair, item ``v = b * Hkv + j``
at rows ``v * r .. v * r + S`` (S = Hq / Hkv q heads, r = 128 / G), every other row zero. An item's
group in its tile is static, so its kv head is too.

Tables (``ragged_tables``, once per step on device from the engine's inputs, shared by every attention
layer): the chunk sequence's page ids per fold, each item's page ids per fold, and row positions. The
caller writes every new K/V row (chunk and decode) into the caches before the call: every key is read
through its sequence's page table.

Simulator-validated only (tests/test_ragged_attention_kernel.py); nothing here is a performance claim.
"""
from __future__ import annotations

import nki.isa as nisa
import nki.language as nl

NEG = -30000.0
MAX_NBF = 128  # KV pages per fold at most (one page per partition)
SC = 512  # score columns per QK matmul (one PSUM bank of fp32)
P_ROWS = 128  # query rows per tile
DP = 128  # partitions per head_dim slice at most
DEC_FOLD_KEYS = 3072  # keys per decode fold at most (fp32 scores leave PSUM banks free)
KT_MAX = 24  # 128-key tiles per chunk fold at most (fp32 scores fit 12 KB of SBUF per row)
BIG = float(1 << 24)  # position of an unused decode row: sees every key; its output is discarded
LAYOUTS = ("token", "head")


# ------------------------------------------------------------------ static plan (host side, traced ints)
def fold_shape(nblocks: int, max_nbf: int = MAX_NBF):
    """Fewest folds of at most ``max_nbf`` blocks; fold size a multiple of 16 (at least 16)."""
    nblocks = max(1, nblocks)
    nf = max(1, -(-nblocks // max_nbf))
    per = -(-nblocks // nf)  # blocks per fold
    return nf, -(-per // 16) * 16


def dec_max_nbf(block_size: int) -> int:
    """KV pages per decode fold at most: a multiple of 16, at most ``MAX_NBF``."""
    return max(16, min(MAX_NBF, DEC_FOLD_KEYS // block_size) // 16 * 16)


def dec_groups_for(n_items: int, rows: int) -> int:
    """Decode items per 128-row tile: the smallest power of two >= ``n_items`` with room for ``rows``
    rows per item, so a step with few decode rows does not load KV for empty groups."""
    g = 1
    while g < n_items and g * 2 * rows <= P_ROWS:
        g *= 2
    return g


def head_slices(d: int):
    """head_dim cut into partition slices ``(offset, size)`` of at most 128."""
    assert 0 < d <= 4 * DP, f"head_dim {d}: at most {4 * DP} (one fp32 PSUM bank per output row)"
    return [(o, min(DP, d - o)) for o in range(0, d, DP)]


def plan(chunk: int, prior_bucket: int, bsz: int, dec_ctx: int, *, q_heads: int, kv_heads: int,
         block_size: int):
    """The kernel's static ints for a C-row chunk after at most ``prior_bucket`` cached tokens and B decode
    rows whose positions stay below ``dec_ctx``; head counts are per rank."""
    assert chunk % P_ROWS == 0 and chunk > 0 and bsz >= 1, (chunk, bsz)
    assert kv_heads >= 1 and q_heads % kv_heads == 0, (q_heads, kv_heads)
    assert block_size % 8 == 0, f"block_size {block_size}: a multiple of 8 (16 pages = whole 128-key tiles)"
    S = q_heads // kv_heads
    assert S <= P_ROWS, f"{S} q heads per kv head: at most {P_ROWS}"
    chunk_folds, chunk_nbf = fold_shape(-(-(prior_bucket + chunk) // block_size))
    n_items = bsz * kv_heads
    G = dec_groups_for(n_items, S)
    dec_folds, dec_nbf = fold_shape(-(-dec_ctx // block_size), dec_max_nbf(block_size))
    return {"chunk": chunk, "chunk_prior": prior_bucket, "chunk_folds": chunk_folds, "chunk_nbf": chunk_nbf,
            "bsz": bsz, "q_heads": q_heads, "kv_heads": kv_heads, "block_size": block_size,
            "n_dec_tiles": -(-n_items // G), "dec_groups": G, "dec_folds": dec_folds, "dec_nbf": dec_nbf}


def _kv_strides(layout: str, kv_heads: int, d: int, bs: int):
    """(token stride, head stride) inside one page of ``bs * kv_heads * d`` elements."""
    assert layout in LAYOUTS, f"kv_layout {layout!r}: one of {LAYOUTS}"
    return (kv_heads * d, d) if layout == "token" else (d, bs * d)


# ------------------------------------------------------------------ decode tiles
def _dec_tile_steps(w, G, nfolds, NBF, q_dec, k_blk, v_blk, qpos, kvblk, out_dec, keypos, scale, window,
                    kv, Hkv, D):
    """Attention of decode tile ``w``: ``G`` items of ``128 / G`` rows (a generator; the fork's
    ``_tile_steps`` with one query per item). Group ``g`` (item ``w * G + g``, kv head ``(w * G + g) %
    Hkv``) attends to its own pages: ``kvblk`` row ``w * NBF + b``, column ``g * nfolds + fold`` is page
    ``fold * NBF + b`` of the item's table. Keys of a fold are in (offset-in-page, page) order: free index
    ``f = t * NBF + b`` is key ``(fold * NBF + b) * BS + t``. QK: a group's Q^T columns (zero elsewhere)
    against its K^T, accumulated over the groups and the head_dim slices into one score tile per bank.
    Softmax and PV per fold (split-K), folds combined at the end."""
    tok, hst = kv
    sl = head_slices(D)
    PE = k_blk.shape[1]  # elements per page
    BS = PE // (Hkv * D)
    FK = BS * NBF
    W = P_ROWS
    r = P_ROWS // G
    rows = w * P_ROWS
    banks = [(c, min(SC, FK - c)) for c in range(0, FK, SC)]
    q_sb = nl.ndarray((P_ROWS, D), dtype=q_dec.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=q_sb, src=q_dec[rows:rows + P_ROWS, 0:D])
    pp = nl.ndarray((P_ROWS, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=pp, src=qpos[rows:rows + P_ROWS, 0:1])
    qt = []  # per slice: [dn, G * 128], group g's rows at columns g * 128 + g * r .. + r, zero elsewhere
    for d0, dn in sl:
        qT_ps = nl.ndarray((dn, P_ROWS), dtype=q_dec.dtype, buffer=nl.psum)
        nisa.nc_transpose(dst=qT_ps, data=q_sb[0:P_ROWS, d0:d0 + dn])
        t = nl.ndarray((dn, G * P_ROWS), dtype=q_dec.dtype, buffer=nl.sbuf)
        if G > 1:
            nisa.memset(dst=t, value=0.0)
        for g in range(G):
            nisa.activation(dst=t[0:dn, g * P_ROWS + g * r:g * P_ROWS + (g + 1) * r], op=nl.copy,
                            data=qT_ps[0:dn, g * r:(g + 1) * r], scale=scale)
        qt.append(t)

    ids = nl.ndarray((NBF, G * nfolds), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=ids, src=kvblk[w * NBF:(w + 1) * NBF, 0:G * nfolds])

    def blocks(g, fo):
        return ids[0:NBF, g * nfolds + fo:g * nfolds + fo + 1]

    def head_off(g):
        return ((w * G + g) % Hkv) * hst

    def k_fold(g, fo):
        """K^T of group g's fold, per head_dim slice: [dn, FK] in (offset, page) key order."""
        bidx = blocks(g, fo).view(nl.uint32)
        out = []
        for d0, dn in sl:
            kT = nl.ndarray((dn, 1, BS, NBF), dtype=k_blk.dtype, buffer=nl.sbuf)
            nisa.dma_transpose(
                dst=kT,
                src=k_blk.ap(pattern=[[PE, NBF], [1, 1], [tok, BS], [1, dn]], offset=head_off(g) + d0,
                             vector_offset=bidx, indirect_dim=0),
                axes=(3, 1, 2, 0), dge_mode=nisa.dge_mode.swdge,
            )
            out.append(kT.reshape((dn, FK)))
        return out

    m_all = nl.ndarray((P_ROWS, nfolds), dtype=nl.float32, buffer=nl.sbuf)
    l_all = nl.ndarray((P_ROWS, nfolds), dtype=nl.float32, buffer=nl.sbuf)
    oT_all = [nl.ndarray((dn, nfolds * W), dtype=nl.float32, buffer=nl.sbuf) for _, dn in sl]
    TB = SC // P_ROWS  # P^T transposes per PSUM tile
    for fo in range(nfolds):  # dma-lint: allowed (per-fold page gathers)
        qrel = nl.ndarray((P_ROWS, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=qrel, data=pp, op0=nl.subtract, operand0=float(fo * FK))
        bias = nl.ndarray((P_ROWS, FK), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=bias, data=keypos, op0=nl.greater, operand0=qrel, op1=nl.multiply, operand1=NEG)
        if window:
            qlo = nl.ndarray((P_ROWS, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=qlo, data=qrel, op0=nl.subtract, operand0=float(window - 1))
            b2 = nl.ndarray((P_ROWS, FK), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=b2, data=keypos, op0=nl.less, operand0=qlo, op1=nl.multiply, operand1=NEG)
            nisa.tensor_tensor(dst=bias, data1=bias, data2=b2, op=nl.add)
        # one PSUM tile per 512-column bank: accumulate=False starts a group for its whole tensor, so a
        # tile shared by the banks would restart bank 0's group when bank 1 starts (UB on trn2)
        s_ps = [nl.ndarray((P_ROWS, n), dtype=nl.float32, buffer=nl.psum) for _, n in banks]
        for g in range(G):
            kT = k_fold(g, fo)
            for i, (_, dn) in enumerate(sl):
                for bi, (c, n) in enumerate(banks):
                    nisa.nc_matmul(dst=s_ps[bi], stationary=qt[i][0:dn, g * P_ROWS:(g + 1) * P_ROWS],
                                   moving=kT[i][0:dn, c:c + n], accumulate=(g > 0 or i > 0))
        sm = nl.ndarray((P_ROWS, FK), dtype=nl.float32, buffer=nl.sbuf)
        for bi, (c, n) in enumerate(banks):
            nisa.tensor_tensor(dst=sm[0:P_ROWS, c:c + n], data1=s_ps[bi], data2=bias[0:P_ROWS, c:c + n], op=nl.add)
        nisa.tensor_reduce(dst=m_all[0:P_ROWS, fo:fo + 1], op=nl.maximum, data=sm, axis=(1,))
        negm = nl.ndarray((P_ROWS, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=negm, data=m_all[0:P_ROWS, fo:fo + 1], op0=nl.multiply, operand0=-1.0)
        p = nl.ndarray((P_ROWS, FK), dtype=v_blk.dtype, buffer=nl.sbuf)
        nisa.activation_reduce(dst=p, op=nl.exp, data=sm, reduce_op=nl.add,
                               reduce_res=l_all[0:P_ROWS, fo:fo + 1], bias=negm)
        yield

        # pT column t * W + row: P^T of offset t; up to TB transposes share one PSUM tile and one copy.
        pT = nl.ndarray((NBF, BS * W), dtype=v_blk.dtype, buffer=nl.sbuf)
        for j0 in range(0, BS, TB):
            m = min(TB, BS - j0)
            pT_ps = nl.ndarray((NBF, m * P_ROWS), dtype=v_blk.dtype, buffer=nl.psum)
            for jj in range(m):
                t = j0 + jj
                nisa.nc_transpose(dst=pT_ps[0:NBF, jj * P_ROWS:(jj + 1) * P_ROWS],
                                  data=p[0:P_ROWS, t * NBF:(t + 1) * NBF])
            nisa.tensor_copy(dst=pT[0:NBF, j0 * P_ROWS:(j0 + m) * P_ROWS], src=pT_ps)
            yield
        # PV, transposed per head_dim slice: O^T[:, group cols] = V_g[:, t, slice]^T x P^T[:, t, group cols].
        o_ps = [nl.ndarray((dn, W), dtype=nl.float32, buffer=nl.psum) for _, dn in sl]
        for g in range(G):  # dma-lint: allowed (one V page gather per decode item per fold)
            bidx = blocks(g, fo)
            v_sb = nl.ndarray((NBF, BS * D), dtype=v_blk.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=v_sb.ap(pattern=[[BS * D, NBF], [D, BS], [1, D]], offset=0),
                          src=v_blk.ap(pattern=[[PE, NBF], [tok, BS], [1, D]], offset=head_off(g),
                                       vector_offset=bidx, indirect_dim=0))
            for i, (d0, dn) in enumerate(sl):
                for t in range(BS):
                    nisa.nc_matmul(dst=o_ps[i][0:dn, g * r:(g + 1) * r],
                                   stationary=v_sb[0:NBF, t * D + d0:t * D + d0 + dn],
                                   moving=pT[0:NBF, t * W + g * r:t * W + (g + 1) * r], accumulate=(t > 0))
            yield
        for i, (_, dn) in enumerate(sl):
            nisa.tensor_copy(dst=oT_all[i][0:dn, fo * W:(fo + 1) * W], src=o_ps[i])

    o = nl.ndarray((P_ROWS, D), dtype=out_dec.dtype, buffer=nl.sbuf)
    _combine(nfolds, W, 0, sl, m_all, l_all, oT_all, o, 0)
    nisa.dma_copy(dst=out_dec[rows:rows + P_ROWS, 0:D], src=o)
    yield


def _dec_n_steps(G, nfolds, BS):
    return nfolds * (1 + -(-BS // (SC // P_ROWS)) + G) + 1


# ------------------------------------------------------------------ chunk tiles
def _chunk_kv_steps(nfolds, NBF, k_blk, v_blk, kvblk, D, Hkv, kv, j, out):
    """Load kv head ``j`` of the chunk sequence's KV once, in key order (a generator). ``out["KT"]``: K^T
    per head_dim slice ``[dn, keys]``; ``out["V"]``: V token-major, key tile ``k`` at columns ``k * D`` of
    ``[128, keys / 128 * D]``. Gathered per fold of ``NBF`` pages in (offset, page) order by DMA
    transposes, put in key order by one strided copy; V is then transposed back per 128 keys."""
    tok, hst = kv
    sl = head_slices(D)
    PE = k_blk.shape[1]
    BS = PE // (Hkv * D)
    FK = BS * NBF
    KT = [nl.ndarray((dn, nfolds * FK), dtype=k_blk.dtype, buffer=nl.sbuf) for _, dn in sl]
    VT = nl.ndarray((P_ROWS, nfolds * FK // P_ROWS * D), dtype=v_blk.dtype, buffer=nl.sbuf)
    ids = nl.ndarray((NBF, nfolds), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=ids, src=kvblk[0:NBF, 0:nfolds])
    for fo in range(nfolds):  # dma-lint: allowed (per-fold page gathers)
        bidx = ids[0:NBF, fo:fo + 1].view(nl.uint32)
        vT = []
        for src_blk, is_k in ((k_blk, True), (v_blk, False)):  # dma-lint: allowed (K and V)
            for i, (d0, dn) in enumerate(sl):  # dma-lint: allowed (head_dim slices)
                g = nl.ndarray((dn, 1, BS, NBF), dtype=src_blk.dtype, buffer=nl.sbuf)
                nisa.dma_transpose(
                    dst=g,
                    src=src_blk.ap(pattern=[[PE, NBF], [1, 1], [tok, BS], [1, dn]], offset=j * hst + d0,
                                   vector_offset=bidx, indirect_dim=0),
                    axes=(3, 1, 2, 0), dge_mode=nisa.dge_mode.swdge,
                )
                # (offset t, page b) -> key order b * BS + t
                src_ko = g.reshape((dn, FK)).ap(pattern=[[FK, dn], [1, NBF], [NBF, BS]], offset=0)
                if is_k:
                    nisa.tensor_copy(dst=KT[i][0:dn, fo * FK:(fo + 1) * FK], src=src_ko)
                else:
                    t = nl.ndarray((dn, FK), dtype=v_blk.dtype, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=t, src=src_ko)
                    vT.append(t)
        for k in range(FK // P_ROWS):
            v_ps = nl.ndarray((P_ROWS, D), dtype=v_blk.dtype, buffer=nl.psum)
            for i, (d0, dn) in enumerate(sl):
                nisa.nc_transpose(dst=v_ps[0:P_ROWS, d0:d0 + dn], data=vT[i][0:dn, k * P_ROWS:(k + 1) * P_ROWS])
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


def _chunk_tile_steps(qb, S, col0, prior, C, D, q_c, qpos, kv, out_c, p_dma, scale, window):
    """Causal flash attention of chunk query block ``qb`` (128 tokens, the ``S`` q heads at columns
    ``col0 ..`` of one kv head) over the key-ordered KV ``kv`` (a generator). Key tiles past the block's
    last position for the static prior bucket are skipped; the runtime prior enters only through the row
    positions ``qpos``: every key tile is masked to ``position - window < key <= position`` by
    ``range_select`` in the same Vector pass as the row max (a fully masked fold gets weight 0 in the
    combine)."""
    sl = head_slices(D)
    W = S * P_ROWS
    folds = chunk_folds_of(prior, C, qb)
    nact = len(folds)
    r0 = qb * P_ROWS
    q4 = nl.ndarray((P_ROWS, S * D), dtype=q_c.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=q4, src=q_c[r0:r0 + P_ROWS, col0:col0 + S * D])
    qp0 = nl.ndarray((P_ROWS, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=qp0, src=qpos[r0:r0 + P_ROWS, 0:1])
    lo = nl.ndarray((P_ROWS, 1), dtype=nl.float32, buffer=nl.sbuf)
    if window:
        nisa.tensor_scalar(dst=lo, data=qp0, op0=nl.subtract, operand0=float(window - 1))
    else:
        nisa.memset(dst=lo, value=0.0)
    qT = []  # [s][slice]: [dn, 128]
    for s in range(S):
        per = []
        for d0, dn in sl:
            qT_ps = nl.ndarray((dn, P_ROWS), dtype=q_c.dtype, buffer=nl.psum)
            nisa.nc_transpose(dst=qT_ps, data=q4[0:P_ROWS, s * D + d0:s * D + d0 + dn])
            t = nl.ndarray((dn, P_ROWS), dtype=q_c.dtype, buffer=nl.sbuf)
            nisa.activation(dst=t, op=nl.copy, data=qT_ps, scale=scale)
            per.append(t)
        qT.append(per)
    KT, VT = kv["KT"], kv["V"]
    m_all = [nl.ndarray((P_ROWS, nact), dtype=nl.float32, buffer=nl.sbuf) for _ in range(S)]
    l_all = [nl.ndarray((P_ROWS, nact), dtype=nl.float32, buffer=nl.sbuf) for _ in range(S)]
    oT_all = [nl.ndarray((dn, nact * W), dtype=nl.float32, buffer=nl.sbuf) for _, dn in sl]
    for j, (a, b) in enumerate(folds):  # dma-lint: allowed (per key-tile fold, static)
        FKf = (b - a) * P_ROWS
        nkt = b - a
        pTb = nl.ndarray((P_ROWS, nkt * W), dtype=q_c.dtype, buffer=nl.sbuf)  # key tile k, head s: k * W + s * 128
        p = []
        for s in range(S):  # dma-lint: allowed (q heads of one kv head)
            nch = -(-FKf // SC)
            mpart = nl.ndarray((P_ROWS, nch), dtype=nl.float32, buffer=nl.sbuf)
            sm = nl.ndarray((P_ROWS, FKf), dtype=nl.float32, buffer=nl.sbuf)
            for ci in range(nch):
                c = ci * SC
                n = min(SC, FKf - c)
                s_ps = nl.ndarray((P_ROWS, SC), dtype=nl.float32, buffer=nl.psum)
                for i, (_, dn) in enumerate(sl):
                    nisa.nc_matmul(dst=s_ps[0:P_ROWS, 0:n], stationary=qT[s][i],
                                   moving=KT[i][0:dn, a * P_ROWS + c:a * P_ROWS + c + n], accumulate=(i > 0))
                nisa.range_select(
                    dst=sm[0:P_ROWS, c:c + n], on_true_tile=s_ps[0:P_ROWS, 0:n],
                    comp_op0=nl.greater_equal, comp_op1=nl.less_equal, bound0=lo, bound1=qp0,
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
        # PV, transposed per slice: O^T[:, all heads] += V_k[:, slice]^T x P^T_k, per key tile
        o_ps = [nl.ndarray((dn, W), dtype=nl.float32, buffer=nl.psum) for _, dn in sl]
        for k in range(nkt):
            kt = a + k
            if not p_dma:
                pT_ps = nl.ndarray((P_ROWS, W), dtype=q_c.dtype, buffer=nl.psum)
                for s in range(S):
                    nisa.nc_transpose(dst=pT_ps[0:P_ROWS, s * P_ROWS:(s + 1) * P_ROWS],
                                      data=p[s][0:P_ROWS, k * P_ROWS:(k + 1) * P_ROWS])
                nisa.tensor_copy(dst=pTb[0:P_ROWS, k * W:(k + 1) * W], src=pT_ps)
            for i, (d0, dn) in enumerate(sl):
                nisa.nc_matmul(dst=o_ps[i], stationary=VT[0:P_ROWS, kt * D + d0:kt * D + d0 + dn],
                               moving=pTb[0:P_ROWS, k * W:(k + 1) * W], accumulate=(k > 0))
            yield
        for i, (_, dn) in enumerate(sl):
            nisa.tensor_copy(dst=oT_all[i][0:dn, j * W:(j + 1) * W], src=o_ps[i])
    o4 = nl.ndarray((P_ROWS, S * D), dtype=out_c.dtype, buffer=nl.sbuf)
    for s in range(S):
        _combine(nact, W, s, sl, m_all[s], l_all[s], oT_all, o4, s * D)
        yield
    nisa.dma_copy(dst=out_c[r0:r0 + P_ROWS, col0:col0 + S * D], src=o4)


def _chunk_n_steps(S, prior, C, qb):
    return sum(S + b - a for a, b in chunk_folds_of(prior, C, qb)) + S


def _combine(nact, W, s, sl, m_all, l_all, oT_all, o_sb, col0):
    """o_sb[:, col0:col0 + D] = sum_f O_f exp(m_f - M) / sum_f l_f exp(m_f - M) for head ``s``."""
    D = sl[-1][0] + sl[-1][1]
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
        for i, (d0, dn) in enumerate(sl):
            nisa.nc_transpose(dst=o_ps2[0:P_ROWS, d0:d0 + dn], data=oT_all[i][0:dn, c0:c0 + P_ROWS])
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
                          q_heads: int, kv_heads: int, block_size: int, n_dec_tiles: int, dec_groups: int,
                          dec_folds: int, dec_nbf: int, kv_layout: str, scale: float | None = None,
                          window: int = 0, p_dma: bool | None = None):
    """Attention of every row of a mixed step (a traced body; ``plan`` gives the static ints).

    Args:
        q_c: ``[C, Hq * D]`` chunk queries (normed and rotated as the model needs, unscaled).
        q_dec: ``[n_dec_tiles * 128, D]`` decode queries packed by ``pack_decode_q``.
        k_cache, v_cache: paged caches of ``pages * block_size * Hkv * D`` elements in ``kv_layout``
            (``"token"`` or ``"head"``), already holding every new K/V row.
        chunk_qpos: ``[C, 1]`` fp32 position of each chunk row; chunk_ids: ``[chunk_nbf, chunk_folds]``
            int32, row b column fo = page ``fo * chunk_nbf + b`` of the chunk's sequence.
        dec_qpos: ``[n_dec_tiles * 128, 1]`` fp32; dec_ids: ``[n_dec_tiles * dec_nbf, G * dec_folds]``.
        out_c: ``[C, Hq * D]``; out_dec: ``[n_dec_tiles * 128, D]`` (rows as q_dec).
        scale: softmax scale (default ``D ** -0.5``); window: sliding window in keys (0 = full causal).
        p_dma: chunk P^T by DMA transpose (True) or PE (False); default as the fork (P bytes vs decode KV bytes).
    """
    C = chunk
    D = q_dec.shape[1]
    Hkv = kv_heads
    S = q_heads // Hkv
    bs = block_size
    assert q_c.shape[1] == q_heads * D, (q_c.shape, q_heads, D)
    n = 1
    for x in k_cache.shape:
        n *= x
    PE = bs * Hkv * D
    assert n % PE == 0 and C % P_ROWS == 0 and window >= 0, (k_cache.shape, PE, C, window)
    kv = _kv_strides(kv_layout, Hkv, D, bs)
    if scale is None:
        scale = D ** -0.5
    k_blk = k_cache.reshape((n // PE, PE))
    v_blk = v_cache.reshape((n // PE, PE))
    nqb = C // P_ROWS
    keypos = nl.ndarray((P_ROWS, bs * dec_nbf), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(dst=keypos, pattern=[[1, bs], [bs, dec_nbf]], offset=0, channel_multiplier=0)
    if p_dma is None:
        p_bytes = q_heads * sum(P_ROWS * (chunk_prior + (qb + 1) * P_ROWS) for qb in range(nqb)) * 2
        dec_bytes = n_dec_tiles * dec_groups * dec_folds * dec_nbf * bs * D * 2 * 2
        p_dma = p_bytes > dec_bytes
    # Two streams, chunk and decode, advanced in proportion so decode KV DMA runs under chunk compute.
    streams = [[], []]
    for j in range(Hkv):
        kvj = {}
        streams[0].append((_chunk_kv_steps(chunk_folds, chunk_nbf, k_blk, v_blk, chunk_ids, D, Hkv, kv, j, kvj),
                           chunk_folds))
        for qb in range(nqb):
            streams[0].append((_chunk_tile_steps(qb, S, j * S * D, chunk_prior, C, D, q_c, chunk_qpos, kvj, out_c,
                                                 p_dma, scale, window), _chunk_n_steps(S, chunk_prior, C, qb)))
    for w in range(n_dec_tiles):
        streams[1].append((_dec_tile_steps(w, dec_groups, dec_folds, dec_nbf, q_dec, k_blk, v_blk, dec_qpos, dec_ids,
                                           out_dec, keypos, scale, window, kv, Hkv, D),
                           _dec_n_steps(dec_groups, dec_folds, bs)))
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
                  chunk_nbf: int, bsz: int, q_heads: int, kv_heads: int, n_dec_tiles: int, dec_groups: int,
                  dec_folds: int, dec_nbf: int, tag: str = "rg", **_):
    """The kernel's tables from the engine's inputs, once per step (private HBM, shared by every layer).

    block_table: the chunk sequence's page table (``W`` entries); block_tables: ``[B, W_d]`` the decode
    rows' tables; positions_c ``[C]``, positions_d ``[B]`` int32. Pages past a table's width are page 0
    (the engine's scratch page): their keys lie past every row's position, so the mask hides them.
    Items of one decode row (one per kv head) share its page ids: loaded once, copied on chip."""
    W = 1
    for s in block_table.shape:
        W *= s
    Wd = block_tables.shape[-1]
    G = dec_groups
    Hkv = kv_heads
    S = q_heads // Hkv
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
    tiles = []
    first = {}  # decode row -> (tile, group) of its kv head 0 item
    for w in range(n_dec_tiles):  # dma-lint: allowed (one tile per 128 / S items)
        t = nl.ndarray((dec_nbf, G * dec_folds), dtype=nl.int32, buffer=nl.sbuf, name=f"{tag}_did{w}")
        nisa.memset(dst=t, value=0)
        tiles.append(t)
        for gi in range(G):  # dma-lint: allowed (page ids, once per step)
            v = w * G + gi
            b = v // Hkv
            if b >= bsz:
                break
            cols = slice(gi * dec_folds, (gi + 1) * dec_folds)
            if b in first:
                w0, g0 = first[b]
                nisa.tensor_copy(dst=t[0:dec_nbf, cols], src=tiles[w0][0:dec_nbf, g0 * dec_folds:(g0 + 1) * dec_folds])
                continue
            first[b] = (w, gi)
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

    # decode row positions: item v = b * Hkv + j has rows v * r .. v * r + S at positions_d[b]; others BIG
    dec_qpos = nl.ndarray((n_dec_tiles * P_ROWS, 1), dtype=nl.float32, buffer=nl.hbm, name=f"{tag}_dqp")
    big = nl.ndarray((P_ROWS, n_dec_tiles), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_big")
    nisa.memset(dst=big, value=BIG)
    nisa.dma_copy(dst=dec_qpos.ap(pattern=[[1, P_ROWS], [P_ROWS, n_dec_tiles]], offset=0), src=big)
    pdi = nl.ndarray((bsz, 1), dtype=nl.int32, buffer=nl.sbuf, name=f"{tag}_pdi")
    nisa.dma_copy(dst=pdi, src=positions_d.ap(pattern=[[1, bsz], [1, 1]], offset=0))
    pdf = nl.ndarray((bsz, 1), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_pdf")
    nisa.tensor_copy(dst=pdf, src=pdi)
    for j in range(Hkv):  # dma-lint: allowed (once per step)
        for s in range(S):  # dma-lint: allowed (once per step)
            nisa.dma_copy(dst=dec_qpos.ap(pattern=[[Hkv * r, bsz], [1, 1]], offset=j * r + s), src=pdf)
    return chunk_ids, did, chunk_qpos, dec_qpos


def pack_decode_q(q_d, *, bsz: int, q_heads: int, kv_heads: int, n_dec_tiles: int, dec_groups: int, tag: str,
                  **_):
    """q_d ``[B, Hq * D]`` -> ``[n_dec_tiles * 128, D]`` private HBM: item ``v = b * Hkv + j`` (its S q
    heads) at rows ``v * r .. v * r + S``, every other row zero (r = 128 / G)."""
    D = q_d.shape[1] // q_heads
    S = q_heads // kv_heads
    n_items = bsz * kv_heads
    r = P_ROWS // dec_groups
    qd = nl.ndarray((n_dec_tiles * P_ROWS, D), dtype=q_d.dtype, buffer=nl.hbm, name=f"{tag}_qdec")
    z = nl.ndarray((P_ROWS, D), dtype=q_d.dtype, buffer=nl.sbuf, name=f"{tag}_qz")
    nisa.memset(dst=z, value=0.0)
    for w in range(n_dec_tiles):  # dma-lint: allowed (one 128-row tile per G items)
        nisa.dma_copy(dst=qd[w * P_ROWS:(w + 1) * P_ROWS, 0:D], src=z)
    nisa.dma_copy(dst=qd.ap(pattern=[[r * D, n_items], [1, S * D]], offset=0),
                  src=q_d.ap(pattern=[[S * D, n_items], [1, S * D]], offset=0))
    return qd


def unpack_decode_rows(out_dec, *, bsz: int, q_heads: int, kv_heads: int, dec_groups: int, tag: str, **_):
    """``pack_decode_q``'s inverse on the output: ``[B, Hq * D]`` private HBM."""
    D = out_dec.shape[1]
    S = q_heads // kv_heads
    n_items = bsz * kv_heads
    r = P_ROWS // dec_groups
    y = nl.ndarray((bsz, q_heads * D), dtype=out_dec.dtype, buffer=nl.hbm, name=f"{tag}_ody")
    nisa.dma_copy(dst=y.ap(pattern=[[S * D, n_items], [1, S * D]], offset=0),
                  src=out_dec.ap(pattern=[[r * D, n_items], [1, S * D]], offset=0))
    return y
