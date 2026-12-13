"""Qwen3.6-35B-A3B TP8 decode step: embedding, the decoder layers and the vocab-split head in one kernel.

One NEFF per step (the 8B lesson: each collective NEFF launch costs about 0.4 ms over its device time).
``step_source(kinds)`` writes the entry kernel for a list of layer kinds (``"g"`` Gated DeltaNet,
``"a"`` full attention), so a short build (``USMITH_STEP_LAYERS``) has the same per-rank shapes as the
40-layer model and N/2N builds give the per-layer time.

Per layer: RMSNorm (1 + w) -> mixer -> out-proj (row-parallel, partial sums in SBUF) -> SBUF all-reduce
-> residual -> RMSNorm (1 + w) -> router top-8 + routed experts + shared expert -> SBUF all-reduce ->
residual. The shared expert runs beside ``moe_tkg`` as two small matmuls, gated by sigmoid(x . w_sgate).

Every intermediate is private HBM or SBUF (methodology/DEVICE.md: at LNC1 ``shared_hbm`` is one buffer
per HBM pair). Buffer names carry ``L{i}_`` and nkilib's own SBUF names are prefixed with
``sbuf_name_scope``, so 40 layers trace into one program without duplicate op names.

Per-rank shapes (TP8): hidden 2048; DeltaNet 2 key / 4 value heads of 128, conv channels 1024; attention
2 q heads and 1 replicated KV head of 256, rotary 64; experts 256 + 1 shared, 64 intermediate columns.
Neuron host only: imports nki.
"""
from __future__ import annotations

import contextlib
import os

import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl

from engines.qwen3_6_35b_a3b.kernels.mixed_attention import attention_decode_body
from engines.qwen3_6_35b_a3b.kernels.mixed_gdn import gdn_decode_body
from usmith.kernels.nki_utils import private_shared_hbm
from usmith.kernels.nki_utils import sbuf_name_scope as _sbuf_name_scope

NO_SCOPE = os.environ.get("USMITH_Q36_NO_SCOPE") == "1"  # diagnostic: no nkilib SBUF name prefixes


def sbuf_name_scope(prefix):
    return contextlib.nullcontext() if NO_SCOPE else _sbuf_name_scope(prefix)

TP = 8
D = 2048
EPS = 1e-6
HK, HV, DK, DV = 2, 4, 128, 128
CONV = 2 * HK * DK + HV * DV          # 1024 conv channels: q | k | v
ZW = HV * DV                          # 512
GDN_N = CONV + ZW + 2 * HV            # in-proj columns: qkv | z | b | a
HQ, HD, ROT = 2, 256, 64
ATT_N = HQ * 2 * HD + 2 * HD          # q|gate per head, k, v
E, TOPK, IE = 256, 8, 64              # routed experts, top-k, intermediate columns per rank
HEAD_BIG = float(1 << 24)             # above any vocab index; float32 holds every index below it exactly


# ------------------------------------------------------------------ building blocks
def rms1p(x, w1p, name, B):
    """x [B, D] -> x * rsqrt(mean(x^2) + eps) * w1p in bf16 private HBM. w1p is fp32 [1, D] = 1 + gamma
    (Qwen3.5's RMSNorm offset, applied in fp32 at export)."""
    t = nl.ndarray((B, D), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_x")
    nisa.dma_copy(dst=t, src=x)
    sq = nl.ndarray((B, D), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_sq")
    red = nl.ndarray((B, 1), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_r")
    nisa.activation_reduce(sq, op=nl.square, data=t, reduce_op=nl.add, reduce_res=red)
    nisa.activation(red, op=nl.rsqrt, data=red, scale=1.0 / D, bias=EPS)
    nisa.tensor_scalar(t, t, op0=nl.multiply, operand0=red)
    g = nl.ndarray((B, D), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_g")
    nisa.dma_copy(dst=g, src=w1p.ap(pattern=[[0, B], [1, D]], offset=0))
    o = nl.ndarray((B, D), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"{name}_o")
    nisa.tensor_tensor(o, t, g, nl.multiply)
    out = nl.ndarray((B, D), dtype=nl.bfloat16, buffer=nl.hbm, name=name)
    nisa.dma_copy(dst=out, src=o)
    return out


def gemv(x, w, name, B, out_dtype=nl.bfloat16, to_sbuf=False):
    """x [B, K] (HBM) @ w [K, N] (HBM) -> [B, N] in private HBM, or an SBUF tile with ``to_sbuf``.

    x is loaded once as contiguous rows and transposed on the tensor engine into x^T [128, K/128 * B]
    (the stationary operand). Each 512-column block of w arrives in one DMA as [128, K/128, 512]
    (row k = kt * 128 + p); the blocks have no dependence on each other, so their loads run ahead of
    the matmuls as far as SBUF allows. One PSUM bank accumulates each block. B <= 128.
    """
    K, N = w.shape
    nk = (K + 127) // 128
    xs = nl.ndarray((B, K), dtype=x.dtype, buffer=nl.sbuf, name=f"{name}_xs")
    nisa.dma_copy(dst=xs, src=x)
    xT = nl.ndarray((128, nk * B), dtype=x.dtype, buffer=nl.sbuf, name=f"{name}_xT")
    for kt in range(nk):
        kk = min(128, K - kt * 128)
        tp = nl.ndarray((kk, B), dtype=x.dtype, buffer=nl.psum)  # transpose keeps the input dtype (gen3+)
        nisa.nc_transpose(dst=tp, data=xs[0:B, kt * 128:kt * 128 + kk])
        nisa.tensor_copy(dst=xT[0:kk, kt * B:(kt + 1) * B], src=tp)
    out = nl.ndarray((B, N), dtype=out_dtype, buffer=nl.sbuf if to_sbuf else nl.hbm, name=f"{name}_out")
    full = K // 128  # whole 128-row k tiles; a K < 128 or remainder tile loads separately
    for n0 in range(0, N, 512):
        nt = min(512, N - n0)
        wt = nl.ndarray((128, max(full, 1), nt), dtype=w.dtype, buffer=nl.sbuf)
        if full:
            nisa.dma_copy(dst=wt[0:128, 0:full, 0:nt],
                          src=w.ap(pattern=[[N, 128], [128 * N, full], [1, nt]], offset=n0))
        rem = K - full * 128
        if rem:
            wr = nl.ndarray((rem, nt), dtype=w.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=wr, src=w[full * 128:K, n0:n0 + nt])
        ps = nl.ndarray((B, nt), dtype=nl.float32, buffer=nl.psum)
        for kt in range(nk):
            mov = wt[0:128, kt, 0:nt] if kt < full else wr
            kk = 128 if kt < full else rem
            nisa.nc_matmul(dst=ps, stationary=xT[0:kk, kt * B:(kt + 1) * B], moving=mov, accumulate=kt > 0)
        if to_sbuf:
            nisa.tensor_copy(dst=out[0:B, n0:n0 + nt], src=ps)
        else:
            o = nl.ndarray((B, nt), dtype=out_dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=o, src=ps)
            nisa.dma_copy(dst=out[0:B, n0:n0 + nt], src=o)
    return out


def cols(src_sb, c0, c1, dtype, name, B):
    """Columns [c0, c1) of an SBUF tile as a contiguous private-HBM tensor [B, c1 - c0] of ``dtype``."""
    n = c1 - c0
    t = nl.ndarray((B, n), dtype=dtype, buffer=nl.sbuf, name=f"{name}_sb")
    nisa.tensor_copy(dst=t, src=src_sb[0:B, c0:c1])
    out = nl.ndarray((B, n), dtype=dtype, buffer=nl.hbm, name=name)
    nisa.dma_copy(dst=out, src=t)
    return out


def all_reduce_residual(part, h, group, name, B, in_sbuf):
    """h + sum over TP ranks of ``part`` ([B, D] bf16, an SBUF tile if ``in_sbuf`` else HBM). The
    collective runs on SBUF tiles: a partial in SBUF is reduced without an HBM store and reload (8B T035)."""
    if in_sbuf:
        src = part
    else:
        src = nl.ndarray((B, D), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"{name}_in")
        nisa.dma_copy(dst=src, src=part)
    s = nl.ndarray((B, D), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"{name}_sum")
    ncc.all_reduce(srcs=[src], dsts=[s], replica_group=group, op=nl.add)
    hn = nl.ndarray((B, D), dtype=nl.bfloat16, buffer=nl.hbm, name=f"h_{name}")
    nl.store(hn, value=nl.add(nl.load(h), s))
    return hn


# ------------------------------------------------------------------ layers
def slot_index(slots, b, R, name):
    """SBUF int32 [R, 1]: slots[b] * R + p, the rows of slot slots[b] in a [S * R, C] view."""
    si = nl.ndarray((R, 1), dtype=nl.int32, buffer=nl.sbuf, name=f"{name}_si")
    nisa.dma_copy(dst=si, src=slots.ap(pattern=[[0, R], [1, 1]], offset=b))
    sf = nl.ndarray((R, 1), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_sf")
    nisa.tensor_copy(dst=sf, src=si)
    io = nl.ndarray((R, 1), dtype=nl.int32, buffer=nl.sbuf, name=f"{name}_io")
    nisa.iota(io, [[0, 1]], offset=0, channel_multiplier=1)
    iof = nl.ndarray((R, 1), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_iof")
    nisa.tensor_copy(dst=iof, src=io)
    nisa.tensor_scalar(sf, sf, op0=nl.multiply, operand0=float(R))
    nisa.tensor_tensor(sf, sf, iof, nl.add)
    idx = nl.ndarray((R, 1), dtype=nl.int32, buffer=nl.sbuf, name=f"{name}_idx")
    nisa.tensor_copy(dst=idx, src=sf)
    return idx


def slot_rows(state, R, C, slots, B, name):
    """Gather each row's slot of ``state`` (viewed [S * R, C]) into private HBM [B * R, C]: one
    indirect DMA of R partitions per row (the 256 KB recurrent state in 4 KB rows, not 512 pieces).
    The non-indirect side of a vector-DGE DMA must be SBUF, so each row lands in SBUF first."""
    S = state.shape[0]
    view = state.reshape((S * R, C))
    out = nl.ndarray((B * R, C), dtype=state.dtype, buffer=nl.hbm, name=name)
    idx = []
    for b in range(B):
        ib = slot_index(slots, b, R, f"{name}{b}")
        t = nl.ndarray((R, C), dtype=state.dtype, buffer=nl.sbuf, name=f"{name}{b}_sb")
        nisa.dma_copy(dst=t, src=view.ap(pattern=[[C, R], [1, C]], offset=0, vector_offset=ib, indirect_dim=0))
        nisa.dma_copy(dst=out[b * R:(b + 1) * R, 0:C], src=t)
        idx.append(ib)
    return out, idx


def slot_store(state, R, C, rows, idx, B):
    """Write rows [B * R, C] back to each row's slot of ``state`` (in place), with slot_rows' indices."""
    S = state.shape[0]
    view = state.reshape((S * R, C))
    for b in range(B):
        t = nl.ndarray((R, C), dtype=state.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=t, src=rows[b * R:(b + 1) * R, 0:C])
        nisa.dma_copy(dst=view.ap(pattern=[[C, R], [1, C]], offset=0, vector_offset=idx[b], indirect_dim=0), src=t)


# state views: conv [S, CONV, 3] as [S * 8, 384] bf16; recurrent [S, HV, DK, DV] as [S * 64, 1024] fp32
CONV_R, CONV_C = 8, CONV * 3 // 8
REC_R, REC_C = 64, HV * DK * DV // 64


def gdn_layer(i, h, B, group, state_slots, ln1, w_in, conv_w, dt_bias, a_log, norm_w, w_out,
              conv_state, rec_state):
    """Gated DeltaNet mixer + out-proj + all-reduce + residual.

    conv_state [S, CONV, 3] bf16 and rec_state [S, HV, DK, DV] fp32 hold one row per sequence slot;
    row b of the step reads and writes slot state_slots[b] in place (padded rows use slot 0, never read
    for a real row). The host zeroes a slot before a request's first chunk."""
    t, s = f"L{i}", f"S{i}"  # t: the mixer bodies' names; s: this function's own
    conv_rows, cidx = slot_rows(conv_state, CONV_R, CONV_C, state_slots, B, f"{s}_cg")
    rec_rows, ridx = slot_rows(rec_state, REC_R, REC_C, state_slots, B, f"{s}_rg")
    xn = rms1p(h, ln1, f"{s}_xn", B)
    p = gemv(xn, w_in, f"{s}_in", B, out_dtype=nl.float32, to_sbuf=True)
    qkv = cols(p, 0, CONV, nl.bfloat16, f"{s}_qkv", B)
    z = cols(p, CONV, CONV + ZW, nl.bfloat16, f"{s}_z", B)
    b = cols(p, CONV + ZW, CONV + ZW + HV, nl.float32, f"{s}_b", B)
    a = cols(p, CONV + ZW + HV, GDN_N, nl.float32, f"{s}_a", B)
    with private_shared_hbm():
        y, conv_new, rec_new = gdn_decode_body(qkv, z, b, a, conv_w, dt_bias, a_log, norm_w,
                                               conv_rows.reshape((B, CONV, 3)),
                                               rec_rows.reshape((B * HV, DK, DV)), B, HK, HV, DK, DV, t)
    slot_store(conv_state, CONV_R, CONV_C, conv_new.reshape((B * CONV_R, CONV_C)), cidx, B)
    slot_store(rec_state, REC_R, REC_C, rec_new.reshape((B * REC_R, REC_C)), ridx, B)
    o = gemv(y, w_out, f"{s}_out", B, to_sbuf=True)
    return all_reduce_residual(o, h, group, f"{s}_mix", B, True)


def attn_layer(i, h, B, group, cos, sin, slots, prior_idx, prior_len, prior_max,
               ln1, w_qkv, q_norm, k_norm, w_o, k_cache, v_cache):
    """Gated full attention (decode rows) + out-proj + all-reduce + residual. k_cache/v_cache
    [slots, HD] bf16 get the new rows in place."""
    t, s = f"L{i}", f"S{i}"  # t: the mixer bodies' names; s: this function's own
    xn = rms1p(h, ln1, f"{s}_xn", B)
    p = gemv(xn, w_qkv, f"{s}_qkv", B, to_sbuf=True)
    qg = cols(p, 0, HQ * 2 * HD, nl.bfloat16, f"{s}_qg", B)
    k = cols(p, HQ * 2 * HD, HQ * 2 * HD + HD, nl.bfloat16, f"{s}_k", B)
    v = cols(p, HQ * 2 * HD + HD, ATT_N, nl.bfloat16, f"{s}_v", B)
    y = nl.ndarray((B, HQ * HD), dtype=nl.bfloat16, buffer=nl.hbm, name=f"{s}_y")
    with private_shared_hbm():
        attention_decode_body(qg, k, v, slots, prior_idx, prior_len, q_norm, k_norm, cos, sin,
                              k_cache, v_cache, y, B, HQ, HD, prior_max, t)
    o = gemv(y, w_o, f"{s}_o", B, to_sbuf=True)
    return all_reduce_residual(o, h, group, f"{s}_mix", B, True)


def bcast_f32(src, off, R, name):
    """SBUF fp32 [R, 1]: the int32 src[off] (src flat, HBM) on every one of R partitions."""
    si = nl.ndarray((R, 1), dtype=nl.int32, buffer=nl.sbuf, name=f"{name}_i")
    nisa.dma_copy(dst=si, src=src.ap(pattern=[[0, R], [1, 1]], offset=off))
    sf = nl.ndarray((R, 1), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_f")
    nisa.tensor_copy(dst=sf, src=si)
    return sf


def part_iota(R, name, mod=None):
    """SBUF fp32 [R, 1]: the partition index p (p % mod with ``mod``, for mod dividing R)."""
    io = nl.ndarray((R, 1), dtype=nl.int32, buffer=nl.sbuf, name=f"{name}_ii")
    nisa.iota(io, [[0, 1]], offset=0, channel_multiplier=1)
    f = nl.ndarray((R, 1), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_if")
    nisa.tensor_copy(dst=f, src=io)
    if mod:
        for q in range(mod, R, mod):
            nisa.tensor_scalar(f[q:q + mod], f[q:q + mod], op0=nl.subtract, operand0=float(q))
    return f


def row_index(ef, scale, add, R, name, const=0.0):
    """SBUF int32 [R, 1] = ef * scale + add (a tile, or None) + const: fp32 math (exact below 2^24)."""
    t = nl.ndarray((R, 1), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_t")
    nisa.tensor_scalar(t, ef, op0=nl.multiply, operand0=float(scale), op1=nl.add, operand1=float(const))
    if add is not None:
        nisa.tensor_tensor(t, t, add, nl.add)
    ix = nl.ndarray((R, 1), dtype=nl.int32, buffer=nl.sbuf, name=f"{name}_x")
    nisa.tensor_copy(dst=ix, src=t)
    return ix


NB = TOPK + 1  # expert blocks per row: the router's 8, then the shared expert
GU = 2 * IE  # gate-up columns per expert (gate then up)
KT = D // 128  # k = p * KT + kt: each partition's 16 k values are contiguous rows of the weights


def moe_experts(i, xn, aff, idx, w_gu, w_d, w_sgu, w_sd, w_sgate, B):
    """The 8 routed experts and the shared expert for each row, as two gemvs.

    Gate-up: x [1, D] @ [D, 9 * 128] (the 8 picked experts' [D, 128] blocks, then the shared one).
    x is the stationary operand and the weights stream as the moving one, 512 columns per matmul,
    48 matmuls per row (nkilib's selective-expert path swaps the operands: 256 one-column matmuls
    with a 128 x 128 weight load each). With k = p * 16 + kt, partition p of an expert block is one
    contiguous 4 KB weight row, so each expert arrives in one indirect DMA (row e * 128 + p).

    Down: act [1, 9 * 64] @ [9 * 64, D], contracted on partitions in 128-row chunks (two experts per
    chunk); each partition's activation is scaled by its expert's weight first (the router's
    normalized top-8 affinity, or sigmoid(x . w_sgate) for the shared expert).
    Returns SBUF bf16 [B, D]."""
    s = f"S{i}"
    tot = nl.ndarray((B, D), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"{s}_ex_tot")
    gu_rows = w_gu.reshape((E * 128, KT * GU))
    d_rows = w_d.reshape((E * IE, D))
    aff_rows = aff.reshape((B * E, 1))
    idx_flat = idx.reshape((B * TOPK,))
    p128 = part_iota(128, f"{s}_p128")
    p64 = part_iota(128, f"{s}_p64", mod=IE)
    nc = (NB * IE + 127) // 128
    for r in range(B):
        n = f"{s}_ex{r}"
        xT = nl.ndarray((128, KT), dtype=xn.dtype, buffer=nl.sbuf, name=f"{n}_xT")
        nisa.dma_copy(dst=xT, src=xn.ap(pattern=[[KT, 128], [1, KT]], offset=r * D))
        # gate-up weights [128, 16, 9 * 128]: one indirect DMA per routed expert, then the shared block
        wt = nl.ndarray((128, KT, NB * GU), dtype=w_gu.dtype, buffer=nl.sbuf, name=f"{n}_wt")
        ef = []
        for j in range(TOPK):
            e = bcast_f32(idx_flat, r * TOPK + j, 128, f"{n}_e{j}")
            ef.append(e)
            ie = row_index(e, 128, p128, 128, f"{n}_gi{j}")
            nisa.dma_copy(dst=wt[0:128, 0:KT, j * GU:(j + 1) * GU],
                          src=gu_rows.ap(pattern=[[KT * GU, 128], [1, KT * GU]], offset=0,
                                         vector_offset=ie, indirect_dim=0))  # 2D: a 3D source went to software DGE
        nisa.dma_copy(dst=wt[0:128, 0:KT, TOPK * GU:NB * GU],
                      src=w_sgu.ap(pattern=[[KT * GU, 128], [GU, KT], [1, GU]], offset=0))
        # down weights, chunk c = experts 2c and 2c + 1 (rows e * 64 + p % 64); the last chunk is shared
        wd, wq = [], nl.ndarray((128, nc), dtype=nl.float32, buffer=nl.sbuf, name=f"{n}_wq")
        for c in range(nc):
            kk = min(128, NB * IE - c * 128)
            t = nl.ndarray((kk, D), dtype=w_d.dtype, buffer=nl.sbuf, name=f"{n}_wd{c}")
            if c * 2 < TOPK:
                ec = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf, name=f"{n}_ec{c}")
                nisa.tensor_copy(dst=ec[0:IE], src=ef[2 * c][0:IE])
                nisa.tensor_copy(dst=ec[IE:128], src=ef[2 * c + 1][IE:128])
                di = row_index(ec, IE, p64, 128, f"{n}_di{c}")
                nisa.dma_copy(dst=t, src=d_rows.ap(pattern=[[D, 128], [1, D]], offset=0, vector_offset=di,
                                                   indirect_dim=0))
                aidx = row_index(ec, 1, None, 128, f"{n}_aa{c}", const=float(r * E))
                nisa.dma_copy(dst=wq[0:128, c:c + 1],
                              src=aff_rows.ap(pattern=[[1, 128], [1, 1]], offset=0, vector_offset=aidx,
                                              indirect_dim=0))
            else:
                nisa.dma_copy(dst=t, src=w_sd)
            wd.append((t, kk))
        # shared-expert gate on the shared chunk's partitions: sigmoid(x . w_sgate)
        kk_s = wd[-1][1]
        xs = nl.ndarray((kk_s, D), dtype=nl.float32, buffer=nl.sbuf, name=f"{n}_sgx")
        nisa.dma_copy(dst=xs, src=xn.ap(pattern=[[0, kk_s], [1, D]], offset=r * D))
        ws = nl.ndarray((kk_s, D), dtype=nl.float32, buffer=nl.sbuf, name=f"{n}_sgw")
        nisa.dma_copy(dst=ws, src=w_sgate.ap(pattern=[[0, kk_s], [1, D]], offset=0))
        nisa.tensor_tensor(xs, xs, ws, nl.multiply)
        nisa.tensor_reduce(dst=wq[0:kk_s, nc - 1:nc], op=nl.add, data=xs, axis=1)
        nisa.activation(wq[0:kk_s, nc - 1:nc], op=nl.sigmoid, data=wq[0:kk_s, nc - 1:nc])
        # gate-up matmuls: per kt, the 1-column x^T stays loaded for the 512-column weight blocks
        blocks = [(c0, min(c0 + 512, NB * GU)) for c0 in range(0, NB * GU, 512)]
        ps = [nl.ndarray((1, c1 - c0), dtype=nl.float32, buffer=nl.psum) for c0, c1 in blocks]
        for kt in range(KT):
            for (c0, c1), p_ in zip(blocks, ps):
                nisa.nc_matmul(dst=p_, stationary=xT[0:128, kt:kt + 1], moving=wt[0:128, kt, c0:c1],
                               accumulate=kt > 0)
        gu = nl.ndarray((1, NB * GU), dtype=nl.float32, buffer=nl.sbuf, name=f"{n}_gu")
        for (c0, c1), p_ in zip(blocks, ps):
            nisa.tensor_copy(dst=gu[0:1, c0:c1], src=p_)
        act = nl.ndarray((1, NB * IE), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"{n}_act")
        g = nl.ndarray((1, IE), dtype=nl.float32, buffer=nl.sbuf, name=f"{n}_g")
        for j in range(NB):
            nisa.activation(g, op=nl.silu, data=gu[0:1, j * GU:j * GU + IE])
            nisa.tensor_tensor(act[0:1, j * IE:(j + 1) * IE], g, gu[0:1, j * GU + IE:(j + 1) * GU], nl.multiply)
        # down: act^T chunks on partitions, scaled per partition by the expert weight
        pd = [nl.ndarray((1, 512), dtype=nl.float32, buffer=nl.psum) for _ in range(D // 512)]
        for c, (t, kk) in enumerate(wd):
            tp = nl.ndarray((kk, 1), dtype=nl.bfloat16, buffer=nl.psum)
            nisa.nc_transpose(dst=tp, data=act[0:1, c * 128:c * 128 + kk])
            aT = nl.ndarray((kk, 1), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"{n}_aT{c}")
            nisa.tensor_scalar(aT, tp, op0=nl.multiply, operand0=wq[0:kk, c:c + 1])
            for q, p_ in enumerate(pd):
                nisa.nc_matmul(dst=p_, stationary=aT, moving=t[0:kk, q * 512:(q + 1) * 512], accumulate=c > 0)
        if B == 1:
            for q, p_ in enumerate(pd):
                nisa.tensor_copy(dst=tot[0:1, q * 512:(q + 1) * 512], src=p_)
        else:  # a row's result sits on partition 0: through HBM to partition r
            o = nl.ndarray((1, D), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"{n}_o")
            for q, p_ in enumerate(pd):
                nisa.tensor_copy(dst=o[0:1, q * 512:(q + 1) * 512], src=p_)
            oh = nl.ndarray((1, D), dtype=nl.bfloat16, buffer=nl.hbm, name=f"{n}_oh")
            nisa.dma_copy(dst=oh, src=o)
            nisa.dma_copy(dst=tot[r:r + 1, 0:D], src=oh)
    return tot


def moe_block(i, h, B, group, ln2, router_w, router_b, w_gu, w_d, w_sgu, w_sd, w_sgate):
    """Router top-8 + routed and shared experts (moe_experts) + all-reduce + residual.
    w_gu [E, D, 2, IE], w_d [E, IE, D] (this rank's 64 intermediate columns of every expert); shared
    expert w_sgu [D, 2*IE] (gate then up), w_sd [IE, D]; router_w [D, E], router_b [1, E] fp32,
    w_sgate [1, D] fp32 (replicated)."""
    from nkilib.core.router_topk.router_topk import router_topk
    from nkilib.core.utils.common_types import RouterActFnType

    s = f"S{i}"
    xn = rms1p(h, ln2, f"{s}_xm", B)
    logits = nl.ndarray((B, E), dtype=nl.float32, buffer=nl.hbm, name=f"{s}_rl")
    aff = nl.ndarray((B, E), dtype=nl.float32, buffer=nl.hbm, name=f"{s}_ra")
    idx = nl.ndarray((B, TOPK), dtype=nl.int32, buffer=nl.hbm, name=f"{s}_ri")
    with private_shared_hbm(), sbuf_name_scope(f"{s}_rt_"):
        router_topk(x=xn, w=router_w, w_bias=router_b, router_logits=logits, expert_affinities=aff,
                    expert_index=idx, act_fn=RouterActFnType.SOFTMAX, k=TOPK, x_hbm_layout=1,
                    x_sb_layout=0, router_pre_norm=True, norm_topk_prob=True)
    tot = moe_experts(i, xn, aff, idx, w_gu, w_d, w_sgu, w_sd, w_sgate, B)
    return all_reduce_residual(tot, h, group, f"{s}_moe", B, True)


# ------------------------------------------------------------------ prep and head
def prep_body(tokens, positions, embed, cos_table, sin_table):
    """Embedding rows [B, D] and the rotary cos/sin rows [B, ROT/2] (qk_norm_rope's layout)."""
    from nkilib.experimental.misc.gather import gather
    with private_shared_hbm():
        return gather(embed, 0, tokens), gather(cos_table, 0, positions), gather(sin_table, 0, positions)


def head_body(h, B, group, norm1p, lm_head, vocab_base):
    """Final norm, this rank's vocab columns (fp32 logits), local max, all-gather of (max, global index),
    global argmax. Ties across ranks pick the lowest index. vocab_base [1, 1] fp32 = rank * V/TP."""
    from nkilib.core.max.cascaded_max import cascaded_max
    vr = lm_head.shape[1]
    xn = rms1p(h, norm1p, "head_xn", B)
    logits = gemv(xn, lm_head, "head", B, out_dtype=nl.float32)
    with private_shared_hbm():
        vals, idx = cascaded_max(logits.reshape((B, vr)))
    # SBUF collective inputs (at LNC1 a collective source must not be shared HBM); one gather for the
    # per-rank max values and one for their global indices: gv[b, r], gx[b, r] = rank r's (max, index)
    v = nl.ndarray((B, 1), dtype=nl.float32, buffer=nl.sbuf, name="head_v")
    nisa.dma_copy(dst=v, src=vals.reshape((B, 1)))
    ix = nl.ndarray((B, 1), dtype=nl.float32, buffer=nl.sbuf, name="head_ix")
    nisa.dma_copy(dst=ix, src=idx.reshape((B, 1)))
    vb = nl.ndarray((B, 1), dtype=nl.float32, buffer=nl.sbuf, name="head_vb")
    nisa.dma_copy(dst=vb, src=vocab_base.ap(pattern=[[0, B], [1, 1]], offset=0))
    gi = nl.ndarray((B, 1), dtype=nl.float32, buffer=nl.sbuf, name="head_gi")
    nisa.tensor_tensor(gi, ix, vb, nl.add)
    gv = nl.ndarray((B, TP), dtype=nl.float32, buffer=nl.sbuf, name="head_gv")
    gx = nl.ndarray((B, TP), dtype=nl.float32, buffer=nl.sbuf, name="head_gx")
    ncc.all_gather(srcs=[v], dsts=[gv], replica_group=group, collective_dim=1)
    ncc.all_gather(srcs=[gi], dsts=[gx], replica_group=group, collective_dim=1)
    mx = nl.max(gv, axis=1, keepdims=True)
    eq = nl.ndarray((B, TP), dtype=nl.float32, buffer=nl.sbuf, name="head_eq")
    nisa.tensor_scalar(dst=eq, data=gv, op0=nl.equal, operand0=mx)
    d = nl.ndarray((B, TP), dtype=nl.float32, buffer=nl.sbuf, name="head_d")
    nisa.tensor_scalar(dst=d, data=gx, op0=nl.subtract, operand0=HEAD_BIG)
    c = nl.ndarray((B, TP), dtype=nl.float32, buffer=nl.sbuf, name="head_c")
    nisa.tensor_tensor(dst=c, data1=d, data2=eq, op=nl.multiply)
    nisa.tensor_scalar(dst=c, data=c, op0=nl.add, operand0=HEAD_BIG)
    best = nl.min(c, axis=1, keepdims=True)
    out = nl.ndarray((B, 1), dtype=nl.uint32, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    nl.store(out, value=nl.copy(best, dtype=nl.uint32))
    return out


# ------------------------------------------------------------------ entry kernel source
STEP_IN = ("tokens", "positions", "embed", "cos_table", "sin_table", "slots", "prior_idx", "prior_len", "state_slots")
STEP_HEAD = ("final_norm", "lm_head", "vocab_base")
GDN_W = ("ln1", "w_in", "conv_w", "dt_bias", "a_log", "norm_w", "w_out")
GDN_STATE = ("conv_state", "rec_state")
ATT_W = ("ln1", "w_qkv", "q_norm", "k_norm", "w_o")
ATT_STATE = ("k_cache", "v_cache")
MOE_W = ("ln2", "router_w", "router_b", "w_gu", "w_d", "w_sgu", "w_sd", "w_sgate")


def layer_args(i, kind):
    """Entry arguments of layer i: mixer weights, MoE weights, then the state tensors (updated in place)."""
    w, s = (GDN_W, GDN_STATE) if kind == "g" else (ATT_W, ATT_STATE)
    return [f"l{i}_{n}" for n in (*w, *MOE_W)], [f"l{i}_{n}" for n in s]


def step_source(kinds, bsz, prior_max, skip_moe=False):
    """Source of ``decode_step``: prep, the layers in ``kinds`` and the head; returns
    (next_token [B, 1] uint32, h [B, D] bf16 before the final norm, then every state tensor).
    ``skip_moe`` leaves out the MoE blocks (a diagnostic build; their weights stay in the signature)."""
    weights, states, body = [], [], []
    for i, kind in enumerate(kinds):
        w, s = layer_args(i, kind)
        weights += w
        states += s
        mixer, moe = w[:-len(MOE_W)], w[-len(MOE_W):]
        if kind == "g":
            body.append(f"    h = gdn_layer({i}, h, B, group, state_slots, {', '.join(mixer)}, {', '.join(s)})")
        else:
            body.append(f"    h = attn_layer({i}, h, B, group, cos, sin, slots, prior_idx, prior_len, "
                        f"{prior_max}, {', '.join(mixer)}, {', '.join(s)})")
        if not skip_moe:
            body.append(f"    h = moe_block({i}, h, B, group, {', '.join(moe)})")
    sig = ", ".join((*STEP_IN, *STEP_HEAD, *weights, *states))
    return "\n".join([
        "# AUTO-GENERATED by engines.qwen3_6_35b_a3b.kernels.step.step_source; do not edit.",
        "import nki",
        "import nki.collectives as ncc",
        "import nki.isa as nisa",
        "import nki.language as nl",
        "from engines.qwen3_6_35b_a3b.kernels.step import attn_layer, gdn_layer, head_body, moe_block, prep_body",
        "", "",
        "@nki.jit",
        f"def decode_step({sig}):",
        f"    B = {bsz}",
        f"    group = ncc.ReplicaGroup([list(range({TP}))])",
        "    h, cos, sin = prep_body(tokens, positions, embed, cos_table, sin_table)",
        *body,
        f"    h_out = nl.ndarray((B, {D}), dtype=nl.bfloat16, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)",
        "    nisa.dma_copy(dst=h_out, src=h)",
        f"    return (head_body(h, B, group, final_norm, lm_head, vocab_base), h_out, {', '.join(states)})",
        "",
    ])


def load_step(kinds, bsz, prior_max, out_dir, skip_moe=False):
    """Write the entry source for ``kinds`` to ``out_dir`` and return the ``decode_step`` kernel."""
    import importlib.util
    from pathlib import Path
    tag = "".join(kinds)
    src = Path(out_dir) / f"q36_step_{tag}{'_nomoe' if skip_moe else ''}_b{bsz}_p{prior_max}.py"
    src.write_text(step_source(kinds, bsz, prior_max, skip_moe))
    spec = importlib.util.spec_from_file_location(src.stem, src)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.decode_step
