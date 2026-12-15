"""Qwen4-35B-A3B step building blocks (one TP rank, LNC1): collectives, hyper-connection mixer + inject, PLE,
embedding expand, head. The step programs (``step.py``) compose them with Qwen3.6's mixer and MoE bodies.

Collectives run on SBUF tiles of at most 128 rows (an LNC1 collective source must not be shared HBM).
Every intermediate is private HBM or SBUF; names carry the caller's tag so 40 layers trace into one program.
Neuron host only: imports nki.
"""
from __future__ import annotations

import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl

from engines.qwen3_6_35b_a3b.kernels.step import HEAD_BIG, TP, D, gemv
from engines.qwen4_35b_a3b.kernels.hc import S, hc_inject_rows, hc_mix_rows, hc_pre_rows
from engines.qwen4_35b_a3b.kernels.ple import L as PLE_L
from engines.qwen4_35b_a3b.kernels.ple import (
    ple_post_chunk,
    ple_post_dec_rows,
    ple_pre_rows,
)

P = 128
DR = D // TP            # hidden slice of every stream on one rank
PC = S * DR             # PLE conv channels per rank
SD = S * D              # hyper width
PLE_R = 8               # PLE state slot [PC, 9] fp32 viewed as [8, 1152] rows (4.6 KB) for the slot DMAs
PLE_CC = PC * PLE_L // PLE_R


def tiles(n):
    return [(r0, min(P, n - r0)) for r0 in range(0, n, P)]


# ------------------------------------------------------------------ collectives
def ar_rows(src, n, width, dtype, group, name, p0=0):
    """Sum over ranks of src rows [p0, p0 + n) ([*, width] HBM) -> new private HBM [n, width].

    The add is elementwise, so when src is exactly [n, width] and n * width is a multiple of 128, the whole
    message goes as one [128, n * width / 128] all-reduce instead of one per 128-row tile (vision 46f1ad7:
    1.8 MB bf16 in 50 us vs 7 x 18.5 us tiled). Otherwise (row offset / wider src): 128-row tiles."""
    out = nl.ndarray((n, width), dtype=dtype, buffer=nl.hbm, name=name)
    if p0 == 0 and tuple(src.shape) == (n, width) and (n * width) % P == 0 and n > P:
        w = n * width // P
        views = [(src.reshape((P, w)), out.reshape((P, w)), 0, P, w, 0)]
    else:
        views = [(src, out, p0 + r0, tl, width, r0) for r0, tl in tiles(n)]
    for q, (sv, ov, s0, tl, w, r0) in enumerate(views):
        a = nl.ndarray((tl, w), dtype=dtype, buffer=nl.sbuf, name=f"{name}_a{q}")
        nisa.dma_copy(dst=a, src=sv[s0:s0 + tl, 0:w])
        s = nl.ndarray((tl, w), dtype=dtype, buffer=nl.sbuf, name=f"{name}_s{q}")
        ncc.all_reduce(srcs=[a], dsts=[s], replica_group=group, op=nl.add)
        nisa.dma_copy(dst=ov[r0:r0 + tl, 0:w], src=s)
    return out


def ar_sbuf(src_sb, B, group, name):
    """Sum over ranks of an SBUF partial [B, D] bf16 -> private HBM [B, D]."""
    s = nl.ndarray((B, D), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"{name}_s")
    ncc.all_reduce(srcs=[src_sb], dsts=[s], replica_group=group, op=nl.add)
    out = nl.ndarray((B, D), dtype=nl.bfloat16, buffer=nl.hbm, name=name)
    nisa.dma_copy(dst=out, src=s)
    return out


def ag_rows(src, n, width, dtype, group, name, out=None, o0=0):
    """All-gather src [n, width] along columns -> rows [o0, o0 + n) of out [*, TP * width] (rank-major)."""
    if out is None:
        out = nl.ndarray((n, TP * width), dtype=dtype, buffer=nl.hbm, name=name)
    for q, (r0, tl) in enumerate(tiles(n)):
        a = nl.ndarray((tl, width), dtype=dtype, buffer=nl.sbuf, name=f"{name}_a{q}")
        nisa.dma_copy(dst=a, src=src[r0:r0 + tl, 0:width])
        g = nl.ndarray((tl, TP * width), dtype=dtype, buffer=nl.sbuf, name=f"{name}_g{q}")
        ncc.all_gather(srcs=[a], dsts=[g], replica_group=group, collective_dim=1)
        nisa.dma_copy(dst=out[o0 + r0:o0 + r0 + tl, 0:TP * width], src=g)
    return out


# ------------------------------------------------------------------ hyper-connections
def hc_mixer(hyper, n, group, hc_rank, norm1p, w_dn, w_up, name, inject=True, x_out=None, o0=0):
    """-> (sublayer input x [n, D] bf16 (rows [o0, o0 + n) of ``x_out`` if given), inject weights [n, S] fp32
    or None). hc_pre on the rank's slice -> all-reduce -> hc_mix -> all-gather of the slices."""
    N = w_dn.shape[1]
    part = nl.ndarray((n, N), dtype=nl.float32, buffer=nl.hbm, name=f"{name}_part")
    hc_pre_rows(hyper, norm1p, w_dn, hc_rank, part, n, DR, name)
    low = ar_rows(part, n, N, nl.float32, group, f"{name}_low")
    xl = nl.ndarray((n, DR), dtype=nl.bfloat16, buffer=nl.hbm, name=f"{name}_xl")
    inj = nl.ndarray((n, S), dtype=nl.float32, buffer=nl.hbm, name=f"{name}_inj") if inject else None
    hc_mix_rows(low, hyper, norm1p, w_up, hc_rank, xl, inj, n, DR, name)
    x = ag_rows(xl, n, DR, nl.bfloat16, group, f"{name}_x", out=x_out, o0=o0)
    return x, inj


def inject(hyper, y, inj, n, name):
    out = nl.ndarray((n, SD), dtype=nl.bfloat16, buffer=nl.hbm, name=name)
    hc_inject_rows(hyper, y, inj, out, n, name)
    return out


def expand(e, n, name):
    """Embedding rows [n, D] -> hyper [n, S*D] (every stream the same)."""
    hyper = nl.ndarray((n, SD), dtype=nl.bfloat16, buffer=nl.hbm, name=name)
    for q, (r0, tl) in enumerate(tiles(n)):
        t = nl.ndarray((tl, D), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"{name}_t{q}")
        nisa.dma_copy(dst=t, src=e[r0:r0 + tl, 0:D])
        for s in range(S):
            nisa.dma_copy(dst=hyper[r0:r0 + tl, s * D:(s + 1) * D], src=t)
    return hyper


# ------------------------------------------------------------------ PLE
def _ple_add(hyper, g, n, name):
    """hyper + the all-gathered PLE output g [n, TP*PC] (rank-major [r, s, j]) put back stream-major."""
    out = nl.ndarray((n, SD), dtype=nl.bfloat16, buffer=nl.hbm, name=name)
    for q, (r0, tl) in enumerate(tiles(n)):
        gt = nl.ndarray((tl, SD), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"{name}_g{q}")
        nisa.dma_copy(dst=gt, src=g.ap(pattern=[[SD, tl], [DR, S], [PC, TP], [1, DR]], offset=r0 * SD))
        h = nl.ndarray((tl, SD), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"{name}_h{q}")
        nisa.dma_copy(dst=h, src=hyper[r0:r0 + tl, 0:SD])
        o = nl.ndarray((tl, SD), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"{name}_o{q}")
        nisa.tensor_tensor(o, h, gt, nl.add)
        nisa.dma_copy(dst=out[r0:r0 + tl, 0:SD], src=o)
    return out


def _ple_pre(hyper, rows, ro, n, group, hc_rank, wk, wv, nk, nq, name):
    part = nl.ndarray((n, 2 * S + 1), dtype=nl.float32, buffer=nl.hbm, name=f"{name}_part")
    v = nl.ndarray((n, DR), dtype=nl.float32, buffer=nl.hbm, name=f"{name}_v")
    ple_pre_rows(hyper, rows, wk, wv, nk, nq, hc_rank, part, v, n, DR, name, ro=ro)
    return ar_rows(part, n, 2 * S + 1, nl.float32, group, f"{name}_ps"), v


def ple_dec(hyper, rows, ro, B, group, hc_rank, state_slots, wk, wv, nk, nq, nc, conv_w, ple_state, name):
    """PLE on B decode rows; row b's conv state is slot state_slots[b] of ple_state [slots, PC, 9] (in place)."""
    from engines.qwen3_6_35b_a3b.kernels.step import slot_rows, slot_store
    st, sidx = slot_rows(ple_state, PLE_R, PLE_CC, state_slots, B, f"{name}_sg")
    ps, v = _ple_pre(hyper, rows, ro, B, group, hc_rank, wk, wv, nk, nq, name)
    out = nl.ndarray((B, PC), dtype=nl.bfloat16, buffer=nl.hbm, name=f"{name}_out")
    new = nl.ndarray((B, PC, PLE_L), dtype=nl.float32, buffer=nl.hbm, name=f"{name}_new")
    ple_post_dec_rows(ps, v, nc, conv_w, st.reshape((B, PC, PLE_L)), out, new, B, DR, name)
    slot_store(ple_state, PLE_R, PLE_CC, new.reshape((B * PLE_R, PLE_CC)), sidx, B)
    g = ag_rows(out, B, PC, nl.bfloat16, group, f"{name}_ag")
    return _ple_add(hyper, g, B, f"{name}_h")


def ple_chunk(hyper, rows, ro, T, group, hc_rank, state_slot, chunk_len, wk, wv, nk, nq, nc, conv_w, ple_state,
              name):
    """PLE on one sequence's chunk of T rows (chunk_len real), continuing slot state_slot [1]."""
    from engines.qwen3_6_35b_a3b.kernels.step import slot_rows, slot_store
    st, sidx = slot_rows(ple_state, PLE_R, PLE_CC, state_slot, 1, f"{name}_sg")
    ps, v = _ple_pre(hyper, rows, ro, T, group, hc_rank, wk, wv, nk, nq, name)
    out = nl.ndarray((T, PC), dtype=nl.bfloat16, buffer=nl.hbm, name=f"{name}_out")
    new = nl.ndarray((PC, PLE_L), dtype=nl.float32, buffer=nl.hbm, name=f"{name}_new")
    ple_post_chunk(ps, v, nc, conv_w, st.reshape((PC, PLE_L)), chunk_len, out, new, T, DR, name)
    slot_store(ple_state, PLE_R, PLE_CC, new.reshape((PLE_R, PLE_CC)), sidx, 1)
    g = ag_rows(out, T, PC, nl.bfloat16, group, f"{name}_ag")
    return _ple_add(hyper, g, T, f"{name}_h")


# ------------------------------------------------------------------ rows and head
def last_hyper(h, chunk_len, name):
    """h[chunk_len - 1] as [1, S*D] private HBM."""
    li = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf, name=f"{name}_li")
    nisa.dma_copy(dst=li, src=chunk_len)
    lf = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_lf")
    nisa.tensor_copy(dst=lf, src=li)
    nisa.tensor_scalar(lf, lf, op0=nl.subtract, operand0=1.0)
    lm = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf, name=f"{name}_lm")
    nisa.tensor_copy(dst=lm, src=lf)
    r = nl.ndarray((1, SD), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"{name}_r")
    nisa.dma_copy(dst=r, src=h.ap(pattern=[[SD, 1], [1, SD]], offset=0, scalar_offset=lm))
    out = nl.ndarray((1, SD), dtype=nl.bfloat16, buffer=nl.hbm, name=name)
    nisa.dma_copy(dst=out, src=r)
    return out


def head4(hyper, B, group, hc_rank, hcf_norm, hcf_w_dn, hcf_w_up, lm_head, vocab_base, tp: int = TP):
    """Final mixer (no inject) -> this rank's vocab columns -> global argmax (ties: lowest index).
    Returns (next tokens [B, 1] uint32, the LM-head input x [B, D] bf16), both NEFF outputs."""
    from nkilib.core.max.cascaded_max import cascaded_max

    from usmith.kernels.nki_utils import private_shared_hbm
    vr = lm_head.shape[1]
    x, _ = hc_mixer(hyper, B, group, hc_rank, hcf_norm, hcf_w_dn, hcf_w_up, "hf", inject=False)
    logits = gemv(x, lm_head, "head", B, out_dtype=nl.float32)
    with private_shared_hbm():
        vals, idx = cascaded_max(logits.reshape((B, vr)))
    v = nl.ndarray((B, 1), dtype=nl.float32, buffer=nl.sbuf, name="head_v")
    nisa.dma_copy(dst=v, src=vals.reshape((B, 1)))
    ix = nl.ndarray((B, 1), dtype=nl.float32, buffer=nl.sbuf, name="head_ix")
    nisa.dma_copy(dst=ix, src=idx.reshape((B, 1)))
    vb = nl.ndarray((B, 1), dtype=nl.float32, buffer=nl.sbuf, name="head_vb")
    nisa.dma_copy(dst=vb, src=vocab_base.ap(pattern=[[0, B], [1, 1]], offset=0))
    gi = nl.ndarray((B, 1), dtype=nl.float32, buffer=nl.sbuf, name="head_gi")
    nisa.tensor_tensor(gi, ix, vb, nl.add)
    gv = nl.ndarray((B, tp), dtype=nl.float32, buffer=nl.sbuf, name="head_gv")
    gx = nl.ndarray((B, tp), dtype=nl.float32, buffer=nl.sbuf, name="head_gx")
    ncc.all_gather(srcs=[v], dsts=[gv], replica_group=group, collective_dim=1)
    ncc.all_gather(srcs=[gi], dsts=[gx], replica_group=group, collective_dim=1)
    mx = nl.max(gv, axis=1, keepdims=True)
    eq = nl.ndarray((B, tp), dtype=nl.float32, buffer=nl.sbuf, name="head_eq")
    nisa.tensor_scalar(dst=eq, data=gv, op0=nl.equal, operand0=mx)
    d = nl.ndarray((B, tp), dtype=nl.float32, buffer=nl.sbuf, name="head_d")
    nisa.tensor_scalar(dst=d, data=gx, op0=nl.subtract, operand0=HEAD_BIG)
    c = nl.ndarray((B, tp), dtype=nl.float32, buffer=nl.sbuf, name="head_c")
    nisa.tensor_tensor(dst=c, data1=d, data2=eq, op=nl.multiply)
    nisa.tensor_scalar(dst=c, data=c, op0=nl.add, operand0=HEAD_BIG)
    best = nl.min(c, axis=1, keepdims=True)
    out = nl.ndarray((B, 1), dtype=nl.uint32, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    nl.store(out, value=nl.copy(best, dtype=nl.uint32))
    xs = nl.ndarray((B, D), dtype=nl.bfloat16, buffer=nl.sbuf, name="head_xo")
    nisa.dma_copy(dst=xs, src=x)
    x_out = nl.ndarray((B, D), dtype=nl.bfloat16, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    nisa.dma_copy(dst=x_out, src=xs)
    return out, x_out

