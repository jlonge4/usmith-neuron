"""Qwen3.6-35B-A3B prefill step: one chunk of one sequence (C tokens, real length ``chunk_len``) in one NEFF.

Issue #6 prefill proposal, order item 1: a prefill-only program (no decode rows) with the blockwise MoE
(``moe_prefill``, T016) so TTFT can be benched before the mixed step. Same structure as the decode step
(``step.py``): ``prefill_source(kinds, chunk, prior_max)`` writes the entry kernel for a list of layer
kinds, so 1/2-layer builds have the real per-rank shapes and N/2N builds give the per-layer time.

Per layer, on C rows: RMSNorm (1 + w) -> in-projection GEMM -> mixer chunk body (DeltaNet: conv + gdn_cte
continuing from the sequence's state slot, pad rows inert (T010); attention: qk norm/rope, paged KV write,
prefix gather, attention_cte) -> out-projection GEMM -> all-reduce (128-row SBUF tiles) + residual ->
RMSNorm -> moe_prefill -> all-reduce + residual. The head runs on the last real row only.

GEMMs load each 512-column weight block once and run it against every 128-token tile (x^T for the whole
chunk stays in SBUF), so a chunk reads each weight once. Every intermediate is private HBM or SBUF.
Neuron host only: imports nki.
"""
from __future__ import annotations

import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl

from engines.qwen3_6_35b_a3b.kernels.mixed_attention import attention_chunk_body
from engines.qwen3_6_35b_a3b.kernels.mixed_gdn import gdn_chunk_body
from engines.qwen3_6_35b_a3b.kernels.moe_prefill import moe_prefill
from engines.qwen3_6_35b_a3b.kernels.step import (
    ATT_N,
    CONV,
    CONV_C,
    CONV_R,
    DK,
    DV,
    EPS,
    GDN_N,
    HD,
    HK,
    HQ,
    HV,
    REC_C,
    REC_R,
    TOPK,
    TP,
    ZW,
    D,
    head_body,  # noqa: F401  (re-exported: generated prefill programs import it from this module)
    slot_rows,
    slot_store,
)
from usmith.kernels.nki_utils import private_shared_hbm

P = 128


# ------------------------------------------------------------------ row-tiled building blocks
def _tiles(T):
    """(row start, rows) for T rows in 128-row tiles; the last may be partial (decode rows)."""
    return [(r0, min(P, T - r0)) for r0 in range(0, T, P)]


def rms1p_rows(x, w1p, name, T, out=None, o0=0):
    """x [T, D] (HBM) -> x * rsqrt(mean(x^2) + eps) * w1p in bf16; w1p fp32 [1, D] = 1 + gamma.
    Writes rows [o0, o0 + T) of ``out`` (a new private-HBM [T, D] if None) and returns it."""
    g = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_g")
    nisa.dma_copy(dst=g, src=w1p.ap(pattern=[[0, P], [1, D]], offset=0))
    if out is None:
        out = nl.ndarray((T, D), dtype=nl.bfloat16, buffer=nl.hbm, name=name)
    for q, (r0, tl) in enumerate(_tiles(T)):
        t = nl.ndarray((tl, D), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_x{q}")
        nisa.dma_copy(dst=t, src=x[r0:r0 + tl, 0:D])
        sq = nl.ndarray((tl, D), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_sq{q}")
        red = nl.ndarray((tl, 1), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_r{q}")
        nisa.activation_reduce(sq, op=nl.square, data=t, reduce_op=nl.add, reduce_res=red)
        nisa.activation(red, op=nl.rsqrt, data=red, scale=1.0 / D, bias=EPS)
        nisa.tensor_scalar(t, t, op0=nl.multiply, operand0=red)
        o = nl.ndarray((tl, D), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"{name}_o{q}")
        nisa.tensor_tensor(o, t, g[0:tl, 0:D], nl.multiply)
        nisa.dma_copy(dst=out[o0 + r0:o0 + r0 + tl, 0:D], src=o)
    return out


def gemm_multi(xs, w, name, cols):
    """For each (x [rows, Kd] bf16 HBM, rows) in ``xs``: x @ w [Kd, N] -> one private-HBM output per
    ``cols`` entry (c0, c1, dtype), out[:, 0:c1-c0] = (x @ w)[:, c0:c1]. Returns one list per input.

    x^T for every input is built once in SBUF (128-row tiles, the last of an input may be partial).
    Each 512-column weight block is loaded once ([128, Kd/128, 512], one DMA) and multiplied against
    every tile of every input, so a step reads w exactly once however many row sets share it."""
    Kd, N = w.shape
    assert Kd % P == 0
    nk = Kd // P
    tiles = [(i, r0, tl) for i, (_x, rows) in enumerate(xs) for r0, tl in _tiles(rows)]
    nt_all = len(tiles)
    xT = nl.ndarray((P, nk * nt_all * P), dtype=xs[0][0].dtype, buffer=nl.sbuf, name=f"{name}_xT")
    for ti, (i, r0, tl) in enumerate(tiles):
        x = xs[i][0]
        xsb = nl.ndarray((tl, Kd), dtype=x.dtype, buffer=nl.sbuf, name=f"{name}_xs{ti}")
        nisa.dma_copy(dst=xsb, src=x[r0:r0 + tl, 0:Kd])
        for kt in range(nk):
            tp = nl.ndarray((P, tl), dtype=x.dtype, buffer=nl.psum)
            nisa.nc_transpose(dst=tp, data=xsb[0:tl, kt * P:(kt + 1) * P])
            c = (kt * nt_all + ti) * P
            nisa.tensor_copy(dst=xT[0:P, c:c + tl], src=tp)
    outs = [[nl.ndarray((rows, c1 - c0), dtype=dt, buffer=nl.hbm, name=f"{name}_o{i}_{j}")
             for j, (c0, c1, dt) in enumerate(cols)] for i, (_x, rows) in enumerate(xs)]
    for n0 in range(0, N, 512):
        nt = min(512, N - n0)
        wt = nl.ndarray((P, nk, nt), dtype=w.dtype, buffer=nl.sbuf, name=f"{name}_w{n0}")
        nisa.dma_copy(dst=wt, src=w.ap(pattern=[[N, P], [P * N, nk], [1, nt]], offset=n0))
        hits = [(j, max(c0, n0), min(c1, n0 + nt)) for j, (c0, c1, _) in enumerate(cols) if c0 < n0 + nt and c1 > n0]
        for ti, (i, r0, tl) in enumerate(tiles):
            ps = nl.ndarray((tl, nt), dtype=nl.float32, buffer=nl.psum)
            for kt in range(nk):
                c = (kt * nt_all + ti) * P
                nisa.nc_matmul(dst=ps, stationary=xT[0:P, c:c + tl], moving=wt[0:P, kt, 0:nt], accumulate=kt > 0)
            for j, a0, a1 in hits:
                c0, _, dt = cols[j]
                o = nl.ndarray((tl, a1 - a0), dtype=dt, buffer=nl.sbuf, name=f"{name}_s{n0}_{ti}_{j}")
                nisa.tensor_copy(dst=o, src=ps[0:tl, a0 - n0:a1 - n0])
                nisa.dma_copy(dst=outs[i][j][r0:r0 + tl, a0 - c0:a1 - c0], src=o)
    return outs


def gemm(x, w, name, T, cols):
    """``gemm_multi`` for one input: x [T, Kd] @ w -> one output per ``cols`` entry."""
    return gemm_multi([(x, T)], w, name, cols)[0]


def all_reduce_residual_rows(part, h, group, name, T, p0=0):
    """h + sum over TP ranks of ``part`` rows [p0, p0 + T) ([*, D] bf16 HBM), in 128-row SBUF tiles
    (an LNC1 collective source must not be shared HBM). Returns the new residual [T, D] bf16 private HBM."""
    hn = nl.ndarray((T, D), dtype=nl.bfloat16, buffer=nl.hbm, name=f"h_{name}")
    for q, (r0, tl) in enumerate(_tiles(T)):
        src = nl.ndarray((tl, D), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"{name}_in{q}")
        nisa.dma_copy(dst=src, src=part[p0 + r0:p0 + r0 + tl, 0:D])
        s = nl.ndarray((tl, D), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"{name}_sum{q}")
        ncc.all_reduce(srcs=[src], dsts=[s], replica_group=group, op=nl.add)
        ht = nl.ndarray((tl, D), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"{name}_h{q}")
        nisa.dma_copy(dst=ht, src=h[r0:r0 + tl, 0:D])
        nisa.tensor_tensor(ht, ht, s, nl.add)
        nisa.dma_copy(dst=hn[r0:r0 + tl, 0:D], src=ht)
    return hn


# ------------------------------------------------------------------ layers
def gdn_layer_prefill(i, h, T, group, state_slot, chunk_len, mask_pack, ln1, w_in, conv_w, dt_bias, a_log,
                      norm_w, w_out, conv_state, rec_state):
    """DeltaNet chunk continuing the sequence's state at slot ``state_slot`` [1] (read and written in
    place: conv_state [S, CONV, 3] bf16, rec_state [S, HV, DK, DV] fp32)."""
    t, s = f"L{i}", f"S{i}"
    conv_rows, cidx = slot_rows(conv_state, CONV_R, CONV_C, state_slot, 1, f"{s}_cg")
    rec_rows, ridx = slot_rows(rec_state, REC_R, REC_C, state_slot, 1, f"{s}_rg")
    xn = rms1p_rows(h, ln1, f"{s}_xn", T)
    qkv, z, b, a = gemm(xn, w_in, f"{s}_in", T, [(0, CONV, nl.bfloat16), (CONV, CONV + ZW, nl.bfloat16),
                                                 (CONV + ZW, CONV + ZW + HV, nl.float32),
                                                 (CONV + ZW + HV, GDN_N, nl.float32)])
    with private_shared_hbm():
        y, conv_new, rec_new = gdn_chunk_body(qkv, z, b, a, conv_w, dt_bias, a_log, norm_w,
                                              conv_rows.reshape((CONV, 3)), rec_rows.reshape((1, HV, DK, DV)),
                                              mask_pack, chunk_len, T, HK, HV, DK, DV, t)
    slot_store(conv_state, CONV_R, CONV_C, conv_new.reshape((CONV_R, CONV_C)), cidx, 1)
    slot_store(rec_state, REC_R, REC_C, rec_new.reshape((REC_R, REC_C)), ridx, 1)
    (o,) = gemm(y, w_out, f"{s}_out", T, [(0, D, nl.bfloat16)])
    return all_reduce_residual_rows(o, h, group, f"{s}_mix", T)


def attn_layer_prefill(i, h, T, group, cos, sin, slots, prior_idx, prior_len, prior_max,
                       ln1, w_qkv, q_norm, k_norm, w_o, k_cache, v_cache):
    """Gated full attention on the chunk: K/V rows written to ``slots`` [T] (pad rows to a scratch slot),
    attending to ``prior_max`` gathered prefix rows (``prior_len`` [1] of them real) + the causal chunk."""
    t, s = f"L{i}", f"S{i}"
    xn = rms1p_rows(h, ln1, f"{s}_xn", T)
    qg, k, v = gemm(xn, w_qkv, f"{s}_qkv", T, [(0, HQ * 2 * HD, nl.bfloat16),
                                               (HQ * 2 * HD, HQ * 2 * HD + HD, nl.bfloat16),
                                               (HQ * 2 * HD + HD, ATT_N, nl.bfloat16)])
    y = nl.ndarray((T, HQ * HD), dtype=nl.bfloat16, buffer=nl.hbm, name=f"{s}_y")
    if len(k_cache.shape) == 3:  # the engine's KV cache is [rows, 1 head, HD]; the bodies take [rows, HD]
        k_cache, v_cache = k_cache.reshape((k_cache.shape[0], HD)), v_cache.reshape((v_cache.shape[0], HD))
    with private_shared_hbm():
        attention_chunk_body(qg, k, v, slots, prior_idx, prior_len, q_norm, k_norm, cos, sin,
                             k_cache, v_cache, y, T, HQ, HD, prior_max, t)
    (o,) = gemm(y, w_o, f"{s}_o", T, [(0, D, nl.bfloat16)])
    return all_reduce_residual_rows(o, h, group, f"{s}_mix", T)


def moe_layer_prefill(i, h, T, group, ln2, router_w, router_b, w_gu, w_d, w_sgu, w_sd, w_sgate):
    s = f"S{i}"
    xn = rms1p_rows(h, ln2, f"{s}_xm", T)
    y, _ = moe_prefill(xn, router_w, router_b, w_gu, w_d, w_sgu, w_sd, w_sgate, TOPK, f"{s}_mp")
    return all_reduce_residual_rows(y, h, group, f"{s}_moe", T)


# ------------------------------------------------------------------ prep and head
def prep_prefill(tokens, positions, embed, cos_table, sin_table):
    """Embedding rows [T, D] and rotary rows [T, ROT/2] for the chunk."""
    from nkilib.experimental.misc.gather import gather
    with private_shared_hbm():
        return gather(embed, 0, tokens), gather(cos_table, 0, positions), gather(sin_table, 0, positions)


def last_row(h, chunk_len):
    """h[chunk_len - 1] as [1, D] private HBM (the row whose logits pick the next token)."""
    li = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf, name="last_li")
    nisa.dma_copy(dst=li, src=chunk_len)
    lf = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf, name="last_lf")
    nisa.tensor_copy(dst=lf, src=li)
    nisa.tensor_scalar(lf, lf, op0=nl.subtract, operand0=1.0)
    lm = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf, name="last_lm")
    nisa.tensor_copy(dst=lm, src=lf)
    r = nl.ndarray((1, D), dtype=nl.bfloat16, buffer=nl.sbuf, name="last_r")
    nisa.dma_copy(dst=r, src=h.ap(pattern=[[D, 1], [1, D]], offset=0, scalar_offset=lm))
    out = nl.ndarray((1, D), dtype=nl.bfloat16, buffer=nl.hbm, name="last_h")
    nisa.dma_copy(dst=out, src=r)
    return out


# ------------------------------------------------------------------ entry kernel source
PREFILL_IN = ("tokens", "positions", "chunk_len", "embed", "cos_table", "sin_table", "slots", "prior_rows",
              "prior_used", "state_slot", "mask_pack")
PREFILL_HEAD = ("final_norm", "lm_head", "vocab_base")


def prefill_source(kinds, chunk, prior_max, tp=TP):
    """Source of ``prefill_step``: prep, the layers in ``kinds`` (each with its MoE) and the head on the
    last real row; returns (next_token [1, 1] uint32, h [chunk, D] bf16 before the final norm, then every
    state tensor). Layer arguments are named like the decode step's (``step.layer_args``)."""
    from engines.qwen3_6_35b_a3b.kernels.step import MOE_W, layer_args
    weights, states, body = [], [], []
    for i, kind in enumerate(kinds):
        w, s = layer_args(i, kind)
        weights += w
        states += s
        mixer, moe = w[:-len(MOE_W)], w[-len(MOE_W):]
        if kind == "g":
            body.append(f"    h = gdn_layer_prefill({i}, h, T, group, state_slot, chunk_len, mask_pack, "
                        f"{', '.join(mixer)}, {', '.join(s)})")
        else:
            body.append(f"    h = attn_layer_prefill({i}, h, T, group, cos, sin, slots, prior_rows, prior_used, "
                        f"{prior_max}, {', '.join(mixer)}, {', '.join(s)})")
        body.append(f"    h = moe_layer_prefill({i}, h, T, group, {', '.join(moe)})")
    sig = ", ".join((*PREFILL_IN, *PREFILL_HEAD, *weights, *states))
    return "\n".join([
        "# AUTO-GENERATED by engines.qwen3_6_35b_a3b.kernels.prefill.prefill_source; do not edit.",
        "import nki",
        "import nki.collectives as ncc",
        "import nki.isa as nisa",
        "import nki.language as nl",
        "from engines.qwen3_6_35b_a3b.kernels.prefill import (attn_layer_prefill, gdn_layer_prefill, head_body,",
        "    last_row, moe_layer_prefill, prep_prefill)",
        "", "",
        "@nki.jit",
        f"def prefill_step({sig}):",
        f"    T = {chunk}",
        f"    group = ncc.ReplicaGroup([list(range({tp}))])",
        "    h, cos, sin = prep_prefill(tokens, positions, embed, cos_table, sin_table)",
        *body,
        f"    h_out = nl.ndarray((T, {D}), dtype=nl.bfloat16, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)",
        "    for q in range(T // 128):",
        "        t = nl.ndarray((128, " + str(D) + "), dtype=nl.bfloat16, buffer=nl.sbuf, name=f'hout{q}')",
        "        nisa.dma_copy(dst=t, src=h[q * 128:(q + 1) * 128, 0:" + str(D) + "])",
        "        nisa.dma_copy(dst=h_out[q * 128:(q + 1) * 128, 0:" + str(D) + "], src=t)",
        f"    nt = head_body(last_row(h, chunk_len), 1, group, final_norm, lm_head, vocab_base, {tp})",
        f"    return (nt, h_out, {', '.join(states)})",
        "",
    ])


def load_prefill(kinds, chunk, prior_max, out_dir, tp=TP):
    """Write the entry source for ``kinds`` to ``out_dir`` and return the ``prefill_step`` kernel."""
    import importlib.util
    from pathlib import Path
    src = Path(out_dir) / f"q36_prefill_{''.join(kinds)}_c{chunk}_p{prior_max}_tp{tp}.py"
    src.write_text(prefill_source(kinds, chunk, prior_max, tp))
    spec = importlib.util.spec_from_file_location(src.stem, src)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {src}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.prefill_step
