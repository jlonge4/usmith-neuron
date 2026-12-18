"""Qwen3.6-35B-A3B mixed step: one prefill chunk (C tokens, real length ``chunk_len``) and B decode rows
in one NEFF (issue #6 prefill proposal, order item 2: after the prefill-only program).

Per layer the two row sets share every weight read:

* RMSNorm on each row set; ONE in-projection GEMM pass over chunk + decode rows (``gemm_multi``: each
  512-column weight block loaded once for every tile of both sets);
* mixers split: chunk rows -> the chunk bodies (DeltaNet ``gdn_chunk_body`` from the sequence's state
  slot, pad rows inert; attention ``attention_chunk_body``), decode rows -> the decode bodies
  (``gdn_decode_body`` per row slot, ``attention_decode_body``);
* ONE out-projection GEMM pass, per-set all-reduce + residual;
* MoE on [chunk | decode | zero pad] = C + 128 rows through ``moe_prefill``: the decode rows ride the
  chunk's expert stream, which already reads every expert (issue #6 2026-12-14 notes, item 2), so they
  cost no extra weight bytes. Pad rows route somewhere and are discarded.

The head runs once on [last real chunk row | decode rows] (B + 1 rows, one lm_head read).

Mixers (``impl``, env ``USMITH_Q36_MIXED``, default ``ragged``): ``ragged`` runs the chunk rows and the decode
rows through one pass per mixer: attention in ONE ragged paged-attention kernel (``usmith.kernels.ragged_attention``, the
vllm-neuron fork's mixed-step kernel ported to d=256 / LNC1, reading every key through the sequences' page
tables: entry inputs ``block_table`` [the chunk's] and ``block_tables`` [B, W], tables built once per step);
DeltaNet in ``gdn_ragged_body`` (one conv over [chunk | decode segments], the chunk's gdn_cte and the decode
rows' recurrent step with their states slot -> SBUF -> slot in place). ``split`` keeps the previous separate
chunk and decode bodies of both mixers.
Neuron host only: imports nki.
"""
from __future__ import annotations

import os

import nki.isa as nisa
import nki.language as nl

from engines.qwen3_6_35b_a3b.kernels.mixed_attention import (
    PAGE,
    attention_chunk_body,
    attention_decode_body,
    attention_ragged_body,
)
from engines.qwen3_6_35b_a3b.kernels.mixed_gdn import (
    gdn_chunk_body,
    gdn_decode_body,
    gdn_ragged_body,
)
from engines.qwen3_6_35b_a3b.kernels.moe_prefill import moe_prefill
from engines.qwen3_6_35b_a3b.kernels.prefill import (
    P,
    all_reduce_residual_rows,
    gemm_multi,
    last_row,
    rms1p_rows,
)
from engines.qwen3_6_35b_a3b.kernels.step import (
    ATT_N,
    CONV,
    CONV_C,
    CONV_R,
    DK,
    DV,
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
    slot_rows,
    slot_store,
)
from usmith.kernels.nki_utils import private_shared_hbm, sbuf_name_scope

GDN_COLS = [(0, CONV, nl.bfloat16), (CONV, CONV + ZW, nl.bfloat16), (CONV + ZW, CONV + ZW + HV, nl.float32),
            (CONV + ZW + HV, GDN_N, nl.float32)]
ATT_COLS = [(0, HQ * 2 * HD, nl.bfloat16), (HQ * 2 * HD, HQ * 2 * HD + HD, nl.bfloat16),
            (HQ * 2 * HD + HD, ATT_N, nl.bfloat16)]


def gdn_layer_mixed(i, hc, hd, T, B, group, state_slot, state_slots, chunk_len, mask_pack,
                    ln1, w_in, conv_w, dt_bias, a_log, norm_w, w_out, conv_state, rec_state):
    """DeltaNet on the chunk (continuing slot ``state_slot`` [1]) and on B decode rows (slots
    ``state_slots`` [B]); both read and write their slots of conv_state / rec_state in place."""
    s = f"S{i}"
    c_rows, c_idx = slot_rows(conv_state, CONV_R, CONV_C, state_slot, 1, f"{s}_ccg")
    r_rows, r_idx = slot_rows(rec_state, REC_R, REC_C, state_slot, 1, f"{s}_crg")
    dc_rows, dc_idx = slot_rows(conv_state, CONV_R, CONV_C, state_slots, B, f"{s}_dcg")
    dr_rows, dr_idx = slot_rows(rec_state, REC_R, REC_C, state_slots, B, f"{s}_drg")
    xc = rms1p_rows(hc, ln1, f"{s}_xc", T)
    xd = rms1p_rows(hd, ln1, f"{s}_xd", B)
    (qc, zc, bc, ac), (qd, zd, bd, ad) = gemm_multi([(xc, T), (xd, B)], w_in, f"{s}_in", GDN_COLS)
    with private_shared_hbm():
        yc, conv_c, rec_c = gdn_chunk_body(qc, zc, bc, ac, conv_w, dt_bias, a_log, norm_w,
                                           c_rows.reshape((CONV, 3)), r_rows.reshape((1, HV, DK, DV)),
                                           mask_pack, chunk_len, T, HK, HV, DK, DV, f"L{i}c")
        yd, conv_d, rec_d = gdn_decode_body(qd, zd, bd, ad, conv_w, dt_bias, a_log, norm_w,
                                            dc_rows.reshape((B, CONV, 3)), dr_rows.reshape((B * HV, DK, DV)),
                                            B, HK, HV, DK, DV, f"L{i}d")
    slot_store(conv_state, CONV_R, CONV_C, conv_c.reshape((CONV_R, CONV_C)), c_idx, 1)
    slot_store(rec_state, REC_R, REC_C, rec_c.reshape((REC_R, REC_C)), r_idx, 1)
    slot_store(conv_state, CONV_R, CONV_C, conv_d.reshape((B * CONV_R, CONV_C)), dc_idx, B)
    slot_store(rec_state, REC_R, REC_C, rec_d.reshape((B * REC_R, REC_C)), dr_idx, B)
    (oc,), (od,) = gemm_multi([(yc, T), (yd, B)], w_out, f"{s}_out", [(0, D, nl.bfloat16)])
    return (all_reduce_residual_rows(oc, hc, group, f"{s}_mc", T),
            all_reduce_residual_rows(od, hd, group, f"{s}_md", B))


def gdn_layer_ragged(i, hc, hd, T, B, group, state_slot, state_slots, chunk_len, mask_pack,
                     ln1, w_in, conv_w, dt_bias, a_log, norm_w, w_out, conv_state, rec_state):
    """DeltaNet on the chunk and the B decode rows in one pass (``gdn_ragged_body``): the chunk continues
    slot ``state_slot`` (gathered and stored back as in gdn_layer_mixed), each decode row's recurrent state
    goes slot -> SBUF -> slot in place inside the body; the conv states are stored back by slot_store."""
    s = f"S{i}"
    c_rows, c_idx = slot_rows(conv_state, CONV_R, CONV_C, state_slot, 1, f"{s}_ccg")
    r_rows, r_idx = slot_rows(rec_state, REC_R, REC_C, state_slot, 1, f"{s}_crg")
    dc_rows, dc_idx = slot_rows(conv_state, CONV_R, CONV_C, state_slots, B, f"{s}_dcg")
    xc = rms1p_rows(hc, ln1, f"{s}_xc", T)
    xd = rms1p_rows(hd, ln1, f"{s}_xd", B)
    (qc, zc, bc, ac), (qd, zd, bd, ad) = gemm_multi([(xc, T), (xd, B)], w_in, f"{s}_in", GDN_COLS)
    with private_shared_hbm():
        yc, yd, conv_c, rec_c, conv_d = gdn_ragged_body(
            qc, zc, bc, ac, qd, zd, bd, ad, conv_w, dt_bias, a_log, norm_w, c_rows.reshape((CONV, 3)),
            r_rows.reshape((1, HV, DK, DV)), dc_rows.reshape((B, CONV, 3)), rec_state, state_slots, mask_pack,
            chunk_len, T, B, HK, HV, DK, DV, f"L{i}r")
    slot_store(conv_state, CONV_R, CONV_C, conv_c.reshape((CONV_R, CONV_C)), c_idx, 1)
    slot_store(rec_state, REC_R, REC_C, rec_c.reshape((REC_R, REC_C)), r_idx, 1)
    slot_store(conv_state, CONV_R, CONV_C, conv_d.reshape((B * CONV_R, CONV_C)), dc_idx, B)
    (oc,), (od,) = gemm_multi([(yc, T), (yd, B)], w_out, f"{s}_out", [(0, D, nl.bfloat16)])
    return (all_reduce_residual_rows(oc, hc, group, f"{s}_mc", T),
            all_reduce_residual_rows(od, hd, group, f"{s}_md", B))


def attn_layer_mixed(i, hc, hd, T, B, group, cos_c, sin_c, cos_d, sin_d, slots_c, prior_idx_c, prior_len_c,
                     slots_d, prior_idx_d, prior_len_d, prior_max_c, prior_max_d,
                     ln1, w_qkv, q_norm, k_norm, w_o, k_cache, v_cache):
    s = f"S{i}"
    xc = rms1p_rows(hc, ln1, f"{s}_xc", T)
    xd = rms1p_rows(hd, ln1, f"{s}_xd", B)
    (qgc, kc, vc), (qgd, kd, vd) = gemm_multi([(xc, T), (xd, B)], w_qkv, f"{s}_qkv", ATT_COLS)
    yc = nl.ndarray((T, HQ * HD), dtype=nl.bfloat16, buffer=nl.hbm, name=f"{s}_yc")
    yd = nl.ndarray((B, HQ * HD), dtype=nl.bfloat16, buffer=nl.hbm, name=f"{s}_yd")
    if len(k_cache.shape) == 3:  # the engine's KV cache is [rows, 1 head, HD]; the bodies take [rows, HD]
        k_cache, v_cache = k_cache.reshape((k_cache.shape[0], HD)), v_cache.reshape((v_cache.shape[0], HD))
    with private_shared_hbm():
        attention_chunk_body(qgc, kc, vc, slots_c, prior_idx_c, prior_len_c, q_norm, k_norm, cos_c, sin_c,
                             k_cache, v_cache, yc, T, HQ, HD, prior_max_c, f"L{i}c")
        attention_decode_body(qgd, kd, vd, slots_d, prior_idx_d, prior_len_d, q_norm, k_norm, cos_d, sin_d,
                              k_cache, v_cache, yd, B, HQ, HD, prior_max_d, f"L{i}d")
    (oc,), (od,) = gemm_multi([(yc, T), (yd, B)], w_o, f"{s}_o", [(0, D, nl.bfloat16)])
    return (all_reduce_residual_rows(oc, hc, group, f"{s}_mc", T),
            all_reduce_residual_rows(od, hd, group, f"{s}_md", B))


def attn_layer_ragged(i, hc, hd, T, B, group, cos_c, sin_c, cos_d, sin_d, slots_c, slots_d, rg, pl,
                      ln1, w_qkv, q_norm, k_norm, w_o, k_cache, v_cache):
    """Attention on the chunk and the B decode rows in one ragged kernel (``rg``: the step's tables)."""
    s = f"S{i}"
    xc = rms1p_rows(hc, ln1, f"{s}_xc", T)
    xd = rms1p_rows(hd, ln1, f"{s}_xd", B)
    (qgc, kc, vc), (qgd, kd, vd) = gemm_multi([(xc, T), (xd, B)], w_qkv, f"{s}_qkv", ATT_COLS)
    yc = nl.ndarray((T, HQ * HD), dtype=nl.bfloat16, buffer=nl.hbm, name=f"{s}_yc")
    yd = nl.ndarray((B, HQ * HD), dtype=nl.bfloat16, buffer=nl.hbm, name=f"{s}_yd")
    with private_shared_hbm():
        attention_ragged_body(qgc, kc, vc, slots_c, qgd, kd, vd, slots_d, q_norm, k_norm, cos_c, sin_c, cos_d, sin_d,
                              k_cache, v_cache, rg, pl, yc, yd, HQ, HD, f"L{i}r")
    (oc,), (od,) = gemm_multi([(yc, T), (yd, B)], w_o, f"{s}_o", [(0, D, nl.bfloat16)])
    return (all_reduce_residual_rows(oc, hc, group, f"{s}_mc", T),
            all_reduce_residual_rows(od, hd, group, f"{s}_md", B))


def ragged_prologue(block_table, block_tables, positions_c, positions_d, T, B, prior_max_c):
    """The ragged kernel's static plan and its per-step tables (shared by every attention layer)."""
    from usmith.kernels.ragged_attention import plan, ragged_tables
    pl = plan(T, prior_max_c, B, block_tables.shape[-1] * PAGE, q_heads=HQ, kv_heads=1, block_size=PAGE)
    with private_shared_hbm():
        rg = ragged_tables(block_table, block_tables, positions_c, positions_d, **pl)
    return rg, pl


def moe_layer_mixed(i, hc, hd, T, B, group, ln2, router_w, router_b, w_gu, w_d, w_sgu, w_sd, w_sgate):
    """One blockwise MoE over [chunk | decode | zero pad] = T + 128 rows (moe_prefill needs % 128)."""
    s = f"S{i}"
    M = T + P
    xm = nl.ndarray((M, D), dtype=nl.bfloat16, buffer=nl.hbm, name=f"{s}_xm")
    zero = nl.ndarray((P - B, D), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"{s}_zpad")
    nisa.memset(zero, value=0)
    nisa.dma_copy(dst=xm[T + B:M, 0:D], src=zero)
    rms1p_rows(hc, ln2, f"{s}_xmc", T, out=xm, o0=0)
    rms1p_rows(hd, ln2, f"{s}_xmd", B, out=xm, o0=T)
    y, _ = moe_prefill(xm, router_w, router_b, w_gu, w_d, w_sgu, w_sd, w_sgate, TOPK, f"{s}_mp")
    return (all_reduce_residual_rows(y, hc, group, f"{s}_ec", T, 0),
            all_reduce_residual_rows(y, hd, group, f"{s}_ed", B, T))


def prep_mixed(tokens_c, positions_c, tokens_d, positions_d, embed, cos_table, sin_table):
    from nkilib.experimental.misc.gather import gather
    with private_shared_hbm(), sbuf_name_scope("pc_"):
        hc, cc, sc = gather(embed, 0, tokens_c), gather(cos_table, 0, positions_c), gather(sin_table, 0, positions_c)
    with private_shared_hbm(), sbuf_name_scope("pd_"):
        hd, cd, sd = gather(embed, 0, tokens_d), gather(cos_table, 0, positions_d), gather(sin_table, 0, positions_d)
    return hc, cc, sc, hd, cd, sd


def head_rows(hc, hd, chunk_len, B):
    """[last real chunk row | decode rows] as [B + 1, D] private HBM, for one head pass."""
    hh = nl.ndarray((B + 1, D), dtype=nl.bfloat16, buffer=nl.hbm, name="head_rows")
    lr = nl.ndarray((1, D), dtype=nl.bfloat16, buffer=nl.sbuf, name="head_lr")
    nisa.dma_copy(dst=lr, src=last_row(hc, chunk_len))
    nisa.dma_copy(dst=hh[0:1, 0:D], src=lr)
    dr = nl.ndarray((B, D), dtype=nl.bfloat16, buffer=nl.sbuf, name="head_dr")
    nisa.dma_copy(dst=dr, src=hd)
    nisa.dma_copy(dst=hh[1:B + 1, 0:D], src=dr)
    return hh


# ------------------------------------------------------------------ entry kernel source
# Entry names are the engine's (rust/usmith-serve/src/executor/staged.rs derives the split chunk/decode rows).
MIXED_IN = ("tokens_c", "positions_c", "chunk_len", "slots_c", "prior_rows", "prior_used", "state_slot",
            "mask_pack", "tokens_d", "positions_d", "slots_d", "prior_rows_d", "prior_used_d", "state_slots",
            "embed", "cos_table", "sin_table")
RAGGED_IN = ("block_table", "block_tables")  # engine inputs: the chunk's page table, the decode rows' [B, W]
MIXED_IMPL = os.environ.get("USMITH_Q36_MIXED", "ragged")


def mixed_in(kinds, impl=None):
    """Entry inputs before the head/weights/states: MIXED_IN, plus the page tables for ragged attention."""
    return MIXED_IN + (RAGGED_IN if (impl or MIXED_IMPL) == "ragged" and "a" in kinds else ())


def mixed_source(kinds, chunk, bsz, prior_max_c, prior_max_d, tp=TP, impl=None, skip_moe=False):
    """Source of ``mixed_step``: returns (next tokens [B + 1, 1] uint32 (row 0: the chunk's next token,
    rows 1..B: the decode rows'), h_c [chunk, D], h_d [B, D] bf16 before the final norm, then every
    state tensor). Layer arguments are named like the decode step's (``step.layer_args``)."""
    from engines.qwen3_6_35b_a3b.kernels.prefill import PREFILL_HEAD
    from engines.qwen3_6_35b_a3b.kernels.step import MOE_W, layer_args
    impl = impl or MIXED_IMPL
    assert impl in ("ragged", "split"), impl
    ragged = impl == "ragged"
    weights, states, body = [], [], []
    if ragged and "a" in kinds:
        body.append(f"    rg, pl = ragged_prologue(block_table, block_tables, positions_c, positions_d, T, B, {prior_max_c})")
    for i, kind in enumerate(kinds):
        w, s = layer_args(i, kind)
        weights += w
        states += s
        mixer, moe = w[:-len(MOE_W)], w[-len(MOE_W):]
        if kind == "g":
            body.append(f"    hc, hd = {'gdn_layer_ragged' if ragged else 'gdn_layer_mixed'}({i}, hc, hd, T, B, group, state_slot, state_slots, chunk_len, "
                        f"mask_pack, {', '.join(mixer)}, {', '.join(s)})")
        elif ragged:
            body.append(f"    hc, hd = attn_layer_ragged({i}, hc, hd, T, B, group, cos_c, sin_c, cos_d, sin_d, slots_c, "
                        f"slots_d, rg, pl, {', '.join(mixer)}, {', '.join(s)})")
        else:
            body.append(f"    hc, hd = attn_layer_mixed({i}, hc, hd, T, B, group, cos_c, sin_c, cos_d, sin_d, slots_c, "
                        f"prior_rows, prior_used, slots_d, prior_rows_d, prior_used_d, {prior_max_c}, "
                        f"{prior_max_d}, {', '.join(mixer)}, {', '.join(s)})")
        if not skip_moe:  # a diagnostic build (as step_source): the MoE weights stay in the signature
            body.append(f"    hc, hd = moe_layer_mixed({i}, hc, hd, T, B, group, {', '.join(moe)})")
    sig = ", ".join((*mixed_in(kinds, impl), *PREFILL_HEAD, *weights, *states))
    return "\n".join([
        "# AUTO-GENERATED by engines.qwen3_6_35b_a3b.kernels.mixed_step.mixed_source; do not edit.",
        "import nki",
        "import nki.collectives as ncc",
        "import nki.isa as nisa",
        "import nki.language as nl",
        "from engines.qwen3_6_35b_a3b.kernels.mixed_step import (attn_layer_mixed, attn_layer_ragged, gdn_layer_mixed,",
        "    gdn_layer_ragged, head_rows, moe_layer_mixed, prep_mixed, ragged_prologue)",
        "from engines.qwen3_6_35b_a3b.kernels.step import head_body",
        "", "",
        "@nki.jit",
        f"def mixed_step({sig}):",
        f"    T, B = {chunk}, {bsz}",
        f"    group = ncc.ReplicaGroup([list(range({tp}))])",
        ("    hc, cos_c, sin_c, hd, cos_d, sin_d = prep_mixed(tokens_c, positions_c, tokens_d, positions_d, embed, "
         "cos_table, sin_table)"),
        *body,
        f"    hc_out = nl.ndarray((T, {D}), dtype=nl.bfloat16, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)",
        "    for q in range(T // 128):",
        f"        t = nl.ndarray((128, {D}), dtype=nl.bfloat16, buffer=nl.sbuf, name=f'hout{{q}}')",
        f"        nisa.dma_copy(dst=t, src=hc[q * 128:(q + 1) * 128, 0:{D}])",
        f"        nisa.dma_copy(dst=hc_out[q * 128:(q + 1) * 128, 0:{D}], src=t)",
        f"    hd_out = nl.ndarray((B, {D}), dtype=nl.bfloat16, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)",
        f"    td = nl.ndarray((B, {D}), dtype=nl.bfloat16, buffer=nl.sbuf, name='houtd')",
        "    nisa.dma_copy(dst=td, src=hd)",
        "    nisa.dma_copy(dst=hd_out, src=td)",
        f"    nt = head_body(head_rows(hc, hd, chunk_len, B), B + 1, group, final_norm, lm_head, vocab_base, {tp})",
        f"    return (nt, hc_out, hd_out, {', '.join(states)})",
        "",
    ])


def load_mixed(kinds, chunk, bsz, prior_max_c, prior_max_d, out_dir, tp=TP, impl=None, skip_moe=False):
    """Write the entry source for ``kinds`` to ``out_dir`` and return the ``mixed_step`` kernel."""
    import importlib.util
    from pathlib import Path
    impl = impl or MIXED_IMPL
    src = Path(out_dir) / f"q36_mixed_{''.join(kinds)}_c{chunk}_b{bsz}_p{prior_max_c}_{prior_max_d}_tp{tp}_{impl}{'_nomoe' if skip_moe else ''}.py"
    src.write_text(mixed_source(kinds, chunk, bsz, prior_max_c, prior_max_d, tp, impl, skip_moe))
    spec = importlib.util.spec_from_file_location(src.stem, src)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {src}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.mixed_step
