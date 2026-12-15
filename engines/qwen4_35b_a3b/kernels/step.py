"""Qwen4-35B-A3B TP8 step programs (decode, prefill, mixed), one NEFF each.

Same structure as Qwen3.6's (``engines/qwen3_6_35b_a3b/kernels/step.py``, ``prefill.py``, ``mixed_step.py``),
whose mixer and MoE bodies run unchanged (the DeltaNet output gate is sigmoid). What differs per layer:

    [PLE layer: hyper = hyper + ple(hyper, ple_rows)]
    x  = hc_mixer(hyper, hca)        (no RMSNorm: the mixer's grouped norm feeds the sublayer)
    y  = all_reduce(mixer out-proj partial);  hyper = hyper + y * inj
    x2 = hc_mixer(hyper, hcm);  y2 = all_reduce(MoE partial);  hyper = hyper + y2 * inj2

and the head is the final mixer (no inject) -> lm_head -> argmax. ``hyper`` [n, 4*2048] bf16 is replicated;
the mixer and PLE weights are the rank's hidden slice (TACTICS T001), selected by the resident ``hc_rank``
[1, 1] int32 = rank. Every program returns (next tokens [rows, 1] uint32, the LM-head input x [rows, D]
bf16, then every state tensor, updated in place); x lets a host check the logits.

``*_source(kinds, ..., ple=(1,))`` writes the entry kernel for a list of layer kinds (``"g"`` DeltaNet,
``"a"`` attention) with PLE on the layer indices in ``ple``, so 1/2-layer builds have the 40-layer per-rank
shapes. Neuron host only: imports nki.

``vision=True`` (image prompts, campaign qwen4-35b-a3b-vision) changes only the entry's inputs and ``prep``:

* the rotary rows come from the host as ``rope_cos`` / ``rope_sin`` [rows, 32] fp32 (mixed: ``_c`` for the
  chunk rows, ``_d`` for the decode rows) in place of gathering ``cos_table`` / ``sin_table`` at
  ``positions``. The host takes them from the same exported tables at the M-RoPE positions
  (``engines.qwen4_35b_a3b.mrope.rope_rows``), so a text row gets the bits the gather would give.
* prefill and mixed chunks read the encoder cache ``enc_cache`` [R, 2048] bf16 (resident) and take
  ``image_slots`` [T] int32 (``image_slots_c`` in mixed): ``kernels/splice.py`` puts the cache row of each
  image position in place of its embedding row before ``hc_expand``; text rows (slot R) keep the gather.
* ``positions`` is not an input (the KV inputs derived from it stay as they are).

PLE needs no change: the host hashes the prompt's token ids, which hold the image placeholder ids.
"""
from __future__ import annotations

import nki.isa as nisa
import nki.language as nl

from engines.qwen3_6_35b_a3b.kernels.mixed_attention import (
    attention_chunk_body,
    attention_decode_body,
)
from engines.qwen3_6_35b_a3b.kernels.mixed_gdn import gdn_chunk_body, gdn_decode_body
from engines.qwen3_6_35b_a3b.kernels.moe_decode import moe_decode
from engines.qwen3_6_35b_a3b.kernels.moe_prefill import moe_prefill
from engines.qwen3_6_35b_a3b.kernels.prefill import gemm, gemm_multi
from engines.qwen3_6_35b_a3b.kernels.step import (
    ATT_N,
    ATTN_IMPL,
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
    attention_decode_tkg_body,
    cols,
    gemv,
    slot_rows,
    slot_store,
)
from engines.qwen4_35b_a3b.kernels.blocks import (
    SD,
    P,
    ar_rows,
    ar_sbuf,
    expand,
    hc_mixer,
    inject,
    ple_chunk,
    ple_dec,
)
from engines.qwen4_35b_a3b.kernels.splice import embed_splice_body
from usmith.kernels.nki_utils import private_shared_hbm, sbuf_name_scope

GATE = "sigmoid"
GDN_COLS = [(0, CONV, nl.bfloat16), (CONV, CONV + ZW, nl.bfloat16), (CONV + ZW, CONV + ZW + HV, nl.float32),
            (CONV + ZW + HV, GDN_N, nl.float32)]
ATT_COLS = [(0, HQ * 2 * HD, nl.bfloat16), (HQ * 2 * HD, HQ * 2 * HD + HD, nl.bfloat16),
            (HQ * 2 * HD + HD, ATT_N, nl.bfloat16)]


def _kv2(k_cache, v_cache):
    if len(k_cache.shape) == 3:  # the engine's KV cache is [rows, 1 head, HD]; the bodies take [rows, HD]
        return k_cache.reshape((k_cache.shape[0], HD)), v_cache.reshape((v_cache.shape[0], HD))
    return k_cache, v_cache


# ------------------------------------------------------------------ decode sublayers (B rows)
def gdn_dec(i, x, c, w_in, conv_w, dt_bias, a_log, norm_w, w_out, conv_state, rec_state, sfx=""):
    """DeltaNet on B decode rows (slots c["state_slots"]); returns the out-proj partial [B, D] bf16 SBUF."""
    B, s = c["B"], f"S{i}{sfx}"
    conv_rows, cidx = slot_rows(conv_state, CONV_R, CONV_C, c["state_slots"], B, f"{s}_cg")
    p = gemv(x, w_in, f"{s}_in", B, out_dtype=nl.float32, to_sbuf=True)
    qkv = cols(p, 0, CONV, nl.bfloat16, f"{s}_qkv", B)
    z = cols(p, CONV, CONV + ZW, nl.bfloat16, f"{s}_z", B)
    b = cols(p, CONV + ZW, CONV + ZW + HV, nl.float32, f"{s}_b", B)
    a = cols(p, CONV + ZW + HV, GDN_N, nl.float32, f"{s}_a", B)
    with private_shared_hbm():
        y, conv_new, _ = gdn_decode_body(qkv, z, b, a, conv_w, dt_bias, a_log, norm_w,
                                         conv_rows.reshape((B, CONV, 3)), rec_state, B, HK, HV, DK, DV,
                                         f"L{i}{sfx}", state_slots=c["state_slots"], gate=GATE)
    slot_store(conv_state, CONV_R, CONV_C, conv_new.reshape((B * CONV_R, CONV_C)), cidx, B)
    return gemv(y, w_out, f"{s}_out", B, to_sbuf=True)


def attn_dec(i, x, c, w_qkv, q_norm, k_norm, w_o, k_cache, v_cache, sfx=""):
    B, s = c["B"], f"S{i}{sfx}"
    p = gemv(x, w_qkv, f"{s}_qkv", B, to_sbuf=True)
    qg = cols(p, 0, HQ * 2 * HD, nl.bfloat16, f"{s}_qg", B)
    k = cols(p, HQ * 2 * HD, HQ * 2 * HD + HD, nl.bfloat16, f"{s}_k", B)
    v = cols(p, HQ * 2 * HD + HD, ATT_N, nl.bfloat16, f"{s}_v", B)
    y = nl.ndarray((B, HQ * HD), dtype=nl.bfloat16, buffer=nl.hbm, name=f"{s}_y")
    k_cache, v_cache = _kv2(k_cache, v_cache)
    body = attention_decode_tkg_body if ATTN_IMPL == "tkg" else attention_decode_body
    with private_shared_hbm():
        body(qg, k, v, c["slots"], c["prior_rows"], c["prior_used"], q_norm, k_norm, c["cos"], c["sin"],
             k_cache, v_cache, y, B, HQ, HD, c["prior_max"], f"L{i}{sfx}")
    return gemv(y, w_o, f"{s}_o", B, to_sbuf=True)


def dec_layer(i, kind, hyper, c, hca, mix, hcm, moe, st, ple=None):
    """One decoder layer on B decode rows. ``ple``: (wk, wv, nk, nq, nc, conv_w, ple_state) or None."""
    B, g, rk, t = c["B"], c["group"], c["hc_rank"], f"Q{i}"
    if ple is not None:
        hyper = ple_dec(hyper, c["ple_rows"], c.get("ro", 0), B, g, rk, c["state_slots"], *ple, f"{t}p")
    x, inj = hc_mixer(hyper, B, g, rk, *hca, f"{t}a")
    o = gdn_dec(i, x, c, *mix, *st) if kind == "g" else attn_dec(i, x, c, *mix, *st)
    hyper = inject(hyper, ar_sbuf(o, B, g, f"{t}_ya"), inj, B, f"{t}ia")
    x2, inj2 = hc_mixer(hyper, B, g, rk, *hcm, f"{t}m")
    tot = moe_decode(x2, *moe, TOPK, f"S{i}_mg")
    return inject(hyper, ar_sbuf(tot, B, g, f"{t}_ym"), inj2, B, f"{t}im")


# ------------------------------------------------------------------ chunk sublayers (T rows, one sequence)
def gdn_chunk(i, x, c, w_in, conv_w, dt_bias, a_log, norm_w, w_out, conv_state, rec_state):
    """DeltaNet chunk continuing slot c["state_slot"]; returns the out-proj partial [T, D] bf16 HBM."""
    T, s = c["T"], f"S{i}"
    conv_rows, cidx = slot_rows(conv_state, CONV_R, CONV_C, c["state_slot"], 1, f"{s}_cg")
    rec_rows, ridx = slot_rows(rec_state, REC_R, REC_C, c["state_slot"], 1, f"{s}_rg")
    qkv, z, b, a = gemm(x, w_in, f"{s}_in", T, GDN_COLS)
    with private_shared_hbm():
        y, conv_new, rec_new = gdn_chunk_body(qkv, z, b, a, conv_w, dt_bias, a_log, norm_w,
                                              conv_rows.reshape((CONV, 3)), rec_rows.reshape((1, HV, DK, DV)),
                                              c["mask_pack"], c["chunk_len"], T, HK, HV, DK, DV, f"L{i}", gate=GATE)
    slot_store(conv_state, CONV_R, CONV_C, conv_new.reshape((CONV_R, CONV_C)), cidx, 1)
    slot_store(rec_state, REC_R, REC_C, rec_new.reshape((REC_R, REC_C)), ridx, 1)
    (o,) = gemm(y, w_out, f"{s}_out", T, [(0, D, nl.bfloat16)])
    return o


def attn_chunk(i, x, c, w_qkv, q_norm, k_norm, w_o, k_cache, v_cache):
    T, s = c["T"], f"S{i}"
    qg, k, v = gemm(x, w_qkv, f"{s}_qkv", T, ATT_COLS)
    y = nl.ndarray((T, HQ * HD), dtype=nl.bfloat16, buffer=nl.hbm, name=f"{s}_y")
    k_cache, v_cache = _kv2(k_cache, v_cache)
    with private_shared_hbm():
        attention_chunk_body(qg, k, v, c["slots"], c["prior_rows"], c["prior_used"], q_norm, k_norm, c["cos"],
                             c["sin"], k_cache, v_cache, y, T, HQ, HD, c["prior_max"], f"L{i}")
    (o,) = gemm(y, w_o, f"{s}_o", T, [(0, D, nl.bfloat16)])
    return o


def chunk_layer(i, kind, hyper, c, hca, mix, hcm, moe, st, ple=None):
    T, g, rk, t = c["T"], c["group"], c["hc_rank"], f"Q{i}"
    if ple is not None:
        hyper = ple_chunk(hyper, c["ple_rows"], 0, T, g, rk, c["state_slot"], c["chunk_len"], *ple, f"{t}p")
    x, inj = hc_mixer(hyper, T, g, rk, *hca, f"{t}a")
    o = gdn_chunk(i, x, c, *mix, *st) if kind == "g" else attn_chunk(i, x, c, *mix, *st)
    hyper = inject(hyper, ar_rows(o, T, D, nl.bfloat16, g, f"{t}_ya"), inj, T, f"{t}ia")
    x2, inj2 = hc_mixer(hyper, T, g, rk, *hcm, f"{t}m")
    m, _ = moe_prefill(x2, *moe, TOPK, f"S{i}_mp")
    return inject(hyper, ar_rows(m, T, D, nl.bfloat16, g, f"{t}_ym"), inj2, T, f"{t}im")


# ------------------------------------------------------------------ mixed: chunk + B decode rows
def mixed_layer(i, kind, hc, hd, c, d, hca, mix, hcm, moe, st, ple=None):
    """The chunk (context ``c``) and B decode rows (context ``d``) share each weight read: one in/out-proj
    GEMM pass over both row sets and one blockwise MoE over [chunk | decode | zero pad]."""
    T, B, g, rk, t = c["T"], d["B"], c["group"], c["hc_rank"], f"Q{i}"
    if ple is not None:
        hc = ple_chunk(hc, c["ple_rows"], 0, T, g, rk, c["state_slot"], c["chunk_len"], *ple, f"{t}pc")
        hd = ple_dec(hd, d["ple_rows"], T, B, g, rk, d["state_slots"], *ple, f"{t}pd")
    xc, ic = hc_mixer(hc, T, g, rk, *hca, f"{t}ac")
    xd, idd = hc_mixer(hd, B, g, rk, *hca, f"{t}ad")
    s = f"S{i}"
    if kind == "g":
        w_in, conv_w, dt_bias, a_log, norm_w, w_out = mix
        conv_state, rec_state = st
        c_rows, c_idx = slot_rows(conv_state, CONV_R, CONV_C, c["state_slot"], 1, f"{s}_ccg")
        r_rows, r_idx = slot_rows(rec_state, REC_R, REC_C, c["state_slot"], 1, f"{s}_crg")
        dc_rows, dc_idx = slot_rows(conv_state, CONV_R, CONV_C, d["state_slots"], B, f"{s}_dcg")
        dr_rows, dr_idx = slot_rows(rec_state, REC_R, REC_C, d["state_slots"], B, f"{s}_drg")
        (qc, zc, bc, ac), (qd, zd, bd, ad) = gemm_multi([(xc, T), (xd, B)], w_in, f"{s}_in", GDN_COLS)
        with private_shared_hbm():
            yc, conv_c, rec_c = gdn_chunk_body(qc, zc, bc, ac, conv_w, dt_bias, a_log, norm_w,
                                               c_rows.reshape((CONV, 3)), r_rows.reshape((1, HV, DK, DV)),
                                               c["mask_pack"], c["chunk_len"], T, HK, HV, DK, DV, f"L{i}c", gate=GATE)
            yd, conv_d, rec_d = gdn_decode_body(qd, zd, bd, ad, conv_w, dt_bias, a_log, norm_w,
                                                dc_rows.reshape((B, CONV, 3)), dr_rows.reshape((B * HV, DK, DV)),
                                                B, HK, HV, DK, DV, f"L{i}d", gate=GATE)
        slot_store(conv_state, CONV_R, CONV_C, conv_c.reshape((CONV_R, CONV_C)), c_idx, 1)
        slot_store(rec_state, REC_R, REC_C, rec_c.reshape((REC_R, REC_C)), r_idx, 1)
        slot_store(conv_state, CONV_R, CONV_C, conv_d.reshape((B * CONV_R, CONV_C)), dc_idx, B)
        slot_store(rec_state, REC_R, REC_C, rec_d.reshape((B * REC_R, REC_C)), dr_idx, B)
        w_proj = w_out
    else:
        w_qkv, q_norm, k_norm, w_o = mix
        k_cache, v_cache = _kv2(*st)
        (qgc, kc, vc), (qgd, kd, vd) = gemm_multi([(xc, T), (xd, B)], w_qkv, f"{s}_qkv", ATT_COLS)
        yc = nl.ndarray((T, HQ * HD), dtype=nl.bfloat16, buffer=nl.hbm, name=f"{s}_yc")
        yd = nl.ndarray((B, HQ * HD), dtype=nl.bfloat16, buffer=nl.hbm, name=f"{s}_yd")
        with private_shared_hbm():
            attention_chunk_body(qgc, kc, vc, c["slots"], c["prior_rows"], c["prior_used"], q_norm, k_norm,
                                 c["cos"], c["sin"], k_cache, v_cache, yc, T, HQ, HD, c["prior_max"], f"L{i}c")
            attention_decode_body(qgd, kd, vd, d["slots"], d["prior_rows"], d["prior_used"], q_norm, k_norm,
                                  d["cos"], d["sin"], k_cache, v_cache, yd, B, HQ, HD, d["prior_max"], f"L{i}d")
        w_proj = w_o
    (oc,), (od,) = gemm_multi([(yc, T), (yd, B)], w_proj, f"{s}_out", [(0, D, nl.bfloat16)])
    hc = inject(hc, ar_rows(oc, T, D, nl.bfloat16, g, f"{t}_yac"), ic, T, f"{t}iac")
    hd = inject(hd, ar_rows(od, B, D, nl.bfloat16, g, f"{t}_yad"), idd, B, f"{t}iad")
    M = T + P
    xm = nl.ndarray((M, D), dtype=nl.bfloat16, buffer=nl.hbm, name=f"{t}_xm")
    zero = nl.ndarray((P - B, D), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"{t}_zpad")
    nisa.memset(zero, value=0)
    nisa.dma_copy(dst=xm[T + B:M, 0:D], src=zero)
    _, ic2 = hc_mixer(hc, T, g, rk, *hcm, f"{t}mc", x_out=xm, o0=0)
    _, id2 = hc_mixer(hd, B, g, rk, *hcm, f"{t}md", x_out=xm, o0=T)
    y, _ = moe_prefill(xm, *moe, TOPK, f"S{i}_mp")
    hc = inject(hc, ar_rows(y, T, D, nl.bfloat16, g, f"{t}_ymc", 0), ic2, T, f"{t}imc")
    hd = inject(hd, ar_rows(y, B, D, nl.bfloat16, g, f"{t}_ymd", T), id2, B, f"{t}imd")
    return hc, hd


# ------------------------------------------------------------------ prep
def prep(tokens, positions, embed, cos_table, sin_table, n, tag):
    from nkilib.experimental.misc.gather import gather
    with private_shared_hbm(), sbuf_name_scope(f"{tag}_"):
        e, cos, sin = gather(embed, 0, tokens), gather(cos_table, 0, positions), gather(sin_table, 0, positions)
    return expand(e, n, f"{tag}_hyper"), cos, sin


def prep_v(tokens, rope_cos, rope_sin, embed, n, tag, enc_cache=None, image_slots=None):
    """``prep`` of the vision programs: host rotary rows, and the image rows spliced in when given."""
    if enc_cache is None:
        from nkilib.experimental.misc.gather import gather
        with private_shared_hbm(), sbuf_name_scope(f"{tag}_"):
            e = gather(embed, 0, tokens)
    else:
        e = nl.ndarray((n, D), dtype=nl.bfloat16, buffer=nl.hbm, name=f"{tag}_emb")
        embed_splice_body(embed, tokens, enc_cache, image_slots, e, f"{tag}_spl")
    return expand(e, n, f"{tag}_hyper"), rope_cos, rope_sin


def head_rows4(hc_last, hd, B, name="head_rows"):
    """[last real chunk row | decode rows] of hyper as [B + 1, S*D] private HBM."""
    hh = nl.ndarray((B + 1, SD), dtype=nl.bfloat16, buffer=nl.hbm, name=name)
    lr = nl.ndarray((1, SD), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"{name}_lr")
    nisa.dma_copy(dst=lr, src=hc_last)
    nisa.dma_copy(dst=hh[0:1, 0:SD], src=lr)
    dr = nl.ndarray((B, SD), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"{name}_dr")
    nisa.dma_copy(dst=dr, src=hd)
    nisa.dma_copy(dst=hh[1:B + 1, 0:SD], src=dr)
    return hh


# ------------------------------------------------------------------ entry argument names
HC_W = ("norm", "w_dn", "w_up")
GDN_W = ("w_in", "conv_w", "dt_bias", "a_log", "norm_w", "w_out")
GDN_STATE = ("conv_state", "rec_state")
ATT_W = ("w_qkv", "q_norm", "k_norm", "w_o")
ATT_STATE = ("k_cache", "v_cache")
MOE_W = ("router_w", "router_b", "w_gu", "w_d", "w_sgu", "w_sd", "w_sgate")
PLE_W = ("ple_wk", "ple_wv", "ple_nk", "ple_nq", "ple_nc", "ple_conv_w")
PLE_STATE = ("ple_state",)
HEAD = ("hcf_norm", "hcf_w_dn", "hcf_w_up", "lm_head", "vocab_base")
DECODE_IN = ("tokens", "positions", "embed", "cos_table", "sin_table", "slots", "prior_rows", "prior_used",
             "state_slots", "ple_rows", "hc_rank")
PREFILL_IN = ("tokens", "positions", "chunk_len", "embed", "cos_table", "sin_table", "slots", "prior_rows",
              "prior_used", "state_slot", "mask_pack", "ple_rows", "hc_rank")
MIXED_IN = ("tokens_c", "positions_c", "chunk_len", "slots_c", "prior_rows", "prior_used", "state_slot",
            "mask_pack", "tokens_d", "positions_d", "slots_d", "prior_rows_d", "prior_used_d", "state_slots",
            "embed", "cos_table", "sin_table", "ple_rows", "hc_rank")
# vision=True entries
DECODE_IN_V = ("tokens", "embed", "rope_cos", "rope_sin", "slots", "prior_rows", "prior_used", "state_slots",
               "ple_rows", "hc_rank")
PREFILL_IN_V = ("tokens", "chunk_len", "embed", "enc_cache", "image_slots", "rope_cos", "rope_sin", "slots",
                "prior_rows", "prior_used", "state_slot", "mask_pack", "ple_rows", "hc_rank")
MIXED_IN_V = ("tokens_c", "chunk_len", "slots_c", "prior_rows", "prior_used", "state_slot", "mask_pack",
              "tokens_d", "slots_d", "prior_rows_d", "prior_used_d", "state_slots", "embed", "enc_cache",
              "image_slots_c", "rope_cos_c", "rope_sin_c", "rope_cos_d", "rope_sin_d", "ple_rows", "hc_rank")


def layer_args(i, kind, ple):
    """(weights, states, the layer call's tuple arguments as source text) of layer i."""
    L = f"l{i}_"
    mix, st = (GDN_W, GDN_STATE) if kind == "g" else (ATT_W, ATT_STATE)
    groups = {"hca": [f"{L}hca_{n}" for n in HC_W], "mix": [L + n for n in mix],
              "hcm": [f"{L}hcm_{n}" for n in HC_W], "moe": [L + n for n in MOE_W], "st": [L + n for n in st]}
    weights = groups["hca"] + groups["mix"] + groups["hcm"] + groups["moe"]
    states = list(groups["st"])
    args = ", ".join(f"({', '.join(groups[k])},)" for k in ("hca", "mix", "hcm", "moe", "st"))
    if i in ple:
        pw = [L + n for n in PLE_W]
        weights += pw
        states += [L + n for n in PLE_STATE]
        args += f", ple=({', '.join(pw + [L + PLE_STATE[0]])},)"
    return weights, states, args


def _source(fn, inputs, pre, kinds, ple, call, post):
    weights, states, body = [], [], []
    for i, kind in enumerate(kinds):
        w, s, args = layer_args(i, kind, ple)
        weights += w
        states += s
        body.append(call(i, kind, args))
    sig = ", ".join((*inputs, *HEAD, *weights, *states))
    return "\n".join([
        "# AUTO-GENERATED by engines.qwen4_35b_a3b.kernels.step; do not edit.",
        "import nki",
        "import nki.collectives as ncc",
        "import nki.language as nl",
        "from engines.qwen4_35b_a3b.kernels.blocks import hc_mixer, head4, last_hyper",
        "from engines.qwen4_35b_a3b.kernels.step import chunk_layer, dec_layer, head_rows4, mixed_layer, prep, prep_v",
        "", "",
        "@nki.jit",
        f"def {fn}({sig}):",
        f"    group = ncc.ReplicaGroup([list(range({TP}))])",
        *pre, *body, *post(states), "",
    ])


def decode_source(kinds, bsz, prior_max, ple=(1,), vision=False):
    pre = [f"    B = {bsz}",
           ("    h, cos, sin = prep_v(tokens, rope_cos, rope_sin, embed, B, 'pd')" if vision else
            "    h, cos, sin = prep(tokens, positions, embed, cos_table, sin_table, B, 'pd')"),
           "    c = dict(B=B, group=group, hc_rank=hc_rank, state_slots=state_slots, slots=slots, prior_rows=prior_rows,",
           f"             prior_used=prior_used, prior_max={prior_max}, cos=cos, sin=sin, ple_rows=ple_rows)"]
    return _source("decode_step", DECODE_IN_V if vision else DECODE_IN, pre, kinds, ple,
                   lambda i, k, a: f"    h = dec_layer({i}, {k!r}, h, c, {a})",
                   lambda st: ["    nt, x = head4(h, B, group, hc_rank, hcf_norm, hcf_w_dn, hcf_w_up, lm_head, vocab_base)",
                               f"    return (nt, x, {', '.join(st)})"])


def prefill_source(kinds, chunk, prior_max, ple=(1,), all_rows=False, vision=False):
    """``all_rows`` (the logits gate): also return x [T, D] of every chunk row (output 2, before the states)."""
    pre = [f"    T = {chunk}",
           ("    h, cos, sin = prep_v(tokens, rope_cos, rope_sin, embed, T, 'pc', enc_cache, image_slots)" if vision
            else "    h, cos, sin = prep(tokens, positions, embed, cos_table, sin_table, T, 'pc')"),
           "    c = dict(T=T, group=group, hc_rank=hc_rank, state_slot=state_slot, chunk_len=chunk_len,",
           "             mask_pack=mask_pack, slots=slots, prior_rows=prior_rows, prior_used=prior_used,",
           f"             prior_max={prior_max}, cos=cos, sin=sin, ple_rows=ple_rows)"]
    return _source("prefill_step", PREFILL_IN_V if vision else PREFILL_IN, pre, kinds, ple,
                   lambda i, k, a: f"    h = chunk_layer({i}, {k!r}, h, c, {a})",
                   lambda st: [("    nt, x = head4(last_hyper(h, chunk_len, 'last_h'), 1, group, hc_rank, hcf_norm, "
                                "hcf_w_dn, hcf_w_up, lm_head, vocab_base)"),
                               *(_ALL_ROWS if all_rows else []),
                               f"    return (nt, x, {'xa, ' if all_rows else ''}{', '.join(st)})"])


_ALL_ROWS = [
    "    xa = nl.ndarray((T, 2048), dtype=nl.bfloat16, buffer=nl.shared_hbm, name='x_rows')  # hbm-lint: allowed (NEFF entry argument)",
    "    hc_mixer(h, T, group, hc_rank, hcf_norm, hcf_w_dn, hcf_w_up, 'hr', inject=False, x_out=xa)",
]


def mixed_source(kinds, chunk, bsz, prior_max_c, prior_max_d, ple=(1,), vision=False):
    prep_c = ("    hc, cos_c, sin_c = prep_v(tokens_c, rope_cos_c, rope_sin_c, embed, T, 'pc', enc_cache, image_slots_c)"
              if vision else "    hc, cos_c, sin_c = prep(tokens_c, positions_c, embed, cos_table, sin_table, T, 'pc')")
    prep_d = ("    hd, cos_d, sin_d = prep_v(tokens_d, rope_cos_d, rope_sin_d, embed, B, 'pd')" if vision
              else "    hd, cos_d, sin_d = prep(tokens_d, positions_d, embed, cos_table, sin_table, B, 'pd')")
    pre = [f"    T, B = {chunk}, {bsz}", prep_c, prep_d,
           "    c = dict(T=T, group=group, hc_rank=hc_rank, state_slot=state_slot, chunk_len=chunk_len,",
           "             mask_pack=mask_pack, slots=slots_c, prior_rows=prior_rows, prior_used=prior_used,",
           f"             prior_max={prior_max_c}, cos=cos_c, sin=sin_c, ple_rows=ple_rows)",
           "    d = dict(B=B, group=group, hc_rank=hc_rank, state_slots=state_slots, slots=slots_d,",
           "             prior_rows=prior_rows_d, prior_used=prior_used_d,",
           f"             prior_max={prior_max_d}, cos=cos_d, sin=sin_d, ple_rows=ple_rows)"]
    return _source("mixed_step", MIXED_IN_V if vision else MIXED_IN, pre, kinds, ple,
                   lambda i, k, a: f"    hc, hd = mixed_layer({i}, {k!r}, hc, hd, c, d, {a})",
                   lambda st: ["    hh = head_rows4(last_hyper(hc, chunk_len, 'last_h'), hd, B)",
                               ("    nt, x = head4(hh, B + 1, group, hc_rank, hcf_norm, hcf_w_dn, hcf_w_up, lm_head, "
                                "vocab_base)"),
                               f"    return (nt, x, {', '.join(st)})"])


def load(src: str, path):
    """Write ``src`` to ``path`` and return its step kernel (the module's only ``*_step``)."""
    import importlib.util
    from pathlib import Path
    path = Path(path)
    path.write_text(src)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return next(getattr(mod, n) for n in ("decode_step", "prefill_step", "mixed_step") if hasattr(mod, n))
