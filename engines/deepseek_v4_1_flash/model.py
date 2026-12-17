"""DeepSeek-V4.1-Flash serving programs for one TP rank, in the usmith graph IR. AGENTS OWN THIS FILE.

One program per bucket: decode (B rows, one token each), prefill (one back-padded chunk) and mixed
(B decode rows plus one chunk). Semantics are the reference kernels in ``ref_kernels.py``.

Per-rank split (``config.shard``):
* the residual stream ``[n, hc, D]`` and everything that reads it whole (hc mixes, wq_a, wkv, the
  compressor, the router) is replicated;
* query heads, indexer heads, wo_a, the shared expert, the routed experts and the vocab are split;
  wo_b rows of a group are held by every rank of that group (no intra-group collective);
* one all-reduce after attention, one after the MoE, one after each indexer layer's scores and
  two per engram layer (gathered rows, then the wkv output all-gather).

Weight formats (``layout.weight_dtype`` for the routed experts; T002): fp8 for the checkpoint's fp8
linears, bf16 for wo_a, the compressor, the indexer's wk / weights_proj, the router and the head,
fp32 for the hc projections and the compressor pooling of ratio > 1 (as the reference).
"""
from __future__ import annotations

from typing import Any

from usmith.graph.ir import Program

from . import ref_kernels  # noqa: F401  (registers the kernels)
from .config import DSV41Config, shard
from .ref_math import layer_rope

# T001 layout options (engine.build_programs reads them from USMITH_DSV41_OPTS, see NOTES.md):
#   shard: replicated weights split over ranks, each with the collective it needs:
#     hc (hc_fn K-split + all-reduce of partials), wq_a / wkv / comp / router (column split + all-gather),
#     wo_b (all-reduce of z inside the o-group, then the rank's rows of wo_b)
#   attn_dp: attention data parallel over this many groups (attention TP = tp / attn_dp)
#   hc_dtype: fp32 (reference) or bf16
DEFAULT_OPTS: dict[str, Any] = {"shard": frozenset(), "attn_dp": 1, "hc_dtype": "fp32", "cache_dtype": None, "ar_wire": None,
                "lin_dtype": "fp8", "engram_dtype": "fp8", "expert_scale": False}
# the checkpoint's dense fp8 linears (128 x 128 block scales); lin_dtype=bf16 holds them dequantized
FP8_LINEARS = ("wq_a", "wq_b", "wkv", "wo_b", "i_wq", "s_w13", "s_w2", "e_wkv")
FP8DR_LINEARS = ("wq_a", "wq_b", "wkv", "wo_b", "s_w13", "s_w2", "e_wkv")  # lin_dtype=fp8dr: linear_fp8dr


def _lin_weight(p, o, name: str, shape):
    """A dense linear weight in the lin_dtype format (fp8dr adds its per-channel scale ``<name>.qs``)."""
    if o["lin_dtype"] == "fp8dr":
        p.weight(name, shape, "fp8")
        p.weight(f"{name}.qs", (shape[-1],), "fp32")
    else:
        p.weight(name, shape, o["lin_dtype"])


def _lin(p, x, w: str, name: str, label: str, **kw):
    """x @ W; an fp8dr weight (one with a ``.qs`` scale) runs linear_fp8dr."""
    if f"{w}.qs" in p.tensors:
        return p.call("linear_fp8dr", [x, w, f"{w}.qs"], name=name, label=label, **kw)
    return p.call("linear", [x, w], name=name, label=label, **kw)


def opts_from(s: str | None) -> dict[str, Any]:
    """``"shard=hc+wq_a+wkv,attn_dp=8,hc_dtype=bf16"`` -> options dict."""
    o: dict[str, Any] = dict(DEFAULT_OPTS)
    for part in (s or "").split(","):
        if not part.strip():
            continue
        k, _, v = part.partition("=")
        if k == "shard":
            o["shard"] = frozenset(x for x in v.split("+") if x)
        elif k == "attn_dp":
            o["attn_dp"] = int(v)
        elif k == "hc_dtype":
            o["hc_dtype"] = v
        elif k == "ar_wire":  # fp32: the attention / MoE partial all-reduces add in fp32 (bf16 tensors)
            o["ar_wire"] = v
        elif k == "cache_dtype":  # bf16: the CPU-phase NKI kernels store the window / compressed caches as bf16
            o["cache_dtype"] = v
        elif k == "lin_dtype":  # bf16: the dense fp8 linears dequantized on the host (no block scales in-kernel);
            # fp8dr: trn2 e4m3 weights with a per-output-channel power-of-two scale ("<w>.qs"), activations
            # quantized per row in-kernel, double-row fp8 matmuls (FP8DR_LINEARS; i_wq stays bf16)
            o["lin_dtype"] = v
        elif k == "engram_dtype":  # bf16: the engram table dequantized on the host
            o["engram_dtype"] = v
        elif k == "expert_scale":  # 1: fp8 experts with per-output-channel fp32 scales (w13_s, w2_s)
            o["expert_scale"] = v not in ("0", "", "false")
        else:
            raise ValueError(f"unknown option {k!r}")
    return o


EXPERT_DTYPE = {None: "fp8", "fp8": "fp8", "bf16": "bf16", "fp16": "fp16", "fp32": "fp32", "fp4-in-hbm": "fp4"}
EXPERT_SCALE = {"fp8": 0.0, "fp4": 1 / 32}  # fp8 is requantized per output channel at load; fp4 keeps 32-blocks


def _wire(opts) -> dict:
    return {"wire_dtype": opts["ar_wire"]} if opts and opts.get("ar_wire") else {}


def max_ctx(lay) -> int:
    return lay.page_size * lay.max_pages_per_seq


def state_slots(lay, decode_buckets=(1,)) -> int:
    """Slot 0 is scratch; the largest decode batch plus one chunk sequence."""
    return max(decode_buckets) + 2


def _attn_shard(cfg, lay, o):
    dp = o["attn_dp"]
    if lay.tp % dp:
        raise ValueError(f"attn_dp={dp} does not divide tp={lay.tp}")
    return shard(cfg, lay.tp // dp, "tp")


def _ranks_per_group(cfg, sa) -> int:
    return max(1, sa.attn_tp // cfg.o_groups)


def declare(p: Program, cfg: DSV41Config, lay, slots: int, rank: int = 0, o=None):
    o = o or DEFAULT_OPTS
    sh = shard(cfg, lay.tp, lay.moe_layout)
    sa = _attn_shard(cfg, lay, o)
    sd, tp = o["shard"], lay.tp
    D, hc = cfg.dim, cfg.hc
    mix = (2 + hc) * hc
    Lmax = max_ctx(lay)
    edt = EXPERT_DTYPE[lay.weight_dtype]
    p.weight("embed", (cfg.vocab, D), "bf16")
    p.weight("head", (D, sh.vocab_local), "bf16")
    p.weight("norm", (D,), "fp32")
    for i in cfg.layers():
        L = f"l{i}"
        for s in ("attn", "ffn"):
            p.weight(f"{L}.hc_{s}_fn", (mix, hc * D // (tp if "hc" in sd else 1)), o["hc_dtype"])
            p.weight(f"{L}.hc_{s}_scale", (3,), "fp32")
            p.weight(f"{L}.hc_{s}_base", (mix,), "fp32")
        p.weight(f"{L}.attn_norm", (D,), "fp32")
        p.weight(f"{L}.ffn_norm", (D,), "fp32")
        # attention
        at = sa.attn_tp
        _lin_weight(p, o, f"{L}.wq_a", (D, cfg.q_lora // (at if "wq_a" in sd else 1)))
        p.weight(f"{L}.q_norm", (cfg.q_lora,), "fp32")
        _lin_weight(p, o, f"{L}.wq_b", (cfg.q_lora, sa.hq * cfg.head_dim))
        _lin_weight(p, o, f"{L}.wkv", (D, cfg.head_dim // (at if "wkv" in sd else 1)))
        p.weight(f"{L}.kv_norm", (cfg.head_dim,), "fp32")
        p.weight(f"{L}.attn_sink", (sa.hq,), "fp32")
        g = sa.groups_per_rank
        p.weight(f"{L}.wo_a", (g, sa.hq * cfg.head_dim // g, cfg.o_lora), "bf16")
        rpg = _ranks_per_group(cfg, sa) if "wo_b" in sd else 1
        _lin_weight(p, o, f"{L}.wo_b", (g * cfg.o_lora // rpg, D))
        p.state(f"{L}.win", (slots, cfg.window, cfg.head_dim), o["cache_dtype"] or "fp8")
        r = cfg.ratio(i)
        if cfg.is_kv_source(i):
            wd = "fp32" if r > 1 else "bf16"
            cw = cfg.head_dim // (tp if "comp" in sd else 1)
            p.weight(f"{L}.c_wkv", (D, cw), wd)
            if r > 1:
                p.weight(f"{L}.c_wgate", (D, cw), wd)
                p.state(f"{L}.c_kv", (slots, r, cfg.head_dim), "fp32")
                p.state(f"{L}.c_score", (slots, r, cfg.head_dim), "fp32")
            p.weight(f"{L}.c_norm", (cfg.head_dim,), "fp32")
            p.state(f"{L}.ckv", (slots, Lmax // r, cfg.head_dim), o["cache_dtype"] or "fp4")
            if cfg.is_index_source(i):
                p.weight(f"{L}.i_wk", (cfg.head_dim, cfg.index_dim), "bf16")
                p.weight(f"{L}.i_knorm", (cfg.index_dim,), "fp32")
                p.state(f"{L}.idxk", (slots, Lmax // r, cfg.index_dim), o["cache_dtype"] or "fp4")
        if cfg.is_index_source(i):
            p.weight(f"{L}.i_wq", (cfg.q_lora, sa.ih * cfg.index_dim),
                     "bf16" if o["lin_dtype"] == "fp8dr" else o["lin_dtype"])
            p.weight(f"{L}.i_wproj", (D, sa.ih), "bf16")
        # MoE
        p.weight(f"{L}.gate", (D, cfg.experts // (tp if "router" in sd else 1)), "bf16")
        p.weight(f"{L}.gate_bias", (cfg.experts,), "fp32")
        p.weight(f"{L}.w13", (sh.e_local, D, 2 * sh.inter_local), edt)
        p.weight(f"{L}.w2", (sh.e_local, sh.inter_local, D), edt)
        if o["expert_scale"]:
            p.weight(f"{L}.w13_s", (sh.e_local, 2 * sh.inter_local), "fp32")
            p.weight(f"{L}.w2_s", (sh.e_local, D), "fp32")
        _lin_weight(p, o, f"{L}.s_w13", (D, 2 * sh.shared_inter))
        _lin_weight(p, o, f"{L}.s_w2", (sh.shared_inter, D))
        if i in cfg.engram_layers:
            k = cfg.engram_layers.index(i)
            rows = -(-cfg.engram_rows[k] // lay.tp)
            p.weight(f"{L}.e_table", (rows, cfg.engram_dim), o["engram_dtype"])
            _lin_weight(p, o, f"{L}.e_wkv", (cfg.n_hash_cols * cfg.engram_dim, (hc + 1) * D // lay.tp))
            p.weight(f"{L}.e_qk", (hc, D), "fp32")
    return sh


def _rope_attrs(cfg, i) -> dict[str, Any]:
    return {"freqs": tuple(float(f) for f in layer_rope(cfg, i)), "rd": cfg.rope_dim}


def _hc_mix(p, cfg, lay, o, h, L, which, N, rank):
    hcm: dict[str, Any] = {"iters": cfg.hc_iters, "hc_eps": cfg.hc_eps, "eps": cfg.eps}
    fn, sc, base = f"{L}.hc_{which}_fn", f"{L}.hc_{which}_scale", f"{L}.hc_{which}_base"
    if "hc" in o["shard"] and lay.tp > 1:
        k = cfg.hc * cfg.dim // lay.tp
        (part,) = p.call("ds_hc_mix_part", [h, fn], name=N(f"hc_{which}_part"), k0=rank * k)
        (part,) = p.call("all_reduce", [part], name=N(f"hc_{which}_ar"), world=lay.tp)
        return p.call("ds_hc_mix_fin", [part, sc, base], name=N(f"hc_{which}"), hc=cfg.hc, dim=cfg.dim, **hcm)
    return p.call("ds_hc_mix", [h, fn, sc, base], name=N(f"hc_{which}"), **hcm)


def _col_linear(p, x, w, name, label, world, sharded):
    """x @ W for a replicated weight, or a column-split W followed by an all-gather."""
    (y,) = _lin(p, x, w, name, label)
    if sharded and world > 1:
        (y,) = p.call("all_gather", [y], name=f"{name}_ag", world=world)
    return y


def _layer(p: Program, cfg: DSV41Config, lay, i: int, h: str, pre: str, n: int, io: dict, rank: int,
           tag: str, shared: dict, chunk: bool, o=None):
    """One block. ``io`` names the row inputs (pos, slots, nvalid, engram ids). Returns (h, next pre)."""
    o = o or DEFAULT_OPTS
    sh = shard(cfg, lay.tp, lay.moe_layout)
    sa = _attn_shard(cfg, lay, o)
    sd, tp, dp = o["shard"], lay.tp, o["attn_dp"]
    at = sa.attn_tp
    L = f"l{i}"

    def N(s):
        return f"{L}.{tag}{s}"

    ctx: dict[str, Any] = {"chunk": chunk}
    # ---- engram (before the block)
    if i in cfg.engram_layers:
        k = cfg.engram_layers.index(i)
        rows = -(-cfg.engram_rows[k] // tp)
        (ids,) = p.call("ds_slice_ids", [io["eids"]], name=N("e_ids"), k=k)
        (vals,) = p.call("ds_engram_gather", [ids, f"{L}.e_table", io["erow0"]], name=N("e_gather"),
                         row_first=rank * rows, world=tp, k=k)
        if tp > 1:
            (vals,) = p.call("all_reduce", [vals], name=N("e_ar"), world=tp)
        (kv,) = _lin(p, vals, f"{L}.e_wkv", N("e_wkv"), "engram_wkv")
        if tp > 1:
            (kv,) = p.call("all_gather", [kv], name=N("e_ag"), world=tp)
        (h,) = p.call("ds_engram_gate", [h, kv, f"{L}.e_qk"], name=N("e_gate"), eps=cfg.eps)
    # ---- attention
    (a_pre, a_post, a_comb) = _hc_mix(p, cfg, lay, o, h, L, "attn", N, rank)
    (x,) = p.call("ds_hc_pre", [h, pre], name=N("hc_pre_attn"))
    (x,) = p.call("rmsnorm", [x, f"{L}.attn_norm"], name=N("attn_norm"), eps=cfg.eps)
    aio = io
    split = dp > 1 and not chunk  # a prefill chunk runs whole in every attention group (one sequence)
    if split:  # this attention group's rows
        g = rank // at
        (x,) = p.call("ds_rows", [x], name=N("dp_rows"), dp=dp, g=g)
        aio = dict(io)
        for key in ("pos", "slots"):
            (aio[key],) = p.call("ds_rows", [io[key]], name=N(f"dp_{key}"), dp=dp, g=g)
    qa = _col_linear(p, x, f"{L}.wq_a", N("wq_a"), "wq_a", at, "wq_a" in sd)
    (qr,) = p.call("rmsnorm", [qa, f"{L}.q_norm"], name=N("q_norm"), eps=cfg.eps)
    (qb,) = _lin(p, qr, f"{L}.wq_b", N("wq_b"), "wq_b")
    ra = _rope_attrs(cfg, i)
    (q,) = p.call("ds_rope_heads", [qb, aio["pos"]], name=N("q_rope"), d=cfg.head_dim, **ra)
    kvl = _col_linear(p, x, f"{L}.wkv", N("wkv"), "wkv", at, "wkv" in sd)
    (kvn,) = p.call("ds_kv_new", [kvl, f"{L}.kv_norm", aio["pos"]], name=N("kv_new"), eps=cfg.eps, **ra)
    rows_io = [aio["pos"], aio["slots"], aio["nvalid"]]
    r = cfg.ratio(i)
    attn_in = [q, kvn, f"{L}.win"]
    if r:
        src = cfg.kv_source_of(i)
        S = f"l{src}"
        if cfg.is_kv_source(i):
            owns = cfg.is_index_source(i)
            if "comp" in sd and at > 1:
                ws = [f"{L}.c_wkv"] + ([f"{L}.c_wgate"] if r > 1 else [])
                projs = [_col_linear(p, x, w, N(f"c_proj{j}"), "compress_proj", at, True) for j, w in enumerate(ws)]
                reads = projs + [f"{L}.c_norm"]
                pa: dict[str, Any] = {"proj_in": True}
            else:
                reads = [x, f"{L}.c_wkv"] + ([f"{L}.c_wgate"] if r > 1 else []) + [f"{L}.c_norm"]
                pa = {}
            reads += [f"{L}.i_wk", f"{L}.i_knorm"] if owns else []
            reads += rows_io
            states = [f"{L}.ckv"] + ([f"{L}.idxk"] if owns else []) + ([f"{L}.c_kv", f"{L}.c_score"] if r > 1 else [])
            p.call("ds_compress", reads + states, name=N("compress"), outs=states, ratio=r, owns_k=owns,
                   eps=cfg.eps, **pa, **ra, **ctx)
        if cfg.is_index_source(i):
            ksrc = max(s for s in cfg.kv_sources if s <= i and cfg.is_index_source(s))
            (sc,) = p.call("ds_index_score", [x, qr, f"{L}.i_wq", f"{L}.i_wproj", f"l{ksrc}.idxk", aio["pos"],
                                              aio["slots"]], name=N("i_score"), ih=sa.ih, d=cfg.index_dim,
                           ratio=r, n_heads=cfg.index_heads, **ra, **ctx)
            if at > 1:
                (sc,) = p.call("all_reduce", [sc], name=N("i_ar"), world=at)
            sel_in = [sc, aio["pos"]]
            # a chunk selects into a mask [n, Lc] (1 = attend), which chunk sparse attention reads densely
            sa_: dict[str, Any] = {"ratio": r, "topk": cfg.index_topk, **({"chunk": True} if chunk else {})}
            if cfg.uses_candidates(i):
                sel_in.append(shared["cand"])
                sa_["uses_cand"] = True
            if cfg.is_candidate_source(i):
                sa_.update(cand_source=True, cand_blocks=cfg.candidate_blocks, cand_bs=cfg.candidate_block_size)
                (idx, cand) = p.call("ds_index_select", sel_in, name=N("i_select"), **sa_)
                shared["cand"] = cand
            else:
                (idx,) = p.call("ds_index_select", sel_in, name=N("i_select"), **sa_)
            shared["idx"] = idx
        attn_in += [f"{S}.ckv", shared["idx"]]
    attn_in += [f"{L}.attn_sink"] + rows_io
    (oa,) = p.call("ds_sparse_attn", attn_in, name=N("attn"), ratio=r, topk=cfg.index_topk, d=cfg.head_dim, **ctx)
    p.call("ds_ring_write", [kvn, *rows_io, f"{L}.win"], name=N("ring_write"), outs=[f"{L}.win"], **ctx)
    (oa,) = p.call("ds_o_post", [oa, aio["pos"]], name=N("o_post"), d=cfg.head_dim, **ra)
    (z,) = p.call("ds_grouped_linear", [oa, f"{L}.wo_a"], name=N("wo_a"), label="wo_a")
    rpg = _ranks_per_group(cfg, sa)
    if "wo_b" in sd and rpg > 1:
        (z,) = p.call("all_reduce", [z], name=N("wo_a_ar"), world=rpg)
        (z,) = p.call("ds_cols", [z], name=N("wo_b_rows"), parts=rpg, part=rank % rpg)
    (y,) = _lin(p, z, f"{L}.wo_b", N("wo_b"), "wo_b")
    if at > 1:
        (y,) = p.call("all_reduce", [y], name=N("attn_ar"), world=at, **_wire(o))
    if split:
        (y,) = p.call("all_gather_rows", [y], name=N("dp_gather"), world=dp)
    (h,) = p.call("ds_hc_post", [y, h, a_post, a_comb], name=N("hc_post_attn"))
    # ---- MoE
    (f_pre, f_post, f_comb) = _hc_mix(p, cfg, lay, o, h, L, "ffn", N, rank)
    (x,) = p.call("ds_hc_pre", [h, a_pre], name=N("hc_pre_ffn"))
    (x,) = p.call("rmsnorm", [x, f"{L}.ffn_norm"], name=N("ffn_norm"), eps=cfg.eps)
    if "router" in sd and tp > 1:
        (lg,) = p.call("linear", [x, f"{L}.gate"], name=N("router_logits"), label="router")
        (lg,) = p.call("all_gather", [lg], name=N("router_ag"), world=tp)
        (idx_e, w_e) = p.call("ds_router_logits", [lg, f"{L}.gate_bias"], name=N("router"), top_k=cfg.top_k,
                              route_scale=cfg.route_scale)
    else:
        (idx_e, w_e) = p.call("ds_router", [x, f"{L}.gate", f"{L}.gate_bias"], name=N("router"), top_k=cfg.top_k,
                              route_scale=cfg.route_scale)
    eg_rank = rank // sh.moe_tp
    edt = EXPERT_DTYPE[lay.weight_dtype]
    escale = [f"{L}.w13_s", f"{L}.w2_s"] if o["expert_scale"] else []
    (ye,) = p.call("ds_experts", [x, idx_e, w_e, f"{L}.w13", f"{L}.w2", *escale], name=N("experts"),
                   e_first=eg_rank * sh.e_local, limit=cfg.swiglu_limit, top_k=cfg.top_k, ep_groups=sh.ep_groups,
                   scale_per_value=EXPERT_SCALE.get(edt, 0.0))
    (gu,) = _lin(p, x, f"{L}.s_w13", N("s_w13"), "shared_w13")
    (u,) = p.call("ds_swiglu", [gu], name=N("s_act"), limit=cfg.swiglu_limit)
    (ys,) = _lin(p, u, f"{L}.s_w2", N("s_w2"), "shared_w2")
    (m,) = p.call("add", [ye, ys], name=N("moe_sum"))
    if tp > 1:
        (m,) = p.call("all_reduce", [m], name=N("moe_ar"), world=tp, **_wire(o))
    (h,) = p.call("ds_hc_post", [m, h, f_post, f_comb], name=N("hc_post_ffn"))
    return h, f_pre


def _row_inputs(p: Program, cfg, n: int, sfx: str = ""):
    io = {"pos": p.input(f"positions{sfx}", (n,), "int32"), "slots": p.input(f"slots{sfx}", (n,), "int32"),
          "nvalid": p.input(f"nvalid{sfx}", (1,), "int32")}
    if any(cfg.has(i) for i in cfg.engram_layers):
        io["eids"] = p.input(f"engram_ids{sfx}", (n, len(cfg.engram_layers), cfg.n_hash_cols), "int32")
        # this rank's first table row per engram layer (rank * rows per rank): a per-rank input, so one step
        # NEFF serves every rank (the row_first attribute is the same value, for the reference)
        io["erow0"] = p.input(f"engram_row0{sfx}", (len(cfg.engram_layers),), "int32")
    return io


def _embed(p, cfg, tok, tag):
    (h,) = p.call("ds_embed_hc", [tok, "embed"], name=f"embed{tag}", hc=cfg.hc)
    (pre,) = p.call("ds_onehot_pre", [h], name=f"pre0{tag}")
    return h, pre


def _head(p, cfg, lay, h, pre, nvalid=None, tag="", out="logits"):
    (x,) = p.call("ds_hc_pre", [h, pre], name=f"hc_pre_head{tag}")
    if nvalid is not None:
        (x,) = p.call("ds_take_row", [x, nvalid], name=f"take_row{tag}")
    (x,) = p.call("rmsnorm", [x, "norm"], name=f"final_norm{tag}", eps=cfg.eps)
    if lay.tp > 1:
        (lg,) = p.call("linear", [x, "head"], name=f"head{tag}", label="lm_head")
        p.call("all_gather", [lg], name=f"head_ag{tag}", world=lay.tp, outs=[out], out_kinds=["output"])
        # T013: argmax on this rank's vocabulary shard, gather the (max, index) pairs, pick the first best rank
        (pr,) = p.call("ds_argmax_local", [lg], name=f"argmax_local{tag}")
        (prs,) = p.call("all_gather", [pr], name=f"argmax_ag{tag}", world=lay.tp)
        p.call("ds_argmax_pairs", [prs], name=f"sample{tag}", F=p.tensors[lg].shape[-1],
               outs=["next_tokens" + tag], out_kinds=["output"])
        return
    p.call("linear", [x, "head"], name=f"head{tag}", label="lm_head", outs=[out], out_kinds=["output"])
    nt = "next_tokens" + tag
    p.call("argmax", [out], name=f"sample{tag}", outs=[nt], out_kinds=["output"])


def build_decode(cfg, lay, batch, rank=0, slots=None, opts=None):
    p = Program(f"dsv41.decode.B{batch}", "decode", {"batch": batch, "tp": lay.tp, "moe_layout": lay.moe_layout})
    declare(p, cfg, lay, slots or batch + 2, rank, opts)
    tok = p.input("tokens", (batch,), "int32")
    io = _row_inputs(p, cfg, batch)
    h, pre = _embed(p, cfg, tok, "")
    shared: dict = {}
    for i in cfg.layers():
        h, pre = _layer(p, cfg, lay, i, h, pre, batch, io, rank, "", shared, False, opts)
    _head(p, cfg, lay, h, pre)
    return p


def build_prefill(cfg, lay, chunk, rank=0, slots=None, opts=None):
    p = Program(f"dsv41.prefill.C{chunk}", "prefill", {"chunk": chunk, "tp": lay.tp, "moe_layout": lay.moe_layout})
    declare(p, cfg, lay, slots or 3, rank, opts)
    tok = p.input("tokens", (chunk,), "int32")
    io = _row_inputs(p, cfg, chunk)
    h, pre = _embed(p, cfg, tok, "")
    shared: dict = {}
    o = opts
    for i in cfg.layers():
        h, pre = _layer(p, cfg, lay, i, h, pre, chunk, io, rank, "", shared, True, o)
    _head(p, cfg, lay, h, pre, nvalid=io["nvalid"])
    return p


def build_mixed(cfg, lay, batch, chunk, rank=0, slots=None, opts=None):
    """B decode rows and one chunk in one program. The reference graph runs them as two row sets
    through each layer (the chunk first; their slots are disjoint)."""
    p = Program(f"dsv41.mixed.B{batch}C{chunk}", "mixed",
                {"batch": batch, "chunk": chunk, "tp": lay.tp, "moe_layout": lay.moe_layout})
    declare(p, cfg, lay, slots or batch + 2, rank, opts)
    tok_d = p.input("tokens_dec", (batch,), "int32")
    io_d = _row_inputs(p, cfg, batch, "_dec")
    tok_c = p.input("tokens_chunk", (chunk,), "int32")
    io_c = _row_inputs(p, cfg, chunk, "_chunk")
    hd, pd = _embed(p, cfg, tok_d, "_dec")
    hc_, pc = _embed(p, cfg, tok_c, "_chunk")
    sd: dict = {}
    sc: dict = {}
    oc = opts
    for i in cfg.layers():
        hc_, pc = _layer(p, cfg, lay, i, hc_, pc, chunk, io_c, rank, "c_", sc, True, oc)
        hd, pd = _layer(p, cfg, lay, i, hd, pd, batch, io_d, rank, "", sd, False, opts)
    _head(p, cfg, lay, hd, pd, tag="_dec", out="logits_dec")
    _head(p, cfg, lay, hc_, pc, nvalid=io_c["nvalid"], tag="_chunk", out="logits_chunk")
    return p
