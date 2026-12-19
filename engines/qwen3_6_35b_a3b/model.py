"""Qwen3.6-35B-A3B text-model serving programs (Qwen3.5-MoE architecture).

One rank of a TP8 program, in the graph IR. The model is 30 Gated DeltaNet
layers and 10 full-attention layers (every 4th), every layer followed by a
256-expert top-8 MoE with a shared expert.

The MoE layout is a deployment choice carried on ``Layout.moe_layout``:

* ``tp`` -- every expert's intermediate is split across ranks; each rank reads
  only the experts its tokens select. One all-reduce per layer.
* ``ep`` -- 32 whole experts per rank. Router scores are replicated (every rank
  must know the expert set); tokens are dispatched with an all-to-all and the
  results combined with the reverse all-to-all.

State:
* DeltaNet conv state ``[C_r, K-1]`` and recurrent state ``[Hv_r, dk, dv]``
  (fp32), per sequence. Decode adds a batch dimension.
* Full attention uses a paged KV cache, one replicated KV head per rank.

Reference semantics: ``engines.qwen3_6_35b_a3b.ref_kernels``. The transformers module under
test is ``models/qwen3_5_moe/modeling_qwen3_5_moe.py``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from usmith.graph.ir import Program
from usmith.kernels import reference  # noqa: F401  (registers embed/linear/add/collectives)
from usmith.models.qwen3 import Layout

from . import ref_kernels as _ref  # noqa: F401  (registers the Qwen3.6 kernels)

LINEAR, FULL = "linear_attention", "full_attention"


@dataclass(frozen=True)
class Qwen36Config:
    hidden: int = 2048
    layers: int = 40
    layer_types: tuple[str, ...] = ()
    # full attention
    heads: int = 16
    kv_heads: int = 2
    head_dim: int = 256
    partial_rotary: float = 0.25
    rope_theta: float = 1e7
    # gated delta net
    k_heads: int = 16
    v_heads: int = 32
    k_dim: int = 128
    v_dim: int = 128
    conv_k: int = 4
    # MoE
    experts: int = 256
    top_k: int = 8
    moe_intermediate: int = 512
    shared_intermediate: int = 512
    # common
    vocab: int = 248320
    rms_eps: float = 1e-6
    tie_embeddings: bool = False

    def __post_init__(self):
        if not self.layer_types:
            types = tuple(LINEAR if (i + 1) % 4 else FULL for i in range(self.layers))
            object.__setattr__(self, "layer_types", types)

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary)

    @classmethod
    def from_hf(cls, cfg) -> Qwen36Config:
        if isinstance(cfg, (str, Path)):
            p = Path(cfg)
            data = json.loads((p / "config.json" if p.is_dir() else p).read_text())
        elif hasattr(cfg, "to_dict"):
            data = cfg.to_dict()
        else:
            data = dict(cfg)
        data = data.get("text_config", data)
        rope = data.get("rope_parameters") or data.get("rope_scaling") or {}
        theta = rope.get("rope_theta", data.get("rope_theta", 1e7))
        return cls(
            hidden=data["hidden_size"], layers=data["num_hidden_layers"],
            layer_types=tuple(data.get("layer_types") or ()),
            heads=data["num_attention_heads"], kv_heads=data["num_key_value_heads"],
            head_dim=data.get("head_dim") or data["hidden_size"] // data["num_attention_heads"],
            partial_rotary=float(rope.get("partial_rotary_factor", data.get("partial_rotary_factor", 1.0))),
            rope_theta=float(theta),
            k_heads=data.get("linear_num_key_heads", 16),
            v_heads=data.get("linear_num_value_heads", 32),
            k_dim=data.get("linear_key_head_dim", 128),
            v_dim=data.get("linear_value_head_dim", 128),
            conv_k=data.get("linear_conv_kernel_dim", 4),
            experts=data.get("num_experts", 256), top_k=data.get("num_experts_per_tok", 8),
            moe_intermediate=data.get("moe_intermediate_size", 512),
            shared_intermediate=data.get("shared_expert_intermediate_size", 512),
            vocab=data["vocab_size"], rms_eps=data.get("rms_norm_eps", 1e-6),
            tie_embeddings=data.get("tie_word_embeddings", False),
        )

    def per_rank(self, tp: int, moe_layout: str = "tp"):
        if self.heads % tp:
            raise ValueError(f"tp={tp} does not divide query heads={self.heads}")
        if tp % self.kv_heads:
            raise ValueError(f"tp={tp} must be a multiple of kv heads={self.kv_heads} (KV is replicated)")
        if self.k_heads % tp or self.v_heads % tp:
            raise ValueError(f"tp={tp} does not divide DeltaNet key/value heads")
        hq = self.heads // tp
        hkv = 1  # one replicated KV head per rank: rank // (tp // kv_heads)
        hk, hv = self.k_heads // tp, self.v_heads // tp
        conv_c = 2 * hk * self.k_dim + hv * self.v_dim
        if moe_layout == "ep":
            e_local, expert_inter = self.experts // tp, self.moe_intermediate
        else:
            e_local, expert_inter = self.experts, self.moe_intermediate // tp
        mid = self.shared_intermediate // tp
        return {"hq": hq, "hkv": hkv, "hk": hk, "hv": hv, "conv_c": conv_c, "e_local": e_local,
                    "expert_inter": expert_inter, "shared_inter": mid, "vocab": self.vocab // tp}


QWEN36_35B_A3B = Qwen36Config()


def _declare(p: Program, cfg: Qwen36Config, lay: Layout, batches: tuple[int, ...] = ()):
    """Weights, caches and per-sequence DeltaNet state for one rank.

    ``batches`` says which leading batch sizes appear: decoded rows and the one
    sequence of a prefill chunk.
    """
    r = cfg.per_rank(lay.tp, lay.moe_layout)
    D, dt = cfg.hidden, lay.dtype
    p.weight("embed", (cfg.vocab, D), dt)
    p.weight("lm_head", (D, r["vocab"]), dt)
    p.weight("norm", (D,), dt)
    for i in range(cfg.layers):
        p.weight(f"l{i}.ln1", (D,), dt)
        p.weight(f"l{i}.ln2", (D,), dt)
        declare_layer(p, cfg, lay, i, batches)
    return r


def declare_layer(p: Program, cfg: Qwen36Config, lay: Layout, i: int, batches: tuple[int, ...] = ()):
    """One layer's mixer and MoE weights, KV cache or DeltaNet state on one rank (no norms)."""
    r = cfg.per_rank(lay.tp, lay.moe_layout)
    D, dt = cfg.hidden, lay.dtype
    L, kind = f"l{i}", cfg.layer_types[i]
    if kind == LINEAR:
        p.weight(f"{L}.wqkv", (D, r["conv_c"]), dt)
        p.weight(f"{L}.wz", (D, r["hv"] * cfg.v_dim), dt)
        p.weight(f"{L}.wb", (D, r["hv"]), dt)
        p.weight(f"{L}.wa", (D, r["hv"]), dt)
        p.weight(f"{L}.conv_w", (r["conv_c"], cfg.conv_k), dt)
        p.weight(f"{L}.dt_bias", (r["hv"],), dt)
        p.weight(f"{L}.a_log", (r["hv"],), dt)
        p.weight(f"{L}.norm_w", (cfg.v_dim,), dt)
        p.weight(f"{L}.w_out", (r["hv"] * cfg.v_dim, D), dt)
        for b in batches:
            lead = () if b == 0 else (b,)
            p.state(f"{L}.bs{b}.conv_state", (*lead, r["conv_c"], cfg.conv_k - 1), "fp32")
            p.state(f"{L}.bs{b}.rec_state", (*lead, r["hv"], cfg.k_dim, cfg.v_dim), "fp32")
    else:
        p.weight(f"{L}.wqgate", (D, 2 * r["hq"] * cfg.head_dim), dt)
        p.weight(f"{L}.wk", (D, r["hkv"] * cfg.head_dim), dt)
        p.weight(f"{L}.wv", (D, r["hkv"] * cfg.head_dim), dt)
        p.weight(f"{L}.wo", (r["hq"] * cfg.head_dim, D), dt)
        p.weight(f"{L}.q_norm", (cfg.head_dim,), dt)
        p.weight(f"{L}.k_norm", (cfg.head_dim,), dt)
        p.state(f"{L}.k_cache", (lay.num_slots, r["hkv"], cfg.head_dim), lay.kv_dtype)
        p.state(f"{L}.v_cache", (lay.num_slots, r["hkv"], cfg.head_dim), lay.kv_dtype)
    # MoE weights (every layer has one)
    p.weight(f"{L}.router", (D, cfg.experts), dt)
    if lay.moe_layout == "ep":
        p.weight(f"{L}.w_gu", (r["e_local"], D, 2 * r["expert_inter"]), dt)
        p.weight(f"{L}.w_d", (r["e_local"], r["expert_inter"], D), dt)
    else:
        p.weight(f"{L}.w_gu", (cfg.experts, D, 2 * r["expert_inter"]), dt)
        p.weight(f"{L}.w_d", (cfg.experts, r["expert_inter"], D), dt)
    p.weight(f"{L}.w_sgu", (D, 2 * r["shared_inter"]), dt)
    p.weight(f"{L}.w_sd", (r["shared_inter"], D), dt)
    p.weight(f"{L}.w_sgate", (D, 1), dt)


def _gdn(p: Program, cfg: Qwen36Config, lay: Layout, i: int, x: str, n: int, batch: int | None,
         tag: str = "", gate: str = "silu"):
    """One Gated DeltaNet mixer for n packed tokens; batch=None means one sequence. ``gate`` is the
    output-norm activation (Qwen4: sigmoid)."""
    L, r = f"l{i}", cfg.per_rank(lay.tp, lay.moe_layout)
    N = (lambda s: f"{L}.{tag}{s}") if tag else (lambda s: f"{L}.{s}")
    hk, hv, dk, dv = r["hk"], r["hv"], cfg.k_dim, cfg.v_dim
    (qkv,) = p.call("linear", [x, f"{L}.wqkv"], name=N("qkv"), label="qkv", out_kinds=["temp"])
    (z,) = p.call("linear", [x, f"{L}.wz"], name=N("z"), label="z")
    (b,) = p.call("linear", [x, f"{L}.wb"], name=N("b"), label="b")
    (a,) = p.call("linear", [x, f"{L}.wa"], name=N("a"), label="a")
    if batch is None:
        state = f"{L}.bs0.conv_state"
        (cy, _) = p.call("gdn_conv", [qkv, f"{L}.conv_w", state], name=N("conv"),
                         outs=[N("cy"), state], hk=hk, hv=hv, dk=dk, dv=dv)
        rec = f"{L}.bs0.rec_state"
        (o, _) = p.call("gdn_delta", [cy, b, a, f"{L}.dt_bias", f"{L}.a_log", rec], name=N("delta"),
                        outs=[N("o"), rec], hk=hk, hv=hv, dk=dk, dv=dv)
    else:
        state = f"{L}.bs{batch}.conv_state"
        (cy, _) = p.call("gdn_conv_dec", [qkv, f"{L}.conv_w", state], name=N("conv"),
                         outs=[N("cy"), state], hk=hk, hv=hv, dk=dk, dv=dv)
        rec = f"{L}.bs{batch}.rec_state"
        (o, _) = p.call("gdn_delta_dec", [cy, b, a, f"{L}.dt_bias", f"{L}.a_log", rec], name=N("delta"),
                        outs=[N("o"), rec], hk=hk, hv=hv, dk=dk, dv=dv)
    (on,) = p.call("gdn_gated_norm", [o, z, f"{L}.norm_w"], name=N("gnorm"),
                   hv=hv, dv=dv, eps=cfg.rms_eps, gate=gate)
    (y,) = p.call("linear", [on, f"{L}.w_out"], name=N("out"), label="out_proj")
    return y


def _attention(p: Program, cfg: Qwen36Config, lay: Layout, i: int, x: str, n: int, *,
               decode: bool, pos: str, slots: str, tables: str, lengths: str | None, tag: str = "",
               rope_pos: str | None = None, mrope_section: tuple[int, ...] | None = None):
    """``rope_pos`` [3, n] (M-RoPE T/H/W positions, ``mrope_section`` interleaved) rotates q and k in place
    of ``pos``; ``pos`` still gives the causal mask and KV positions."""
    L, r = f"l{i}", cfg.per_rank(lay.tp, lay.moe_layout)
    N = (lambda s: f"{L}.{tag}{s}") if tag else (lambda s: f"{L}.{s}")
    hq, hkv, d = r["hq"], r["hkv"], cfg.head_dim
    mr = {"mrope_section": tuple(mrope_section)} if rope_pos else {}  # ty: ignore[invalid-argument-type]
    (qgate,) = p.call("linear", [x, f"{L}.wqgate"], name=N("qgate"), label="qgate")
    (k,) = p.call("linear", [x, f"{L}.wk"], name=N("k_proj"), label="k_proj")
    (v,) = p.call("linear", [x, f"{L}.wv"], name=N("v_proj"), label="v_proj")
    (q, k2, gate) = p.call("qk_norm_rope_gated", [qgate, k, f"{L}.q_norm", f"{L}.k_norm", rope_pos or pos],
                           name=N("qkn"), hq=hq, hkv=hkv, d=d,
                           rotary_dim=cfg.rotary_dim, rope_theta=cfg.rope_theta, eps=cfg.rms_eps, **mr)
    p.call("kv_write", [k2, v, slots, f"{L}.k_cache", f"{L}.v_cache"], name=N("kvw"),
           outs=[f"{L}.k_cache", f"{L}.v_cache"])
    if decode:
        (o,) = p.call("attn_decode", [q, f"{L}.k_cache", f"{L}.v_cache", tables, lengths],
                      name=N("attn"), page_size=lay.page_size)
    else:
        (o,) = p.call("attn_prefill", [q, f"{L}.k_cache", f"{L}.v_cache", tables, pos],
                      name=N("attn"), page_size=lay.page_size)
    (og,) = p.call("sigmoid_mul", [o, gate], name=N("ogate"))
    (y,) = p.call("linear", [og, f"{L}.wo"], name=N("o_proj"), label="o_proj")
    return y


def _moe(p: Program, cfg: Qwen36Config, lay: Layout, i: int, x: str, n: int, rank: int, tag: str = ""):
    L, r = f"l{i}", cfg.per_rank(lay.tp, lay.moe_layout)
    N = (lambda s: f"{L}.{tag}{s}") if tag else (lambda s: f"{L}.{s}")
    (idx, w) = p.call("moe_router", [x, f"{L}.router"], name=N("router"),
                      top_k=cfg.top_k, num_experts=cfg.experts)
    if lay.moe_layout == "ep":
        (routed, expert, token, rw) = p.call(
            "moe_dispatch", [x, idx, w], name=N("dispatch"), top_k=cfg.top_k,
            ep_world=lay.tp, ep_rank=rank, num_experts=cfg.experts)
        (ery,) = p.call("moe_experts_ep", [routed, expert, f"{L}.w_gu", f"{L}.w_d"],
                        name=N("experts"), e_local=r["e_local"], expert_inter=r["expert_inter"])
        (eout,) = p.call("moe_combine", [ery, token, rw], name=N("combine"), tokens=n)
    else:
        (eout,) = p.call("moe_experts_tp", [x, idx, w, f"{L}.w_gu", f"{L}.w_d"],
                         name=N("experts"), top_k=cfg.top_k, expert_inter=cfg.moe_intermediate,
                         tp=lay.tp, num_experts=cfg.experts)
    (gu,) = p.call("linear", [x, f"{L}.w_sgu"], name=N("shared_gu"), label="shared_gate_up")
    (u,) = p.call("silu_mul", [gu], name=N("shared_act"))
    (sd,) = p.call("linear", [u, f"{L}.w_sd"], name=N("shared_down"), label="shared_down")
    (sg,) = p.call("linear", [x, f"{L}.w_sgate"], name=N("shared_gate"), label="shared_gate")
    (sgm,) = p.call("sigmoid_mul", [sd, sg], name=N("shared_scale"))
    (moe,) = p.call("add", [eout, sgm], name=N("moe_sum"))
    return moe


def _layer(p: Program, cfg: Qwen36Config, lay: Layout, i: int, h: str, n: int, *, decode: bool,
           pos: str, slots: str, tables: str, lengths: str | None, rank: int = 0, tag: str = "") -> str:
    L = f"l{i}"
    N = (lambda s: f"{L}.{tag}{s}") if tag else (lambda s: f"{L}.{s}")
    (x,) = p.call("rmsnorm_1p", [h, f"{L}.ln1"], name=N("ln1"), eps=cfg.rms_eps)
    if cfg.layer_types[i] == LINEAR:
        y = _gdn(p, cfg, lay, i, x, n, None if not decode else n, tag=tag)
    else:
        y = _attention(p, cfg, lay, i, x, n, decode=decode, pos=pos, slots=slots,
                       tables=tables, lengths=lengths, tag=tag)
    if lay.tp > 1:
        (y,) = p.call("all_reduce", [y], name=N("ar_attn"), world=lay.tp)
    (h1,) = p.call("add", [h, y], name=N("res1"))
    (x2,) = p.call("rmsnorm_1p", [h1, f"{L}.ln2"], name=N("ln2"), eps=cfg.rms_eps)
    m = _moe(p, cfg, lay, i, x2, n, rank, tag=tag)
    if lay.tp > 1:
        (m,) = p.call("all_reduce", [m], name=N("ar_moe"), world=lay.tp)
    (h2,) = p.call("add", [h1, m], name=N("res2"))
    return h2


def _head(p: Program, cfg: Qwen36Config, lay: Layout, h: str, n: int, name: str = "logits",
          tag: str = ""):
    T = (lambda s: f"{s}_{tag}") if tag else (lambda s: s)
    (x,) = p.call("rmsnorm_1p", [h, "norm"], name=T("final_norm"), eps=cfg.rms_eps)
    if lay.tp > 1:
        (ls,) = p.call("linear", [x, "lm_head"], name=T("lm_head"), label="lm_head")
        p.call("all_gather", [ls], name=T("lm_gather"), world=lay.tp, outs=[name], out_kinds=["output"])
    else:
        p.call("linear", [x, "lm_head"], name=T("lm_head"), label="lm_head", outs=[name],
               out_kinds=["output"])
    p.call("argmax", [name], name=T("sample"), outs=[f"next_tokens_{tag}" if tag else "next_tokens"], out_kinds=["output"])


def build_decode(cfg: Qwen36Config, lay: Layout, batch: int, rank: int = 0) -> Program:
    p = Program(f"qwen36.decode.B{batch}", "decode", {"batch": batch, "tp": lay.tp,
                                                      "moe_layout": lay.moe_layout})
    _declare(p, cfg, lay, batches=(batch,))
    p.input("tokens", (batch,), "int32")
    p.input("positions", (batch,), "int32")
    p.input("slots", (batch,), "int32")
    p.input("block_tables", (batch, lay.max_pages_per_seq), "int32")
    p.input("seq_lens", (batch,), "int32")
    (h,) = p.call("embed", ["tokens", "embed"], name="embed", act_dtype=lay.dtype)
    for i in range(cfg.layers):
        h = _layer(p, cfg, lay, i, h, batch, decode=True, pos="positions", slots="slots",
                   tables="block_tables", lengths="seq_lens", rank=rank)
    _head(p, cfg, lay, h, batch)
    return p


def build_prefill(cfg: Qwen36Config, lay: Layout, chunk: int, rank: int = 0) -> Program:
    p = Program(f"qwen36.prefill.C{chunk}", "prefill", {"chunk": chunk, "tp": lay.tp,
                                                        "moe_layout": lay.moe_layout})
    _declare(p, cfg, lay, batches=(0,))
    p.input("tokens", (chunk,), "int32")
    p.input("positions", (chunk,), "int32")
    p.input("slots", (chunk,), "int32")
    p.input("block_table", (lay.max_pages_per_seq,), "int32")
    (h,) = p.call("embed", ["tokens", "embed"], name="embed", act_dtype=lay.dtype)
    for i in range(cfg.layers):
        h = _layer(p, cfg, lay, i, h, chunk, decode=False, pos="positions", slots="slots",
                   tables="block_table", lengths=None, rank=rank)
    (last,) = p.call("take_last", [h], name="take_last")
    _head(p, cfg, lay, last, 1)
    return p


def build_mixed(cfg: Qwen36Config, lay: Layout, batch: int, chunk: int, rank: int = 0) -> Program:
    """B decode rows and one prefill chunk in one program (not yet fused: two paths)."""
    p = Program(f"qwen36.mixed.B{batch}C{chunk}", "mixed", {"batch": batch, "chunk": chunk,
                                                           "tp": lay.tp, "moe_layout": lay.moe_layout})
    _declare(p, cfg, lay, batches=(batch, 0))
    p.input("tokens_dec", (batch,), "int32")
    p.input("positions_dec", (batch,), "int32")
    p.input("slots_dec", (batch,), "int32")
    p.input("block_tables_dec", (batch, lay.max_pages_per_seq), "int32")
    p.input("seq_lens_dec", (batch,), "int32")
    p.input("tokens_chunk", (chunk,), "int32")
    p.input("positions_chunk", (chunk,), "int32")
    p.input("slots_chunk", (chunk,), "int32")
    p.input("block_table_chunk", (lay.max_pages_per_seq,), "int32")
    p.input("chunk_len", (1,), "int32")
    (hd,) = p.call("embed", ["tokens_dec", "embed"], name="embed_dec", act_dtype=lay.dtype)
    (hc,) = p.call("embed", ["tokens_chunk", "embed"], name="embed_chunk", act_dtype=lay.dtype)
    for i in range(cfg.layers):
        hd = _layer(p, cfg, lay, i, hd, batch, decode=True, pos="positions_dec", slots="slots_dec",
                    tables="block_tables_dec", lengths="seq_lens_dec", rank=rank)
        hc = _layer(p, cfg, lay, i, hc, chunk, decode=False, pos="positions_chunk",
                    slots="slots_chunk", tables="block_table_chunk", lengths=None, rank=rank, tag="c")
    _head(p, cfg, lay, hd, batch, name="logits_dec")
    (last,) = p.call("take_last", [hc], name="take_last_chunk")
    _head(p, cfg, lay, last, 1, name="logits_chunk", tag="c")
    return p
