"""Qwen4-35B-A3B text-model serving programs (transformers ``models/qwen4_moe``).

One rank of a TP program, in the graph IR. The mixers and MoE blocks are Qwen3.6's
(``engines.qwen3_6_35b_a3b.model``: 30 Gated DeltaNet + 10 gated full-attention layers, 256 experts
top-8 + a shared expert); the DeltaNet output gate is sigmoid. What is new:

* the residual is ``hc_count`` = 4 streams (``hyper`` [n, 4 * 2048], replicated on every rank). A
  hyper-connection mixer gives each sublayer its input and an inject adds the output back
  (``engines.qwen4_35b_a3b.ref_kernels``); a final mixer without inject feeds the LM head. No other norms.
* PLE on layer index 1 (one-indexed layer 2): the host gathers each token's 16 hashed n-gram rows
  (step input ``ple_rows`` [rows, 2048], rows in ``tokens`` order, zeros on pad rows) and the layer
  gates them per stream and runs a dilated causal conv with a 9-token state per sequence.
* full attention is dense: for context <= 2048 the QSA indexer selects every key block.

Per-rank TP layout of the hyper-connection and PLE weights (``hc_shard``, TACTICS): rank r owns the
hidden slice [r*Dr, (r+1)*Dr) of every stream, Dr = 2048 / tp. Each mixer costs one all-reduce of
R + 4 partial sums per token and one all-gather of the mixed input; PLE one all-reduce of 9 values per
token and one all-gather of its output. ``hc_shard=False`` replicates them (no collectives).

Mixed programs take one packed ``ple_rows`` [chunk + B, 2048] (chunk rows first, as the engine packs
``tokens``).

Image prompts (``enc_rows`` > 0, campaign qwen4-35b-a3b-vision): the programs also read the encoder cache
``enc_cache`` [enc_rows, D] (the vision encoder's merged rows, written before the prompt's prefill) and
take ``image_slots`` [n] (the cache row of each image placeholder position, ``enc_rows`` elsewhere) and
``rope_positions`` [3, n] (M-RoPE T/H/W positions, ``engines.qwen4_35b_a3b.mrope``). ``embed_splice``
replaces the embedding of every image position with its cache row before ``hc_expand``, and attention
rotates by ``rope_positions``. ``positions`` keeps the KV positions. PLE hashes the placeholder token
ids, as transformers does (``ple_input_ids = input_ids``).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from engines.qwen3_6_35b_a3b.model import (
    LINEAR,
    Qwen36Config,
    _attention,
    _gdn,
    _moe,
    declare_layer,
)
from usmith.graph.ir import Program
from usmith.models.qwen3 import Layout

from . import ref_kernels as _ref4  # noqa: F401  (registers the Qwen4 kernels)


@dataclass(frozen=True)
class Qwen4Config(Qwen36Config):
    hc_count: int = 4
    hc_lowrank: int = 256
    ple_layers: tuple[int, ...] = (1,)  # zero-indexed (HF ple_layer_ids is one-indexed: [2])
    ple_dim: int = 2048                 # 16 n-gram heads x 128
    ple_conv_k: int = 4
    ple_dilation: int = 3               # = ngram_size
    output_gate: str = "sigmoid"
    hc_shard: bool = True
    mrope_section: tuple[int, ...] = (11, 11, 10)  # interleaved T/H/W rotary frequencies (image prompts)

    @property
    def ple_state(self) -> int:
        return (self.ple_conv_k - 1) * self.ple_dilation

    @classmethod
    def from_hf(cls, cfg, **over) -> Qwen4Config:
        if isinstance(cfg, (str, Path)):
            p = Path(cfg)
            data = json.loads((p / "config.json" if p.is_dir() else p).read_text())
        elif hasattr(cfg, "to_dict"):
            data = cfg.to_dict()
        else:
            data = dict(cfg)
        data = data.get("text_config", data)
        base = Qwen36Config.from_hf(data)
        types = tuple(LINEAR if t == LINEAR else "full_attention" for t in base.layer_types)
        kw = {k: getattr(base, k) for k in Qwen36Config.__dataclass_fields__}
        kw.update(
            layer_types=types,
            hc_count=data.get("hc_count", 4), hc_lowrank=data.get("hc_lowrank", 256),
            ple_layers=tuple(i - 1 for i in data.get("ple_layer_ids") or ()),
            ple_dim=data.get("ple_embed_dim") or data["hidden_size"],
            ple_conv_k=data.get("ple_conv_kernel_size", 4), ple_dilation=data.get("ngram_size", 3),
            output_gate=data.get("output_gate_type") or data.get("hidden_act", "silu"),
            mrope_section=tuple((data.get("rope_parameters") or {}).get("mrope_section") or (11, 11, 10)),
        )
        kw.update(over)
        return cls(**kw)

    def hc_rank(self, tp: int) -> dict:
        dr = self.hidden // tp if self.hc_shard else self.hidden
        if self.hidden % tp:
            raise ValueError(f"tp={tp} does not divide hidden={self.hidden}")
        return {"dr": dr, "S": self.hc_count, "R": self.hc_lowrank}


QWEN4_35B_A3B = Qwen4Config()


def _declare(p: Program, cfg: Qwen4Config, lay: Layout, batches: tuple[int, ...]):
    r = cfg.per_rank(lay.tp, lay.moe_layout)
    h = cfg.hc_rank(lay.tp)
    D, dt, S, dr, R = cfg.hidden, lay.dtype, h["S"], h["dr"], h["R"]
    p.weight("embed", (cfg.vocab, D), dt)
    p.weight("lm_head", (D, r["vocab"]), dt)

    def hc(prefix, inject=True):
        p.weight(f"{prefix}.norm", (S * dr,), dt)
        p.weight(f"{prefix}.w_dn", (S * dr, R + (S if inject else 0)), dt)
        p.weight(f"{prefix}.w_up", (R, S * dr), dt)

    hc("hcf", inject=False)
    for i in range(cfg.layers):
        L = f"l{i}"
        hc(f"{L}.hca")
        hc(f"{L}.hcm")
        if i in cfg.ple_layers:
            p.weight(f"{L}.ple_wk", (cfg.ple_dim, S * dr), dt)
            p.weight(f"{L}.ple_wv", (cfg.ple_dim, dr), dt)
            for nm in ("ple_nk", "ple_nq", "ple_nc"):
                p.weight(f"{L}.{nm}", (S * dr,), dt)
            p.weight(f"{L}.ple_conv_w", (S * dr, cfg.ple_conv_k), dt)
            for b in batches:
                lead = () if b == 0 else (b,)
                p.state(f"{L}.bs{b}.ple_state", (*lead, S * dr, cfg.ple_state), "fp32")
        declare_layer(p, cfg, lay, i, batches)
    return r


def _hc(p: Program, cfg: Qwen4Config, lay: Layout, prefix: str, hyper: str, rank: int, name, inject=True):
    """Hyper-connection mixer: -> (sublayer input [n, D], inject weights [n, S] or None)."""
    h = cfg.hc_rank(lay.tp)
    attrs: dict[str, Any] = {"streams": h["S"], "d_off": rank * h["dr"] if cfg.hc_shard else 0, "dr": h["dr"],
             "eps": cfg.rms_eps}
    (low,) = p.call("hc_pre", [hyper, f"{prefix}.norm", f"{prefix}.w_dn"], name=name("pre"), **attrs)
    if lay.tp > 1 and cfg.hc_shard:
        (low,) = p.call("all_reduce", [low], name=name("ar"), world=lay.tp)
    res = p.call("hc_mix", [low, hyper, f"{prefix}.norm", f"{prefix}.w_up"], name=name("mix"),
                 rank_dim=h["R"], inject=inject, **attrs)
    x = res[0]
    if lay.tp > 1 and cfg.hc_shard:
        (x,) = p.call("all_gather", [x], name=name("ag"), world=lay.tp)
    return x, (res[1] if inject else None)


def _ple(p: Program, cfg: Qwen4Config, lay: Layout, i: int, hyper: str, rows: str, batch: int | None,
         rank: int, name) -> str:
    L, h = f"l{i}", cfg.hc_rank(lay.tp)
    attrs: dict[str, Any] = {"streams": h["S"], "d_off": rank * h["dr"] if cfg.hc_shard else 0, "dr": h["dr"],
             "eps": cfg.rms_eps}
    part, v = p.call("ple_pre", [hyper, rows, f"{L}.ple_wk", f"{L}.ple_wv", f"{L}.ple_nk", f"{L}.ple_nq"],
                     name=name("ple_pre"), **attrs)
    if lay.tp > 1 and cfg.hc_shard:
        (part,) = p.call("all_reduce", [part], name=name("ple_ar"), world=lay.tp)
    state = f"{L}.bs{batch or 0}.ple_state"
    kern = "ple_post" if batch is None else "ple_post_dec"
    (out, _) = p.call(kern, [part, v, f"{L}.ple_nc", f"{L}.ple_conv_w", state], name=name("ple_post"),
                      outs=[name("ple_out"), state], hidden=cfg.hidden, dilation=cfg.ple_dilation, **attrs)
    tp = 1
    if lay.tp > 1 and cfg.hc_shard:
        (out,) = p.call("all_gather", [out], name=name("ple_ag"), world=lay.tp)
        tp = lay.tp
    (hyper,) = p.call("ple_add", [hyper, out], name=name("ple_add"), tp=tp, streams=h["S"])
    return hyper


def _layer(p: Program, cfg: Qwen4Config, lay: Layout, i: int, hyper: str, n: int, *, decode: bool,
           pos: str, slots: str, tables: str, lengths: str | None, rows: str, rank: int = 0,
           tag: str = "", rope_pos: str | None = None) -> str:
    L = f"l{i}"

    def N(s):
        return f"{L}.{tag}{s}"

    if i in cfg.ple_layers:
        hyper = _ple(p, cfg, lay, i, hyper, rows, n if decode else None, rank, N)
    x, inj = _hc(p, cfg, lay, f"{L}.hca", hyper, rank, lambda s: N(f"hca_{s}"))
    if cfg.layer_types[i] == LINEAR:
        y = _gdn(p, cfg, lay, i, x, n, n if decode else None, tag=tag, gate=cfg.output_gate)
    else:
        y = _attention(p, cfg, lay, i, x, n, decode=decode, pos=pos, slots=slots, tables=tables,
                       lengths=lengths, tag=tag, rope_pos=rope_pos, mrope_section=cfg.mrope_section)
    if lay.tp > 1:
        (y,) = p.call("all_reduce", [y], name=N("ar_attn"), world=lay.tp)
    (hyper,) = p.call("hc_inject", [hyper, y, inj], name=N("inj_attn"))
    x2, inj2 = _hc(p, cfg, lay, f"{L}.hcm", hyper, rank, lambda s: N(f"hcm_{s}"))
    m = _moe(p, cfg, lay, i, x2, n, rank, tag=tag)
    if lay.tp > 1:
        (m,) = p.call("all_reduce", [m], name=N("ar_moe"), world=lay.tp)
    (hyper,) = p.call("hc_inject", [hyper, m, inj2], name=N("inj_moe"))
    return hyper


def _head(p: Program, cfg: Qwen4Config, lay: Layout, hyper: str, rank: int, name: str = "logits",
          tag: str = ""):
    T = (lambda s: f"{s}_{tag}") if tag else (lambda s: s)
    x, _ = _hc(p, cfg, lay, "hcf", hyper, rank, lambda s: T(f"hcf_{s}"), inject=False)
    if lay.tp > 1:
        (ls,) = p.call("linear", [x, "lm_head"], name=T("lm_head"), label="lm_head")
        p.call("all_gather", [ls], name=T("lm_gather"), world=lay.tp, outs=[name], out_kinds=["output"])
    else:
        p.call("linear", [x, "lm_head"], name=T("lm_head"), label="lm_head", outs=[name], out_kinds=["output"])
    p.call("argmax", [name], name=T("sample"), outs=[f"next_tokens_{tag}" if tag else "next_tokens"],
           out_kinds=["output"])


def _embed(p: Program, cfg: Qwen4Config, lay: Layout, tokens: str, name: str, image_slots: str | None = None) -> str:
    if image_slots:
        (h,) = p.call("embed_splice", [tokens, "embed", image_slots, "enc_cache"], name=name, act_dtype=lay.dtype)
    else:
        (h,) = p.call("embed", [tokens, "embed"], name=name, act_dtype=lay.dtype)
    (hyper,) = p.call("hc_expand", [h], name=f"{name}_hc", streams=cfg.hc_count)
    return hyper


def _vision_inputs(p: Program, cfg: Qwen4Config, enc_rows: int, *rows: tuple[str, int, bool]):
    """``enc_cache`` and, per (suffix, rows, has images), ``rope_positions<sfx>`` [3, rows] and
    ``image_slots<sfx>`` [rows]."""
    if enc_rows:
        p.state("enc_cache", (enc_rows, cfg.hidden), "bf16")
    for sfx, n, img in rows:
        if enc_rows:
            p.input(f"rope_positions{sfx}", (3, n), "int32")
            if img:
                p.input(f"image_slots{sfx}", (n,), "int32")
    return (lambda s: f"rope_positions{s}" if enc_rows else None), (lambda s: f"image_slots{s}" if enc_rows else None)


def build_decode(cfg: Qwen4Config, lay: Layout, batch: int, rank: int = 0, enc_rows: int = 0) -> Program:
    p = Program(f"qwen4.decode.B{batch}", "decode", {"batch": batch, "tp": lay.tp, "moe_layout": lay.moe_layout})
    _declare(p, cfg, lay, batches=(batch,))
    rp, _ = _vision_inputs(p, cfg, enc_rows, ("", batch, False))
    p.input("tokens", (batch,), "int32")
    p.input("ple_rows", (batch, cfg.ple_dim), lay.dtype)
    p.input("positions", (batch,), "int32")
    p.input("slots", (batch,), "int32")
    p.input("block_tables", (batch, lay.max_pages_per_seq), "int32")
    p.input("seq_lens", (batch,), "int32")
    h = _embed(p, cfg, lay, "tokens", "embed")
    for i in range(cfg.layers):
        h = _layer(p, cfg, lay, i, h, batch, decode=True, pos="positions", slots="slots",
                   tables="block_tables", lengths="seq_lens", rows="ple_rows", rank=rank, rope_pos=rp(""))
    _head(p, cfg, lay, h, rank)
    return p


def build_prefill(cfg: Qwen4Config, lay: Layout, chunk: int, rank: int = 0, enc_rows: int = 0) -> Program:
    p = Program(f"qwen4.prefill.C{chunk}", "prefill", {"chunk": chunk, "tp": lay.tp, "moe_layout": lay.moe_layout})
    _declare(p, cfg, lay, batches=(0,))
    rp, isl = _vision_inputs(p, cfg, enc_rows, ("", chunk, True))
    p.input("tokens", (chunk,), "int32")
    p.input("ple_rows", (chunk, cfg.ple_dim), lay.dtype)
    p.input("positions", (chunk,), "int32")
    p.input("slots", (chunk,), "int32")
    p.input("block_table", (lay.max_pages_per_seq,), "int32")
    h = _embed(p, cfg, lay, "tokens", "embed", isl(""))
    for i in range(cfg.layers):
        h = _layer(p, cfg, lay, i, h, chunk, decode=False, pos="positions", slots="slots",
                   tables="block_table", lengths=None, rows="ple_rows", rank=rank, rope_pos=rp(""))
    (last,) = p.call("take_last", [h], name="take_last")
    _head(p, cfg, lay, last, rank)
    return p


def build_mixed(cfg: Qwen4Config, lay: Layout, batch: int, chunk: int, rank: int = 0, enc_rows: int = 0) -> Program:
    """B decode rows and one prefill chunk in one program (two paths, as Qwen3.6's)."""
    p = Program(f"qwen4.mixed.B{batch}C{chunk}", "mixed", {"batch": batch, "chunk": chunk, "tp": lay.tp,
                                                          "moe_layout": lay.moe_layout})
    _declare(p, cfg, lay, batches=(batch, 0))
    rp, isl = _vision_inputs(p, cfg, enc_rows, ("_dec", batch, False), ("_chunk", chunk, True))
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
    p.input("ple_rows", (chunk + batch, cfg.ple_dim), lay.dtype)
    (rows_c,) = p.call("take_rows", ["ple_rows"], name="ple_rows_chunk", start=0, count=chunk)
    (rows_d,) = p.call("take_rows", ["ple_rows"], name="ple_rows_dec", start=chunk, count=batch)
    hd = _embed(p, cfg, lay, "tokens_dec", "embed_dec")
    hc = _embed(p, cfg, lay, "tokens_chunk", "embed_chunk", isl("_chunk"))
    for i in range(cfg.layers):
        hd = _layer(p, cfg, lay, i, hd, batch, decode=True, pos="positions_dec", slots="slots_dec",
                    tables="block_tables_dec", lengths="seq_lens_dec", rows=rows_d, rank=rank,
                    rope_pos=rp("_dec"))
        hc = _layer(p, cfg, lay, i, hc, chunk, decode=False, pos="positions_chunk", slots="slots_chunk",
                    tables="block_table_chunk", lengths=None, rows=rows_c, rank=rank, tag="c",
                    rope_pos=rp("_chunk"))
    _head(p, cfg, lay, hd, rank, name="logits_dec")
    (last,) = p.call("take_last", [hc], name="take_last_chunk")
    _head(p, cfg, lay, last, rank, name="logits_chunk", tag="c")
    return p
