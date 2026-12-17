"""Build the DeepSeek-V4.1 golden at small size with random weights, and map its weights into the
tensors of a usmith program.

``build_golden(cfg, seed)`` returns the vendored ``Transformer`` (dtype bf16, expert_dtype None, as
``DSV41Config.to_args``) with every parameter filled from one seeded generator. The weights are
bf16 values wherever the checkpoint stores bf16 (also where the golden holds them in fp32: the
head and the ratio > 1 compressor); the hc projections, the attention sinks and the router bias
are fp32 as in the checkpoint. ``precision="fp32"`` returns the same weights with every activation
in fp32 (``model.float()``), which separates structural differences from bf16 rounding.

The engram hash needs the tokenizer's compressed token map; the golden here uses
``token_id % engram_compressed_vocab_size`` instead (the hash code itself runs unchanged), and the
table sizes follow from the prime layout of ``EngramLayout`` exactly as in the real config.
"""
from __future__ import annotations

import copy
from contextlib import contextmanager
from typing import Any

import numpy as np
import torch

from ..config import DSV41Config
from . import engram as _engram
from . import model as G

F32 = np.float32

# fp32 in the checkpoint: kept fp32 (every other weight is drawn as bf16 values)
_FP32_PARAMS = ("hc_attn_fn", "hc_ffn_fn", "hc_attn_base", "hc_ffn_base", "hc_attn_scale", "hc_ffn_scale",
                "attn_sink", "gate.bias")


def _fake_token_map(n_vocab: int, n_compressed: int):
    def build(tokenizer):
        return [t % n_compressed for t in range(n_vocab)], n_compressed
    return build


def golden_args(cfg: DSV41Config, max_seq_len: int, max_batch_size: int = 1, engram_vocab_size: int = 50,
                compressed_vocab: int | None = None):
    """ModelArgs for ``cfg`` and the cfg with ``engram_rows`` set to the golden's table sizes."""
    extra: dict[str, Any] = {"max_batch_size": max_batch_size, "max_seq_len": max_seq_len, "temperature": 0.0, "vision_n_layers": 0,
             "engram_vocab_size": engram_vocab_size,
             "engram_compressed_vocab_size": compressed_vocab or max(3, cfg.vocab // 2), "engram_pad_id": 2}
    args = G.ModelArgs(**{**cfg.to_args(), **extra})
    lay = _engram.EngramLayout.from_args(args)
    if lay is not None:
        rows = tuple(int(sum(p for per in layer for p in per)) for layer in lay.primes)
        args.engram_num_embeddings = rows
        cfg = cfg.small(engram_rows=rows)
    return args, cfg


@contextmanager
def _default_dtype(dt):
    prev = torch.get_default_dtype()
    torch.set_default_dtype(dt)
    try:
        yield
    finally:
        torch.set_default_dtype(prev)


def _fill(model: torch.nn.Module, seed: int, hc_std: float):
    g = torch.Generator().manual_seed(seed)

    def randn(*shape):
        return torch.randn(*shape, generator=g, dtype=torch.float32)

    for name, p in model.named_parameters():
        shp = tuple(p.shape)
        leaf = name.rsplit(".", 1)[-1]
        if name.endswith("engram.embed.weight"):  # fp8 table values
            v = randn(*shp)
        elif name.endswith("engram.embed.scale"):  # e8m0 block scales 2^-2 .. 2^0
            v = torch.exp2(torch.randint(-2, 1, shp, generator=g).float())
        elif leaf in ("q_weight", "k_weight") or name.endswith("norm.weight"):
            v = 1.0 + 0.1 * randn(*shp)
        elif leaf in ("hc_attn_fn", "hc_ffn_fn"):
            v = hc_std * randn(*shp)
        elif leaf in ("hc_attn_scale", "hc_ffn_scale"):
            v = 0.5 + torch.rand(*shp, generator=g)
        elif leaf in ("hc_attn_base", "hc_ffn_base"):
            v = 0.5 * randn(*shp)
        elif leaf == "attn_sink":
            v = randn(*shp)
        elif name.endswith("gate.bias"):
            v = 0.1 * randn(*shp)
        elif name == "embed.weight":
            v = randn(*shp)
        elif p.ndim == 2:  # every linear [out, in] (gate and head included)
            v = randn(*shp) * shp[1] ** -0.5
        else:
            raise ValueError(f"no init rule for {name} {shp}")
        if not any(name.endswith(k) for k in _FP32_PARAMS) and p.dtype != torch.float8_e8m0fnu:
            v = v.to(torch.bfloat16).float()
        with torch.no_grad():
            p.copy_(v.to(p.dtype))


def build_golden(cfg: DSV41Config, seed: int = 0, max_seq_len: int = 64, max_batch_size: int = 1,
                 precision: str = "bf16", hc_std: float = 0.05, **kw):
    """(model, args, cfg): the golden Transformer with random weights; cfg carries the engram table sizes."""
    args, cfg = golden_args(cfg, max_seq_len, max_batch_size, **kw)
    _engram.build_compressed_token_map = _fake_token_map(args.vocab_size, args.engram_compressed_vocab_size)
    with _default_dtype(torch.bfloat16):
        model = G.Transformer(args)
    _fill(model, seed, hc_std)
    model.precision = "bf16"
    if precision == "fp32":
        model = to_fp32(model)
    model.eval()
    return model, args, cfg


def to_fp32(model):
    """The same weights with fp32 activations. The engram lookup's hard-coded bf16 cast is lossless
    (fp8 values times a power of 2), so its output is simply widened again for the fp32 wkv."""
    m = copy.deepcopy(model).float()
    for layer in m.layers:
        if layer.engram is not None:
            emb = layer.engram.embed
            emb.forward = _widened(emb.forward)
    m.precision = "fp32"
    return m


def _widened(f):
    def forward(idx):
        return f(idx).float()
    return forward


def _dt(model):
    return torch.float32 if getattr(model, "precision", "bf16") == "fp32" else torch.bfloat16


class GoldenSeq:
    """One sequence through its own copy of the golden (batch 1): prefill from 0, then one token per step."""

    def __init__(self, model):
        self.m = copy.deepcopy(model)
        self.pos = 0

    def prefill(self, tokens) -> np.ndarray:
        t = torch.as_tensor(np.asarray(tokens, np.int64))[None]
        with _default_dtype(_dt(self.m)):
            _, logits, _ = self.m(t, 0)
        self.pos = t.shape[1]
        return logits[0].float().numpy()

    def decode(self, token) -> np.ndarray:
        t = torch.tensor([[int(token)]], dtype=torch.long)
        with _default_dtype(_dt(self.m)):
            _, logits, _ = self.m(t, self.pos)
        self.pos += 1
        return logits[0].float().numpy()


def engram_ids(model, tokens) -> np.ndarray | None:
    """The golden's hash ids for a whole token sequence from position 0: [T, n_engram_layers, n_hash_cols]."""
    if model.engram_hash is None:
        return None
    h = copy.deepcopy(model.engram_hash)
    with torch.inference_mode():
        ids = h(torch.as_tensor(np.asarray(tokens, np.int64))[None], 0)[0]
    return ids.numpy().astype(np.int32)


# ------------------------------------------------------------------ golden weights -> usmith tensors
def _np(t) -> np.ndarray:
    return t.detach().float().numpy().astype(F32)


def _t(t) -> np.ndarray:
    return np.ascontiguousarray(_np(t).T)


def _round_bf16(a: np.ndarray) -> np.ndarray:
    return torch.from_numpy(np.ascontiguousarray(a, F32)).to(torch.bfloat16).float().numpy()


def _layer_weight(model, cfg: DSV41Config, i: int, field: str) -> np.ndarray:
    b = model.layers[i]
    at = b.attn
    direct = {"attn_norm": b.attn_norm.weight, "ffn_norm": b.ffn_norm.weight, "q_norm": at.q_norm.weight,
              "kv_norm": at.kv_norm.weight, "attn_sink": at.attn_sink}
    for s in ("attn", "ffn"):
        for k in ("fn", "scale", "base"):
            direct[f"hc_{s}_{k}"] = getattr(b, f"hc_{s}_{k}")
    if field in direct:
        return _np(direct[field])
    lin = {"wq_a": at.wq_a, "wq_b": at.wq_b, "wkv": at.wkv, "wo_b": at.wo_b}
    if at.compressor is not None:
        lin["c_wkv"] = at.compressor.wkv
        if at.compressor.compress_ratio > 1:
            lin["c_wgate"] = at.compressor.wgate
    if at.indexer is not None:
        lin["i_wq"] = at.indexer.wq_b
        lin["i_wproj"] = at.indexer.weights_proj
        if at.indexer.owns_k:
            lin["i_wk"] = at.indexer.wk
    if field in lin:
        return _t(lin[field].weight)
    if field == "c_norm":
        return _np(at.compressor.norm.weight)
    if field == "i_knorm":
        return _np(at.indexer.k_norm.weight)
    if field == "wo_a":  # [G * R, Din] -> [G, Din, R]
        w = _np(at.wo_a.weight).reshape(at.n_local_groups, at.o_lora_rank, -1)
        return np.ascontiguousarray(w.transpose(0, 2, 1))
    f = b.ffn
    if field == "gate":
        return _t(f.gate.weight)
    if field == "gate_bias":
        return _np(f.gate.bias)
    if field == "w13":
        return np.stack([np.concatenate([_t(e.w1.weight), _t(e.w3.weight)], -1) for e in f.experts])
    if field == "w2":
        return np.stack([_t(e.w2.weight) for e in f.experts])
    if field == "s_w13":
        e = f.shared_experts
        return np.concatenate([_t(e.w1.weight), _t(e.w3.weight)], -1)
    if field == "s_w2":
        return _t(f.shared_experts.w2.weight)
    en = b.engram
    if field == "e_table":
        emb = en.embed
        v = emb.weight.float().unflatten(-1, (-1, emb.block_size)) * emb.scale.float().unsqueeze(-1)
        return _np(v.flatten(-2))
    if field == "e_wkv":
        return _t(en.wkv.weight)
    if field == "e_qk":
        return _np(en.q_weight.float() * en.k_weight.float())
    raise KeyError(f"no golden source for l{i}.{field}")


def program_weights(model, cfg: DSV41Config, prog) -> dict:
    """Every weight tensor of ``prog`` (one world=1 usmith program) from the golden's parameters.
    Weights declared bf16 are rounded to bf16 (a no-op except for ``hc_dtype=bf16``); the CPU
    executor holds the fp8 / fp4 declared ones at the golden's bf16 values."""
    out = {}
    for name, t in prog.tensors.items():
        if t.kind != "weight":
            continue
        if name == "embed":
            v = _np(model.embed.weight)
        elif name == "head":
            v = _t(model.head.weight)
        elif name == "norm":
            v = _np(model.norm.weight)
        elif name.endswith(".qs"):  # fp8dr per-column scale: from the base weight's requant
            continue
        else:
            li, field = name.split(".", 1)
            v = _layer_weight(model, cfg, int(li[1:]), field)
            if f"{name}.qs" in prog.tensors:  # lin_dtype=fp8dr: trn2 e4m3 values, pow2 scale per column
                from engines.deepseek_v4_1_flash.export import requant_rows
                q, sc = requant_rows(np.asarray(v, np.float32).T)
                v = q.astype(np.float32).T
                out[f"{name}.qs"] = sc.astype(np.float32)
        if tuple(v.shape) != tuple(t.shape):
            raise ValueError(f"{name}: golden {v.shape} vs program {t.shape}")
        out[name] = _round_bf16(v) if t.dtype == "bf16" else v
    return out
