"""Qwen3 (dense) serving-step programs, written in the graph IR.

``build_decode`` / ``build_prefill`` emit ONE rank's program for one bucket.
They are the v0 engine: unfused reference kernels, one node per op. Campaigns
start here, prove correctness on CPU, port each kernel to NKI, then rewrite the
program (fuse, overlap, re-layout) under the agentic loop.

Tensor-parallel layout per rank (tp ranks): q/k/v heads and the MLP width are
split; o_proj and down_proj are row-parallel followed by an all_reduce; the LM
head is vocab-parallel followed by an all_gather.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..graph.ir import Program
from ..kernels import reference  # noqa: F401  (registers kernels)


@dataclass(frozen=True)
class Qwen3Config:
    hidden: int
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    intermediate: int
    vocab: int
    rms_eps: float = 1e-6
    rope_theta: float = 1e6
    tie_embeddings: bool = False

    @classmethod
    def from_hf(cls, cfg) -> Qwen3Config:
        if isinstance(cfg, (str, Path)):
            p = Path(cfg)
            cfg = json.loads((p / "config.json" if p.is_dir() else p).read_text())
        elif not isinstance(cfg, dict):
            cfg = cfg.to_dict()
        rope = cfg.get("rope_parameters") or cfg.get("rope_scaling") or {}
        if rope.get("rope_type", "default") not in ("default", None):
            raise NotImplementedError(f"rope scaling {rope} not implemented in the reference kernels")
        theta = cfg.get("rope_theta") or rope.get("rope_theta")
        if theta is None:
            raise KeyError("config has no rope_theta")
        return cls(
            hidden=cfg["hidden_size"],
            layers=cfg["num_hidden_layers"],
            heads=cfg["num_attention_heads"],
            kv_heads=cfg["num_key_value_heads"],
            head_dim=cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"],
            intermediate=cfg["intermediate_size"],
            vocab=cfg["vocab_size"],
            rms_eps=cfg.get("rms_norm_eps", 1e-6),
            rope_theta=float(theta),
            tie_embeddings=cfg.get("tie_word_embeddings", False),
        )

    def param_count(self) -> int:
        D, d = self.hidden, self.head_dim
        attn = D * (self.heads + 2 * self.kv_heads) * d + self.heads * d * D + 2 * d
        mlp = 3 * D * self.intermediate
        per_layer = attn + mlp + 2 * D
        emb = self.vocab * D * (1 if self.tie_embeddings else 2)
        return self.layers * per_layer + emb + D


# Qwen/Qwen3-8B config.json (values as published on the Hub)
QWEN3_8B = Qwen3Config(hidden=4096, layers=36, heads=32, kv_heads=8, head_dim=128,
                       intermediate=12288, vocab=151936, rms_eps=1e-6, rope_theta=1e6,
                       tie_embeddings=False)


@dataclass(frozen=True)
class Layout:
    """KV cache + parallel layout shared by every program of an engine."""

    tp: int = 1
    page_size: int = 32
    num_pages: int = 256
    max_pages_per_seq: int = 64
    dtype: str = "bf16"
    kv_dtype: str = "bf16"
    moe_layout: str = "tp"  # MoE models: "tp" (every expert split) or "ep" (whole experts per rank)
    weight_dtype: str | None = None  # HBM weight format (schemas.WeightFormat); None means ``dtype``

    @property
    def num_slots(self) -> int:
        return self.page_size * self.num_pages


def _shard(cfg: Qwen3Config, lay: Layout):
    tp = lay.tp
    for what, v in (("heads", cfg.heads), ("kv_heads", cfg.kv_heads), ("intermediate", cfg.intermediate),
                    ("vocab", cfg.vocab)):
        if v % tp:
            raise ValueError(f"tp={tp} does not divide {what}={v}")
    return cfg.heads // tp, cfg.kv_heads // tp, cfg.intermediate // tp, cfg.vocab // tp


def _declare_weights_and_cache(p: Program, cfg: Qwen3Config, lay: Layout):
    hq, hkv, f, v = _shard(cfg, lay)
    D, d, dt = cfg.hidden, cfg.head_dim, lay.dtype
    p.weight("embed", (cfg.vocab, D), dt)
    for i in range(cfg.layers):
        p.weight(f"l{i}.ln1", (D,), dt)
        p.weight(f"l{i}.wqkv", (D, (hq + 2 * hkv) * d), dt)
        p.weight(f"l{i}.q_norm", (d,), dt)
        p.weight(f"l{i}.k_norm", (d,), dt)
        p.weight(f"l{i}.wo", (hq * d, D), dt)
        p.weight(f"l{i}.ln2", (D,), dt)
        p.weight(f"l{i}.w_gate_up", (D, 2 * f), dt)
        p.weight(f"l{i}.w_down", (f, D), dt)
        p.state(f"l{i}.k_cache", (lay.num_slots, hkv, d), lay.kv_dtype)
        p.state(f"l{i}.v_cache", (lay.num_slots, hkv, d), lay.kv_dtype)
    p.weight("norm", (D,), dt)
    p.weight("lm_head", (D, v), dt)
    return hq, hkv, f, v


def _layers(p: Program, cfg: Qwen3Config, lay: Layout, h: str, pos: str, slots: str, attn) -> str:
    hq, hkv, _, _ = _shard(cfg, lay)
    eps, d = cfg.rms_eps, cfg.head_dim
    for i in range(cfg.layers):
        L = f"l{i}"
        (x,) = p.call("rmsnorm", [h, f"{L}.ln1"], name=f"{L}.ln1", eps=eps)
        (qkv,) = p.call("linear", [x, f"{L}.wqkv"], name=f"{L}.qkv", label="qkv")
        q, k, v = p.call("qk_norm_rope", [qkv, f"{L}.q_norm", f"{L}.k_norm", pos], name=f"{L}.qknr",
                         hq=hq, hkv=hkv, d=d, eps=eps, rope_theta=cfg.rope_theta)
        p.call("kv_write", [k, v, slots, f"{L}.k_cache", f"{L}.v_cache"], name=f"{L}.kvw",
               outs=[f"{L}.k_cache", f"{L}.v_cache"])
        (o,) = attn(L, q)
        (a,) = p.call("linear", [o, f"{L}.wo"], name=f"{L}.o_proj", label="o_proj")
        if lay.tp > 1:
            (a,) = p.call("all_reduce", [a], name=f"{L}.ar_attn", world=lay.tp)
        (h2,) = p.call("add", [h, a], name=f"{L}.res1")
        (x2,) = p.call("rmsnorm", [h2, f"{L}.ln2"], name=f"{L}.ln2", eps=eps)
        (gu,) = p.call("linear", [x2, f"{L}.w_gate_up"], name=f"{L}.gate_up", label="gate_up")
        (m,) = p.call("silu_mul", [gu], name=f"{L}.act")
        (mo,) = p.call("linear", [m, f"{L}.w_down"], name=f"{L}.down", label="down")
        if lay.tp > 1:
            (mo,) = p.call("all_reduce", [mo], name=f"{L}.ar_mlp", world=lay.tp)
        (h,) = p.call("add", [h2, mo], name=f"{L}.res2")
    return h


def _head(p: Program, cfg: Qwen3Config, lay: Layout, h: str):
    (x,) = p.call("rmsnorm", [h, "norm"], name="final_norm", eps=cfg.rms_eps)
    if lay.tp > 1:
        (ls,) = p.call("linear", [x, "lm_head"], name="lm_head", label="lm_head")
        p.call("all_gather", [ls], name="lm_gather", world=lay.tp, outs=["logits"], out_kinds=["output"])
    else:
        p.call("linear", [x, "lm_head"], name="lm_head", label="lm_head", outs=["logits"], out_kinds=["output"])
    p.call("argmax", ["logits"], name="sample", outs=["next_tokens"], out_kinds=["output"])


def build_decode(cfg: Qwen3Config, lay: Layout, batch: int, name: str | None = None) -> Program:
    """Decode step for ``batch`` requests (one new token each).

    Inputs: tokens[B], positions[B], slots[B] (where this token's K/V go),
    block_tables[B, P], seq_lens[B] (KV length including this token).
    """
    p = Program(name or f"qwen3.decode.B{batch}", "decode", {"batch": batch, "tp": lay.tp})
    _declare_weights_and_cache(p, cfg, lay)
    p.input("tokens", (batch,), "int32")
    p.input("positions", (batch,), "int32")
    p.input("slots", (batch,), "int32")
    p.input("block_tables", (batch, lay.max_pages_per_seq), "int32")
    p.input("seq_lens", (batch,), "int32")
    (h,) = p.call("embed", ["tokens", "embed"], name="embed", act_dtype=lay.dtype)

    def attn(L, q):
        return p.call("attn_decode", [q, f"{L}.k_cache", f"{L}.v_cache", "block_tables", "seq_lens"],
                      name=f"{L}.attn", page_size=lay.page_size)

    h = _layers(p, cfg, lay, h, "positions", "slots", attn)
    _head(p, cfg, lay, h)
    return p


def build_prefill(cfg: Qwen3Config, lay: Layout, chunk: int, name: str | None = None) -> Program:
    """Prefill one request's chunk of ``chunk`` tokens (prefix may already be cached).

    Inputs: tokens[C], positions[C], slots[C], block_table[P]. Outputs the
    logits and sampled token for the chunk's last position.
    """
    p = Program(name or f"qwen3.prefill.C{chunk}", "prefill", {"chunk": chunk, "tp": lay.tp})
    _declare_weights_and_cache(p, cfg, lay)
    p.input("tokens", (chunk,), "int32")
    p.input("positions", (chunk,), "int32")
    p.input("slots", (chunk,), "int32")
    p.input("block_table", (lay.max_pages_per_seq,), "int32")
    (h,) = p.call("embed", ["tokens", "embed"], name="embed", act_dtype=lay.dtype)

    def attn(L, q):
        return p.call("attn_prefill", [q, f"{L}.k_cache", f"{L}.v_cache", "block_table", "positions"],
                      name=f"{L}.attn", page_size=lay.page_size)

    h = _layers(p, cfg, lay, h, "positions", "slots", attn)
    (last,) = p.call("take_last", [h], name="take_last")
    _head(p, cfg, lay, last)
    return p


# ---------------------------------------------------------------- weights

def weights_from_hf_state_dict(sd: dict, cfg: Qwen3Config, lay: Layout, rank: int = 0) -> dict:
    """Map a HuggingFace Qwen3ForCausalLM state dict (torch or numpy) to this
    engine's weight names/layouts for one TP rank. Linear weights become
    [in, out]; q/k/v are packed per rank; gate/up are packed [gate | up]."""

    def g(k):
        t = sd[k]
        if hasattr(t, "detach"):
            t = t.detach().float().cpu().numpy()
        return np.asarray(t, dtype=np.float32)

    hq, hkv, f, v = _shard(cfg, lay)
    d = cfg.head_dim
    out = {"embed": g("model.embed_tokens.weight"), "norm": g("model.norm.weight")}
    lm = g("lm_head.weight") if "lm_head.weight" in sd else g("model.embed_tokens.weight")
    out["lm_head"] = lm[rank * v:(rank + 1) * v].T.copy()
    for i in range(cfg.layers):
        pre = f"model.layers.{i}."
        q = g(pre + "self_attn.q_proj.weight")[rank * hq * d:(rank + 1) * hq * d]
        k = g(pre + "self_attn.k_proj.weight")[rank * hkv * d:(rank + 1) * hkv * d]
        vv = g(pre + "self_attn.v_proj.weight")[rank * hkv * d:(rank + 1) * hkv * d]
        out[f"l{i}.wqkv"] = np.concatenate([q, k, vv], axis=0).T.copy()
        out[f"l{i}.wo"] = g(pre + "self_attn.o_proj.weight")[:, rank * hq * d:(rank + 1) * hq * d].T.copy()
        out[f"l{i}.q_norm"] = g(pre + "self_attn.q_norm.weight")
        out[f"l{i}.k_norm"] = g(pre + "self_attn.k_norm.weight")
        out[f"l{i}.ln1"] = g(pre + "input_layernorm.weight")
        out[f"l{i}.ln2"] = g(pre + "post_attention_layernorm.weight")
        gate = g(pre + "mlp.gate_proj.weight")[rank * f:(rank + 1) * f]
        up = g(pre + "mlp.up_proj.weight")[rank * f:(rank + 1) * f]
        out[f"l{i}.w_gate_up"] = np.concatenate([gate, up], axis=0).T.copy()
        out[f"l{i}.w_down"] = g(pre + "mlp.down_proj.weight")[:, rank * f:(rank + 1) * f].T.copy()
    return out


def load_hf_checkpoint(path: str | Path, cfg: Qwen3Config, lay: Layout, rank: int = 0) -> dict:
    """Load safetensors shards from a local HF snapshot directory."""
    sd = {}
    for f in sorted(Path(path).glob("*.safetensors")):
        sd.update(read_safetensors(f))
    return weights_from_hf_state_dict(sd, cfg, lay, rank)


def read_safetensors(path: str | Path) -> dict:
    """Arrays of one safetensors file, memory-mapped. Reads the format directly (8-byte header
    length, JSON header, raw data) because ``safetensors.numpy`` cannot represent bfloat16."""
    import ml_dtypes

    dtypes = {"BF16": ml_dtypes.bfloat16, "F16": np.float16, "F32": np.float32, "F64": np.float64,
              "I64": np.int64, "I32": np.int32, "I16": np.int16, "I8": np.int8, "U8": np.uint8,
              "BOOL": np.bool_, "F8_E4M3": ml_dtypes.float8_e4m3fn}
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    n = int(raw[:8].view(np.uint64)[0])
    header = json.loads(bytes(raw[8:8 + n]))
    out = {}
    for name, t in header.items():
        if name == "__metadata__":
            continue
        a, b = t["data_offsets"]
        out[name] = raw[8 + n + a:8 + n + b].view(dtypes[t["dtype"]]).reshape(t["shape"])
    return out


def random_weights(cfg: Qwen3Config, lay: Layout, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    p = build_decode(cfg, lay, 1)
    w = {}
    for t in p.tensors.values():
        if t.kind == "weight":
            if len(t.shape) == 1:
                w[t.name] = (1.0 + 0.1 * rng.standard_normal(t.shape)).astype(np.float32)
            else:
                w[t.name] = (0.05 * rng.standard_normal(t.shape)).astype(np.float32)
    return w
