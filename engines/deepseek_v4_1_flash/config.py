"""DeepSeek-V4.1-Flash text model: dimensions and the per-rank split. AGENTS OWN THIS FILE.

Field names follow the model repo's ``inference/model.py`` ``ModelArgs`` (the golden). ``from_hf``
reads either the HF ``config.json`` (``text_config``) or the repo's ``inference/config.json``.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

HF_CONFIG = Path(__file__).resolve().parents[2] / "campaigns" / "deepseek-v4.1-flash" / "hf_config.json"


@dataclass(frozen=True)
class DSV41Config:
    vocab: int = 129280
    dim: int = 5120
    n_layers: int = 40
    n_heads: int = 64
    head_dim: int = 512
    rope_dim: int = 64
    q_lora: int = 1280
    o_lora: int = 1024
    o_groups: int = 8
    window: int = 128
    compress_ratios: tuple[int, ...] = ()
    kv_sources: tuple[int, ...] = (2, 8, 14, 20)
    index_sources: tuple[int, ...] = (2, 8, 14, 20, 24, 28, 32, 36)
    index_heads: int = 32
    index_dim: int = 128
    index_topk: int = 512
    candidate_source: int = 20
    candidate_blocks: int = 2048
    candidate_block_size: int = 8
    # MoE
    experts: int = 384
    top_k: int = 6
    moe_inter: int = 2304
    route_scale: float = 1.5
    swiglu_limit: float = 10.0
    # hyper-connections
    hc: int = 4
    hc_iters: int = 20
    hc_eps: float = 1e-6
    # engram
    engram_layers: tuple[int, ...] = (1, 14)
    engram_rows: tuple[int, ...] = (384006168, 384016682)
    engram_ngram: int = 4
    engram_heads: int = 8
    engram_dim: int = 256
    # rope
    rope_theta: float = 10000.0
    compress_rope_theta: float = 160000.0
    original_seq_len: int = 65536
    rope_factor: float = 16.0
    beta_fast: int = 32
    beta_slow: int = 1
    eps: float = 1e-20
    # a subset of the layers (real indices, so each keeps its kind) for 1- and 2-layer builds; () = all
    layer_ids: tuple[int, ...] = ()
    extra: dict = field(default_factory=dict, compare=False, hash=False)

    def __post_init__(self):
        if not self.compress_ratios:
            object.__setattr__(self, "compress_ratios", (0,) * self.n_layers)
        if len(self.compress_ratios) < self.n_layers:
            raise ValueError("compress_ratios shorter than n_layers")

    # ------------------------------------------------------------ layer kinds
    def layers(self) -> tuple[int, ...]:
        return self.layer_ids or tuple(range(self.n_layers))

    def has(self, i: int) -> bool:
        return i in self.layers()

    def ratio(self, i: int) -> int:
        return self.compress_ratios[i]

    def kv_source_of(self, i: int) -> int | None:
        """The KV-source layer whose compressed cache layer ``i`` reads (None: window only)."""
        if not self.ratio(i):
            return None
        src = [s for s in self.kv_sources if s <= i and self.has(s)]
        if not src or self.ratio(src[-1]) != self.ratio(i):
            raise ValueError(f"layer {i} (ratio {self.ratio(i)}) has no KV source with its ratio")
        return src[-1]

    def index_source_of(self, i: int) -> int | None:
        if not self.ratio(i):
            return None
        src = [s for s in self.index_sources if s <= i and self.has(s)]
        if not src:
            raise ValueError(f"layer {i} has no index source")
        return src[-1]

    def is_kv_source(self, i: int) -> bool:
        return i in self.kv_sources and self.has(i)

    def is_index_source(self, i: int) -> bool:
        return i in self.index_sources and self.has(i)

    def uses_candidates(self, i: int) -> bool:
        return self.is_index_source(i) and 0 <= self.candidate_source < i and self.has(self.candidate_source)

    def is_candidate_source(self, i: int) -> bool:
        return self.is_index_source(i) and i == self.candidate_source

    @property
    def n_hash_cols(self) -> int:
        return (self.engram_ngram - 1) * self.engram_heads

    # ------------------------------------------------------------ loading
    @classmethod
    def from_hf(cls, cfg=None) -> DSV41Config:
        p = Path(cfg) if cfg else HF_CONFIG
        data = json.loads((p / "config.json" if p.is_dir() else p).read_text())
        if "text_config" in data:
            t = data["text_config"]
            rs = t.get("rope_scaling") or {}
            d: dict[str, Any] = {
                "vocab": t["vocab_size"], "dim": t["hidden_size"], "n_layers": t["num_hidden_layers"],
                "n_heads": t["num_attention_heads"], "head_dim": t["head_dim"], "rope_dim": t["qk_rope_head_dim"],
                "q_lora": t["q_lora_rank"], "o_lora": t["o_lora_rank"], "o_groups": t["o_groups"],
                "window": t["sliding_window"], "compress_ratios": tuple(t["compress_ratios"]),
                "kv_sources": tuple(t["kv_source_layer_ids"]), "index_sources": tuple(t["index_source_layer_ids"]),
                "index_heads": t["index_n_heads"], "index_dim": t["index_head_dim"], "index_topk": t["index_topk"],
                "candidate_source": t["candidate_source_layer_id"], "candidate_blocks": t["candidate_topk_blocks"],
                "candidate_block_size": t["candidate_block_size"], "experts": t["n_routed_experts"],
                "top_k": t["num_experts_per_tok"], "moe_inter": t["moe_intermediate_size"],
                "route_scale": t["routed_scaling_factor"], "swiglu_limit": t["swiglu_limit"], "hc": t["hc_mult"],
                "hc_iters": t["hc_sinkhorn_iters"], "hc_eps": t["hc_eps"],
                "engram_layers": tuple(t["engram_layer_ids"]), "engram_rows": tuple(t["engram_num_embeddings"]),
                "engram_ngram": t["engram_max_ngram_size"], "engram_heads": t["engram_n_heads"],
                "engram_dim": t["engram_head_dim"], "rope_theta": float(t["rope_theta"]),
                "compress_rope_theta": float(t["compress_rope_theta"]),
                "original_seq_len": rs.get("original_max_position_embeddings", 0),
                "rope_factor": float(rs.get("factor", 1.0)), "beta_fast": rs.get("beta_fast", 32),
                "beta_slow": rs.get("beta_slow", 1), "eps": t["rms_norm_eps"]}
            return cls(**d)
        m = {f.name: f.name for f in fields(cls)}
        alias = {"dim": "dim", "n_layers": "n_layers", "vocab_size": "vocab", "rope_head_dim": "rope_dim",
                 "q_lora_rank": "q_lora", "o_lora_rank": "o_lora", "window_size": "window",
                 "kv_source_layers": "kv_sources", "index_source_layers": "index_sources",
                 "index_n_heads": "index_heads", "index_head_dim": "index_dim",
                 "candidate_source_layer": "candidate_source", "candidate_topk_blocks": "candidate_blocks",
                 "n_routed_experts": "experts", "n_activated_experts": "top_k", "moe_inter_dim": "moe_inter",
                 "hc_mult": "hc", "hc_sinkhorn_iters": "hc_iters", "engram_layer_ids": "engram_layers",
                 "engram_num_embeddings": "engram_rows", "engram_max_ngram_size": "engram_ngram",
                 "engram_n_heads": "engram_heads", "engram_head_dim": "engram_dim", "norm_eps": "eps"}
        d: dict[str, Any] = {}
        for k, v in data.items():
            name = alias.get(k, m.get(k))
            if name:
                d[name] = tuple(v) if isinstance(v, list) else v
        return cls(**d)

    def to_args(self) -> dict[str, Any]:
        """Keyword arguments for the golden ``ModelArgs`` (inference/model.py)."""
        return {
            "vocab_size": self.vocab, "dim": self.dim, "moe_inter_dim": self.moe_inter, "n_layers": self.n_layers,
            "n_mtp_layers": 0, "n_heads": self.n_heads, "n_routed_experts": self.experts, "n_shared_experts": 1,
            "n_activated_experts": self.top_k, "score_func": "sqrtsoftplus", "route_scale": self.route_scale,
            "swiglu_limit": self.swiglu_limit, "q_lora_rank": self.q_lora, "head_dim": self.head_dim,
            "rope_head_dim": self.rope_dim, "norm_eps": self.eps, "o_groups": self.o_groups, "o_lora_rank": self.o_lora,
            "window_size": self.window, "compress_ratios": tuple(self.compress_ratios[:self.n_layers]),
            "kv_source_layers": tuple(self.kv_sources), "index_source_layers": tuple(self.index_sources),
            "compress_rope_theta": self.compress_rope_theta, "original_seq_len": self.original_seq_len,
            "rope_theta": self.rope_theta, "rope_factor": self.rope_factor, "beta_fast": self.beta_fast,
            "beta_slow": self.beta_slow, "index_n_heads": self.index_heads, "index_head_dim": self.index_dim,
            "index_topk": self.index_topk, "candidate_source_layer": self.candidate_source,
            "candidate_topk_blocks": self.candidate_blocks, "candidate_block_size": self.candidate_block_size,
            "hc_mult": self.hc, "hc_sinkhorn_iters": self.hc_iters, "hc_eps": self.hc_eps,
            "engram_layer_ids": tuple(self.engram_layers), "engram_num_embeddings": tuple(self.engram_rows),
            "engram_max_ngram_size": self.engram_ngram, "engram_n_heads": self.engram_heads,
            "engram_head_dim": self.engram_dim, "dtype": "bf16", "expert_dtype": None}

    def small(self, **kw) -> DSV41Config:
        return replace(self, **kw)


def parse_moe_layout(layout: str | None, tp: int) -> tuple[int, int]:
    """(ep groups, TP ranks per group) for a MoE layout: tp -> (1, tp), ep -> (tp, 1), epN -> (N, tp/N)."""
    if layout in (None, "tp"):
        return 1, tp
    if layout == "ep":
        return tp, 1
    m = re.fullmatch(r"ep([1-9][0-9]*)", layout)
    if not m:
        raise ValueError(f"unknown moe layout {layout!r}")
    n = int(m.group(1))
    if tp % n:
        raise ValueError(f"ep{n} needs tp divisible by {n}, got tp={tp}")
    return n, tp // n


@dataclass(frozen=True)
class Shard:
    """One rank's slice. Heads that do not divide over the ranks are replicated (``*_rep`` copies)."""

    tp: int
    attn_tp: int  # ranks sharing the 64 heads; tp / attn_tp copies of each head group
    hq: int  # query heads per rank
    groups_per_rank: int  # o_groups touched by this rank's heads (always 1 when hq <= heads per group)
    idx_tp: int
    ih: int  # indexer heads per rank
    ep_groups: int
    moe_tp: int  # TP ranks inside an EP group
    e_local: int  # experts held by this rank
    inter_local: int  # routed-expert intermediate columns held by this rank
    shared_inter: int
    vocab_local: int


def shard(cfg: DSV41Config, tp: int, moe_layout: str | None = "tp") -> Shard:
    attn_tp = min(tp, cfg.n_heads)
    idx_tp = min(tp, cfg.index_heads)
    for what, v, d in (("heads", cfg.n_heads, attn_tp), ("index heads", cfg.index_heads, idx_tp),
                       ("tp/attn_tp", tp, attn_tp), ("tp/idx_tp", tp, idx_tp), ("vocab", cfg.vocab, tp),
                       ("shared intermediate", cfg.moe_inter, tp)):
        if v % d:
            raise ValueError(f"{what}={v} does not divide by {d}")
    hq = cfg.n_heads // attn_tp
    per_group = cfg.n_heads // cfg.o_groups
    groups = max(1, hq // per_group)
    eg, mtp = parse_moe_layout(moe_layout, tp)
    if cfg.experts % eg or cfg.moe_inter % mtp:
        raise ValueError(f"moe layout {moe_layout} at tp={tp}: experts {cfg.experts} / {eg} or "
                         f"intermediate {cfg.moe_inter} / {mtp} does not divide")
    return Shard(tp, attn_tp, hq, groups, idx_tp, cfg.index_heads // idx_tp, eg, mtp, cfg.experts // eg,
                 cfg.moe_inter // mtp, cfg.moe_inter // tp, cfg.vocab // tp)


DSV41_FLASH = DSV41Config.from_hf() if HF_CONFIG.exists() else DSV41Config()
