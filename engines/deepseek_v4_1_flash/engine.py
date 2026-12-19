"""The made-to-order engine for DeepSeek-V4.1-Flash. AGENTS OWN THIS FILE.

v0 = the reference programs of ``model.py``, unfused, one node per op. Every kept optimization edits
this file (or the kernels it registers) and is logged in the campaign's tactics.jsonl.

``USMITH_DSV41_OPTS`` selects T001 layout options for analysis (``model.opts_from``), e.g.
``shard=hc+wq_a+wkv+wo_b+router+comp,attn_dp=8``. ``USMITH_DSV41_RANK`` picks the rank to build.
"""
from __future__ import annotations

import os

from usmith.kernels import registry

from . import ref_kernels  # noqa: F401  registers the reference kernels
from .config import DSV41_FLASH, DSV41Config
from .model import build_decode, build_mixed, build_prefill, opts_from

# kernel name -> "module:function" of its NKI implementation
_OPS = "engines.deepseek_v4_1_flash.kernels.step_ops"
NKI_KERNELS: dict[str, str] = {k: f"{_OPS}:op_{v}" for k, v in {
    "ds_embed_hc": "embed_hc", "ds_onehot_pre": "onehot_pre", "ds_hc_mix": "hc_mix", "ds_hc_pre": "hc_pre",
    "ds_hc_post": "hc_post", "rmsnorm": "rmsnorm", "linear": "linear", "linear_fp8dr": "linear_fp8dr", "ds_grouped_linear": "grouped_linear",
    "ds_rope_heads": "rope_heads", "ds_kv_new": "kv_new", "ds_o_post": "o_post", "ds_sparse_attn": "sparse_attn",
    "ds_ring_write": "ring_write", "all_reduce": "all_reduce", "all_gather": "all_gather", "ds_router": "router",
    "ds_experts": "experts", "ds_swiglu": "swiglu", "add": "add", "argmax": "argmax", "ds_argmax_local": "argmax_local", "ds_argmax_pairs": "argmax_pairs",
    "ds_slice_ids": "slice_ids",
    "ds_take_row": "take_row",
    "ds_engram_gather": "engram_gather", "ds_engram_gate": "engram_gate", "ds_compress": "compress",
    "ds_index_score": "index_score", "ds_index_select": "index_select",
}.items()}  # destination-passing step ops (kernels/step_ops.py) for usmith.graph.lower_nki


def register_kernels():
    for k, path in NKI_KERNELS.items():
        if registry.has(k):
            registry.set_neuron_impl(k, path)


def build_programs(campaign, model_cfg: DSV41Config | None = None) -> dict:
    register_kernels()
    cfg = model_cfg or DSV41_FLASH
    lay = campaign.layout
    opts = opts_from(os.environ.get("USMITH_DSV41_OPTS"))
    rank = int(os.environ.get("USMITH_DSV41_RANK", "0"))
    slots = max(campaign.decode_buckets()) + 2
    progs = {}
    for b in campaign.decode_buckets():
        progs[("decode", b)] = build_decode(cfg, lay, b, rank, slots, opts)
    for c in campaign.prefill_buckets():
        progs[("prefill", c)] = build_prefill(cfg, lay, c, rank, slots, opts)
    for m in campaign.cfg.get("buckets", {}).get("mixed", []) or []:
        progs[("mixed", (int(m["batch"]), int(m["chunk"])))] = build_mixed(
            cfg, lay, int(m["batch"]), int(m["chunk"]), rank, slots, opts)
    return progs
