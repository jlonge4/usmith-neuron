"""The made-to-order engine for DeepSeek-V4.1-Flash. AGENTS OWN THIS FILE.

v0 = the reference programs of ``model.py``, unfused, one node per op. Every kept optimization edits
this file (or the kernels it registers) and is logged in the campaign's TACTICS.md.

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
NKI_KERNELS: dict[str, str] = {}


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
