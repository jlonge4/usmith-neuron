"""The made-to-order engine for Qwen3.6-35B-A3B. AGENTS OWN THIS FILE.

v0 = the reference programs from ``engines.qwen3_6_35b_a3b.model``, unfused, one
node per op. Every kept optimization edits this file (or the kernels it
registers) and is logged in the campaign's tactics.jsonl.

CPU phase: random weights, TP8 per-rank shapes, NKI simulator + CPU compile.
"""
from __future__ import annotations

from engines.qwen3_6_35b_a3b import ref_kernels as qwen36_ref  # noqa: F401  registers the Qwen3.6 kernels
from engines.qwen3_6_35b_a3b.export import export_campaign  # noqa: F401  the `usmith export` hook
from engines.qwen3_6_35b_a3b.model import (
    QWEN36_35B_A3B,
    Qwen36Config,
    build_decode,
    build_mixed,
    build_prefill,
)
from usmith.kernels import (
    reference,  # noqa: F401  registers the reference kernels
    registry,
)

# kernel name -> "module:function" of its NKI implementation (destination-passing,
# see usmith/graph/lower_nki.py).
NKI_KERNELS: dict[str, str] = {}


def register_kernels():
    """Register engine-specific (e.g. fused) kernels and their NKI paths."""
    for k, path in NKI_KERNELS.items():
        if registry.has(k):
            registry.set_neuron_impl(k, path)


def build_programs(campaign, model_cfg: Qwen36Config | None = None) -> dict:
    register_kernels()
    cfg = model_cfg or QWEN36_35B_A3B
    lay = campaign.layout
    progs = {}
    for b in campaign.decode_buckets():
        progs[("decode", b)] = build_decode(cfg, lay, b)
    for c in campaign.prefill_buckets():
        progs[("prefill", c)] = build_prefill(cfg, lay, c)
    for m in campaign.cfg.get("buckets", {}).get("mixed", []) or []:
        progs[("mixed", (int(m["batch"]), int(m["chunk"])))] = build_mixed(
            cfg, lay, int(m["batch"]), int(m["chunk"]))
    return progs
