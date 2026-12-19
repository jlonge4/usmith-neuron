"""The made-to-order engine for Qwen3-8B. AGENTS OWN THIS FILE.

v0 = the reference programs from ``usmith.models.qwen3``, unfused, one node
per op. Every kept optimization edits this file (or the kernels it registers)
and is logged in the campaign's tactics.jsonl. Keep ``build_programs`` the single
place that says what each bucket's step runs.

Examples of edits the IR supports (see tests/test_graph.py):

    prog = prog.fuse([f"l{i}.res1", f"l{i}.ln2"], "add_rmsnorm", name=f"l{i}.res1_ln2", eps=eps)
    prog.schedule_edge(consumer=f"l{i+1}.qkv", producer=f"l{i}.down", why="prefetch next weights")
"""
from __future__ import annotations

from usmith.kernels import (
    reference,  # noqa: F401  registers the reference kernels
    registry,
)
from usmith.models.qwen3 import QWEN3_8B, build_decode, build_prefill

# kernel name -> "module:function" of its NKI implementation (destination-passing,
# see usmith/graph/lower_nki.py). Phase 0 fills this in.
NKI_KERNELS: dict[str, str] = {
    # "rmsnorm": "engines.qwen3_8b.kernels.rmsnorm:rmsnorm",
}


def register_kernels():
    """Register engine-specific (e.g. fused) kernels and their NKI paths."""
    for k, path in NKI_KERNELS.items():
        if registry.has(k):
            registry.set_neuron_impl(k, path)


def build_programs(campaign, model_cfg=None) -> dict:
    register_kernels()
    cfg = model_cfg or QWEN3_8B
    lay = campaign.layout
    progs = {}
    for b in campaign.decode_buckets():
        progs[("decode", b)] = build_decode(cfg, lay, b)
    for c in campaign.prefill_buckets():
        progs[("prefill", c)] = build_prefill(cfg, lay, c)
    return progs
