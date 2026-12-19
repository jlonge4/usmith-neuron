"""The made-to-order engine for Qwen4-35B-A3B. AGENTS OWN THIS FILE.

v0 = the reference programs from ``engines.qwen4_35b_a3b.model``, unfused, one node per op. The DeltaNet,
attention and MoE kernels are Qwen3.6's (``engines/qwen3_6_35b_a3b/kernels``); the new kernels
(hyper-connection mixer and inject, PLE) are in ``kernels/``.

CPU phase: random weights, TP8 per-rank shapes, NKI simulator.
"""
from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

from engines.qwen3_6_35b_a3b import ref_kernels as qwen36_ref  # noqa: F401  registers the Qwen3.6 kernels
from engines.qwen4_35b_a3b import ref_kernels as qwen4_ref  # noqa: F401  registers the Qwen4 kernels
from engines.qwen4_35b_a3b.model import (
    QWEN4_35B_A3B,
    Qwen4Config,
    build_decode,
    build_mixed,
    build_prefill,
)
from usmith.kernels import (
    reference,  # noqa: F401  registers the reference kernels
    registry,
)
from usmith.models.vision import VisionConfig, build_encoder

# kernel name -> "module:function" of its NKI implementation (destination-passing,
# see usmith/graph/lower_nki.py).
NKI_KERNELS: dict[str, str] = {}

# Hyper-connection / PLE weight layout: "1" = sharded by hidden slice (the default, TACTICS T001), "0" =
# replicated on every rank. Only for comparing the two with `usmith entitle`.
HC_SHARD = os.environ.get("USMITH_Q4_HC_SHARD", "1") == "1"


# Vision encoder buckets in patches per program (campaign qwen4-35b-a3b-vision): one 448x448 image = 784
# patches, the GOAL benchmark. Built only when the campaign dir has a ``vision_config.json`` (an HF config
# or its vision_config); the layout is TP over all ranks (STATUS decision 1).
VISION_BUCKETS = (784,)
VISION_CONFIG = "vision_config.json"


def register_kernels():
    """Register engine-specific (e.g. fused) kernels and their NKI paths."""
    for k, path in NKI_KERNELS.items():
        if registry.has(k):
            registry.set_neuron_impl(k, path)


def build_programs(campaign, model_cfg: Qwen4Config | None = None) -> dict:
    register_kernels()
    cfg = model_cfg or replace(QWEN4_35B_A3B, hc_shard=HC_SHARD)
    lay = campaign.layout
    progs = {}
    for b in campaign.decode_buckets():
        progs[("decode", b)] = build_decode(cfg, lay, b)
    for c in campaign.prefill_buckets():
        progs[("prefill", c)] = build_prefill(cfg, lay, c)
    for m in campaign.cfg.get("buckets", {}).get("mixed", []) or []:
        progs[("mixed", (int(m["batch"]), int(m["chunk"])))] = build_mixed(
            cfg, lay, int(m["batch"]), int(m["chunk"]))
    vpath = Path(campaign.path) / VISION_CONFIG
    if vpath.exists():
        vcfg = VisionConfig.from_hf(vpath)
        for n in VISION_BUCKETS:
            progs[("vision", n)] = build_encoder(vcfg, (n,), vision_tp=lay.tp, dtype=lay.dtype)
    return progs
