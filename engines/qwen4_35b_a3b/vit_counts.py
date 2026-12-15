"""Instruction counts per program node for the vision encoder, from ``nki.simulate`` (CPU only).

    python -m engines.qwen4_35b_a3b.vit_counts [--blocks 1] [--patches 784] [--json out.json]

Runs the ``vision_encode`` entry (``kernels/vit_step.py``, simulator variant: rank 0's shards, collectives
replaced) at the campaign's TP8 per-rank shapes with random weights. Every ``nki.isa`` call is counted with
the source line that issued it, and the calls are grouped into program nodes by the same rules as the
device profile map (``profile_map.classify_sequence``; call order stands in for time).

Counts are NKI instructions as issued by the kernel code, one per ``nki.isa`` call. A DMA call may become
several descriptors on device, and the simulator does not model engine time; use the counts to rank where
instructions go and to check the profile map, not as a time estimate.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CAMPAIGN = ROOT / "campaigns" / "qwen4-35b-a3b-vision"

ENGINE = {"nc_matmul": "PE", "nc_matmul_mx": "PE", "nc_transpose": "PE/DVE",
          "activation": "ACT", "activation_reduce": "ACT", "exponential": "ACT", "activate2": "ACT",
          "dma_copy": "DMA", "dma_transpose": "DMA", "dma_compute": "DMA"}
_MARKS = ("/nkilib/", "/engines/qwen4_35b_a3b/kernels/", "/q4_vision")


def _engine(op: str) -> str:
    return ENGINE.get(op, "DVE/Pool")


def _elements(args, kw) -> tuple[int, int]:
    """(elements, bytes) of the call's destination (0 when it has none)."""
    t = kw.get("dst", args[0] if args else None)
    shape = getattr(t, "shape", None)
    try:
        n = int(np.prod(shape)) if shape is not None else 0
    except TypeError:
        return 0, 0
    try:
        size = np.dtype(getattr(t, "dtype", None)).itemsize
    except TypeError:
        size = 0
    return n, n * size


def _source() -> str | None:
    f = sys._getframe(2)
    while f is not None:
        name = f.f_code.co_filename.replace("\\", "/")
        if any(m in name for m in _MARKS):
            return f"{name}:{f.f_lineno}"
        f = f.f_back
    return None


class Recorder:
    """Wraps every callable of ``nki.isa`` while active; ``calls``: (op, source location, dst elements)."""

    def __init__(self):
        self.calls = []
        self._saved = {}

    def __enter__(self):
        import nki.isa as nisa
        for name in dir(nisa):
            fn = getattr(nisa, name)
            skip = ("_", "get_", "register_", "nc_version", "dge_mode", "engine", "oob_mode", "matmul_perf_mode")
            if name.startswith(skip) or isinstance(fn, type) or not callable(fn):
                continue
            self._saved[name] = fn
            setattr(nisa, name, self._wrap(name, fn))
        return self

    def _wrap(self, name, fn):
        def wrapped(*args, **kw):
            self.calls.append((name, _source(), _elements(args, kw)))
            return fn(*args, **kw)
        return wrapped

    def __exit__(self, *exc):
        import nki.isa as nisa
        for name, fn in self._saved.items():
            setattr(nisa, name, fn)


def run(blocks: int = 1, patches: int = 784, seed: int = 0) -> list:
    import ml_dtypes
    import nki

    from engines.qwen4_35b_a3b.kernels.vit_step import (
        encoder_source,
        load,
        weight_names,
    )
    from engines.qwen4_35b_a3b.vision_export import io_specs, kernel_weights
    from usmith.models.vision import VisionConfig, build_encoder, pos_taps, rope_cos_sin
    vc = dict(json.loads((CAMPAIGN / "vision_config.json").read_text())["vision_config"], depth=blocks)
    cfg = VisionConfig.from_hf({"vision_config": vc})
    side = math.isqrt(patches)
    if side * side != patches:
        raise SystemExit(f"--patches {patches}: needs a square grid")
    rng = np.random.default_rng(seed)
    bf = ml_dtypes.bfloat16
    W = {}
    for t in build_encoder(cfg, (patches,)).tensors.values():
        if t.kind == "weight":
            W[t.name] = (0.02 * rng.normal(size=t.shape)).astype(bf).astype(np.float32)
    idx, pw = pos_taps(cfg, side, side)
    cos, sin = rope_cos_sin(cfg, side, side)
    ins = {"pixels": rng.normal(size=(patches, cfg.patch_dim)), "pos_idx": idx, "pos_w": pw, "cos": cos, "sin": sin}
    dt = {"bf16": bf, "fp32": np.float32, "int32": np.int32}
    specs, _ = io_specs(cfg, patches)
    args = [np.ascontiguousarray(np.asarray(ins[s["name"]]).astype(dt[s["dtype"]])) for s in specs]
    kw = kernel_weights(cfg, W, 8, 0)
    args += [kw[k] for k in weight_names(cfg.depth)]
    with tempfile.TemporaryDirectory() as d:
        k = load(encoder_source(cfg.depth, patches, cfg.out_hidden, sim=True), Path(d) / "q4_vision_counts.py")
        with Recorder() as rec:
            nki.simulate(k)(*args)
    return rec.calls


def summarize(calls) -> dict:
    from engines.qwen4_35b_a3b.profile_map import classify_sequence
    groups = classify_sequence([(i, i, loc) for i, (_, loc, _) in enumerate(calls)])
    out: defaultdict[str, dict[str, Any]] = defaultdict(lambda: {"instructions": 0, "elements": 0, "dma_bytes": 0, "by_engine": Counter(),
                               "elements_by_engine": Counter(), "by_op": Counter()})
    for (op, _, (n, nbytes)), g in zip(calls, groups, strict=True):
        d = out[g or "unattributed"]
        d["instructions"] += 1
        d["elements"] += n
        d["dma_bytes"] += nbytes if _engine(op) == "DMA" else 0
        d["by_engine"][_engine(op)] += 1
        d["elements_by_engine"][_engine(op)] += n
        d["by_op"][op] += 1
    return {g: {**d, "by_engine": dict(d["by_engine"]), "elements_by_engine": dict(d["elements_by_engine"]),
                "by_op": dict(d["by_op"].most_common())}
            for g, d in sorted(out.items(), key=lambda kv: -kv[1]["instructions"])}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--blocks", type=int, default=1)
    ap.add_argument("--patches", type=int, default=784)
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    s = summarize(run(a.blocks, a.patches))
    total = sum(d["instructions"] for d in s.values())
    engines = sorted({e for d in s.values() for e in d["by_engine"]})
    print(f"vision_encode, {a.blocks} block(s), {a.patches} patches, TP8 rank 0: {total} NKI instructions")
    print(f"| node | instructions | {' | '.join(engines)} | DMA MB | top ops |")
    print("|---|---|" + "---|" * len(engines) + "---|---|")
    for g, d in s.items():
        top = ", ".join(f"{k} {v}" for k, v in list(d["by_op"].items())[:3])
        print(f"| {g} | {d['instructions']} | " + " | ".join(str(d["by_engine"].get(e, 0)) for e in engines)
              + f" | {d['dma_bytes'] / 1e6:.2f} | {top} |")
    if a.json:
        Path(a.json).write_text(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
