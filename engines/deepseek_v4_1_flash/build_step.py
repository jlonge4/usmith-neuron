"""Lower a DeepSeek-V4.1 step program to one NKI step kernel and compile it with neuronx-cc on CPU.

    python -m engines.deepseek_v4_1_flash.build_step --phase decode --bucket 1 --layers 0 --out build/step

``--layers`` picks the model layers (a subset keeps each layer's real index, so its type is kept: layer 0
window only, 1 engram, 2 ratio-2 with index keys, 20 ratio 1; ``all`` = the 40-layer model). Writes
``step.py`` (the lowered kernel), ``kernel.neff`` and ``build.json``. ``--segment K`` builds segment K of the
program only (``segments.py``: the step as several NEFFs whose compile time does not grow with the layers). Per-rank shapes are the campaign's
(T001 LNC2 TP64); ``--opts`` adds model options (default ``cache_dtype=bf16,hc_dtype=bf16``: the CPU-phase
cache storage and T006). The ImportError from the absent libnrt ends a CPU compile.
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CAMPAIGN = ROOT / "campaigns" / "deepseek-v4.1-flash"
NP = {"bf16": "bfloat16", "fp32": np.float32, "int32": np.int32, "fp8": "float8_e4m3", "fp16": np.float16}


def build_program(phase: str, bucket, layers, opts: str, rank: int = 0):
    from engines.deepseek_v4_1_flash.config import DSV41_FLASH
    from engines.deepseek_v4_1_flash.model import (
        build_decode,
        build_mixed,
        build_prefill,
        opts_from,
        state_slots,
    )
    from usmith.campaign import load
    c = load(CAMPAIGN)
    cfg = DSV41_FLASH if layers is None else dataclasses.replace(DSV41_FLASH, layer_ids=tuple(layers))
    o = opts_from(opts)
    slots = state_slots(c.layout, c.decode_buckets())
    if phase == "decode":
        p = build_decode(cfg, c.layout, int(bucket), rank, slots, o)
    elif phase == "prefill":
        p = build_prefill(cfg, c.layout, int(bucket), rank, slots, o)
    else:
        b, ch = (int(x) for x in str(bucket).split("x"))
        p = build_mixed(cfg, c.layout, b, ch, rank, slots, o)
    return expose(p, os.environ.get("USMITH_EXPOSE", ""))


def expose(p, spec: str):
    """Debug builds: make intermediate tensors program outputs, so a device rollout dumps them and
    ``device_check compare`` checks each against the lockstep reference per step. ``spec``: "all" (every node
    output that is not a state or already an output) or a comma list of program tensor names. Set the same
    USMITH_EXPOSE for build_step, device_check stage and compare (it decides the outputs and their order).
    Names may be program names or their NEFF identifiers (as in step.py, e.g. final_norm_0)."""
    if not spec:
        return p
    from engines.deepseek_v4_1_flash.step_sim import intermediates
    from usmith.graph.lower_nki import ident
    by_ident = {ident(n): n for n in p.tensors}
    names = intermediates(p) if spec == "all" else [by_ident.get(x, x) for x in spec.split(",") if x]
    for n in names:
        if n not in p.tensors:
            raise KeyError(f"USMITH_EXPOSE: no tensor {n!r} in {p.name}")
        if p.tensors[n].kind not in ("output", "state"):
            p.tensors[n].kind = "output"
    return p


def _array(t):
    import ml_dtypes
    dt = NP[t.dtype]
    dt = getattr(ml_dtypes, dt) if isinstance(dt, str) else dt
    return np.zeros(t.shape, dt)


def _compile_only():
    """``nki.execute`` compiles the NEFF, then runs it on a NeuronCore. A step NEFF is a 64-rank collective
    program, so on a device host that run would wait for its peers: stop after the NEFF is written."""
    import nki  # noqa: F401  (loads nki._standalone.execute)
    from nki.compiler import driver as d
    ex = sys.modules["nki._standalone.execute"]  # the module: the package re-exports the function by that name

    def compile_neff(bir, compile_opts, inputs, executor=None):
        d._compile_bir_to_neff(bir, compile_opts, d._tensor_inputs(inputs))

    ex.run_from_bir = compile_neff  # ty: ignore[missing-attribute]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="decode", choices=["decode", "prefill", "mixed"])
    ap.add_argument("--bucket", default="1")
    ap.add_argument("--layers", default="0", help="comma list of layer ids, or 'all'")
    ap.add_argument("--opts", default="cache_dtype=bf16,hc_dtype=bf16")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--grid", type=int, default=1, help="SPMD programs: 2 launches one per LNC2 physical core "
                    "(ops that split by nl.program_id, e.g. the decode linear, then halve their work)")
    ap.add_argument("--segment", type=int, help="build only this segment of the program (segments.py)")
    ap.add_argument("--rule", default="index", help="segment cut rule (segments.cuts)")
    a = ap.parse_args(argv)
    from engines.deepseek_v4_1_flash.engine import NKI_KERNELS
    from usmith.graph.lower_nki import ident, lower
    layers = None if a.layers == "all" else [int(x) for x in a.layers.split(",")]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    p = build_program(a.phase, a.bucket, layers, a.opts, a.rank)
    seg = {}
    if a.segment is not None:
        from engines.deepseek_v4_1_flash import segments
        _, parts, _, _ = segments.plan(a.phase, a.bucket, layers, a.opts, a.rule, a.rank)
        p = parts[a.segment]
        seg = {"segment": a.segment, "rule": a.rule, "seg_layers": p.meta["layers"], "canon": segments.canon_hash(p)}
    fn = f"step_{a.phase}_{str(a.bucket).replace('x', '_')}" + (f"_s{a.segment}" if a.segment is not None else "")
    (out / "step.py").write_text(lower(p, NKI_KERNELS, func_name=fn))
    rec = {"phase": a.phase, "bucket": a.bucket, "layers": a.layers, "opts": a.opts, "rank": a.rank, "grid": a.grid,
           "nodes": len(p.nodes), "lower_s": round(time.time() - t0, 2),
           "head_ag": os.environ.get("USMITH_HEAD_AG", "hbm"), "expose": os.environ.get("USMITH_EXPOSE", ""),
           "ag": os.environ.get("USMITH_AG", "sb"), "ar": os.environ.get("USMITH_AR", "sb"), "experts": os.environ.get("USMITH_EXPERTS", "hm"), **seg}
    if not a.no_compile:
        os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
        os.environ["USMITH_CORE_SPLIT"] = "1" if a.grid > 1 else "0"  # T019 split only in a --grid 2 build
        os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
        os.environ["NKI_ARTIFACTS_DIR"] = str(out.resolve())
        spec = importlib.util.spec_from_file_location(f"dsv41_{fn}", out / "step.py")
        mod = importlib.util.module_from_spec(spec)  # ty: ignore[invalid-argument-type]
        sys.modules[spec.name] = mod  # ty: ignore[missing-union-attribute]
        spec.loader.exec_module(mod)  # ty: ignore[missing-union-attribute]
        params = [t for t in p.tensors.values() if t.kind in ("input", "weight", "state")]
        args = {ident(t.name): _array(t) for t in params}
        import nki
        _compile_only()
        t1, result = time.time(), "compiled"
        try:
            kern = getattr(mod, fn)
            nki.execute(kern[a.grid] if a.grid > 1 else kern, **args)
        except ImportError as e:
            result = f"ImportError: {str(e)[:120]}"
        except Exception as e:  # noqa: BLE001  a real compile failure must be visible
            result = f"{type(e).__name__}: {str(e)[:2000]}"
            import traceback
            rec["where"] = [f"{Path(f.filename).name}:{f.lineno} {f.name}" for f in traceback.extract_tb(e.__traceback__)
                            if "/engines/" in f.filename or f.filename.endswith("step.py")][-6:]
        neff = out / "kernel.neff"
        rec.update(result=result, compile_s=round(time.time() - t1, 1),
                   neff_bytes=neff.stat().st_size if neff.exists() else None,
                   peak_rss_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 2),
                   peak_rss_children_gb=round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2 ** 20, 2))
    (out / "build.json").write_text(json.dumps(rec, indent=2))
    print(json.dumps(rec))
    return 0 if a.no_compile or rec.get("neff_bytes") else 1


if __name__ == "__main__":
    sys.exit(main())
