"""Collective probe NEFFs: k chained in-kernel collectives of one shape, to split a 64-rank NEFF launch into a
fixed part (k = 0) and a per-collective part (the slope over k).

    python -m engines.deepseek_v4_1_flash.probe_collectives --op all_reduce --n 1 --F 5120 --dtype fp32 \\
        --k 0,1,4,16 --out NEFFS/probe
    NRT_TIME_MODE=pool cargo run --release --features neuron --example nrt_time_tp -- NEFFS/probe/<name>/kernel.neff 64 50

Ops: ``all_reduce`` (SBUF, as ds_all_reduce: the attention / MoE partials), ``all_gather`` (HBM, as
ds_all_gather: the logits), ``all_gather_sb`` (one SBUF block of F columns, as ds_all_gather_sb). Each
collective reads the previous one's result, so they run one after another. Compile only (``build_step``'s
``_compile_only``); writes ``<out>/<op>_n<n>_F<F>_<dtype>_k<k>/kernel.neff`` and ``build.json``.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

_DT = {"fp32": np.float32, "bf16": "bfloat16"}


def make_kernel(op: str, k: int, world: int):
    import nki
    import nki.collectives as ncc
    import nki.isa as nisa
    import nki.language as nl

    grp = ncc.ReplicaGroup([list(range(world))])

    @nki.jit
    def probe(x):
        n, F = x.shape
        wide = op.startswith("all_gather")
        out = nl.ndarray((n, world * F) if wide else (n, F), dtype=x.dtype, buffer=nl.shared_hbm)
        if op == "all_reduce":
            t = nl.ndarray((n, F), dtype=x.dtype, buffer=nl.sbuf, name="pr_t0")
            nisa.dma_copy(dst=t, src=x)
            for i in range(k):
                u = nl.ndarray((n, F), dtype=x.dtype, buffer=nl.sbuf, name=f"pr_t{i + 1}")
                ncc.all_reduce(srcs=[t], dsts=[u], replica_group=grp, op=nl.add)
                t = u
            nisa.dma_copy(dst=out, src=t)
        elif op == "all_gather":
            src = nl.ndarray((n, F), dtype=x.dtype, buffer=nl.hbm, name="pr_s0")
            nisa.dma_copy(dst=src, src=x)
            g = None
            for i in range(k):
                g = nl.ndarray((world * n, F), dtype=x.dtype, buffer=nl.hbm, name=f"pr_g{i}")
                ncc.all_gather(srcs=[src], dsts=[g], replica_group=grp, collective_dim=0)
                src = g[0:n, 0:F]  # the next gather reads this one's result
            if g is None:
                nisa.dma_copy(dst=out[0:n, 0:F], src=src)
            else:
                nisa.dma_copy(dst=out.ap(pattern=[[world * F, n], [F, world], [1, F]], offset=0),
                              src=g.ap(pattern=[[F, n], [n * F, world], [1, F]], offset=0))
        elif op == "all_gather_sb":
            t = nl.ndarray((n, F), dtype=x.dtype, buffer=nl.sbuf, name="pr_t0")
            nisa.dma_copy(dst=t, src=x)
            d = None
            for i in range(k):
                d = nl.ndarray((n, world * F), dtype=x.dtype, buffer=nl.sbuf, name=f"pr_d{i}")
                ncc.all_gather(srcs=[t], dsts=[d], replica_group=grp, collective_dim=1)
                t = d[0:n, 0:F]
            if d is None:
                nisa.dma_copy(dst=out[0:n, 0:F], src=t)
            else:
                nisa.dma_copy(dst=out, src=d)
        else:
            raise ValueError(op)
        return out

    return probe


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--op", default="all_reduce", choices=["all_reduce", "all_gather", "all_gather_sb"])
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--F", type=int, default=5120)
    ap.add_argument("--dtype", default="fp32", choices=sorted(_DT))
    ap.add_argument("--k", default="0,1,4,16")
    ap.add_argument("--world", type=int, default=64)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    import ml_dtypes
    import nki

    from engines.deepseek_v4_1_flash.build_step import _compile_only
    dt = _DT[a.dtype]
    dt = getattr(ml_dtypes, dt) if isinstance(dt, str) else dt
    x = np.zeros((a.n, a.F), dt)
    os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
    os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    _compile_only()
    for k in (int(v) for v in a.k.split(",")):
        d = Path(a.out) / f"{a.op}_n{a.n}_F{a.F}_{a.dtype}_k{k}"
        d.mkdir(parents=True, exist_ok=True)
        os.environ["NKI_ARTIFACTS_DIR"] = str(d.resolve())
        t0 = time.time()
        try:
            nki.execute(make_kernel(a.op, k, a.world), x)
            result = "compiled"
        except ImportError as e:
            result = f"ImportError: {str(e)[:120]}"
        except Exception as e:  # noqa: BLE001  a compile failure must be visible
            result = f"{type(e).__name__}: {str(e)[:1000]}"
        neff = d / "kernel.neff"
        rec = {"op": a.op, "n": a.n, "F": a.F, "dtype": a.dtype, "k": k, "world": a.world, "result": result,
               "compile_s": round(time.time() - t0, 1), "neff_bytes": neff.stat().st_size if neff.exists() else None}
        (d / "build.json").write_text(json.dumps(rec, indent=1))
        print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
