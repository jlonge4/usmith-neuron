"""Measure the latency of the step's collectives on trn2 LNC1 TP8: chains of N dependent all-gathers
([rows, 256] bf16 -> [rows, 2048], the mixer input) and all-reduces ([rows, 260] fp32, the mixer partials).

    python -m engines.qwen4_35b_a3b.cc_latency <out_dir> --rows 1 8 128 --n 1 64

compiles one NEFF per (op, rows, n) into <out_dir>; time each with rust/usmith-serve's ``nrt_time_tp`` and
take (t(n=64) - t(n=1)) / 63 per collective (removes the launch and the load/store). Neuron host; lease the
cores and hold the device lock (multi_rank_execute compiles, then fails without nki.runtime).
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import numpy as np

TP, DR, D, NPRE = 8, 256, 2048, 260


def make(op: str, rows: int, n: int):
    import nki
    import nki.collectives as ncc
    import nki.isa as nisa
    import nki.language as nl

    w, dt = (DR, nl.bfloat16) if op == "ag" else (NPRE, nl.float32)

    @nki.jit
    def chain(x):
        group = ncc.ReplicaGroup([list(range(TP))])
        a = nl.ndarray((rows, w), dtype=dt, buffer=nl.sbuf, name="a0")
        nisa.dma_copy(dst=a, src=x)
        for i in range(n):
            if op == "ag":
                g = nl.ndarray((rows, TP * w), dtype=dt, buffer=nl.sbuf, name=f"g{i}")
                ncc.all_gather(srcs=[a], dsts=[g], replica_group=group, collective_dim=1)
                nxt = nl.ndarray((rows, w), dtype=dt, buffer=nl.sbuf, name=f"a{i + 1}")
                nisa.tensor_copy(dst=nxt, src=g[0:rows, 0:w])
            else:
                nxt = nl.ndarray((rows, w), dtype=dt, buffer=nl.sbuf, name=f"a{i + 1}")
                ncc.all_reduce(srcs=[a], dsts=[nxt], replica_group=group, op=nl.add)
            a = nxt
        out = nl.ndarray((rows, w), dtype=dt, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
        nisa.dma_copy(dst=out, src=a)
        return out

    return chain, np.zeros((rows, w), np.float32 if op == "ar" else _bf16())


def _bf16():
    import ml_dtypes
    return ml_dtypes.bfloat16


def main(argv=None):
    import nki
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--rows", type=int, nargs="+", default=[1, 8, 128])
    ap.add_argument("--n", type=int, nargs="+", default=[1, 64])
    ap.add_argument("--ops", nargs="+", default=["ag", "ar"])
    o = ap.parse_args(argv)
    out = Path(o.out)
    out.mkdir(parents=True, exist_ok=True)
    for op in o.ops:
        for rows in o.rows:
            for n in o.n:
                k, x = make(op, rows, n)
                art = out / f"cmp_{op}_r{rows}_n{n}"
                shutil.rmtree(art, ignore_errors=True)
                os.environ["NKI_ARTIFACTS_DIR"] = str(art)
                try:
                    nki.multi_rank_execute(k, world_size=TP, per_rank_inputs=[((x,), {}) for _ in range(TP)])
                except Exception:
                    if not (art / "kernel.neff").exists():
                        raise
                shutil.copy(art / "kernel.neff", out / f"{op}_r{rows}_n{n}.neff")
                print("NEFF", op, rows, n)


if __name__ == "__main__":
    main()
