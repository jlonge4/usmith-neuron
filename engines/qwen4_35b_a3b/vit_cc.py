"""Collective cost at the vision encoder's message sizes, TP8 LNC1: chains of N dependent collectives on SBUF.

    python -m engines.qwen4_35b_a3b.vit_cc <out_dir> [--n 1 16]

Shapes (bf16, 128 partitions):
* ``ar_tile``  all_reduce [128, 1152]   (295 KB, one 128-row tile of the encoder's residual; what the kernel runs)
* ``ar_1p8``   all_reduce [128, 7056]   (1.8 MB, one image's [784, 1152] residual in one message)
* ``ag_7p2``   all_gather [128, 3528] per rank -> [128, 28224]   (7.2 MB gathered)
* ``ag_3p6`` / ``ag_1p8``  the same at 3.6 MB and 1.8 MB gathered

Compiles one NEFF per (shape, n) into ``out_dir``. Time each with rust/usmith-serve's ``nrt_time_tp`` and take
(t(n=16) - t(n=1)) / 15 per collective; bandwidth = message bytes / that time (the all-gather counts the
gathered bytes). Neuron host; lease the cores and hold the device lock.
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import numpy as np

TP = 8
SHAPES = {"ar_tile": ("ar", 1152), "ar_1p8": ("ar", 7056), "ag_7p2": ("ag", 3528), "ag_3p6": ("ag", 1764),
          "ag_1p8": ("ag", 882)}


def make(op: str, w: int, n: int):
    import nki
    import nki.collectives as ncc
    import nki.isa as nisa
    import nki.language as nl

    @nki.jit
    def chain(x):
        group = ncc.ReplicaGroup([list(range(TP))])
        # two ping-pong buffers (and one gather buffer): 16 fresh [128, 28224] tiles would not fit in SBUF
        buf = [nl.ndarray((128, w), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"a{j}") for j in range(2)]
        g = nl.ndarray((128, TP * w), dtype=nl.bfloat16, buffer=nl.sbuf, name="g") if op == "ag" else None
        a = buf[0]
        nisa.dma_copy(dst=a, src=x)
        for i in range(n):
            nxt = buf[(i + 1) % 2]
            if op == "ag":
                ncc.all_gather(srcs=[a], dsts=[g], replica_group=group, collective_dim=1)
                nisa.tensor_copy(dst=nxt, src=g[0:128, 0:w])  # ty: ignore[not-subscriptable]
            else:
                ncc.all_reduce(srcs=[a], dsts=[nxt], replica_group=group, op=nl.add)
            a = nxt
        out = nl.ndarray((128, w), dtype=nl.bfloat16, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
        nisa.dma_copy(dst=out, src=a)
        return out

    import ml_dtypes
    return chain, np.zeros((128, w), ml_dtypes.bfloat16)


def main(argv=None):
    import nki
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n", type=int, nargs="+", default=[1, 16])
    ap.add_argument("--shapes", nargs="+", default=list(SHAPES))
    o = ap.parse_args(argv)
    out = Path(o.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in o.shapes:
        op, w = SHAPES[name]
        for n in o.n:
            k, x = make(op, w, n)
            art = out / f"cmp_{name}_n{n}"
            shutil.rmtree(art, ignore_errors=True)
            os.environ["NKI_ARTIFACTS_DIR"] = str(art)
            try:
                nki.multi_rank_execute(k, world_size=TP, per_rank_inputs=[((x,), {}) for _ in range(TP)])
            except Exception:
                if not (art / "kernel.neff").exists():
                    raise
            shutil.copy(art / "kernel.neff", out / f"{name}_n{n}.neff")
            print("NEFF", name, n, flush=True)


if __name__ == "__main__":
    main()
