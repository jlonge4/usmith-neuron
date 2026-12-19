"""Compile one Qwen4 step program to a NEFF with the export's tensor names and shapes (Neuron host).

    python -m engines.qwen4_35b_a3b.build_neffs <export_dir> decode1|decode8|prefill1024|prefill1024rows|mixed8 [--layers N]

The entry kernel comes from ``kernels/step.py`` for the checkpoint's layer kinds (the first N with
``--layers``; PLE on layer index 1 when it is included). ``nki.multi_rank_execute`` compiles it and runs it
once on zero inputs (TP8: lease the cores and hold the device lock); the NEFF is copied to
``<export_dir>/neff/step_<key>[_L<N>].neff``. Zero inputs are ``np.zeros`` (untouched pages), shared by the
ranks, so host memory stays at the program's own size.

When the manifest has an ``mm`` section (``export.export_qwen4(..., mm=...)``, image prompts), the programs
are built with ``vision=True`` (``kernels/step.py``): host rotary rows and the encoder-cache splice.
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

TP = 8
ROT = 64  # rotary dims of the text attention (engines.qwen3_6_35b_a3b.export.ROTARY)


def main(argv=None):
    import ml_dtypes
    import nki

    from engines.qwen4_35b_a3b.kernels.step import (
        decode_source,
        load,
        mixed_source,
        prefill_source,
    )

    ap = argparse.ArgumentParser()
    ap.add_argument("export_dir")
    ap.add_argument("program")
    ap.add_argument("--layers", type=int)
    ap.add_argument("--chunk", type=int, default=1024)
    o = ap.parse_args(argv)
    ex = Path(o.export_dir).resolve()
    man = json.loads((ex / "manifest.json").read_text())
    cfg = json.loads(((ex / man["ple"]["model_path"]).resolve() / "config.json").read_text())
    lt = cfg.get("text_config", cfg)["layer_types"]
    kinds = ["g" if t == "linear_attention" else "a" for t in lt][: o.layers or len(lt)]
    ple = tuple(i for i in (1,) if i < len(kinds))
    res = {r["name"]: r for r in man["resident"]}
    DT = {"bf16": ml_dtypes.bfloat16, "fp32": np.float32, "int32": np.int32}
    P = man["layout"]["page_size"] * man["layout"]["max_pages_per_seq"]
    C = o.chunk
    gen = ex / "gen"
    gen.mkdir(exist_ok=True)
    name = o.program
    tag = f"_L{o.layers}" if o.layers else ""
    i32 = np.int32
    vision = "mm" in man
    f32 = np.float32
    R = ROT // 2
    if name.startswith("decode"):
        B = int(name[6:])
        k = load(decode_source(kinds, B, P, ple, vision=vision), gen / f"q4_decode{B}{tag}.py")
        step = {"tokens": (B,), "positions": (B,), "slots": (B,), "prior_rows": (B, P), "prior_used": (B,),
                "state_slots": (B,), "ple_rows": ((B, 2048), ml_dtypes.bfloat16),
                "rope_cos": ((B, R), f32), "rope_sin": ((B, R), f32)}
        key = f"decode_{B}"
    elif name.startswith("mixed"):
        B = int(name[5:])
        k = load(mixed_source(kinds, C, B, P, P, ple, vision=vision), gen / f"q4_mixed{B}{tag}.py")
        step = {"tokens_c": (C,), "positions_c": (C,), "chunk_len": (1, 1), "slots_c": (C,), "prior_rows": (P,),
                "prior_used": (1,), "state_slot": (1,), "tokens_d": (B,), "positions_d": (B,), "slots_d": (B,),
                "prior_rows_d": (B, P), "prior_used_d": (B,), "state_slots": (B,),
                "ple_rows": ((C + B, 2048), ml_dtypes.bfloat16), "image_slots_c": (C,),
                "rope_cos_c": ((C, R), f32), "rope_sin_c": ((C, R), f32), "rope_cos_d": ((B, R), f32),
                "rope_sin_d": ((B, R), f32)}
        key = f"mixed_{B}"
    else:
        rows = name.endswith("rows")  # prefill1024rows: the logits gate's variant (x of every row)
        C = int(name[7:].removesuffix("rows"))
        k = load(prefill_source(kinds, C, P, ple, all_rows=rows, vision=vision),
                 gen / f"q4_prefill{C}{'rows' if rows else ''}{tag}.py")
        step = {"tokens": (C,), "positions": (C,), "slots": (C,), "chunk_len": (1, 1), "prior_rows": (P,),
                "prior_used": (1,), "state_slot": (1,), "ple_rows": ((C, 2048), ml_dtypes.bfloat16),
                "image_slots": (C,), "rope_cos": ((C, R), f32), "rope_sin": ((C, R), f32)}
        key = f"prefill_{C}" + ("_rows" if rows else "")
    fn = getattr(k, "func", None) or getattr(k, "fn", None) or k
    args = []
    for n in inspect.signature(fn).parameters:
        if n in step:
            s = step[n]
            # a step entry is either a shape (int32) or a (shape, dtype) pair
            shape, dt = (s, i32) if all(isinstance(v, int) for v in s) else s  # ty: ignore[invalid-assignment]
            a = np.zeros(shape, dt)  # ty: ignore[no-matching-overload]
            if n == "chunk_len":
                a[...] = 1  # a zero length reads row -1
            args.append(a)
        else:
            r = res[n]
            args.append(np.zeros(r["shape"], DT[r["dtype"]]))
    key += tag
    out = ex / "cmp" / key
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    os.environ["NKI_ARTIFACTS_DIR"] = str(out)
    t = time.time()
    try:
        nki.multi_rank_execute(k, world_size=TP, per_rank_inputs=[(tuple(args), {}) for _ in range(TP)])
    except Exception:
        if not (out / "kernel.neff").exists():
            raise
    dst = ex / "neff"
    dst.mkdir(exist_ok=True)
    shutil.copy(out / "kernel.neff", dst / f"step_{key}.neff")
    print("NEFF", key, (out / "kernel.neff").stat().st_size, "bytes", round(time.time() - t), "s")


if __name__ == "__main__":
    main()
