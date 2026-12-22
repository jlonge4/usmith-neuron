"""Compile one Qwen3.6 step program to a NEFF with the export's tensor names and shapes (trn2 device host).

    python -m engines.qwen3_6_35b_a3b.build_neffs <export_dir> decode1|decode8|prefill1024|mixed8
        [--layers N] [--impl ragged|split] [--moe gather|tkg] [--model-path <hf dir>]
    python -m engines.qwen3_6_35b_a3b.build_neffs <export_dir> manifest [--mixed ragged|split] [--moe gather|tkg]
        [--out manifest_serve.json]

``<export_dir>`` is the output of ``usmith export campaigns/qwen3.6-35b-a3b --model-path <hf dir> -o <dir>``
(``usmith/runtime/export_qwen36.py``). The entry kernel comes from ``kernels/step.py`` (decode),
``kernels/prefill.py`` (prefill) or ``kernels/mixed_step.py`` (mixed) for the checkpoint's layer kinds (the
first N with ``--layers``), at the manifest program's bucket and ``paged_kv.prior`` (page_size x
max_pages_per_seq, 4096 for the campaign layout). Every entry argument is a manifest resident (zeros of its
shape and dtype) or a step input the executor writes (``rust/usmith-serve/src/executor/staged.rs``; zeros at
the shape the program reads, chunk_len 1, chunk positions 0..C-1). The arrays are shared by the 8 ranks, so
host memory stays at one copy of the program's tensors (np.zeros pages are not touched before the runtime
copies them). ``nki.multi_rank_execute`` compiles and runs the program once (TP8: lease the cores and hold
the device lock); the NEFF is copied to ``<export_dir>/neff/step_<key>.neff``, the name in the manifest's
``neffs``.

Variants that coexist with the default NEFFs: ``--impl split`` writes ``step_mixed_<B>_split.neff``,
``--moe tkg`` writes ``step_decode_<B>_tkg.neff``, ``--layers N`` adds ``_L<N>`` (a reduced program for
nrt_time_tp / numerics checks; the serving manifest stays 40-layer). The ``manifest`` command writes a
serving manifest next to ``manifest.json`` with only the programs whose NEFFs exist (the export lists
prefill:2048/3072 too), the buckets trimmed to match, and ``--mixed split`` / ``--moe tkg`` pointing those
programs at the variant NEFFs.
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import re
import shutil
import time
from pathlib import Path

import numpy as np

TP = 8
PROGRAM = re.compile(r"^(decode|prefill|mixed)(\d+)$")


def _dtypes() -> dict:
    import ml_dtypes
    return {"bf16": ml_dtypes.bfloat16, "fp32": np.float32, "int32": np.int32}


def layer_kinds(man: dict, model_path=None) -> list[str]:
    """Layer kinds ("g" DeltaNet, "a" attention) of the export: from the checkpoint's config.json
    ``layer_types`` (``--model-path``, else the directory of the manifest's tokenizer) and checked against
    the exported layer tensors (``l{i}_w_in`` DeltaNet, ``l{i}_w_qkv`` attention); the tensors alone when no
    config.json is found."""
    names = {r["name"] for r in man["resident"]}
    n = 0
    while f"l{n}_ln1" in names:
        n += 1
    if not n:
        raise SystemExit("manifest has no l0_ln1: not a Qwen3.6 step export")
    from_res = []
    for i in range(n):
        g, a = f"l{i}_w_in" in names, f"l{i}_w_qkv" in names
        if g == a:
            raise SystemExit(f"manifest layer {i}: expected exactly one of l{i}_w_in / l{i}_w_qkv")
        from_res.append("g" if g else "a")
    cfg_dir = Path(model_path) if model_path else (Path(man["tokenizer"]).parent if man.get("tokenizer") else None)
    if cfg_dir is None or not (cfg_dir / "config.json").exists():
        if model_path:
            raise SystemExit(f"{cfg_dir}/config.json not found")
        return from_res
    cfg = json.loads((cfg_dir / "config.json").read_text())
    lt = cfg.get("text_config", cfg)["layer_types"]
    kinds = ["g" if t == "linear_attention" else "a" for t in lt]
    if kinds != from_res:
        raise SystemExit(f"config.json layer_types {''.join(kinds)} != exported layers {''.join(from_res)}")
    return kinds


def step_inputs(kind: str, B: int, C: int, P: int, W: int) -> dict:
    """Every step input a ``kind`` program can declare, at the shapes the executor writes (int32):
    decode B rows, prefill C chunk rows, mixed C chunk rows + B decode rows; P prior rows, W pages per
    sequence. chunk_len is 1 (a zero length reads row -1); chunk positions are 0..C-1 (a fresh one-token
    chunk, back-padded as the engine does); every other value is 0 (slot / page / state slot 0: scratch)."""
    z = lambda *s: np.zeros(s, np.int32)
    if kind == "decode":
        return {"tokens": z(B), "positions": z(B), "slots": z(B), "prior_rows": z(B, P), "prior_used": z(B),
                "state_slots": z(B)}
    one = np.ones((1, 1), np.int32)
    pos = np.arange(C, dtype=np.int32)
    if kind == "prefill":
        return {"tokens": z(C), "positions": pos, "chunk_len": one, "slots": z(C), "prior_rows": z(P),
                "prior_used": z(1), "state_slot": z(1)}
    if kind == "mixed":
        return {"tokens_c": z(C), "positions_c": pos, "chunk_len": one, "slots_c": z(C), "prior_rows": z(P),
                "prior_used": z(1), "state_slot": z(1), "tokens_d": z(B), "positions_d": z(B), "slots_d": z(B),
                "prior_rows_d": z(B, P), "prior_used_d": z(B), "state_slots": z(B),
                "block_table": z(1, W), "block_tables": z(B, W)}
    raise ValueError(kind)


def entry_names(kernel) -> list[str]:
    fn = getattr(kernel, "func", None) or getattr(kernel, "fn", None) or kernel
    return list(inspect.signature(fn).parameters)


def entry_args(names, step: dict, resident: dict) -> list:
    """The argument list for entry parameters ``names``: a manifest resident -> zeros of its shape and
    dtype; else a step input -> ``step[name]``. Anything else is an error naming the parameter."""
    dt = None
    args = []
    for n in names:
        if n in resident:
            r = resident[n]
            dt = dt or _dtypes()
            if r["dtype"] not in dt:
                raise SystemExit(f"entry parameter {n}: resident dtype {r['dtype']} not handled")
            args.append(np.zeros(r["shape"], dt[r["dtype"]]))
        elif n in step:
            args.append(step[n])
        else:
            hint = " (re-export with nkilib importable)" if n == "mask_pack" else ""
            raise SystemExit(f"entry parameter {n!r} is neither a manifest resident nor a step input{hint}")
    return args


def prepare(ex: Path, man: dict, program: str, *, layers=None, impl=None, moe="gather", model_path=None):
    """(kernel, args, key) for ``program`` of export ``ex``; key names the NEFF (``step_<key>.neff``)."""
    m = PROGRAM.match(program)
    if not m:
        raise SystemExit(f"program {program!r}: expected decode<B>, prefill<C> or mixed<B>")
    kind, n = m.group(1), int(m.group(2))
    pkey = f"{kind}:{n}"
    if pkey not in man["programs"]:
        raise SystemExit(f"manifest has no program {pkey} (has {sorted(man['programs'])})")
    if impl and kind != "mixed":
        raise SystemExit("--impl applies to mixed programs only")
    if moe != "gather" and kind != "decode":
        raise SystemExit("--moe applies to decode programs only (prefill and mixed use moe_prefill)")
    kv = man["programs"][pkey]["paged_kv"]
    lay = man["layout"]
    P, W = int(kv["prior"]), int(lay["max_pages_per_seq"])
    if kv["page_size"] != 32 or kv.get("heads", 1) != 1:
        raise SystemExit(f"{pkey}: paged_kv {kv}: the kernels take page_size 32, one KV head per rank")
    if man["tp"] != TP:
        raise SystemExit(f"manifest tp {man['tp']}: the kernels are TP{TP}")
    kinds = layer_kinds(man, model_path)[: layers or None]
    gen = ex / "gen"
    gen.mkdir(exist_ok=True)
    key = pkey.replace(":", "_")
    if kind == "decode":
        from engines.qwen3_6_35b_a3b.kernels import step
        step.MOE_IMPL = moe  # read by moe_block at trace time
        k = step.load_step(kinds, n, P, gen)
        B, C = n, 0
        key += "" if moe == "gather" else f"_{moe}"
    elif kind == "prefill":
        from engines.qwen3_6_35b_a3b.kernels import prefill
        k = prefill.load_prefill(kinds, n, P, gen)
        B, C = 0, n
    else:
        from engines.qwen3_6_35b_a3b.kernels import mixed_step
        impl = impl or mixed_step.MIXED_IMPL
        B, C = n, int(kv["chunk"])
        k = mixed_step.load_mixed(kinds, C, B, P, P, gen, impl=impl)
        key += "" if impl == "ragged" else f"_{impl}"
    if layers:
        key += f"_L{layers}"
    res = {r["name"]: r for r in man["resident"]}
    return k, entry_args(entry_names(k), step_inputs(kind, B, C, P, W), res), key


def neff_path(ex: Path, man: dict, key: str) -> Path:
    """Where the NEFF of ``key`` goes: the manifest's ``neffs`` entry for a default program, else beside it."""
    return ex / man["neffs"].get(key, f"neff/step_{key}.neff")


def build(ex: Path, man: dict, program: str, **kw) -> Path:
    import nki
    k, args, key = prepare(ex, man, program, **kw)
    out = ex / "cmp" / key
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    os.environ["NKI_ARTIFACTS_DIR"] = str(out)
    t = time.time()
    shared = tuple(args)  # one set of arrays for every rank
    try:
        nki.multi_rank_execute(k, world_size=TP, per_rank_inputs=[(shared, {}) for _ in range(TP)])
    except Exception as e:  # the compile may succeed and the one run fail; keep the NEFF then
        if not (out / "kernel.neff").exists():
            raise
        print(f"run after compile failed ({type(e).__name__}: {str(e)[:300]}); NEFF kept")
    dst = neff_path(ex, man, key)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(out / "kernel.neff", dst)
    print("NEFF", key, dst, dst.stat().st_size, "bytes", round(time.time() - t), "s")
    return dst


def serve_manifest(ex: Path, man: dict, mixed: str = "ragged", moe: str = "gather") -> dict:
    """``man`` with only the programs whose NEFFs exist under ``ex`` (variants per ``mixed`` / ``moe``)
    and the buckets trimmed to them."""
    m = json.loads(json.dumps(man))
    neffs, progs = {}, {}
    for pkey, p in man["programs"].items():
        kind = pkey.split(":")[0]
        nk = p["calls"][0]["neff"]
        rel = man["neffs"][nk]
        if kind == "mixed" and mixed != "ragged":
            rel = f"neff/step_{nk}_{mixed}.neff"
        if kind == "decode" and moe != "gather":
            rel = f"neff/step_{nk}_{moe}.neff"
        if (ex / rel).exists():
            neffs[nk], progs[pkey] = rel, p
    m["neffs"], m["programs"] = neffs, progs
    m["decode_buckets"] = sorted(int(k.split(":")[1]) for k in progs if k.startswith("decode:"))
    m["prefill_buckets"] = sorted(int(k.split(":")[1]) for k in progs if k.startswith("prefill:"))
    if not any(k.startswith("mixed:") for k in progs):
        m["mixed_chunk"] = None
    if not m["decode_buckets"] or not m["prefill_buckets"]:
        raise SystemExit(f"no decode or no prefill NEFF under {ex}/neff (have {sorted(progs)})")
    return m


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("export_dir")
    ap.add_argument("program", help="decode1|decode8|prefill1024|mixed8|manifest")
    ap.add_argument("--layers", type=int, help="build the first N layers only (step_<key>_L<N>.neff)")
    ap.add_argument("--impl", choices=("ragged", "split"), help="mixed program mixers (default: USMITH_Q36_MIXED, else ragged)")
    ap.add_argument("--moe", choices=("gather", "tkg"), default="gather", help="decode MoE path")
    ap.add_argument("--model-path", help="HF checkpoint dir (config.json layer_types); default: the tokenizer's dir")
    ap.add_argument("--mixed", choices=("ragged", "split"), default="ragged", help="manifest: mixed NEFF variant")
    ap.add_argument("--out", default="manifest_serve.json", help="manifest: file name inside export_dir")
    o = ap.parse_args(argv)
    ex = Path(o.export_dir).resolve()
    man = json.loads((ex / "manifest.json").read_text())
    if o.program == "manifest":
        m = serve_manifest(ex, man, o.mixed, o.moe)
        (ex / o.out).write_text(json.dumps(m, indent=1))
        print("wrote", ex / o.out, "programs", sorted(m["programs"]), "neffs", m["neffs"])
        return
    build(ex, man, o.program, layers=o.layers, impl=o.impl, moe=o.moe, model_path=o.model_path)


if __name__ == "__main__":
    main()
