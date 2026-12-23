"""The Rust server's manifest (``rust/usmith-serve``, nrt executor) for an export.py output and the step NEFFs.

export.py writes the per-rank weights and a weights-only ``manifest.json``. This adds what ``usmith-serve
--manifest`` needs and writes ``serve_manifest.json`` next to it:

* ``programs`` / ``neffs``: decode:B, prefill:C and mixed:B (the engine runs one mixed program, at the
  largest decode bucket) from ``NEFFS/<phase>_<bucket>_Lall/kernel.neff``, or, for a step built as segments
  (``segments.py build``: ``<phase>_<bucket>_plan.json`` and ``<phase>_<bucket>_G<g>/kernel.neff``), one call
  per segment with its ``bind`` map; each binds the NEFF's returned
  outputs (``output_<i>``) to program names; a mixed program's chunk token is bound as ``next_tokens``;
* the per-sequence state (window ring, compressed KV, index keys, pooling state) as ``seq_state``
  ``[state_slots, ...]`` tensors, and ``state_slots``;
* ``engram_row0`` (and its ``_dec`` / ``_chunk`` copies for mixed): each rank's first engram table row per
  engram layer, as per-rank resident files ``rank{r}/engram_row0.bin``;
* ``slot_rows.engram``: the n-gram hash tables (``engram_hash.json``, ``engram_tables.py``) the server hashes
  every row's token history with; ``layout``, buckets, vocab, eos, tokenizer, ``prefill_back_pad``.

    python -m engines.deepseek_v4_1_flash.serve_manifest --export EXP --neffs NEFFS --ckpt CKPT [--prefill-via-decode]

``--prefill-via-decode``: drop the prefill and mixed programs and run every prompt token by token through
decode:1 (``prefill:1`` = ``same_as`` decode:1; one decode step per prompt token).
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np


def _opts_key(opts: str) -> dict:
    """The options that change weights (ar_wire changes only the all-reduce)."""
    d = dict(kv.split("=", 1) for kv in opts.split(",") if kv)
    d.pop("ar_wire", None)
    return d


def _discover_extra_prefill(neffs: Path, known: list[int]) -> list[int]:
    """Find built prefill buckets under ``neffs`` beyond campaign.yaml (e.g. monolithic ``prefill_128_Lall``
    or segmented ``prefill_128_plan.json``) so smaller chunk buckets can be served without editing campaign.yaml."""
    if not neffs.is_dir():
        return []
    found: set[int] = set()
    for p in neffs.iterdir():
        m = re.fullmatch(r"prefill_(\d+)_Lall", p.name)
        if m and (p / "kernel.neff").exists():
            found.add(int(m.group(1)))
            continue
        m = re.fullmatch(r"prefill_(\d+)_plan\.json", p.name)
        if m and p.is_file():
            found.add(int(m.group(1)))
    return sorted(found - set(known))


def _segmented(key, phase, bucket, neffs: Path, out: Path):
    """(neffs, program, full program) of a step built as segments (``<phase>_<bucket>_plan.json`` and
    ``<phase>_<bucket>_G<g>/``), or None if a group's NEFF is missing. Each group's NEFF must have been built
    from the segment structure the plan gives now (canonical hash in its build.json)."""
    from engines.deepseek_v4_1_flash import segments as S
    pj = json.loads((neffs / f"{phase}_{bucket}_plan.json").read_text())
    layers = None if _LAYERS[0] is None else _LAYERS[0]
    p, parts, gs, calls = S.plan(phase, bucket, layers, pj["opts"], pj["rule"])
    nf = {}
    for g, ks in enumerate(gs):
        d = S.neff_dir(neffs, phase, bucket, g)
        if not (d / "kernel.neff").exists():
            return None
        bj = json.loads((d / "build.json").read_text())
        if bj.get("canon") != S.canon_hash(parts[ks[0]]):
            raise SystemExit(f"{d}: built from another segment structure ({bj.get('canon')})")
        nf[f"{phase}_{bucket}_G{g}"] = os.path.relpath((d / "kernel.neff").resolve(), out.resolve())
    prog = {"calls": [{"neff": f"{phase}_{bucket}_G{g}", "bind": b} for g, b in calls], "build_opts": pj["opts"],
            "segments": [q.meta["layers"] for q in parts]}
    return nf, prog, p


_LAYERS = [None]  # the export's layer subset, for _segmented (set by serve_manifest)


def programs_for(campaign_buckets, neffs: Path, out: Path, build):
    """(neffs, programs, built programs by key, missing) for the step NEFFs found under ``neffs``."""
    from usmith.runtime.export import _io
    dec, pre, mixed = campaign_buckets
    keys = [(f"decode:{b}", "decode", b) for b in dec] + [(f"prefill:{c}", "prefill", c) for c in pre]
    if mixed:
        b, c = max(mixed)
        keys.append((f"mixed:{b}", "mixed", f"{b}x{c}"))
    nf, progs, built, missing = {}, {}, {}, []
    for key, phase, bucket in keys:
        d = neffs / f"{phase}_{bucket}_Lall"
        if (neffs / f"{phase}_{bucket}_plan.json").exists():  # segmented step (segments.py build)
            got = _segmented(key, phase, bucket, neffs, out)
            if got is None:
                missing.append(key)
                continue
            nf.update(got[0])
            progs[key], built[key] = got[1], got[2]
            continue
        if not (d / "kernel.neff").exists():
            missing.append(key)
            continue
        p = build(phase, bucket)
        bind = {}
        for o in _io(p, "output"):
            name = {"next_tokens_chunk": "next_tokens"}.get(o["name"], o["name"])
            bind[o["neff_name"]] = name
        nk = key.replace(":", "_")
        nf[nk] = os.path.relpath((d / "kernel.neff").resolve(), out.resolve())
        progs[key] = {"calls": [{"neff": nk, "bind": bind}]}
        bj = d / "build.json"
        if bj.exists():
            progs[key]["build_opts"] = json.loads(bj.read_text()).get("opts")
        built[key] = p
    return nf, progs, built, missing


def via_decode(nf: dict, progs: dict, missing: list) -> None:
    """``--prefill-via-decode``: prompts run token by token through decode:1 (``prefill:1`` is ``same_as``
    decode:1, so nothing is loaded twice); the prefill and mixed programs are dropped (and not read)."""
    if "decode:1" not in progs:
        raise SystemExit("--prefill-via-decode needs the decode:1 program")
    for k in [k for k in progs if k.startswith(("prefill:", "mixed:"))]:
        del progs[k]
        missing.append(f"{k} (dropped: --prefill-via-decode)")
    used = {c["neff"] for pr in progs.values() for c in pr.get("calls", [])}
    for k in [k for k in nf if k not in used]:
        del nf[k]
    progs["prefill:1"] = {"same_as": "decode:1"}


def serve_manifest(export_dir, neffs_dir, ckpt, out_name="serve_manifest.json", engram=True,
                   prefill_via_decode=False, prefill_buckets=None) -> dict:
    from engines.deepseek_v4_1_flash.build_step import CAMPAIGN, build_program
    from engines.deepseek_v4_1_flash.config import DSV41_FLASH as cfg
    from engines.deepseek_v4_1_flash.model import state_slots
    from usmith.campaign import load
    from usmith.graph.lower_nki import ident
    from usmith.runtime.export import DTYPE_BYTES
    exp = Path(export_dir)
    man = json.loads((exp / "manifest.json").read_text())
    tp, opts = man["tp"], man["opts"]
    layers = None if man.get("layers", "all") == "all" else [int(x) for x in str(man["layers"]).split(",")]
    if layers is not None:
        print(f"serve_manifest: the export has layers {layers} only (a test model, not the full one)")
    c = load(CAMPAIGN)
    lay = c.layout
    S = state_slots(lay, c.decode_buckets())
    mixed = [(int(m["batch"]), int(m["chunk"])) for m in c.cfg.get("buckets", {}).get("mixed", [])]

    def build(phase, bucket):
        return build_program(phase, bucket, layers, opts, rank=0)

    _LAYERS[0] = layers
    neffs_p = Path(neffs_dir)
    pre_buckets = (sorted({int(x) for x in prefill_buckets}) if prefill_buckets is not None
                   else sorted(set(c.prefill_buckets()) | set(_discover_extra_prefill(neffs_p, c.prefill_buckets()))))

    nf, progs, built, missing = programs_for((c.decode_buckets(), pre_buckets, mixed), neffs_p, exp, build)
    if not progs:
        raise SystemExit(f"no *_Lall/kernel.neff under {neffs_dir}")
    if prefill_via_decode:
        via_decode(nf, progs, missing)
        built = {k: v for k, v in built.items() if k in progs}
    for k, pr in progs.items():
        bo = pr.get("build_opts")  # (None for a same_as alias)
        if bo is not None and _opts_key(bo) != _opts_key(opts):
            raise SystemExit(f"{k}: NEFF built with {bo}, export has {opts}")

    resident = [{k: r[k] for k in ("name", "kind", "shape", "dtype", "bytes", "files")} for r in man["resident"]]
    have = {r["name"] for r in resident}
    # per-sequence state, and the per-rank engram_row0 inputs, from the programs
    rows_per_rank = [-(-R // tp) for R in cfg.engram_rows]
    row0_files = []
    for r in range(tp):
        f = f"rank{r}/engram_row0.bin"
        (exp / f).parent.mkdir(parents=True, exist_ok=True)
        np.array([r * n for n in rows_per_rank], np.int32).tofile(exp / f)
        row0_files.append(f)
    for p in built.values():
        for name, t in p.tensors.items():
            n = ident(name)
            if n in have:
                continue
            nbytes = int(np.prod(t.shape)) * DTYPE_BYTES[t.dtype]
            if t.kind == "state":
                if t.shape[0] != S:
                    raise ValueError(f"state {name} {t.shape}: leading axis is not the {S} state slots")
                resident.append({"name": n, "kind": "seq_state", "shape": list(t.shape), "dtype": t.dtype,
                                 "bytes": nbytes, "files": []})
            elif t.kind == "input" and n.startswith("engram_row0"):
                resident.append({"name": n, "kind": "weight", "shape": list(t.shape), "dtype": t.dtype,
                                 "bytes": nbytes, "files": row0_files})
            else:
                continue
            have.add(n)
    cfgj = json.loads((Path(ckpt) / "config.json").read_text())
    tok = Path(ckpt) / "tokenizer.json"
    sm = {"model": "deepseek_v4_1_flash", "tp": tp, "opts": opts, "layers": man.get("layers", "all"),
          "layout": {"page_size": lay.page_size, "num_pages": S * lay.max_pages_per_seq,
                     "max_pages_per_seq": lay.max_pages_per_seq},
          "decode_buckets": sorted(int(k.split(":")[1]) for k in progs if k.startswith("decode:")),
          "prefill_buckets": sorted(int(k.split(":")[1]) for k in progs if k.startswith("prefill:")),
          "vocab": cfg.vocab, "eos_id": cfgj.get("eos_token_id"),
          "tokenizer": str(tok.resolve()) if tok.exists() else None,
          "prefill_back_pad": True, "state_slots": S,
          "mixed_chunk": max(mixed)[1] if any(k.startswith("mixed:") for k in progs) else None,
          "slot_rows": {}, "neffs": nf, "programs": progs, "resident": resident, "missing_programs": missing}
    if engram:
        from engines.deepseek_v4_1_flash import engram_tables
        (exp / "engram_hash.json").write_text(json.dumps(engram_tables.tables(ckpt)))
        sm["slot_rows"]["engram"] = "engram_hash.json"
    (exp / out_name).write_text(json.dumps(sm, indent=1))
    return sm


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--export", required=True, help="export.py output directory")
    ap.add_argument("--neffs", required=True, help="directory with <phase>_<bucket>_Lall/kernel.neff")
    ap.add_argument("--ckpt", required=True, help="checkpoint dir: config.json, tokenizer.json, inference/config.json")
    ap.add_argument("--out-name", default="serve_manifest.json")
    ap.add_argument("--prefill-buckets", default=None,
                    help="comma-separated prefill chunk buckets to bind (default: campaign buckets + discovered NEFFs)")
    ap.add_argument("--prefill-via-decode", action="store_true",
                    help="no prefill / mixed programs: prompts run token by token through decode:1")
    a = ap.parse_args(argv)
    pb = [int(x) for x in a.prefill_buckets.split(",") if x] if a.prefill_buckets else None
    sm = serve_manifest(a.export, a.neffs, a.ckpt, a.out_name, prefill_via_decode=a.prefill_via_decode,
                        prefill_buckets=pb)
    print(json.dumps({"manifest": str(Path(a.export) / a.out_name), "programs": sorted(sm["programs"]),
                      "missing": sm["missing_programs"], "resident": len(sm["resident"]),
                      "state_slots": sm["state_slots"]}))


if __name__ == "__main__":
    main()
