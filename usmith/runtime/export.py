"""Export what the Rust serving engine's ``nrt`` executor loads: a manifest plus
per-rank resident weight files in device dtype.

Layout written under ``out_dir``::

    manifest.json
    rank{r}/{tensor}.bin        raw little-endian bytes, row-major, device dtype

Every path in the manifest (weight files, NEFFs) is relative to the manifest's directory.
Tensor names are the NEFF's names: ``ident()`` of the program names (``l0.wqkv`` -> ``l0_wqkv``).

``manifest.json``::

    {"tp", "layout", "decode_buckets", "prefill_buckets", "vocab", "eos_id", "tokenizer",
     "programs": {"decode:1": {"neff": path, "inputs": [{name, shape, dtype}],
                               "outputs": [{name, neff_name, shape, dtype}]}},
     "resident": [{"name", "kind": "weight"|"state", "shape", "dtype", "bytes", "files": [per rank or []]}]}

State tensors (the KV cache) have no files: the engine allocates them zeroed.

Per-sequence state (models with Gated DeltaNet layers; optional, Qwen3 manifests have none)::

    {..., "state_slots": S, "prefill_back_pad": true,
     "resident": [..., {"name": "l0_conv_state", "kind": "seq_state", "shape": [S, ...], ...}]}

* ``kind: "seq_state"``: allocated zeroed like ``state``; the leading axis is the state slot. Every
  ``seq_state`` tensor has the same ``S`` (the Rust engine checks), and ``state_slots`` repeats it.
* Slot 0 is scratch (padded decode rows run on it). The engine gives a request one of slots 1..S-1
  from its first prefill chunk until it finishes or is aborted, and zeroes that slot's row of every
  ``seq_state`` tensor on every rank before the first chunk runs. So at most S-1 requests run at once.
* Every step program of such a model reads int32 step inputs ``state_slots`` ``[B]`` (decode and
  mixed: one per decode row, 0 for a padded row) and ``state_slot`` ``[1]`` (prefill and mixed: the
  chunk's sequence). A prefill program that has only ``state_slots`` (prefill:1 running the decode
  NEFF) gets the chunk's slot there.
* Such models always back-pad prefill chunks and get ``seq_lens = [chunk start + real rows]``: rows
  past the real ones must not update the state.
* There is no cross-request prefix reuse: a recurrent state cannot be rebuilt from another request's
  cached KV prefix. A request's later chunks continue its own slot.

``usmith.runtime.export_qwen36`` writes this form for Qwen3.6-35B-A3B (per-rank layouts there).

``export_staged`` writes the multi-NEFF form, where a step is an ordered list of NEFF calls
whose tensors bind to resident tensors, step inputs or activations passed between calls::

    {..., "neffs": {key: path},
     "programs": {"decode:1": {"calls": [{"neff": key, "bind": {neff_name: step_name}}],
                               "paged_kv": {"heads", "page_size"}},
                  "prefill:1": {"same_as": "decode:1"}}}

(rust/usmith-serve/src/executor/staged.rs has the binding rules.)
The engine binds NEFF tensors by the names the NEFF reports; a state tensor the
step kernel returns appears as ``<name>.must_alias_input`` plus output ``<name>``
and is updated in place (see rust/usmith-serve/src/executor/nrt.rs).
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..graph.lower_nki import ident, neff_output_name

DTYPE_BYTES = {"bf16": 2, "fp16": 2, "fp32": 4, "int32": 4, "fp8": 1, "int8": 1, "uint8": 1}


def _np_dtype(dt: str):
    if dt == "bf16":
        import ml_dtypes
        return ml_dtypes.bfloat16
    if dt == "fp8":
        import ml_dtypes
        return ml_dtypes.float8_e4m3
    return {"fp16": np.float16, "fp32": np.float32, "int32": np.int32, "int8": np.int8}[dt]


def _io(prog, kind: str) -> list:
    ts = [t for t in prog.tensors.values() if t.kind == kind]
    io = [{"name": ident(t.name), "shape": list(t.shape), "dtype": t.dtype} for t in ts]
    if kind == "output":
        for i, d in enumerate(io):
            d["neff_name"] = neff_output_name(i)
    return io


def export(campaign, programs: dict, weights_by_rank: list, out_dir, neff_dir=None, vocab=None,
           eos_id=None, tokenizer=None) -> dict:
    out = Path(out_dir)
    neff_dir = Path(neff_dir) if neff_dir else out
    tp = len(weights_by_rank)
    any_prog = next(iter(programs.values()))
    resident = []
    for t in any_prog.tensors.values():
        if t.kind not in ("weight", "state"):
            continue
        nbytes = int(np.prod(t.shape)) * DTYPE_BYTES[t.dtype]
        files = []
        if t.kind == "weight":
            for r, w in enumerate(weights_by_rank):
                a = np.ascontiguousarray(np.asarray(w[t.name]).astype(_np_dtype(t.dtype)))
                if tuple(a.shape) != tuple(t.shape):
                    raise ValueError(f"rank {r} weight {t.name}: shape {a.shape} != program {t.shape}")
                rel = f"rank{r}/{t.name}.bin"
                (out / f"rank{r}").mkdir(parents=True, exist_ok=True)
                a.tofile(out / rel)
                files.append(rel)
        resident.append({"name": ident(t.name), "kind": t.kind, "shape": list(t.shape), "dtype": t.dtype,
                         "bytes": nbytes, "files": files})
    progs = {}
    for (phase, bucket), p in programs.items():
        neff = os.path.relpath((neff_dir / f"step_{phase}_{bucket}.neff").resolve(), out.resolve())
        progs[f"{phase}:{bucket}"] = {"neff": neff,
                                      "inputs": _io(p, "input"), "outputs": _io(p, "output")}
    manifest = {"tp": tp, "layout": asdict(campaign.layout), "decode_buckets": campaign.decode_buckets(),
                "prefill_buckets": campaign.prefill_buckets(), "vocab": vocab, "eos_id": eos_id,
                "tokenizer": tokenizer, "programs": progs, "resident": resident}
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


def _write_resident(out: Path, weights: dict, dtypes: dict, state: dict) -> list:
    return _write_resident_tp(out, [weights], dtypes, state, tp=1)


def _write_resident_tp(out: Path, weights_by_rank: list, dtypes: dict, state: dict, tp: int) -> list:
    """Write per-rank weight files and return the resident tensor list for the manifest."""
    resident = []
    for r in range(tp):
        (out / f"rank{r}").mkdir(parents=True, exist_ok=True)
    for name in weights_by_rank[0]:
        dt = dtypes[name]
        np_dt = np.uint8 if dt == "uint8" else _np_dtype(dt)
        files = []
        for r, w in enumerate(weights_by_rank):
            a = np.ascontiguousarray(np.asarray(w[name]).astype(np_dt))
            rel = f"rank{r}/{name}.bin"
            a.tofile(out / rel)
            files.append(rel)
        # Use rank-0 shape/bytes as the reference (all ranks must match for TP1; for TP>1
        # the Rust executor uses per-rank file sizes, so we record rank-0's shape/bytes and
        # the executor reads each file by its own length).
        a0 = np.ascontiguousarray(np.asarray(weights_by_rank[0][name]).astype(np_dt))
        resident.append({"name": name, "kind": "weight", "shape": list(a0.shape), "dtype": dt,
                         "bytes": a0.nbytes, "files": files})
    for name, (shape, dt) in state.items():
        resident.append({"name": name, "kind": "state", "shape": list(shape), "dtype": dt,
                         "bytes": int(np.prod(shape)) * DTYPE_BYTES[dt], "files": []})
    return resident


def export_staged(out_dir, weights: dict, dtypes: dict, state: dict, neffs: dict, calls: list, layout: dict,
                  paged_kv: dict | None = None, buckets=(1,), vocab=None, eos_id=None, tokenizer=None,
                  tp: int = 1, extra_rank_weights: list | None = None) -> dict:
    """Multi-NEFF manifest for the nrt executor.

    ``weights``: rank-0 weight dict (written in ``dtypes[name]``).
    ``state``: name -> (shape, dtype), allocated zeroed by the engine.
    ``tp``: tensor-parallelism degree.  When >1, provide ``extra_rank_weights``
      (a list of dicts for ranks 1..tp-1); each dict must have the same keys as
      ``weights``.  Resident tensors will get ``tp`` file entries.
    """
    out = Path(out_dir)
    calls_used = {c["neff"] for c in calls}
    if calls_used - set(neffs):
        raise KeyError(f"calls use NEFFs with no path: {sorted(calls_used - set(neffs))}")
    # Validate per-call ranks: when set, every call's ranks must equal the manifest tp.
    # A call missing 'ranks' or ranks=0 means "use the global tp", which is always valid.
    for c in calls:
        r = c.get("ranks", 0)
        if r and r != tp:
            raise ValueError(
                f"call '{c['neff']}' has ranks={r} but manifest tp={tp}; "
                "set ranks=tp or omit ranks"
            )
    progs = {}
    for b in buckets:
        progs[f"decode:{b}"] = {"calls": calls, **({"paged_kv": paged_kv} if paged_kv else {})}
        progs[f"prefill:{b}"] = {"same_as": f"decode:{b}"}
    # Build per-rank weight list (rank 0 is ``weights``, ranks 1..tp-1 from extra_rank_weights).
    all_rank_weights = [weights] + (list(extra_rank_weights) if extra_rank_weights else [])
    if len(all_rank_weights) != tp:
        raise ValueError(f"tp={tp} but got {len(all_rank_weights)} rank weight dicts")
    resident = _write_resident_tp(out, all_rank_weights, dtypes, state, tp)
    manifest = {"tp": tp, "layout": {"tp": tp, **layout}, "decode_buckets": list(buckets),
                "prefill_buckets": list(buckets), "vocab": vocab, "eos_id": eos_id, "tokenizer": tokenizer,
                "neffs": neffs, "programs": progs, "resident": resident}
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest
