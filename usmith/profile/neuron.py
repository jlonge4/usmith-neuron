"""Thin glue between the loop and Neuron profiling.

Capture and querying are owned by the neuron-agentic-development skills
(neuron-nki-profiling, neuron-nki-profile-querying, neuron-explorer-profile-
schema, neuron-framework-profiling-vllm-neuron). This module only:

* builds the env for a runtime-inspected run,
* turns per-instruction rows (from a profile query) into per-node times using
  the ``<node>::<instr>`` naming convention from ``graph.lower_nki``,
* feeds them to ``entitle.gap``.

Look the table/column names up with the neuron-explorer-profile-schema skill
before writing the query; do not guess them.
"""
from __future__ import annotations

import math
from collections import defaultdict


def _num(v) -> float:
    """Profile numeric cell as float; None and NaN (missing in parquet) count as 0."""
    if v is None:
        return 0.0
    f = float(v)
    return 0.0 if math.isnan(f) else f


def group_rows(rows, classify, start_key="start_ts", end_key="end_ts",
               bytes_key="hbm_read_bytes", write_bytes_key="hbm_write_bytes") -> dict:
    """Group profile instruction rows (dicts) by ``classify(row) -> group | None``.

    Returns group -> {"start", "end" (ns), "span_s", "hbm_read_bytes", "hbm_write_bytes", "rows"}.
    Spans of different groups can overlap: kernels in one NEFF run concurrently."""
    out: dict = {}
    for r in rows:
        g = classify(r)
        if g is None:
            continue
        s, e = float(r[start_key]), float(r[end_key])
        d = out.setdefault(g, {"start": s, "end": e, "hbm_read_bytes": 0.0, "hbm_write_bytes": 0.0, "rows": 0})
        d["start"], d["end"] = min(d["start"], s), max(d["end"], e)
        d["hbm_read_bytes"] += _num(r.get(bytes_key))
        d["hbm_write_bytes"] += _num(r.get(write_bytes_key))
        d["rows"] += 1
    for d in out.values():
        d["span_s"] = (d["end"] - d["start"]) * 1e-9
    return out


def by_source_file(mapping: dict, key: str = "nki_source_location"):
    """Classifier for kernels built from library code (nkilib): the instruction's NKI source file
    names the step-graph node. ``mapping``: source file name -> node, e.g. ``{"qkv_tkg.py": "l0.qkv"}``.
    Rows whose file is not in the mapping are not attributed."""
    def classify(r):
        loc = r.get(key)
        if not isinstance(loc, str):  # None or NaN when the row has no source location
            return None
        return mapping.get(str(loc).rsplit("/", 1)[-1].split(":", 1)[0])
    return classify


def read_instructions(
    profile_dir,
    columns=("start_ts", "end_ts", "nki_source_location", "hbm_read_bytes", "hbm_write_bytes"),
):
    """Rows of the neuron-explorer Instruction table (parquet) in ``profile_dir`` as dicts."""
    import glob

    import pyarrow.parquet as pq  # ty: ignore[import-not-found]  # on the Neuron host only
    files = sorted(glob.glob(f"{profile_dir}/**/Instruction*.parquet", recursive=True))
    if not files:
        raise FileNotFoundError(f"no Instruction*.parquet under {profile_dir}")
    rows = []
    for f in files:
        avail = set(pq.read_schema(f).names)
        cols = [c for c in columns if c in avail]
        rows += pq.read_table(f, columns=cols).to_pylist()
    return rows


def node_times(rows, name_key="name", start_key="start_ns", end_key="end_ns") -> dict:
    """rows: iterable of dicts with an instruction name and start/end timestamps
    (ns). Returns node -> seconds from first to last instruction of that node
    (wall span on the timeline, which is what the step pays)."""
    first, last = {}, defaultdict(float)
    for r in rows:
        name = str(r[name_key])
        if "::" not in name:
            continue
        node = name.split("::", 1)[0]
        s, e = float(r[start_key]), float(r[end_key])
        first[node] = min(first.get(node, s), s)
        last[node] = max(last[node], e)
    return {n: (last[n] - first[n]) * 1e-9 for n in first}
