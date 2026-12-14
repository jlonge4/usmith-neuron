"""Step timelines from a neuron-explorer profile: weight-DMA windows, DMA idle gaps, collective windows.

Used to read one middle layer of a short (N-layer) step build: which weight loads run at what rate,
where no weight DMA runs, and which collectives sit in those windows (methodology/LOOP.md step 1).
The functions take row dicts so they are testable without a profile; ``read_table`` loads parquet.
Times are microseconds from ``t0``, the first input (weight) DMA.
"""
from __future__ import annotations


def read_table(profile_dir, table, columns=None):
    """Rows of a neuron-explorer table (``<table>.parquet`` or sharded ``<table>_<i>.parquet``) as dicts."""
    import glob

    import pyarrow.parquet as pq  # ty: ignore[import-not-found]  # on the Neuron host only
    files = sorted(glob.glob(f"{profile_dir}/**/{table}.parquet", recursive=True)
                   + glob.glob(f"{profile_dir}/**/{table}_[0-9]*.parquet", recursive=True))
    if not files:
        raise FileNotFoundError(f"no {table}*.parquet under {profile_dir}")
    rows = []
    for f in files:
        rows += pq.read_table(f, columns=list(columns) if columns else None).to_pylist()
    return rows


def _is_input(r) -> bool:
    return "INPUT" in str(r.get("source"))


def input_reads(dma_rows):
    """DMA rows that read kernel inputs (weights, caches) from HBM, sorted by start, with t0."""
    rows = sorted((r for r in dma_rows if _is_input(r)), key=lambda r: float(r["start_ts"]))
    t0 = float(rows[0]["start_ts"]) if rows else 0.0
    return rows, t0


def weight_runs(dma_rows, merge_us: float = 15.0, min_bytes: float = 2e5):
    """Consecutive input reads of the same tensor merged into windows:
    [{"variable", "start_us", "end_us", "bytes", "gbps"}]. A gap above ``merge_us`` starts a new window."""
    rows, t0 = input_reads(dma_rows)
    runs: list[tuple[str, float, float, float]] = []
    cur: tuple[str, float, float, float] | None = None
    for r in rows:
        v, s, e = str(r.get("variable")), (float(r["start_ts"]) - t0) / 1e3, (float(r["end_ts"]) - t0) / 1e3
        b = float(r.get("read_bytes") or 0)
        if cur is not None and cur[0] == v and s - cur[2] < merge_us:
            cur = (cur[0], cur[1], max(cur[2], e), cur[3] + b)
            continue
        if cur is not None:
            runs.append(cur)
        cur = (v, s, e, b)
    if cur is not None:
        runs.append(cur)
    return [
        {"variable": v, "start_us": s, "end_us": e, "bytes": b, "gbps": b / max(e - s, 1e-3) / 1e3}
        for v, s, e, b in runs if b >= min_bytes
    ]


def idle_gaps(dma_rows, min_us: float = 5.0):
    """Windows longer than ``min_us`` in which no input read is in flight: [(start_us, length_us)]."""
    rows, t0 = input_reads(dma_rows)
    gaps, end = [], None
    for r in rows:
        s, e = (float(r["start_ts"]) - t0) / 1e3, (float(r["end_ts"]) - t0) / 1e3
        if end is not None and s > end + min_us:
            gaps.append((end, s - end))
        end = e if end is None else max(end, e)
    return gaps


def collectives(cc_rows, t0: float):
    """Collective ops (CcOp rows) as [(start_us, end_us)] relative to ``t0``, sorted."""
    return sorted(((float(r["start_ts"]) - t0) / 1e3, (float(r["end_ts"]) - t0) / 1e3) for r in cc_rows)


def overlap_us(a, b) -> float:
    """Length of the overlap of two (start, end) windows."""
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def collective_contention(dma_rows, cc_rows):
    """Each collective with the input-read bytes in flight during it (bytes pro-rated by overlap):
    [{"start_us", "us", "concurrent_mb"}]. Collectives with weight loads beside them run slower."""
    rows, t0 = input_reads(dma_rows)
    out = []
    for s, e in collectives(cc_rows, t0):
        mb = 0.0
        for r in rows:
            rs, re_ = (float(r["start_ts"]) - t0) / 1e3, (float(r["end_ts"]) - t0) / 1e3
            ov = overlap_us((s, e), (rs, re_))
            if ov > 0:
                mb += float(r.get("read_bytes") or 0) * ov / max(re_ - rs, 1e-3) / 1e6
        out.append({"start_us": s, "us": e - s, "concurrent_mb": mb})
    return out


def per_layer(t_n_us: float, t_2n_us: float, n: int):
    """Per-layer and fixed time from step timings with n and 2n layers (same per-rank shapes)."""
    layer = (t_2n_us - t_n_us) / n
    return {"per_layer_us": layer, "fixed_us": t_n_us - n * layer}


def main(argv=None):
    import argparse
    import json
    ap = argparse.ArgumentParser(prog="usmith timeline", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile-dir", help="neuron-explorer parquet directory of one profile")
    ap.add_argument("--min-gap-us", type=float, default=5.0)
    ap.add_argument("--layers", nargs=3, metavar=("N", "T_N_US", "T_2N_US"),
                    help="per-layer and fixed time from N- and 2N-layer step timings")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    out = {}
    if a.layers:
        n, tn, t2n = int(a.layers[0]), float(a.layers[1]), float(a.layers[2])
        out["layers"] = per_layer(tn, t2n, n)
    if a.profile_dir:
        dma = read_table(a.profile_dir, "DmaPacketAggregated", ["start_ts", "end_ts", "variable", "read_bytes", "source"])
        cc = read_table(a.profile_dir, "CcOp", ["start_ts", "end_ts"])
        out["weights"] = weight_runs(dma)
        out["idle_gaps"] = idle_gaps(dma, a.min_gap_us)
        out["collectives"] = collective_contention(dma, cc)
    if a.json:
        print(json.dumps(out, indent=1))
        return
    if "layers" in out:
        print(f"per layer {out['layers']['per_layer_us']:.1f} us, fixed {out['layers']['fixed_us']:.1f} us")
    for r in out.get("weights", []):
        print(f"{r['variable'][:28]:28s} {r['start_us']:8.1f} {r['end_us']:8.1f} {r['bytes'] / 1e6:7.2f} MB {r['gbps']:6.0f} GB/s")
    if "idle_gaps" in out:
        print("no input DMA (start, us):", [(round(s), round(g)) for s, g in out["idle_gaps"]])
    for c in out.get("collectives", []):
        print(f"collective {c['start_us']:8.1f} {c['us']:6.1f} us, {c['concurrent_mb']:6.2f} MB of input reads beside it")


if __name__ == "__main__":
    main()
