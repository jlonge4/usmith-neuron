"""Attribute a DeepSeek-V4.1 step profile (neuron-explorer parquet) to the step program's nodes.

The step NEFF's instructions carry only their NKI source location (``kernels/<file>.py:<line>``), and one
kernel file serves many nodes (every linear is ``linear.py``). The collectives cut the step into regions
in program order: region k holds the nodes between collective k-1 and collective k. The profile's CcOp rows
give each collective's device time, so each region gets a measured span (previous collective's end to this
collective's start), the busy time of its instructions per kernel file and engine, and the entitlement floor
of its nodes (``usmith.entitle``).

    python -m engines.deepseek_v4_1_flash.profile_map --profile-dir PQ --phase decode --bucket 1 --layers 0,1 \\
        --opts cache_dtype=bf16,... [--exec N] [--json out.json]

``BY_FILE`` maps kernel files to kernel groups for ``usmith attribute --map
engines.deepseek_v4_1_flash.profile_map:BY_FILE`` (per kernel group, not per node).
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

BY_FILE = {
    "hc_apply.py": "hc_pre/hc_post", "hc_mix.py": "hc_mix", "linear.py": "linear", "quant.py": "fp8 quant",
    "experts.py": "experts", "experts_prefill.py": "experts", "norm_router.py": "rmsnorm/router",
    "engram.py": "engram", "sparse_attn.py": "sparse_attn", "compressor.py": "compress", "indexer.py": "indexer",
    "rope.py": "rope", "kv.py": "kv", "collectives.py": "collectives", "step_ops.py": "step ops (copy, argmax)",
}
COLLECTIVES = ("all_reduce", "all_gather")


def _tables(profile_dir):
    import pandas as pd
    import pyarrow.parquet as pq

    def read(name):
        fs = sorted(glob.glob(f"{profile_dir}/**/{name}.parquet", recursive=True)) or \
            sorted(glob.glob(f"{profile_dir}/**/{name}_*.parquet", recursive=True))
        if not fs:
            raise FileNotFoundError(f"no {name} parquet under {profile_dir}")
        return pd.concat([pq.read_table(f).to_pandas() for f in fs], ignore_index=True)
    return read("Instruction"), read("CcOp"), read("ExecutionInfo")


def steady(execs, which=None) -> tuple[int, float, float]:
    """(execution index, start, end): ``which``, else the shortest execution (the others carry the first
    run's warm-up or profiler stalls)."""
    e = execs.assign(d=execs.execution_end_ts - execs.execution_start_ts)
    row = e[e.execution_index == which].iloc[0] if which is not None else e.sort_values("d").iloc[0]
    return int(row.execution_index), float(row.execution_start_ts), float(row.execution_end_ts)


def map_collectives(prog, ccops):
    """Program collective nodes -> their CcOp rows (in time order). An all_reduce of n rows is ceil(n / 128)
    CcOps (one per 128-row tile); an all_gather is the run of consecutive ALLGATHER CcOps (column blocks)."""
    ops = ccops[ccops.operation != "BARRIER"].sort_values("start_ts").reset_index(drop=True)
    nodes = [n for n in prog.nodes if n.kernel in COLLECTIVES]
    out, i = [], 0
    for n in nodes:
        want = "ALLREDUCE" if n.kernel == "all_reduce" else "ALLGATHER"
        if i >= len(ops) or ops.operation[i] != want:
            raise ValueError(f"collective {n.name} ({want}) does not match CcOp {i} "
                             f"({ops.operation[i] if i < len(ops) else 'none'})")
        if n.kernel == "all_reduce":
            k = -(-prog.tensors[n.reads[0]].shape[0] // 128)
        else:
            k = 1
            while i + k < len(ops) and ops.operation[i + k] == "ALLGATHER" and \
                    (len(out) + 1 == len(nodes) or nodes[len(out) + 1].kernel != "all_gather"):
                k += 1
        out.append((n.name, ops.iloc[i:i + k]))
        i += k
    if i != len(ops):
        raise ValueError(f"{len(ops) - i} CcOps left over after {len(nodes)} collective nodes")
    return out


def regions(prog, cc_map, t0, t1):
    """[(label, node names, start, end)]: compute regions between collectives, and the collectives."""
    by_cc = dict(cc_map)
    out, cur, start = [], [], t0
    for n in prog.nodes:
        if n.name in by_cc:
            rows = by_cc[n.name]
            out.append(("compute", cur, start, float(rows.start_ts.min())))
            out.append(("collective", [n.name], float(rows.start_ts.min()), float(rows.end_ts.max())))
            cur, start = [], float(rows.end_ts.max())
        else:
            cur.append(n.name)
    out.append(("compute", cur, start, t1))
    return [r for r in out if r[1]]


def _label(names):
    if len(names) == 1:
        return names[0]
    layers = sorted({n.split(".")[0] for n in names if n.startswith("l") and "." in n})
    first, last = names[0].split(".", 1)[-1], names[-1].split(".", 1)[-1]
    return f"{'/'.join(layers) or 'head'}: {first} .. {last} ({len(names)} nodes)"


def attribute(profile_dir, prog, ent, which=None, top=3):
    instr, cc, execs = _tables(profile_dir)
    ex, t0, t1 = steady(execs, which)
    instr = instr[instr.execution_index == ex].copy()
    cc = cc[(cc.start_ts >= t0) & (cc.start_ts <= t1)]
    instr["file"] = instr.nki_source_location.fillna("?").astype(str).str.rsplit("/", n=1).str[-1]
    instr["kfile"] = instr.file.str.split(":").str[0]
    instr["us"] = instr.duration_ns / 1e3
    work = instr[~instr.opcode.isin(["EVENT_SEMAPHORE", "NOTIFY", "DRAIN"])]  # waits are not work
    floors = {nf.node: nf.t_best for nf in ent.nodes}
    rows = []
    for kind, names, s, e in regions(prog, map_collectives(prog, cc), t0, t1):
        w = work[(work.start_ts >= s) & (work.start_ts < e)]
        busy = w.groupby(["kfile", "engine"]).us.sum().sort_values(ascending=False)
        rows.append({"kind": kind, "region": _label(names), "nodes": names, "span_us": (e - s) / 1e3,
                     "floor_us": sum(floors.get(n, 0.0) for n in names) * 1e6,
                     "top": [(f"{k[0]} {k[1]}", round(v, 1)) for k, v in busy.head(top).items()]})
    barrier = cc[cc.operation == "BARRIER"]
    lines = (work.groupby(["file", "engine", "opcode"])
             .agg(n=("us", "size"), busy_us=("us", "sum"), avg_us=("us", "mean"),
                  partitions=("partition_dimension", "median"), free=("free_dimension", "median"))
             .reset_index().sort_values("busy_us", ascending=False))
    groups = work.assign(group=work.kfile.map(BY_FILE).fillna("other")).groupby("group").us.sum()
    return {"execution": ex, "device_us": (t1 - t0) / 1e3, "floor_us": ent.floor_ideal * 1e6,
            "barrier_us": float(barrier.duration_ns.sum() / 1e3), "regions": rows,
            "busy_by_group_us": {k: round(v, 1) for k, v in groups.sort_values(ascending=False).items()},
            "top_lines": lines.head(25).round(2).to_dict("records")}


def report(res) -> str:
    L = [(f"execution {res['execution']}: device {res['device_us']:.1f} us, entitled {res['floor_us']:.1f} us "
         f"({res['device_us'] / res['floor_us']:.1f}x); start barrier {res['barrier_us']:.1f} us"), "",
         f"{'region':58} {'span us':>9} {'floor us':>9} {'x':>6}  busiest (file engine: busy us)"]
    for r in res["regions"]:
        x = r["span_us"] / r["floor_us"] if r["floor_us"] else float("nan")
        top = ", ".join(f"{k}: {v}" for k, v in r["top"])
        L.append(f"{r['region'][:58]:58} {r['span_us']:9.1f} {r['floor_us']:9.1f} {x:6.1f}  {top}")
    L += ["", "busy by kernel group (us, summed over engines; engines overlap):"]
    L += [f"  {k:28} {v:9.1f}" for k, v in res["busy_by_group_us"].items()]
    L += ["", "top source lines (busy us):"]
    for t in res["top_lines"][:15]:
        L.append(f"  {t['file']:24} {t['engine']:7} {t['opcode']:22} n={t['n']:5} busy={t['busy_us']:8.1f} "
                 f"avg={t['avg_us']:6.2f} partitions={t['partitions']} free={t['free']}")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--profile-dir", required=True)
    ap.add_argument("--phase", default="decode")
    ap.add_argument("--bucket", default="1")
    ap.add_argument("--layers", default="0,1")
    ap.add_argument("--opts", default="cache_dtype=bf16,hc_dtype=bf16,lin_dtype=bf16,engram_dtype=bf16,"
                                      "expert_scale=1,ar_wire=fp32")
    ap.add_argument("--hardware", default="trn2-lnc2")
    ap.add_argument("--kv-len", type=int, default=1536)
    ap.add_argument("--exec", type=int, default=None, help="execution index (default: the shortest)")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    from engines.deepseek_v4_1_flash.build_step import CAMPAIGN, build_program
    from usmith.cli import _campaign
    from usmith.entitle import entitle
    layers = None if a.layers == "all" else [int(x) for x in a.layers.split(",")]
    p = build_program(a.phase, a.bucket, layers, a.opts)
    c = _campaign(str(CAMPAIGN), a.hardware, 64, None)
    ent = entitle(p, c.hw, {"kv_len": a.kv_len} if a.phase == "decode" else {})
    res = attribute(a.profile_dir, p, ent, a.exec)
    print(report(res))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
