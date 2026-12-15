"""Generate the header of a subagent brief (methodology/BRIEF.md) from the campaign and the factory.

Shapes, TP and floors come from campaign.yaml and ``entitle``, never from the config that happens to be
measured. If the work is measured on another config (``--hardware`` / ``--tp``), the brief prints the
override and its reason next to the target numbers, and the kernel is still written for the target shard.

  usmith brief CAMPAIGN --direction "..." --class kernel --nodes l0.gate_up l0.down --base <sha> \\
      --host <box> --cores 2-3 --port 8050 --owns <files> [--attribution attr.json --measured-us X] \\
      [--hardware trn2-lnc1] [--tp 1 --override-reason "..."]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..campaign import load
from ..entitle import Entitlement, entitle

_FIXED = """READ: CLAUDE.md, methodology/BRIEF.md (steps and report), methodology/LOOP.md, methodology/DEVICE.md,
methodology/KERNELS.md{tactics}.
Steps, report format and hard rules: methodology/BRIEF.md. Simulate before every device compile."""


def _ctx(cfg: dict, phase: str, kv_len: int | None, prefix: int) -> dict:
    if phase == "vision":
        return {}
    if phase == "prefill":
        return {"prefix": prefix}
    if kv_len is None:  # the benchmark's longest context
        b = cfg.get("benchmark", {})
        kv_len = int(b.get("isl", 0)) + int(b.get("osl", 0)) or 2048
    return {"kv_len": kv_len}


def node_rows(camp, phase: str, bucket: int, ctx: dict, nodes: list) -> tuple[list, Entitlement]:
    prog = camp.programs()[(phase, bucket)]
    ent = entitle(prog, camp.hw, ctx)
    floors = {n.node: n for n in ent.nodes}
    rows = []
    for name in nodes:
        if name not in floors:
            raise KeyError(f"{name!r} is not a node of {prog.name}")
        node, f = prog.node(name), floors[name]
        rows.append({
            "node": name, "kernel": node.kernel,
            "reads": {r: list(prog.tensors[r].shape) for r in node.reads},
            "writes": {w: list(prog.tensors[w].shape) for w in node.writes},
            "W_GFLOP": f.cost.flops / 1e9, "Q_MB": f.cost.q_bytes() / 1e6, "floor_us": f.t_best * 1e6,
            "bound": f.bound,
        })
    return rows, ent


def render(campaign, *, direction: str, klass: str, nodes: list, base: str, host: str, cores: str, port: int,
           owns: list, forbids: list | None = None, phase: str = "decode", bucket: int | None = None,
           kv_len: int | None = None, prefix: int = 0, hardware: str | None = None, tp: int | None = None,
           override_reason: str = "", attribution: dict | None = None, measured_us: float | None = None,
           tactics: list | None = None) -> str:
    target = load(campaign)
    if tp and tp != target.layout.tp and not override_reason:
        raise ValueError("measuring at a TP other than the campaign's needs --override-reason")
    if bucket is None:
        if phase == "vision":  # the engine's vision buckets (patches per program)
            keys = [k[1] for k in target.programs() if k[0] == "vision"]
            if not keys:
                raise ValueError(f"{target.cfg['engine']} builds no vision programs for {campaign}")
            bucket = keys[0]
        else:
            bucket = (target.decode_buckets() if phase == "decode" else target.prefill_buckets())[0]
    ctx = _ctx(target.cfg, phase, kv_len, prefix)
    # Target shapes: campaign TP. Floors: the hardware the work runs on (roofs.json applies only there).
    t_rows, _ = node_rows(load(campaign, hardware), phase, bucket, ctx, nodes)
    out = [
        f"DIRECTION: {direction}. Class: {klass}.",
        (f"TARGET: {target.cfg['name']}, {phase} bucket {bucket}, ctx {ctx}, TP{target.layout.tp} per-rank shapes "
         f"(campaign.yaml). Write the kernel for these shapes."),
    ]
    host_hw = hardware or target.hw.name
    for r in t_rows:
        out.append(f"  {r['node']} [{r['kernel']}] reads {r['reads']} writes {r['writes']}: "
                   f"W {r['W_GFLOP']:.3f} GFLOP, Q {r['Q_MB']:.1f} MB, floor {r['floor_us']:.1f} us on {host_hw} "
                   f"({r['bound']}-bound)")
    _, t_ent = node_rows(load(campaign, hardware), phase, bucket, ctx, nodes[:1])
    out.append(f"  step floor at TP{target.layout.tp} on {host_hw}: {t_ent.floor_ideal * 1e3:.2f} ms (`usmith entitle`)")
    out += [f"  WARNING: {w}" for w in t_ent.warnings]
    if tp and tp != target.layout.tp:
        o_rows, o_ent = node_rows(load(campaign, hardware, tp), phase, bucket, ctx, nodes)
        out.append(f"OVERRIDE: measured at TP{tp} on {host_hw}. Reason: {override_reason}")
        for r in o_rows:
            out.append(f"  {r['node']} at TP{tp}: Q {r['Q_MB']:.1f} MB, floor {r['floor_us']:.1f} us")
        out.append(f"  step floor at TP{tp}: {o_ent.floor_ideal * 1e3:.2f} ms")
    if attribution:
        by = {r["node"]: r for r in attribution.get("nodes", [])}
        out.append("GAP IT REMOVES (`usmith attribute` rows):")
        gap = 0.0
        for n in nodes:
            if n in by:
                a = by[n]
                gap += a["span_us"] - a["floor_us"]
                out.append(f"  {n}: span {a['span_us']:.1f} us, floor {a['floor_us']:.1f} us, read {a['hbm_read_MB']:.1f} MB "
                           f"(Q {a['Q_MB']:.1f}), {a['pct_of_roof']:.0f}% of roof")
        m = measured_us if measured_us is not None else attribution.get("measured_us")
        if m:
            out.append(f"PREDICTION (nodes at their floor, spans summed): {(m - gap) / 1e3:.3f} ms per attributed "
                       f"profile, from {m / 1e3:.3f} ms. Scale by the layer count when the profile is one layer.")
    else:
        out.append("GAP IT REMOVES: no attribution given. Run `usmith attribute` and pass --attribution.")
    out += [
        f"BASE: `git checkout -B <name> {base}` first (worktrees are created from main).",
        (f"HOST / CORES / PORT: {host}, NEURON_RT_VISIBLE_CORES={cores}, port {port}. "
         f"Lease them first: `usmith lease acquire --cores {cores} --port {port} --owner <name>`."),
        "OWNERSHIP: you may edit " + ", ".join(owns) + (". You may not edit " + ", ".join(forbids) if forbids else "") + ".",
        _FIXED.format(tactics=(", TACTICS " + ", ".join(tactics)) if tactics else ""),
    ]
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="usmith brief", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("campaign")
    ap.add_argument("--direction", required=True)
    ap.add_argument("--class", dest="klass", required=True, choices=["kernel", "between", "deployment", "serving"])
    ap.add_argument("--nodes", nargs="+", required=True, help="step-graph node names, e.g. l0.gate_up")
    ap.add_argument("--base", required=True, help="commit the agent checks out")
    ap.add_argument("--host", required=True)
    ap.add_argument("--cores", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--owns", nargs="+", required=True)
    ap.add_argument("--forbids", nargs="*")
    ap.add_argument("--phase", choices=["decode", "prefill", "vision"], default="decode")
    ap.add_argument("--bucket", type=int)
    ap.add_argument("--kv-len", type=int, help="default: benchmark isl + osl")
    ap.add_argument("--prefix", type=int, default=0)
    ap.add_argument("--hardware", help="hardware the work runs on, if not campaign.yaml's")
    ap.add_argument("--tp", type=int, help="TP the work is measured at, if not the campaign's")
    ap.add_argument("--override-reason", default="")
    ap.add_argument("--attribution", help="JSON written from `usmith attribute`")
    ap.add_argument("--measured-us", type=float)
    ap.add_argument("--tactics", nargs="*")
    a = ap.parse_args(argv)
    attr = json.loads(Path(a.attribution).read_text()) if a.attribution else None
    print(render(a.campaign, direction=a.direction, klass=a.klass, nodes=a.nodes, base=a.base, host=a.host,
                 cores=a.cores, port=a.port, owns=a.owns, forbids=a.forbids, phase=a.phase, bucket=a.bucket,
                 kv_len=a.kv_len, prefix=a.prefix, hardware=a.hardware, tp=a.tp, override_reason=a.override_reason,
                 attribution=attr, measured_us=a.measured_us, tactics=a.tactics))
