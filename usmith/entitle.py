"""Engine-level hardware entitlement for a step program.

Applies the curriculum's Day-7 procedure to a whole serving step:

1. Entitle every node:  t_best(node) = max(W/P, Q/BW)  (its own Q table).
2. ``floor_as_written`` = sum of node floors -- the best this program
   *structure* can do if every kernel hit its roof but nothing overlapped
   across node boundaries (the serialized component policy also used by
   neuron-agentic-development's hardware-entitlement skill).
3. ``floor_ideal``      = max(sum W / P, mandatory Q / BW) + collectives --
   every intermediate on chip, every engine overlapped. Only weights, KV and
   embedding rows cross HBM. This is the ceiling a specialized engine chases.
4. Given measured node times (from the profile timeline) or a measured step
   time, split the gap:

       measured - floor_ideal = (floor_as_written - floor_ideal)   # structure: fix Q (fuse, keep resident)
                              + (measured - floor_as_written)      # execution: fix overlap/utilization

   "Low entitlement means fix Q; high entitlement with a large measured gap
   means fix execution."  The per-node table ranks where the time goes.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from .graph.ir import Program
from .hw import Hardware
from .kernels import registry
from .roofline import OpCost


@dataclass
class NodeFloor:
    node: str
    kernel: str
    cost: OpCost
    t_best: float
    t_compute: float
    t_memory: float
    bound: str


@dataclass
class Entitlement:
    program: str
    hw: str
    context: dict
    nodes: list = field(default_factory=list)
    floor_as_written: float = 0.0
    floor_critical_path: float = 0.0
    floor_ideal: float = 0.0
    w_total: float = 0.0
    q_mandatory: float = 0.0
    t_collectives: float = 0.0
    roof_sources: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)

    def by_kernel(self) -> dict:
        out: dict[str, float] = {}
        for n in self.nodes:
            out[n.kernel] = out.get(n.kernel, 0.0) + n.t_best
        return dict(sorted(out.items(), key=lambda kv: -kv[1]))

    def to_dict(self) -> dict:
        return {
            "program": self.program,
            "hw": self.hw,
            "context": self.context,
            "roofs": self.roof_sources,
            "floor_ideal_us": self.floor_ideal * 1e6,
            "floor_as_written_us": self.floor_as_written * 1e6,
            "floor_critical_path_us": self.floor_critical_path * 1e6,
            "W_total_flops": self.w_total,
            "Q_mandatory_bytes": self.q_mandatory,
            "t_collectives_us": self.t_collectives * 1e6,
            "warnings": self.warnings,
            "by_kernel_us": {k: v * 1e6 for k, v in self.by_kernel().items()},
            "nodes": [
                {"node": n.node, "kernel": n.kernel, "t_best_us": n.t_best * 1e6, "bound": n.bound,
                 "W": n.cost.flops, "Q": n.cost.q_bytes()}
                for n in self.nodes
            ],
        }

    def report(self, top: int = 12) -> str:
        lines = [
            f"Entitlement of {self.program} on {self.hw}  context={self.context}",
            f"  roofs: {self.roof_sources}",
            (f"  floor_ideal       {self.floor_ideal*1e6:10.1f} us   (W={self.w_total/1e9:.3f} GFLOP, "
             f"mandatory Q={self.q_mandatory/1e9:.3f} GB, collectives {self.t_collectives*1e6:.1f} us)"),
            f"  floor_as_written  {self.floor_as_written*1e6:10.1f} us   (sum of node floors, no cross-node overlap)",
            f"  structure headroom {(self.floor_as_written-self.floor_ideal)*1e6:9.1f} us   (fix Q: fuse / keep resident)",
            "  by kernel (sum of node floors):",
        ]
        lines[1:1] = [f"  WARNING: {w}" for w in self.warnings]
        for k, v in list(self.by_kernel().items())[:top]:
            lines.append(f"    {k:16s} {v*1e6:10.1f} us  {100*v/max(self.floor_as_written,1e-12):5.1f}%")
        return "\n".join(lines)


def node_cost(prog: Program, node, ctx: dict) -> OpCost:
    spec = registry.get(node.kernel)
    if spec.cost is None:
        return OpCost(node.name, 0.0, [])
    ins = [(prog.tensors[r].shape, prog.tensors[r].dtype) for r in node.reads]
    outs = [(prog.tensors[w].shape, prog.tensors[w].dtype) for w in node.writes]
    attrs = {**node.attrs, **ctx}
    return spec.cost(attrs, ins, outs)


def entitle(prog: Program, hw: Hardware, ctx: dict | None = None) -> Entitlement:
    """``ctx`` carries runtime facts the shapes don't: ``kv_len`` (decode: KV
    tokens per request), ``prefix`` (prefill: cached tokens before the chunk)."""
    ctx = dict(ctx or {})
    ent = Entitlement(prog.name, hw.name, ctx)
    ent.roof_sources = {
        **{f"P[{k}]": f"{v.value/1e12:.2f}T {v.source}" for k, v in hw.te_peak.items()},
        "BW": f"{hw.hbm_bw.value/1e9:.0f}G {hw.hbm_bw.source}",
    }
    times = {}
    q_mand = 0.0
    # Mixed programs pool mandatory weight bytes per weight set: the decode and chunk paths' nodes that
    # read the same weights read them once in the ideal program. The pool is the sum of the nodes' weight
    # reads capped at the tensors' size, so MoE experts count min(E, (C + B) * k) like one C + B row op.
    # Other programs are unchanged (weights shared across layers stay one read per use).
    wsets: dict[tuple, list[float]] = {}
    for n in prog.nodes:
        c = node_cost(prog, n, ctx)
        tc, tm = c.t_compute(hw) if c.engine == "te" else 0.0, c.t_memory(hw)
        tb = max(tc, tm)
        ent.nodes.append(NodeFloor(n.name, n.kernel, c, tb, tc, tm, "compute" if tc >= tm else "memory"))
        times[n.name] = tb
        if c.engine == "cc":
            ent.t_collectives += tb
            if hw.collective_alpha(c.latency_key, c.world) is None:
                at = f" at world {c.world}" if c.world else ""
                w = f"no measured {c.latency_key} latency{at} on {hw.name}: collective floors are link bandwidth only"
                if w not in ent.warnings:
                    ent.warnings.append(w)
        else:
            if c.engine == "te":
                ent.w_total += c.flops
            mand = sum(t.total(hw.lnc) for t in c.transfers if t.mandatory)
            ws = tuple(sorted({r for r in n.reads if prog.tensors[r].kind == "weight"}))
            if prog.phase == "mixed" and ws and mand:
                # at most the weights' size is weight bytes; the rest (KV, state) is the node's own
                cap = sum(prog.tensors[w].nbytes() for w in ws)
                wread = min(mand, cap)
                wsets.setdefault(ws, [0.0, cap])[0] += wread
                q_mand += mand - wread
            else:
                q_mand += mand
    q_mand += sum(min(read, cap) for read, cap in wsets.values())
    ent.q_mandatory = q_mand
    ent.floor_as_written = sum(times.values())
    ent.floor_critical_path, _ = prog.critical_path(times)
    dtype = prog.tensors[next(t for t in prog.tensors if prog.tensors[t].kind == "weight")].dtype
    ent.floor_ideal = max(ent.w_total / hw.peak(dtype), q_mand / hw.hbm_bw.value) + ent.t_collectives
    return ent


def gap(ent: Entitlement, measured_step: float, node_times: dict | None = None) -> dict:
    """Split measured - ideal into structure and execution, rank nodes by gap."""
    out = {
        "measured_us": measured_step * 1e6,
        "floor_ideal_us": ent.floor_ideal * 1e6,
        "floor_as_written_us": ent.floor_as_written * 1e6,
        "fraction_of_ideal": ent.floor_ideal / measured_step if measured_step else None,
        "structure_headroom_us": (ent.floor_as_written - ent.floor_ideal) * 1e6,
        "execution_headroom_us": (measured_step - ent.floor_as_written) * 1e6,
    }
    if measured_step < ent.floor_ideal * 0.98:
        out["warning"] = "measured beats the ideal floor: a roof or a Q table is wrong (curriculum Day 4)"
    if node_times:
        rows = []
        for n in ent.nodes:
            t = node_times.get(n.node)
            if t is None:
                continue
            rows.append({"node": n.node, "kernel": n.kernel, "measured_us": t * 1e6, "floor_us": n.t_best * 1e6,
                         "gap_us": (t - n.t_best) * 1e6, "bound": n.bound,
                         "over_2x": t > 2 * n.t_best if n.t_best else True})
        rows.sort(key=lambda r: -r["gap_us"])
        out["nodes_by_gap"] = rows
        out["unattributed_us"] = (measured_step - sum(node_times.values())) * 1e6
    return out


def _diagnose_node(span_s: float, floor_s: float, bound: str) -> str:
    if floor_s <= 0 or span_s <= 0:
        return "no floor"
    if span_s < floor_s * 0.98:
        return "measured beats floor: fix roof or Q table"
    if span_s > 2.0 * floor_s:
        return ">2x under roof: look for TE/DMA idle, slower engine, fixed cost, extra bytes, or small tiles"
    if bound == "compute":
        return "compute-bound: fix execution (TE utilization, tile shapes, overlap)"
    return "memory-bound: fix Q (fusion, residency, fewer bytes) or DMA efficiency"


def _group_floor(by_node: dict, g: str, program: str) -> NodeFloor:
    """The floor of profile group ``g``: one node, or nodes joined by ``+`` for a fused kernel that covers
    several program nodes (W, Q and floors summed; the binding roof is the largest member's). Collective
    nodes cannot be fused with others: their bytes cross the link, not HBM."""
    if g in by_node:
        return by_node[g]
    parts = g.split("+")
    missing = [x for x in parts if x not in by_node]
    if len(parts) == 1 or missing:
        raise KeyError(f"profile group {g!r} is not a node of {program}" + (f" (unknown: {missing})" if missing
                                                                            else ""))
    ns = [by_node[x] for x in parts]
    if any(x.cost.engine == "cc" for x in ns):
        raise KeyError(f"profile group {g!r} fuses a collective node with others")
    main = max(ns, key=lambda x: x.t_best)
    te = [x for x in ns if x.cost.engine == "te" and x.cost.flops > 0]
    cost = OpCost(g, sum(x.cost.flops for x in ns), [t for x in ns for t in x.cost.transfers],
                  te[0].cost.dtype if te else main.cost.dtype, engine="te" if te else main.cost.engine)
    return NodeFloor(g, "+".join(x.kernel for x in ns), cost, sum(x.t_best for x in ns),
                     sum(x.t_compute for x in ns), sum(x.t_memory for x in ns), main.bound)


def attribute(ent: Entitlement, groups: dict, hw, measured_step: float,
              total_hbm_read_bytes: float | None = None) -> dict:
    """Compare a profile grouped by node (``profile.neuron.group_rows``) with each node's roofline.

    Per node: measured span, floor, binding roof (``compute`` vs ``memory``), arithmetic intensity ``I``
    vs hardware ``ridge``, HBM read + write bytes vs Q, achieved GB/s & TFLOP/s (``mfu_pct``),
    ``pct_of_roof`` (against the binding roof for compute-bound ops, HBM BW for memory-bound ops),
    and a first-cut roofline diagnosis. Spans overlap when kernels run concurrently, so check
    ``unattributed_hbm_read_MB`` near 0 to verify attribution completeness."""
    by_node = {n.node: n for n in ent.nodes}
    rows, attributed = [], 0.0
    for g, d in groups.items():
        n = _group_floor(by_node, g, ent.program)
        q = n.cost.q_bytes(hw.lnc)
        span_s = d["span_s"]
        hbm_r = d.get("hbm_read_bytes", 0.0)
        hbm_w = d.get("hbm_write_bytes", 0.0)
        hbm_tot = hbm_r + hbm_w
        attributed += hbm_r
        gbps = hbm_tot / span_s / 1e9 if span_s else None
        bw_pct = 100 * hbm_tot / span_s / hw.hbm_bw.value if span_s else None
        has_te = n.cost.engine == "te" and n.cost.flops > 0 and n.cost.dtype in hw.te_peak
        tflops = n.cost.flops / span_s / 1e12 if (span_s and has_te) else None
        mfu_pct = 100 * n.cost.flops / span_s / hw.peak(n.cost.dtype) if (span_s and has_te) else None
        ridge = hw.ridge(n.cost.dtype) if n.cost.dtype in hw.te_peak else None
        intensity = n.cost.intensity(hw.lnc)
        binding_pct = mfu_pct if n.bound == "compute" else bw_pct
        rows.append({
            "node": g, "kernel": n.kernel, "bound": n.bound,
            "span_us": span_s * 1e6, "floor_us": n.t_best * 1e6,
            "I": None if intensity == float("inf") else intensity,
            "ridge": ridge,
            "hbm_read_MB": hbm_r / 1e6, "hbm_write_MB": hbm_w / 1e6, "Q_MB": q / 1e6,
            "extra_bytes": hbm_tot > 1.02 * q if q > 0 else False,
            "GBps": gbps, "TFLOPs": tflops, "mfu_pct": mfu_pct, "bw_pct": bw_pct,
            "pct_of_roof": binding_pct,
            "over_2x": span_s > 2 * n.t_best if n.t_best else None,
            "diagnosis": _diagnose_node(span_s, n.t_best, n.bound),
        })
    rows.sort(key=lambda r: -(r["span_us"] - r["floor_us"]))
    out = {"measured_us": measured_step * 1e6, "nodes": rows, "attributed_hbm_read_MB": attributed / 1e6}
    if total_hbm_read_bytes is not None:
        out["unattributed_hbm_read_MB"] = (total_hbm_read_bytes - attributed) / 1e6
    return out


def dump(ent: Entitlement, path) -> None:
    with open(path, "w") as f:
        json.dump(ent.to_dict(), f, indent=2)


def feasibility(floor_s: float, target_s: float) -> dict:
    """Compare a goal step time with its entitled floor. A target below the floor cannot be reached by
    tuning at the same bytes and FLOPs per step: it needs fewer bytes (lower precision, several tokens per
    weight read) or more hardware, which are goal changes for the human (methodology/LOOP.md step 0)."""
    ok = target_s >= floor_s
    return {"floor_ms": floor_s * 1e3, "target_ms": target_s * 1e3, "reachable_by_tuning": ok,
            "target_over_floor": target_s / floor_s,
            "verdict": ("target at or above the floor" if ok else
                        "target BELOW the floor: unreachable by tuning; raise it with the human before optimizing")}
