"""Every collective a DeepSeek-V4.1 step program issues, for ``usmith cclint``.

Each collective node expands through the plan its kernel follows (kernels/collectives.ar_plan / ag_plan), with
the wire dtype op_all_reduce uses (``wire_dtype=fp32`` adds bf16 partials in fp32). An unknown collective kernel
raises, so a new collective cannot pass the lint unlisted.

  usmith cclint --ops engines.deepseek_v4_1_flash.ccops:program_ccops --phase prefill --bucket 1024
"""
from __future__ import annotations

from usmith.graph.cc_lint import CcOp

DEFAULT_OPTS = "cache_dtype=bf16,hc_dtype=bf16"


def program_ccops(phase: str, bucket, opts: str = DEFAULT_OPTS, layers=None) -> list[CcOp]:
    from engines.deepseek_v4_1_flash.build_step import build_program
    p = build_program(phase, str(bucket), layers, opts, 0)
    return ccops_of(p)


def segment_ccops(phase: str, bucket, opts: str = DEFAULT_OPTS, rule: str = "index",
                  layers=None) -> list[tuple[int, list[int], list[CcOp]]]:
    """Per unique segment group of ``segments.plan``: ``(group_id, layers, ccops)``."""
    from engines.deepseek_v4_1_flash import segments
    _, parts, gs, _ = segments.plan(phase, str(bucket), layers, opts, rule, 0)
    return [(g, parts[ks[0]].meta["layers"], ccops_of(parts[ks[0]])) for g, ks in enumerate(gs)]


def ccops_of(p) -> list[CcOp]:
    from engines.deepseek_v4_1_flash.collective_plans import ag_plan, ar_plan
    out = []
    for nd in p.nodes:
        if nd.kernel not in ("all_reduce", "all_gather") and ("all_" in nd.kernel or "scatter" in nd.kernel):
            raise ValueError(f"{nd.name}: collective kernel {nd.kernel!r} has no plan in ccops.py")
        if nd.kernel not in ("all_reduce", "all_gather"):
            continue
        t = p.tensors[nd.reads[0]]
        n, F = (t.shape[0], 1) if len(t.shape) == 1 else (t.shape[0], int(_prod(t.shape[1:])))
        if nd.kernel == "all_reduce":
            dt = "fp32" if nd.attrs.get("wire_dtype") == "fp32" else t.dtype
            forms = ar_plan(n, F, dt)
        else:
            forms = ag_plan(n, F, t.dtype, nd.attrs.get("world", 64))
        out += [CcOp(nd.kernel, nd.name, s, d, r, c, dt_) for s, d, r, c, dt_ in forms]
    return out


def _prod(xs):
    r = 1
    for x in xs:
        r *= x
    return r
