"""Collective (CcOp) lister and lint for one step program.

An engine exposes a hook ``fn(phase, bucket, opts) -> list[CcOp]`` that expands every collective node of the
program into the collectives its kernel issues (from the same plan the kernel follows). This module numbers
them in program order, prints src/dst memory, shape and dtype, and flags the forms that do not post on device:

* sbuf-to-sbuf with more than ``sb_max_rows`` rows (trn2 runtime: "Unsupported algorithm for two-dimensional
  (sb2sb) input" on a [128, 8192] fp32 all-reduce);
* sbuf-to-sbuf with a dtype outside ``sb_dtypes`` (one-row tiles may also use ``sb_row1_dtypes``);
* sbuf-to-sbuf with a source tile above ``sb_max_bytes`` per partition (``--sb-max-bytes``; a [128, 4096] fp32
  all-reduce, 16 KB per partition, posts);
* a source and destination in different memories;
* with ``--flag-hbm``, any HBM collective (no device rollout has passed with one).

  usmith cclint --ops engines.<e>.ccops:program_ccops --phase prefill --bucket 1024 [--opts ...] [--flag-hbm]

The CLI defaults are the device-proven sb2sb envelope (<= 128 rows, bf16/fp32, <= 16 KB per partition).
"""
from __future__ import annotations

import argparse
import importlib
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class CcOp:
    kind: str       # all_reduce | all_gather | reduce_scatter | ...
    name: str       # program node name
    src_mem: str    # sbuf | hbm
    dst_mem: str
    rows: int
    cols: int
    dtype: str      # bf16 | fp32 | ...


def flags(op: CcOp, sb_max_rows: int = 1, sb_dtypes: Sequence[str] = ("bf16",),
          sb_row1_dtypes: Sequence[str] = ("bf16", "fp32"), sb_max_bytes: int | None = None,
          flag_hbm: bool = False, sb_row1_max_bytes: int | None = None) -> list[str]:
    out = []
    if op.src_mem != op.dst_mem:
        out.append(f"src {op.src_mem} != dst {op.dst_mem}")
    if flag_hbm and "hbm" in (op.src_mem, op.dst_mem):
        out.append("hbm collective (not device-proven)")
    if op.src_mem == "sbuf" and op.dst_mem == "sbuf":
        if op.rows > sb_max_rows:
            out.append(f"sb2sb with {op.rows} rows > {sb_max_rows}")
        ok = sb_row1_dtypes if op.rows <= 1 else sb_dtypes
        if op.dtype not in ok:
            out.append(f"sb2sb dtype {op.dtype} not in {tuple(ok)}")
        nb = op.cols * (4 if op.dtype in ("fp32", "float32") else 2)
        cap = sb_row1_max_bytes if (op.rows <= 1 and sb_row1_max_bytes is not None) else sb_max_bytes
        if cap is not None and nb > cap:
            out.append(f"sb2sb {nb} B per partition > {cap}")
    return out


def check(ops: Iterable[CcOp], **kw) -> list[tuple[int, CcOp, list[str]]]:
    """[(op index, op, reasons)] for every op (reasons empty when the form is allowed)."""
    return [(i, op, flags(op, **kw)) for i, op in enumerate(ops)]


def _hook(spec: str) -> Callable[..., list[CcOp]]:
    mod, _, fn = spec.partition(":")
    return getattr(importlib.import_module(mod), fn or "program_ccops")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="usmith cclint", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ops", required=True, help="module:function returning list[CcOp]")
    ap.add_argument("--phase", default="decode")
    ap.add_argument("--bucket", default="1")
    ap.add_argument("--opts", default=None)
    ap.add_argument("--sb-max-rows", type=int, default=128)
    ap.add_argument("--sb-dtypes", default="bf16,fp32")
    ap.add_argument("--sb-row1-dtypes", default="bf16,fp32")
    ap.add_argument("--sb-max-bytes", type=int, default=16384)
    ap.add_argument("--sb-row1-max-bytes", type=int, default=32768,
                    help="per-partition cap of one-row sb2sb tiles ([1, 8192] fp32 posts and passes the B1 gate)")
    ap.add_argument("--flag-hbm", action="store_true")
    ap.add_argument("--flagged-only", action="store_true")
    a = ap.parse_args(argv)
    kw = {} if a.opts is None else {"opts": a.opts}
    ops = _hook(a.ops)(a.phase, a.bucket, **kw)
    res = check(ops, sb_max_rows=a.sb_max_rows, sb_dtypes=tuple(a.sb_dtypes.split(",")),
                sb_row1_dtypes=tuple(a.sb_row1_dtypes.split(",")), sb_max_bytes=a.sb_max_bytes,
                flag_hbm=a.flag_hbm, sb_row1_max_bytes=a.sb_row1_max_bytes)
    bad = 0
    for i, op, why in res:
        bad += bool(why)
        if why or not a.flagged_only:
            print(f"{i:5d} {op.kind:14s} {op.name:22s} {op.src_mem}->{op.dst_mem:5s} [{op.rows}, {op.cols}] "
                  f"{op.dtype}" + (f"  FLAG: {'; '.join(why)}" if why else ""))
    print(f"{a.phase} {a.bucket}: {len(res)} collectives, {bad} flagged")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
