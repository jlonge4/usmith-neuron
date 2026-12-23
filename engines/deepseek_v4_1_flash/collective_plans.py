"""Pure-Python collective plans for DeepSeek-V4.1 (shared by ``kernels/collectives.py`` and ``ccops.py``).

Kept NKI-free so ``usmith cclint`` and ``tests/test_ccops.py`` run on CPU-only machines without ``nki``.
"""
from __future__ import annotations

import os

P = 128
# Default "sb": SBUF-to-SBUF tiles of <= 128 rows and <= 16 KB per partition (a [128, 8192] fp32 tile,
# 32 KB per partition, failed to post at 966ed07; [128, 4096] fp32 and [128, 6144] bf16 posted).
AR_SB_BYTES = 16384
GB = 32768  # bytes per partition of one gathered SBUF block


def collective_form(kind: str) -> str:
    return os.environ.get(f"USMITH_{kind}", "sb")


def dtype_bytes(dtype) -> int:
    s = str(dtype).lower()
    return 4 if "float32" in s or "fp32" in s or "int32" in s else 2


def ar_plan(n: int, F: int, dtype, sb_rows: int | None = None):
    """The collectives ds_all_reduce issues for x [n, F]: [(src_mem, dst_mem, rows, cols, dtype)] in order.
    ds_all_reduce follows this list, so a static check of the plan is a check of the kernel."""
    if collective_form("AR") == "sb":
        cb = max(1, min(F, AR_SB_BYTES // dtype_bytes(dtype)))
        return [
            ("sbuf", "sbuf", min(P, n - r0), min(cb, F - c0), dtype)
            for r0 in range(0, n, P)
            for c0 in range(0, F, cb)
        ]
    sb_rows = int(os.environ.get("USMITH_AR_SB_ROWS", "1")) if sb_rows is None else sb_rows
    if n <= sb_rows:
        return [("sbuf", "sbuf", n, F, dtype)]
    return [("hbm", "hbm", n, F, dtype)]


def ag_plan(n: int, F: int, dtype, world: int = 64):
    """The collectives ds_all_gather issues: one HBM all-gather of [n, F] into [world * n, F], or
    (USMITH_AG=sb) the SBUF column blocks of ds_all_gather_sb."""
    if collective_form("AG") == "sb":
        cb = max(1, min(F, GB // (world * dtype_bytes(dtype))))
        return [
            ("sbuf", "sbuf", min(P, n - r0), min(cb, F - c0), dtype)
            for r0 in range(0, n, P)
            for c0 in range(0, F, cb)
        ]
    return [("hbm", "hbm", n, F, dtype)]
