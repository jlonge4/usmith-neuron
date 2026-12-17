"""DeepSeek-V4.1 collectives in NKI over one TP group (LNC2 TP64, T001). Forms per call: ar_plan / ag_plan.

ds_all_reduce:      x [n, F] -> sum over ranks      (partials; SBUF for one row, else one HBM all-reduce)
ds_all_gather:      x [n, F] -> [n, world * F]      (vocab-parallel logits, engram wkv columns; one HBM gather)
ds_all_gather_sb:   the same in SBUF column blocks (the T008 device builds; 8 collectives for the logits)
ds_reduce_scatter:  x [world * k, F] -> [k, F]      (rank r keeps rows r * k .. (r + 1) * k of the sum; SBUF
                    reduce-scatter supports only the partition dim. The step graph does not use it today.)
"""
from __future__ import annotations

import os

import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl

from engines.deepseek_v4_1_flash.kernels.scope import nm

P = 128


def _group(world: int):
    return ncc.ReplicaGroup([list(range(world))])


# Rows that may use one SBUF-to-SBUF all-reduce. Only the decode B1 row form ([1, F], bf16 or fp32, F <= 8192) is
# proven on device for every shape the step uses. A prefill [128, 8192] fp32 sb2sb tile failed to post (runtime:
# "Unsupported algorithm for two-dimensional (sb2sb) input", op 362 = l20.i_ar at 966ed07), so every multi-row
# all-reduce goes HBM to HBM. USMITH_AR_SB_ROWS=32 restores the T008 decode B8/B32 form (posted on device).
AR_SB_ROWS = int(os.environ.get("USMITH_AR_SB_ROWS", "1"))


def ar_plan(n: int, F: int, dtype: str, sb_rows: int | None = None):
    """The collectives ds_all_reduce issues for x [n, F]: [(src_mem, dst_mem, rows, cols, dtype)]. ds_all_reduce
    follows this list, so a static check of the plan is a check of the kernel."""
    sb_rows = AR_SB_ROWS if sb_rows is None else sb_rows
    if n <= sb_rows:
        return [("sbuf", "sbuf", n, F, dtype)]
    return [("hbm", "hbm", n, F, dtype)]


def ag_plan(n: int, F: int, dtype: str, world: int = 64):
    """The collectives ds_all_gather issues: one HBM all-gather of [n, F] into [world * n, F]."""
    return [("hbm", "hbm", n, F, dtype)]


@nki.jit
def ds_all_reduce(x, world: int = 64):
    """n <= AR_SB_ROWS: one SBUF all-reduce of [n, F]. Otherwise one HBM all-reduce of the whole [n, F] (private
    HBM source and destination, as in ds_all_gather), which is also 1 collective instead of ceil(n / 128)."""
    n, F = x.shape
    out = nl.ndarray((n, F), dtype=x.dtype, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    ((src_mem, _, _, _, _),) = ar_plan(n, F, "x")
    if src_mem == "sbuf":
        src = nl.ndarray((n, F), dtype=x.dtype, buffer=nl.sbuf, name=nm("ar_src"))
        nisa.dma_copy(dst=src, src=x)
        dst = nl.ndarray((n, F), dtype=x.dtype, buffer=nl.sbuf, name=nm("ar_dst"))
        ncc.all_reduce(srcs=[src], dsts=[dst], replica_group=_group(world), op=nl.add)
        nisa.dma_copy(dst=out, src=dst)
        return out
    xs = nl.ndarray((n, F), dtype=x.dtype, buffer=nl.hbm, name=nm("ar_src"))  # hbm-lint: allowed (collective source)
    for r0 in range(0, n, P):  # HBM -> HBM DMAs of <= 128 rows, as step_ops._copy
        nisa.dma_copy(dst=xs[r0:min(n, r0 + P), 0:F], src=x[r0:min(n, r0 + P), 0:F])
    s = nl.ndarray((n, F), dtype=x.dtype, buffer=nl.hbm, name=nm("ar_sum"))  # hbm-lint: allowed (collective destination)
    ncc.all_reduce(srcs=[xs], dsts=[s], replica_group=_group(world), op=nl.add)
    for r0 in range(0, n, P):
        nisa.dma_copy(dst=out[r0:min(n, r0 + P), 0:F], src=s[r0:min(n, r0 + P), 0:F])
    return out


GB = 32768  # bytes per partition of one gathered SBUF block


@nki.jit
def ds_all_gather(x, world: int = 64):
    """One HBM all-gather (rank-major rows [world * n, F]), then one HBM DMA into [n, world * F]. An SBUF gather
    holds world * F per partition, so a [n, 2020] bf16 logits gather would need 8 collectives of 256 columns
    (``ds_all_gather_sb``). The collective's source and destination are both private HBM (the LNC2 simulator
    requires matching buffers, and a step passes its temps in private HBM while a test passes shared
    inputs), so x is first copied into a private tile."""
    n, F = x.shape
    out = nl.ndarray((n, world * F), dtype=x.dtype, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    xs = nl.ndarray((n, F), dtype=x.dtype, buffer=nl.hbm, name=nm("ag_src"))  # hbm-lint: allowed (collective source)
    nisa.dma_copy(dst=xs, src=x)
    g = nl.ndarray((world * n, F), dtype=x.dtype, buffer=nl.hbm, name=nm("ag_rows"))  # hbm-lint: allowed (collective destination)
    ncc.all_gather(srcs=[xs], dsts=[g], replica_group=_group(world), collective_dim=0)
    nisa.dma_copy(dst=out.ap(pattern=[[world * F, n], [F, world], [1, F]], offset=0),
                  src=g.ap(pattern=[[F, n], [n * F, world], [1, F]], offset=0))
    return out


@nki.jit
def ds_all_gather_sb(x, world: int = 64):
    """Gathered in column blocks of cb so the SBUF destination [rows, world * cb] stays <= 32 KiB per
    partition (the vocab logits gather is 252 KiB per row), then stored rank-major into [n, world * F]."""
    n, F = x.shape
    out = nl.ndarray((n, world * F), dtype=x.dtype, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    isz = 4 if x.dtype == nl.float32 else 2
    CB = max(1, min(F, GB // (world * isz)))
    for r0 in range(0, n, P):
        tt = min(P, n - r0)
        for c0 in range(0, F, CB):
            cb = min(CB, F - c0)
            g = f"ag{r0}_{c0}"
            src = nl.ndarray((tt, cb), dtype=x.dtype, buffer=nl.sbuf, name=nm(f"{g}_src"))
            nisa.dma_copy(dst=src, src=x[r0:r0 + tt, c0:c0 + cb])
            dst = nl.ndarray((tt, world * cb), dtype=x.dtype, buffer=nl.sbuf, name=nm(f"{g}_dst"))
            ncc.all_gather(srcs=[src], dsts=[dst], replica_group=_group(world), collective_dim=1)
            nisa.dma_copy(dst=out.ap(pattern=[[world * F, tt], [F, world], [1, cb]], offset=r0 * world * F + c0),
                          src=dst.ap(pattern=[[world * cb, tt], [cb, world], [1, cb]], offset=0))
    return out


@nki.jit
def ds_reduce_scatter(x, world: int = 64):
    WK, F = x.shape
    k = WK // world
    assert WK <= P
    out = nl.ndarray((k, F), dtype=x.dtype, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    src = nl.ndarray((WK, F), dtype=x.dtype, buffer=nl.sbuf, name=nm("rs_src"))
    nisa.dma_copy(dst=src, src=x)
    dst = nl.ndarray((k, F), dtype=x.dtype, buffer=nl.sbuf, name=nm("rs_dst"))
    ncc.reduce_scatter(srcs=[src], dsts=[dst], replica_group=_group(world), op=nl.add, collective_dim=0)
    nisa.dma_copy(dst=out, src=dst)
    return out
