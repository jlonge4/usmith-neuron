"""Dense linear y = x @ W for the DeepSeek-V4.1 projections (wq_a, wq_b, wkv, wo_b, shared expert,
engram e_wkv, lm head) at LNC2 TP64 per-rank shapes. W is bf16 or fp8 (trn2 e4m3; per-channel scales
are applied by the caller's export, not here).

The contraction index is k = p * J + j (J = K / 128) for x^T and W alike, so each partition reads a
contiguous run of W per output block (J * NB elements). Output columns go in 512-wide blocks (one
PSUM bank); for each block the weights are loaded once and every 128-row tile of x reuses them.
"""
from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl

from engines.deepseek_v4_1_flash.kernels.scope import nm

P = 128
NB = 512


GB = 4  # PSUM banks (512 fp32 columns each) accumulated at once on the decode path
WMAX = 48 * 1024  # weight bytes per partition per DMA chunk on the decode path


def _linear_rows(x, w, out, n: int, K: int, N: int, Pk: int, J: int):
    """n <= 128 rows (decode): x^T loaded once; up to GB output blocks share each stationary x^T column
    (contraction step j outer, blocks inner), weights in [Pk, JC, gw] chunks; one cast and one output DMA."""
    isz = 1 if w.dtype != nl.bfloat16 and w.dtype != nl.float16 else 2
    # LNC2 launched as a 2-program grid: each physical core computes half the columns, then a core barrier
    # on the shared output (a 1-program launch runs the whole op on both cores)
    split = nl.num_programs(0) == 2 and N % 2 == 0 and N >= 2 * 64
    Nh = N // 2 if split else N
    c0 = nl.program_id(0) * Nh if split else 0
    xT = nl.ndarray((Pk, n * J), dtype=x.dtype, buffer=nl.sbuf, name=nm("xT"))
    nisa.dma_copy(dst=xT, src=x.ap(pattern=[[J, Pk], [K, n], [1, J]], offset=0))  # dma-lint: allowed
    y = nl.ndarray((n, Nh), dtype=nl.bfloat16, buffer=nl.sbuf, name=nm("y"))
    for g0 in range(0, Nh, GB * NB):
        gw = min(GB * NB, Nh - g0)
        blocks = [(b0, min(NB, gw - b0)) for b0 in range(0, gw, NB)]
        ps = [nl.ndarray((n, cb), dtype=nl.float32, buffer=nl.psum, name=nm(f"g{g0}b{b0}_ps")) for b0, cb in blocks]
        JC = max(1, min(J, WMAX // (gw * isz)))
        for j0 in range(0, J, JC):
            jn = min(JC, J - j0)
            wt = nl.ndarray((Pk, jn, gw), dtype=w.dtype, buffer=nl.sbuf, name=nm(f"g{g0}j{j0}_w"))
            nisa.dma_copy(dst=wt, src=w.ap(pattern=[[J * N, Pk], [N, jn], [1, gw]], offset=j0 * N + c0 + g0))  # dma-lint: allowed
            for j in range(j0, j0 + jn):
                st = xT.ap(pattern=[[n * J, Pk], [J, n]], offset=j)
                for (b0, cb), pb in zip(blocks, ps):
                    nisa.nc_matmul(dst=pb, stationary=st, moving=wt[0:Pk, j - j0, b0:b0 + cb], accumulate=j > 0)
        for (b0, cb), pb in zip(blocks, ps):
            nisa.tensor_copy(dst=y[0:n, g0 + b0:g0 + b0 + cb], src=pb)
    if split:
        nisa.dma_copy(dst=out.ap(pattern=[[N, n], [1, Nh]], offset=c0), src=y)
        nisa.core_barrier(data=out, cores=(0, 1))
    else:
        nisa.dma_copy(dst=out[0:n, 0:N], src=y)


@nki.jit
def ds_linear(x, w):
    """x [n, K] bf16, w [K, N] bf16/fp8 -> [n, N] bf16."""
    n, K = x.shape
    K2, N = w.shape
    Pk = min(P, K)  # contraction partitions (K < 128: one partial tile, e.g. the shared expert's w2)
    assert K == K2 and K % Pk == 0
    J = K // Pk
    out = nl.ndarray((n, N), dtype=nl.bfloat16, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    if n <= P:
        _linear_rows(x, w, out, n, K, N, Pk, J)
        return out
    for c0 in range(0, N, NB):
        cb = min(NB, N - c0)
        wb = nl.ndarray((Pk, J, cb), dtype=w.dtype, buffer=nl.sbuf, name=nm(f"w{c0}"))
        nisa.dma_copy(dst=wb, src=w.ap(pattern=[[J * N, Pk], [N, J], [1, cb]], offset=c0))  # dma-lint: allowed
        for r0 in range(0, n, P):
            tt = min(P, n - r0)
            g = f"c{c0}r{r0}"
            xT = nl.ndarray((Pk, tt * J), dtype=x.dtype, buffer=nl.sbuf, name=nm(f"{g}_xT"))
            nisa.dma_copy(dst=xT, src=x.ap(pattern=[[J, Pk], [K, tt], [1, J]], offset=r0 * K))  # dma-lint: allowed
            ps = nl.ndarray((tt, cb), dtype=nl.float32, buffer=nl.psum, name=nm(f"{g}_ps"))
            for j in range(J):
                nisa.nc_matmul(dst=ps, stationary=xT.ap(pattern=[[tt * J, Pk], [J, tt]], offset=j),
                               moving=wb[0:Pk, j, 0:cb], accumulate=j > 0)
            y = nl.ndarray((tt, cb), dtype=nl.bfloat16, buffer=nl.sbuf, name=nm(f"{g}_y"))
            nisa.tensor_copy(dst=y, src=ps)
            nisa.dma_copy(dst=out[r0:r0 + tt, c0:c0 + cb], src=y)  # dma-lint: allowed
    return out
