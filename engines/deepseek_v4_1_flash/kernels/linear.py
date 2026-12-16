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


@nki.jit
def ds_linear(x, w):
    """x [n, K] bf16, w [K, N] bf16/fp8 -> [n, N] bf16."""
    n, K = x.shape
    K2, N = w.shape
    Pk = min(P, K)  # contraction partitions (K < 128: one partial tile, e.g. the shared expert's w2)
    assert K == K2 and K % Pk == 0
    J = K // Pk
    out = nl.ndarray((n, N), dtype=nl.bfloat16, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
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
