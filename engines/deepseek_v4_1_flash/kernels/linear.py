"""Dense linear y = x @ W for the DeepSeek-V4.1 projections (wq_a, wq_b, wkv, wo_b, shared expert,
engram e_wkv, lm head) at LNC2 TP64 per-rank shapes. W is bf16 or fp8 (trn2 e4m3; per-channel scales
are applied by the caller's export, not here).

The contraction index is k = p * J + j (J = K / 128) for x^T and W alike, so each partition reads a
contiguous run of W per output block (J * NB elements). Output columns go in 512-wide blocks (one
PSUM bank); for each block the weights are loaded once and every 128-row tile of x reuses them.
"""
from __future__ import annotations

import os

import nki
import nki.isa as nisa
import nki.language as nl

from engines.deepseek_v4_1_flash.kernels.scope import into, nm

P = 128
NB = 512


GB = 4  # PSUM banks (512 fp32 columns each) accumulated at once on the decode path
WMAX = 48 * 1024  # weight bytes per partition per DMA chunk on the decode path


def _linear_rows(x, w, out, n: int, K: int, N: int, Pk: int, J: int):
    """n <= 128 rows (decode): x^T loaded once; up to GB output blocks share each stationary x^T column
    (contraction step j outer, blocks inner), weights in [Pk, JC, gw] chunks; one cast and one output DMA."""
    isz = 1 if w.dtype != nl.bfloat16 and w.dtype != nl.float16 else 2
    # T019 core split, opt-in only (USMITH_CORE_SPLIT=1, set by build_step --grid 2): each physical core computes
    # half the columns, then a core barrier on the shared output. The device tracer returns num_programs(0) = 2
    # for every LNC2 compile, grid or not (it traces the kernel once per core), so gating on num_programs alone
    # turned the split on in every LNC2 build since 33d14ed; the 88db6cf decode_1_L0 rollout then gave all-zero
    # logits. The simulator returns 1 without a grid, which is why no simulate test saw it.
    split = (os.environ.get("USMITH_CORE_SPLIT", "0") == "1" and nl.num_programs(0) == 2
             and N % 2 == 0 and N >= 2 * 64)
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
def ds_linear(x, w, out=None):
    """x [n, K] bf16, w [K, N] bf16/fp8 -> [n, N] bf16."""
    n, K = x.shape
    K2, N = w.shape
    Pk = min(P, K)  # contraction partitions (K < 128: one partial tile, e.g. the shared expert's w2)
    assert K == K2 and K % Pk == 0
    J = K // Pk
    out = into(out, (n, N), nl.bfloat16)
    if n <= P:
        _linear_rows(x, w, out, n, K, N, Pk, J)
        return out
    isz = 1 if w.dtype != nl.bfloat16 and w.dtype != nl.float16 else 2
    bg = max(1, min(GB, WMAX // (J * NB * isz)))
    for g0 in range(0, N, bg * NB):
        gw = min(bg * NB, N - g0)
        blocks = [(b0, min(NB, gw - b0)) for b0 in range(0, gw, NB)]
        wb = nl.ndarray((Pk, J, gw), dtype=w.dtype, buffer=nl.sbuf, name=nm(f"w{g0}"))
        nisa.dma_copy(dst=wb, src=w.ap(pattern=[[J * N, Pk], [N, J], [1, gw]], offset=g0))  # dma-lint: allowed
        for r0 in range(0, n, P):
            tt = min(P, n - r0)
            g = f"c{g0}r{r0}"
            xT = nl.ndarray((Pk, tt * J), dtype=x.dtype, buffer=nl.sbuf, name=nm(f"{g}_xT"))
            nisa.dma_copy(dst=xT, src=x.ap(pattern=[[J, Pk], [K, tt], [1, J]], offset=r0 * K))  # dma-lint: allowed
            ps = [nl.ndarray((tt, cb), dtype=nl.float32, buffer=nl.psum, name=nm(f"{g}b{b0}_ps")) for b0, cb in blocks]
            for j in range(J):
                st = xT.ap(pattern=[[tt * J, Pk], [J, tt]], offset=j)
                for (b0, cb), pb in zip(blocks, ps):
                    nisa.nc_matmul(dst=pb, stationary=st, moving=wb[0:Pk, j, b0:b0 + cb], accumulate=j > 0)
            y = nl.ndarray((tt, gw), dtype=nl.bfloat16, buffer=nl.sbuf, name=nm(f"{g}_y"))
            for (b0, cb), pb in zip(blocks, ps):
                nisa.tensor_copy(dst=y[0:tt, b0:b0 + cb], src=pb)
            nisa.dma_copy(dst=out[r0:r0 + tt, g0:g0 + gw], src=y)  # dma-lint: allowed
    return out


# ------------------------------------------------------------------ fp8 double-row (lin_dtype=fp8dr)
E4M3_MAX = 240.0  # trn2 fp8 e4m3 (IEEE style)


def _fp8dr_tile(x, w, sN, out, r0: int, n: int, K: int, N: int, Pk: int, J: int, g: str):
    """Rows r0 .. r0 + n (n <= 128) of y = (q(x) @ w) * s_x * s, q(x) = e4m3(x / s_x) with a per-row power-of-two
    s_x (|x / s_x| <= 240). The contraction index is k = p * J + j; double-row pairs are (j, j + 1)."""
    from engines.deepseek_v4_1_flash.kernels.quant import ceil_pow2
    f32, bf, f8 = nl.float32, nl.bfloat16, nl.float8_e4m3
    xT = nl.ndarray((Pk, n * J), dtype=x.dtype, buffer=nl.sbuf, name=nm(f"{g}_xT"))
    nisa.dma_copy(dst=xT, src=x.ap(pattern=[[J, Pk], [K, n], [1, J]], offset=r0 * K))  # dma-lint: allowed
    ax = nl.ndarray((Pk, n * J), dtype=f32, buffer=nl.sbuf, name=nm(f"{g}_ax"))
    nisa.activation(ax, op=nl.abs, data=xT)
    mp = nl.ndarray((Pk, n), dtype=f32, buffer=nl.sbuf, name=nm(f"{g}_mp"))
    nisa.tensor_reduce(dst=mp, data=ax.ap(pattern=[[n * J, Pk], [J, n], [1, J]], offset=0), op=nl.maximum, axis=2)
    mt = nl.ndarray((n, Pk), dtype=f32, buffer=nl.psum, name=nm(f"{g}_mt"))
    nisa.nc_transpose(dst=mt, data=mp)
    am = nl.ndarray((n, 1), dtype=f32, buffer=nl.sbuf, name=nm(f"{g}_am"))
    nisa.tensor_reduce(dst=am, data=mt, op=nl.maximum, axis=1)
    nisa.tensor_scalar(am, am, op0=nl.maximum, operand0=1e-30, op1=nl.multiply, operand1=1.0 / E4M3_MAX)
    sx = nl.ndarray((n, 1), dtype=f32, buffer=nl.sbuf, name=nm(f"{g}_sx"))
    tmp = nl.ndarray((n, 1), dtype=f32, buffer=nl.sbuf, name=nm(f"{g}_tmp"))
    ceil_pow2(sx, am, tmp)
    inv = nl.ndarray((n, 1), dtype=f32, buffer=nl.sbuf, name=nm(f"{g}_inv"))
    nisa.reciprocal(dst=inv, data=sx)  # a power of two: exact, and exact in bf16
    it = nl.ndarray((1, n), dtype=f32, buffer=nl.psum, name=nm(f"{g}_it"))
    nisa.nc_transpose(dst=it, data=inv)
    itb = nl.ndarray((1, n), dtype=bf, buffer=nl.sbuf, name=nm(f"{g}_itb"))
    nisa.tensor_copy(dst=itb, src=it)
    ones = nl.ndarray((1, Pk), dtype=bf, buffer=nl.sbuf, name=nm(f"{g}_one"))
    nisa.memset(ones, 1.0)
    ib = nl.ndarray((Pk, n), dtype=f32, buffer=nl.psum, name=nm(f"{g}_ib"))
    nisa.nc_matmul(dst=ib, stationary=ones, moving=itb, accumulate=False)  # 1 / s_x of row i on every partition
    ibs = nl.ndarray((Pk, n), dtype=f32, buffer=nl.sbuf, name=nm(f"{g}_ibs"))
    nisa.tensor_copy(dst=ibs, src=ib)
    # q(x) j-major with the rows padded to NP (a multiple of 16): column j * NP + b. The double-row pair (j, j + 1)
    # is then a second AP dim of Num 2 and step NP; the device requires that step % 16 == 0 (BIR verification
    # NCC_INLA001; the simulator does not check it)
    NP = -(-n // 16) * 16
    xq = nl.ndarray((Pk, J * NP), dtype=f8, buffer=nl.sbuf, name=nm(f"{g}_xq"))
    v3 = [[n * J, Pk], [J, n], [1, J]]
    nisa.tensor_tensor(xq.ap(pattern=[[J * NP, Pk], [1, n], [NP, J]], offset=0), xT.ap(pattern=v3, offset=0),
                       ibs.ap(pattern=[[n, Pk], [1, n], [0, J]], offset=0), nl.multiply)
    y = nl.ndarray((n, N), dtype=bf, buffer=nl.sbuf, name=nm(f"{g}_y"))
    yf = nl.ndarray((n, NB), dtype=f32, buffer=nl.sbuf, name=nm(f"{g}_yf"))
    for g0 in range(0, N, GB * NB):
        gw = min(GB * NB, N - g0)
        blocks = [(b0, min(NB, gw - b0)) for b0 in range(0, gw, NB)]
        ps = [nl.ndarray((n, cb), dtype=f32, buffer=nl.psum, name=nm(f"{g}g{g0}b{b0}_ps")) for b0, cb in blocks]
        JC = max(2, min(J, (WMAX // gw) // 2 * 2))
        for j0 in range(0, J, JC):
            jn = min(JC, J - j0)
            gw16 = -(-gw // 16) * 16  # the moving pair step (the tile's j stride) must be a multiple of 16 too
            wt = nl.ndarray((Pk, jn, gw16), dtype=w.dtype, buffer=nl.sbuf, name=nm(f"{g}g{g0}j{j0}_w"))
            nisa.dma_copy(dst=wt[0:Pk, 0:jn, 0:gw],
                          src=w.ap(pattern=[[J * N, Pk], [N, jn], [1, gw]], offset=j0 * N + g0))  # dma-lint: allowed
            for j in range(j0, j0 + jn, 2):
                st = xq.ap(pattern=[[J * NP, Pk], [NP, 2], [1, n]], offset=j * NP)
                for (b0, cb), pb in zip(blocks, ps):
                    nisa.nc_matmul(dst=pb, stationary=st, moving=wt[0:Pk, j - j0:j - j0 + 2, b0:b0 + cb],
                                   accumulate=j > 0, perf_mode="double_row")
        for (b0, cb), pb in zip(blocks, ps):
            c = g0 + b0
            nisa.tensor_tensor(yf[0:n, 0:cb], pb, sN[0:n, c:c + cb], nl.multiply)
            nisa.tensor_scalar(y[0:n, c:c + cb], yf[0:n, 0:cb], op0=nl.multiply, operand0=sx)
    nisa.dma_copy(dst=out[r0:r0 + n, 0:N], src=y)


@nki.jit
def ds_linear_fp8dr(x, w, s, out=None):
    """x [n, K] bf16, w [K, N] trn2 e4m3, s [N] fp32 (per-column power-of-two scale) -> [n, N] bf16:
    y = (e4m3(x / s_x) @ w) * s_x * s with a per-row power-of-two s_x, double-row fp8 matmuls."""
    n, K = x.shape
    K2, N = w.shape
    assert K == K2
    Pk = min(P, K)
    J = K // Pk
    if J % 2:  # double-row pairs need an even J: halve the partitions
        assert Pk % 2 == 0, K
        Pk, J = Pk // 2, J * 2
    assert Pk * J == K
    out = into(out, (n, N), nl.bfloat16)
    tn = min(P, n)
    sN = nl.ndarray((tn, N), dtype=nl.float32, buffer=nl.sbuf, name=nm("sN"))
    nisa.dma_copy(dst=sN, src=s.ap(pattern=[[0, tn], [1, N]], offset=0))
    for r0 in range(0, n, P):
        _fp8dr_tile(x, w, sN, out, r0, min(P, n - r0), K, N, Pk, J, f"r{r0}")
    return out
