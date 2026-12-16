"""DeepSeek-V4.1 hyper-connection mix (Block.hc_mixes + hc_split_sinkhorn) in NKI.

x [n, hc=4, D=5120] (the residual stream, bf16), hc_fn^T [hc*D=20480, 24] (bf16, T006; stored
transposed so each partition reads 160 x 24 values = 7680 B contiguous), hc_scale [3], hc_base [24]
(fp32). Returns pre [n, 4], post [n, 4], comb [n, 4, 4] fp32:

  mixes = (x_flat @ hc_fn^T) * rsqrt(mean(x_flat^2) + norm_eps)
  pre   = sigmoid(mixes[:, 0:4] * s0 + base[0:4]) + hc_eps
  post  = 2 * sigmoid(mixes[:, 4:8] * s1 + base[4:8])
  comb  = softmax over k of (mixes[:, 8:24] * s2 + base[8:24]) viewed [j, k], + hc_eps, then column
          normalize (sum over j), then (iters - 1) x (row normalize, column normalize), each with +hc_eps.

The contraction index is k = p * 160 + t (partition p, step t), for x^T and hc_fn^T alike.
Rows go in 128-row tiles; the Sinkhorn runs on the free dimension of each row.
"""
from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl

from engines.deepseek_v4_1_flash.kernels.scope import nm

P = 128


@nki.jit
def ds_hc_mix(x, fnT, scale, base, iters: int = 20, hc_eps: float = 1e-6, norm_eps: float = 1e-20,
              mix_major: bool = False):
    """mix_major: the weight is the program's hc_fn [mix, hc * D] (read as 160-value runs per partition and
    mix row) instead of hc_fn^T. An fp32 weight (campaign hc_dtype=fp32) runs the matmul in fp32."""
    n, hc, D = x.shape
    MIX, KD = fnT.shape if mix_major else fnT.shape[::-1]
    assert KD == hc * D and MIX == (2 + hc) * hc and KD % P == 0
    T = KD // P
    pre_o = nl.ndarray((n, hc), dtype=nl.float32, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    post_o = nl.ndarray((n, hc), dtype=nl.float32, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    comb_o = nl.ndarray((n, hc, hc), dtype=nl.float32, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    fw = nl.ndarray((P, T * MIX), dtype=fnT.dtype, buffer=nl.sbuf, name=nm("fw"))
    if mix_major:  # fw[p, m * T + t] = fn[m, p * T + t]
        nisa.dma_copy(dst=fw, src=fnT.ap(pattern=[[T, P], [KD, MIX], [1, T]], offset=0))
    else:  # fw[p, t * MIX + m] = fnT[p * T + t, m]
        nisa.dma_copy(dst=fw, src=fnT.reshape((P, T * MIX)))
    # m = m * scale_cols + base, scale_cols = [s0]*hc + [s1]*hc + [s2]*hc*hc; loaded once for all row tiles
    pr = min(P, n)
    sc = nl.ndarray((pr, MIX), dtype=nl.float32, buffer=nl.sbuf, name=nm("sc"))
    nisa.dma_copy(dst=sc[0:pr, 0:hc], src=scale.ap(pattern=[[0, pr], [0, hc]], offset=0))
    nisa.dma_copy(dst=sc[0:pr, hc:2 * hc], src=scale.ap(pattern=[[0, pr], [0, hc]], offset=1))
    nisa.dma_copy(dst=sc[0:pr, 2 * hc:MIX], src=scale.ap(pattern=[[0, pr], [0, hc * hc]], offset=2))
    bs = nl.ndarray((pr, MIX), dtype=nl.float32, buffer=nl.sbuf, name=nm("bs"))
    nisa.dma_copy(dst=bs, src=base.ap(pattern=[[0, pr], [1, MIX]], offset=0))
    for r0 in range(0, n, P):
        tt = min(P, n - r0)
        g = f"r{r0}"
        # row statistic: rsqrt(mean(x^2) + eps), rows on partitions
        xr = nl.ndarray((tt, KD), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_xr"))
        nisa.dma_copy(dst=xr, src=x.ap(pattern=[[KD, tt], [1, KD]], offset=r0 * KD))
        sq = nl.ndarray((tt, KD), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_sq"))
        rs = nl.ndarray((tt, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_rs"))
        nisa.activation_reduce(sq, op=nl.square, data=xr, reduce_op=nl.add, reduce_res=rs)
        nisa.activation(rs, op=nl.rsqrt, data=rs, scale=1.0 / KD, bias=norm_eps)
        # x^T: column b*T + t holds x[r0 + b, p*T + t]  (320 B contiguous per partition and row)
        xT = nl.ndarray((P, tt * T), dtype=x.dtype, buffer=nl.sbuf, name=nm(f"{g}_xT"))
        nisa.dma_copy(dst=xT, src=x.ap(pattern=[[T, P], [KD, tt], [1, T]], offset=r0 * KD))  # dma-lint: allowed
        if fnT.dtype != x.dtype:
            xc = nl.ndarray((P, tt * T), dtype=fnT.dtype, buffer=nl.sbuf, name=nm(f"{g}_xTc"))
            nisa.tensor_copy(dst=xc, src=xT)
            xT = xc
        ps = nl.ndarray((tt, MIX), dtype=nl.float32, buffer=nl.psum, name=nm(f"{g}_ps"))
        for t in range(T):
            nisa.nc_matmul(dst=ps, stationary=xT.ap(pattern=[[tt * T, P], [T, tt]], offset=t),
                           moving=fw.ap(pattern=[[T * MIX, P], [T, MIX]], offset=t) if mix_major
                           else fw[0:P, t * MIX:(t + 1) * MIX], accumulate=t > 0)
        m = nl.ndarray((tt, MIX), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_m"))
        nisa.tensor_scalar(m, ps, op0=nl.multiply, operand0=rs)
        nisa.tensor_tensor(m, m, sc[0:tt, 0:MIX], nl.multiply)
        nisa.tensor_tensor(m, m, bs[0:tt, 0:MIX], nl.add)

        pre = nl.ndarray((tt, hc), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_pre"))
        nisa.activation(pre, op=nl.sigmoid, data=m[0:tt, 0:hc])
        nisa.tensor_scalar(pre, pre, op0=nl.add, operand0=hc_eps)
        nisa.dma_copy(dst=pre_o[r0:r0 + tt, 0:hc], src=pre)
        post = nl.ndarray((tt, hc), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_post"))
        nisa.activation(post, op=nl.sigmoid, data=m[0:tt, hc:2 * hc])
        nisa.tensor_scalar(post, post, op0=nl.multiply, operand0=2.0)
        nisa.dma_copy(dst=post_o[r0:r0 + tt, 0:hc], src=post)

        # comb[j, k] at column j*hc + k. Row softmax over k.
        c = nl.ndarray((tt, hc * hc), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_c"))
        red = nl.ndarray((tt, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_red"))
        for j in range(hc):
            src = m[0:tt, 2 * hc + j * hc:2 * hc + (j + 1) * hc]
            dst = c[0:tt, j * hc:(j + 1) * hc]
            nisa.tensor_reduce(dst=red, data=src, op=nl.maximum, axis=1)
            nisa.tensor_scalar(red, red, op0=nl.multiply, operand0=-1.0)
            nisa.activation(dst, op=nl.exp, data=src, bias=red)
            nisa.tensor_reduce(dst=red, data=dst, op=nl.add, axis=1)
            nisa.reciprocal(dst=red, data=red)
            nisa.tensor_scalar(dst, dst, op0=nl.multiply, operand0=red, op1=nl.add, operand1=hc_eps)
        col = nl.ndarray((tt, hc), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_col"))

        def col_norm():
            nisa.tensor_tensor(col, c[0:tt, 0:hc], c[0:tt, hc:2 * hc], nl.add)
            for j in range(2, hc):
                nisa.tensor_tensor(col, col, c[0:tt, j * hc:(j + 1) * hc], nl.add)
            nisa.tensor_scalar(col, col, op0=nl.add, operand0=hc_eps)
            nisa.reciprocal(dst=col, data=col)
            for j in range(hc):
                nisa.tensor_tensor(c[0:tt, j * hc:(j + 1) * hc], c[0:tt, j * hc:(j + 1) * hc], col, nl.multiply)

        def row_norm():
            for j in range(hc):
                dst = c[0:tt, j * hc:(j + 1) * hc]
                nisa.tensor_reduce(dst=red, data=dst, op=nl.add, axis=1)
                nisa.tensor_scalar(red, red, op0=nl.add, operand0=hc_eps)
                nisa.reciprocal(dst=red, data=red)
                nisa.tensor_scalar(dst, dst, op0=nl.multiply, operand0=red)

        col_norm()
        for _ in range(iters - 1):
            row_norm()
            col_norm()
        nisa.dma_copy(dst=comb_o.reshape((n, hc * hc))[r0:r0 + tt, 0:hc * hc], src=c)
    return pre_o, post_o, comb_o
