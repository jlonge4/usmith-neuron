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
Rows go in 128-row tiles; the Sinkhorn runs on the free dimension of each row, one reduce + reciprocal + one multiply per
normalize over all hc x hc values (3D views). Decode tiles (n <= SMALL) take the row statistic on 128
partitions and the mix matmul in blocks (_mix_blocks): about T * n / 128 + 2 matmuls instead of T = 160 (T014).
"""
from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl

from engines.deepseek_v4_1_flash.kernels.scope import nm

P = 128
SMALL = 32  # row tiles up to this many rows take the 128-partition row statistic


def _mix_blocks(xT, fwt, tt, T, MIX, g):
    """mixes [tt, MIX] (PSUM) = x_flat @ hc_fn^T for a small row tile, in about T * tt / 128 matmuls instead
    of T: the stationary holds G = 128 // tt steps t' x tt rows (column t' * tt + b), the moving w steps t x
    MIX (w * MIX <= 512); the wanted t' == t terms are masked out of the [G * tt, w * MIX] product, and a
    selector matmul sums the partitions of each row b into one accumulator [tt, w_max * MIX]."""
    G = P // tt
    W = min(G, 512 // MIX)
    # x^T reordered t-major: xTt[p, t * tt + b] = xT[p, b * T + t]
    xTt = nl.ndarray((P, T * tt), dtype=xT.dtype, buffer=nl.sbuf, name=nm(f"{g}_xTt"))
    nisa.tensor_copy(dst=xTt, src=xT.ap(pattern=[[tt * T, P], [1, T], [T, tt]], offset=0))
    # partition q of a stationary block holds step t' = q // tt, row b = q mod tt; built from iotas and compares
    # only (no mod / divide). sel[q, b] = sum over t' of (q == t' * tt + b)
    qa = nl.ndarray((P, G * tt), dtype=nl.int32, buffer=nl.sbuf, name=nm(f"{g}_qa"))
    nisa.iota(qa, [[0, G * tt]], offset=0, channel_multiplier=1)
    tb = nl.ndarray((P, G * tt), dtype=nl.int32, buffer=nl.sbuf, name=nm(f"{g}_tb"))
    nisa.iota(tb, [[1, G * tt]], offset=0, channel_multiplier=0)  # t' * tt + b at column t' * tt + b
    eq = nl.ndarray((P, G * tt), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_eq"))
    nisa.tensor_copy(dst=eq, src=qa)
    tbf = nl.ndarray((P, G * tt), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_tbf"))
    nisa.tensor_copy(dst=tbf, src=tb)
    nisa.tensor_tensor(eq, eq, tbf, nl.subtract)
    nisa.tensor_scalar(eq, eq, op0=nl.equal, operand0=0.0)
    sel = nl.ndarray((P, tt), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_sel"))
    nisa.tensor_reduce(dst=sel, op=nl.add, data=eq.ap(pattern=[[G * tt, P], [1, tt], [tt, G]], offset=0), axis=2)
    # v[q, j] = q - j * tt: moving step t1 + j matches partition q iff 0 <= v - (t1 - t0) * tt < tt
    qj = nl.ndarray((P, W), dtype=nl.int32, buffer=nl.sbuf, name=nm(f"{g}_qj"))
    nisa.iota(qj, [[0, W]], offset=0, channel_multiplier=1)
    jt = nl.ndarray((P, W), dtype=nl.int32, buffer=nl.sbuf, name=nm(f"{g}_jt"))
    nisa.iota(jt, [[tt, W]], offset=0, channel_multiplier=0)
    dt = nl.ndarray((P, W), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_dt"))
    nisa.tensor_copy(dst=dt, src=qj)
    jtf = nl.ndarray((P, W), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_jtf"))
    nisa.tensor_copy(dst=jtf, src=jt)
    nisa.tensor_tensor(dt, dt, jtf, nl.subtract)
    mk2 = nl.ndarray((P, W), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_mk2"))
    acc = nl.ndarray((tt, W * MIX), dtype=nl.float32, buffer=nl.psum, name=nm(f"{g}_acc"))
    mk = nl.ndarray((P, W), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_mk"))
    pr = nl.ndarray((P, W * MIX), dtype=nl.float32, buffer=nl.psum, name=nm(f"{g}_pr"))
    pm = nl.ndarray((P, W * MIX), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_pm"))
    first = True
    for t0 in range(0, T, G):
        ga = min(G, T - t0)
        K = ga * tt
        for t1 in range(t0, t0 + ga, W):
            w = min(W, t0 + ga - t1)
            nisa.nc_matmul(dst=pr[0:K, 0:w * MIX], stationary=xTt[0:P, t0 * tt:(t0 + ga) * tt],
                           moving=fwt[0:P, t1 * MIX:(t1 + w) * MIX], accumulate=False)
            # keep the terms with t' == t
            c0 = float((t1 - t0) * tt)
            nisa.tensor_scalar(mk[0:K, 0:w], dt[0:K, 0:w], op0=nl.greater_equal, operand0=c0)
            nisa.tensor_scalar(mk2[0:K, 0:w], dt[0:K, 0:w], op0=nl.less, operand0=c0 + tt)
            nisa.tensor_tensor(mk[0:K, 0:w], mk[0:K, 0:w], mk2[0:K, 0:w], nl.multiply)
            nisa.tensor_tensor(pm.ap(pattern=[[W * MIX, K], [MIX, w], [1, MIX]], offset=0),
                               pr.ap(pattern=[[W * MIX, K], [MIX, w], [1, MIX]], offset=0),
                               mk.ap(pattern=[[W, K], [1, w], [0, MIX]], offset=0), nl.multiply)
            nisa.nc_matmul(dst=acc[0:tt, 0:w * MIX], stationary=sel[0:K, 0:tt], moving=pm[0:K, 0:w * MIX],
                           accumulate=not first, is_stationary_onezero=True)  # sel is 0 / 1: fp32 at 2x
            first = False
    mx = nl.ndarray((tt, MIX), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_mx"))
    nisa.tensor_reduce(dst=mx, op=nl.add, data=acc.ap(pattern=[[W * MIX, tt], [1, MIX], [MIX, W]], offset=0), axis=2)
    return mx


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
    fwt = fw  # t-major [P, t * MIX + m] for the blocked small-tile matmul
    if mix_major and n <= SMALL:
        fwt = nl.ndarray((P, T * MIX), dtype=fnT.dtype, buffer=nl.sbuf, name=nm("fwt"))
        nisa.tensor_copy(dst=fwt, src=fw.ap(pattern=[[T * MIX, P], [1, T], [T, MIX]], offset=0))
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
        # x^T: column b*T + t holds x[r0 + b, p*T + t]  (320 B contiguous per partition and row)
        xT = nl.ndarray((P, tt * T), dtype=x.dtype, buffer=nl.sbuf, name=nm(f"{g}_xT"))
        nisa.dma_copy(dst=xT, src=x.ap(pattern=[[T, P], [KD, tt], [1, T]], offset=r0 * KD))  # dma-lint: allowed
        # row statistic: rsqrt(mean(x^2) + eps)
        rs = nl.ndarray((tt, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_rs"))
        if tt <= SMALL:  # from x^T on all 128 partitions, then one matmul sums the partitions
            sq = nl.ndarray((P, tt * T), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_sq"))
            nisa.tensor_tensor(sq, xT, xT, nl.multiply)
            part = nl.ndarray((P, tt), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_part"))
            nisa.tensor_reduce(dst=part, op=nl.add, data=sq.ap(pattern=[[tt * T, P], [T, tt], [1, T]], offset=0), axis=2)
            ones = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_one"))
            nisa.memset(ones, 1.0)
            pss = nl.ndarray((tt, 1), dtype=nl.float32, buffer=nl.psum, name=nm(f"{g}_pss"))
            nisa.nc_matmul(dst=pss, stationary=part, moving=ones, is_moving_onezero=True)
            nisa.activation(rs, op=nl.rsqrt, data=pss, scale=1.0 / KD, bias=norm_eps)
        else:  # rows on partitions
            xr = nl.ndarray((tt, KD), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_xr"))
            nisa.dma_copy(dst=xr, src=x.ap(pattern=[[KD, tt], [1, KD]], offset=r0 * KD))
            sq = nl.ndarray((tt, KD), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_sq"))
            nisa.activation_reduce(sq, op=nl.square, data=xr, reduce_op=nl.add, reduce_res=rs)
            nisa.activation(rs, op=nl.rsqrt, data=rs, scale=1.0 / KD, bias=norm_eps)
        if fnT.dtype != x.dtype:
            xc = nl.ndarray((P, tt * T), dtype=fnT.dtype, buffer=nl.sbuf, name=nm(f"{g}_xTc"))
            nisa.tensor_copy(dst=xc, src=xT)
            xT = xc
        if n <= SMALL:  # (fwt is t-major only then)
            ps = _mix_blocks(xT, fwt, tt, T, MIX, g)
        else:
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

        # comb[j, k] at column j*hc + k; every normalize is one reduce, + eps, reciprocal and one multiply over
        # all hc x hc values (tensor_tensor divide is integer-only on device)
        H2 = hc * hc
        c = nl.ndarray((tt, H2), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_c"))
        red = nl.ndarray((tt, hc), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_red"))
        by_row = c.ap(pattern=[[H2, tt], [hc, hc], [1, hc]], offset=0)  # [., j, k]: reduce over k
        by_col = c.ap(pattern=[[H2, tt], [1, hc], [hc, hc]], offset=0)  # [., k, j]: reduce over j
        red_b = red.ap(pattern=[[hc, tt], [1, hc], [0, hc]], offset=0)  # red[i] over the view's reduced axis
        mc = m.ap(pattern=[[MIX, tt], [hc, hc], [1, hc]], offset=2 * hc)
        nisa.tensor_reduce(dst=red, op=nl.maximum, data=mc, axis=2)
        nisa.tensor_tensor(by_row, mc, red_b, nl.subtract)
        nisa.activation(c, op=nl.exp, data=c)
        nisa.tensor_reduce(dst=red, op=nl.add, data=by_row, axis=2)
        nisa.reciprocal(dst=red, data=red)
        nisa.tensor_tensor(by_row, by_row, red_b, nl.multiply)
        nisa.tensor_scalar(c, c, op0=nl.add, operand0=hc_eps)

        def norm(view, bcast):
            nisa.tensor_reduce(dst=red, op=nl.add, data=view, axis=2)
            nisa.tensor_scalar(red, red, op0=nl.add, operand0=hc_eps)
            nisa.reciprocal(dst=red, data=red)
            nisa.tensor_tensor(view, view, bcast, nl.multiply)

        norm(by_col, red_b)
        for _ in range(iters - 1):
            norm(by_row, red_b)
            norm(by_col, red_b)
        nisa.dma_copy(dst=comb_o.reshape((n, hc * hc))[r0:r0 + tt, 0:hc * hc], src=c)
    return pre_o, post_o, comb_o
