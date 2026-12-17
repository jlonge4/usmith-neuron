"""DeepSeek-V4.1 routed experts, TP (T001: every expert's intermediate split over the 64 ranks), decode.

Specialized from engines/qwen3_6_35b_a3b/kernels/moe_decode.py (``moe_decode_experts``): same
per-row structure, with the DeepSeek-V4.1 shapes and math.

Per rank: w13 [E=384, H=5120, 2I=72] fp8 (gate columns 0..I-1, up columns I..2I-1), w2 [E, I=36, H] fp8.
Per decode row b and pick j: e = idx[b, j], gate|up = x_b @ w13[e], h = silu(min(gate, L)) *
clip(up, -L, L) * wt[b, j], y_b += h @ w2[e]. The result is this rank's partial (an all_reduce over
the 64 ranks completes it), fp32 [B, H].

* gate-up: ONE DMA per expert of its [H, 2I] slice as [128, 40 * 72], partition p holding rows
  h = p * 40 + j (2880 B contiguous per partition), offset by e through ``scalar_offset``;
  x^T comes from HBM in the same order; 40 matmuls accumulate all K=6 experts side by side
  (6 * 72 = 432 fp32 columns, one PSUM bank).
* down (ds_experts_decode_sb, the T008 builds): two experts per tile stacked on partitions [0, I) and
  [I, 2I); all K experts accumulate into one PSUM [1, 512] per column block, so s2 is dequantized into
  the weights in SBUF first.
* down (ds_experts_decode_hm, the entry ds_experts_decode): three experts per tile as the stationary, read
  h-major, with a block-diagonal activation as the moving, so each expert's output has its own PSUM
  columns and s2 applies after the matmul (see its docstring).
"""
from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl

from engines.deepseek_v4_1_flash.kernels.scope import into, nm

P = 128


def _hw_queue(n: int):
    return {"dge_mode": nisa.dge_mode.hwdge, "engine": nisa.engine.sync if n % 2 == 0 else nisa.engine.scalar}


def ds_experts_decode_sb(xn, idx, wt, w13, w2, limit: float = 10.0, tag: str = "dx", s13=None, s2=None):
    """xn [B, H] bf16 HBM, idx [B, K] int32 HBM, wt [B, K] fp32 HBM, w13 [E, H, 2I], w2 [E, I, H].
    s13 [E, 2I] / s2 [E, H] fp32 (optional): per-output-channel weight scales. The gate-up scale is
    applied to the matmul result; the down weights are dequantized to bf16 in SBUF (two experts per
    tile share one PSUM accumulation, so their scales cannot be applied after it).
    Returns the partial [B, H] fp32 as an SBUF tile."""
    B, H = xn.shape
    K = idx.shape[1]
    I = w2.shape[1]
    J = H // P
    G = 2 * I
    HB = 512
    assert H % P == 0 and K * G <= HB and K % 2 == 0 and 2 * I <= P
    out = nl.ndarray((B, H), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_out"))
    xT = nl.ndarray((P, B * J), dtype=xn.dtype, buffer=nl.sbuf, name=nm(f"{tag}_xT"))  # column b*J + j: h = p*J + j
    nisa.dma_copy(dst=xT, src=xn.ap(pattern=[[J, P], [H, B], [1, J]], offset=0))  # dma-lint: allowed (B * 10 KB total)
    ids = nl.ndarray((1, B * K), dtype=nl.int32, buffer=nl.sbuf, name=nm(f"{tag}_ids"))
    nisa.dma_copy(dst=ids, src=idx.reshape((1, B * K)))
    afs = nl.ndarray((1, B * K), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_afs"))
    nisa.dma_copy(dst=afs, src=wt.reshape((1, B * K)))

    for b in range(B):
        t = f"{tag}_r{b}"
        wgu = nl.ndarray((P, K * J * G), dtype=w13.dtype, buffer=nl.sbuf, name=nm(f"{t}_wgu"))
        for q in range(K):
            e_sb = ids[0:1, b * K + q:b * K + q + 1]
            nisa.dma_copy(dst=wgu[0:P, q * J * G:(q + 1) * J * G],  # dma-lint: allowed
                          src=w13.ap(pattern=[[J * G, P], [1, J * G]], offset=0, scalar_offset=e_sb),
                          **_hw_queue(q))
        wds = []
        for pr in range(K // 2):
            wd = nl.ndarray((2 * I, H), dtype=w2.dtype, buffer=nl.sbuf, name=nm(f"{t}_wd{pr}"))
            for h_ in range(2):
                e_sb = ids[0:1, b * K + 2 * pr + h_:b * K + 2 * pr + h_ + 1]
                nisa.dma_copy(dst=wd[h_ * I:(h_ + 1) * I, 0:H],  # dma-lint: allowed
                              src=w2.ap(pattern=[[H, I], [1, H]], offset=0, scalar_offset=e_sb),
                              **_hw_queue(h_ + 1))
            if s2 is not None:  # dequantize: row block h_ times s2[e_h] (broadcast over the I rows)
                sc = nl.ndarray((2 * I, H), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{t}_s2{pr}"))
                for h_ in range(2):
                    e_sb = ids[0:1, b * K + 2 * pr + h_:b * K + 2 * pr + h_ + 1]
                    nisa.dma_copy(dst=sc[h_ * I:(h_ + 1) * I, 0:H],  # dma-lint: allowed
                                  src=s2.ap(pattern=[[0, I], [1, H]], offset=0, scalar_offset=e_sb))
                wdq = nl.ndarray((2 * I, H), dtype=nl.bfloat16, buffer=nl.sbuf, name=nm(f"{t}_wdq{pr}"))
                nisa.tensor_tensor(wdq, wd, sc, nl.multiply)
                wd = wdq
            wds.append(wd)
        if s13 is not None:
            sg = nl.ndarray((1, K * G), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{t}_s13"))
            for q in range(K):
                e_sb = ids[0:1, b * K + q:b * K + q + 1]
                nisa.dma_copy(dst=sg[0:1, q * G:(q + 1) * G],  # dma-lint: allowed
                              src=s13.ap(pattern=[[G, 1], [1, G]], offset=0, scalar_offset=e_sb))
        gu = nl.ndarray((1, K * G), dtype=nl.float32, buffer=nl.psum)
        for j in range(J):
            nisa.nc_matmul(dst=gu, stationary=xT[0:P, b * J + j:b * J + j + 1],
                           moving=wgu.ap(pattern=[[K * J * G, P], [J * G, K], [1, G]], offset=j * G),
                           accumulate=j > 0)
        if s13 is not None:
            gsc = nl.ndarray((1, K * G), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{t}_gsc"))
            nisa.tensor_tensor(gsc, gu, sg, nl.multiply)
            gu = gsc
        acts = []
        for pr in range(K // 2):
            act = nl.ndarray((1, 2 * I), dtype=nl.bfloat16, buffer=nl.sbuf, name=nm(f"{t}_act{pr}"))
            for hh in range(2):
                q = 2 * pr + hh
                c0 = q * G
                gs = nl.ndarray((1, I), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{t}_gs{q}"))
                nisa.tensor_scalar(gs, gu[0:1, c0:c0 + I], op0=nl.minimum, operand0=limit)
                nisa.activation(gs, op=nl.silu, data=gs)
                nisa.tensor_scalar(gs, gs, op0=nl.multiply, operand0=afs[0:1, b * K + q:b * K + q + 1])
                up = nl.ndarray((1, I), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{t}_up{q}"))
                nisa.tensor_scalar(up, gu[0:1, c0 + I:c0 + G], op0=nl.minimum, operand0=limit,
                                   op1=nl.maximum, operand1=-limit)
                nisa.tensor_tensor(act[0:1, hh * I:(hh + 1) * I], gs, up, nl.multiply)
            tp = nl.ndarray((2 * I, 1), dtype=nl.bfloat16, buffer=nl.psum)
            nisa.nc_transpose(dst=tp, data=act)
            aT = nl.ndarray((2 * I, 1), dtype=nl.bfloat16, buffer=nl.sbuf, name=nm(f"{t}_aT{pr}"))
            nisa.tensor_copy(dst=aT, src=tp)
            acts.append((aT, wds[pr]))
        # engine ops may write a 1-partition slice only at partition 0/32/64/96, so row b > 0 is built
        # on partition 0 and placed by one SBUF DMA
        row = out if b == 0 else nl.ndarray((1, H), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{t}_row"))
        for h0 in range(0, H, HB):
            ps = nl.ndarray((1, HB), dtype=nl.float32, buffer=nl.psum)
            for k, (aT, wd) in enumerate(acts):
                nisa.nc_matmul(dst=ps, stationary=aT, moving=wd[0:2 * I, h0:h0 + HB], accumulate=k > 0)
            nisa.tensor_copy(dst=row[0:1, h0:h0 + HB], src=ps)
        if b > 0:
            nisa.dma_copy(dst=out[b:b + 1, 0:H], src=row)  # dma-lint: budget=32 (B - 1 = 31 rows at B = 32; the lint counts the loop bound)
    return out


def ds_experts_decode_hm(xn, idx, wt, w13, w2, o, limit: float = 10.0, tag: str = "dh", s13=None, s2=None):
    """As ds_experts_decode_sb, with the down projection h-major and s2 applied after it. Writes the partial
    [B, H] fp32 into the HBM tensor ``o``.

    gate-up: as ds_experts_decode_sb (x_b stationary, the K experts' [H, 2I] side by side as moving).
    down: g = P // I experts per group (3 at I = 36) stacked on partitions as the stationary w2 [g * I, H],
    columns read h-major (column p of matmul j is h = p * J + j); the moving is the block-diagonal
    activation [g * I, g] (expert q's activation in column q). Each matmul j writes [128 h, g], so expert q's
    output sits in its own columns of one PSUM tile [128, J * g] and its per-output-channel scale s2 applies
    after the matmul as a [128, J] fp32 tile per expert (one 160 B row per partition). This replaces the
    [I, H] fp32 broadcast of s2 (737 KB per pick) and the [2I, H] dequantize of ds_experts_decode_sb, and
    keeps about 35 KB per partition per row live instead of about 120 KB."""
    B, H = xn.shape
    K = idx.shape[1]
    I = w2.shape[1]
    J = H // P
    G = 2 * I
    g = min(K, P // I)
    groups = [list(range(q0, min(K, q0 + g))) for q0 in range(0, K, g)]
    assert H % P == 0 and K * G <= 512 and 2 * I <= P
    xT = nl.ndarray((P, B * J), dtype=xn.dtype, buffer=nl.sbuf, name=nm(f"{tag}_xT"))  # column b*J + j: h = p*J + j
    nisa.dma_copy(dst=xT, src=xn.ap(pattern=[[J, P], [H, B], [1, J]], offset=0))  # dma-lint: allowed (B * 10 KB total)
    ids = nl.ndarray((1, B * K), dtype=nl.int32, buffer=nl.sbuf, name=nm(f"{tag}_ids"))
    nisa.dma_copy(dst=ids, src=idx.reshape((1, B * K)))
    afs = nl.ndarray((1, B * K), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_afs"))
    nisa.dma_copy(dst=afs, src=wt.reshape((1, B * K)))
    # block-diagonal masks: mask_n[p, q] = 1 if q * I <= p < (q + 1) * I (n experts in the group)
    masks = {}
    for n in sorted({len(q) for q in groups}):
        it = nl.ndarray((n * I, n), dtype=nl.int32, buffer=nl.sbuf, name=nm(f"{tag}_mi{n}"))
        nisa.iota(it, [[-I, n]], offset=0, channel_multiplier=1)  # p - q * I
        mf = nl.ndarray((n * I, n), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_mf{n}"))
        nisa.tensor_copy(dst=mf, src=it)
        lo = nl.ndarray((n * I, n), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_ml{n}"))
        nisa.tensor_scalar(lo, mf, op0=nl.greater_equal, operand0=0.0)
        m = nl.ndarray((n * I, n), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_m{n}"))
        nisa.tensor_scalar(m, mf, op0=nl.less, operand0=float(I))
        nisa.tensor_tensor(m, m, lo, nl.multiply)
        masks[n] = m
    acc = nl.ndarray((P, B * J), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_acc"))  # column b*J + j: h = p*J + j

    for b in range(B):
        t = f"{tag}_r{b}"
        wgu = nl.ndarray((P, K * J * G), dtype=w13.dtype, buffer=nl.sbuf, name=nm(f"{t}_wgu"))
        for q in range(K):
            e_sb = ids[0:1, b * K + q:b * K + q + 1]
            nisa.dma_copy(dst=wgu[0:P, q * J * G:(q + 1) * J * G],  # dma-lint: allowed
                          src=w13.ap(pattern=[[J * G, P], [1, J * G]], offset=0, scalar_offset=e_sb),
                          **_hw_queue(q))
        wds, s2s = [], []
        for gi, grp in enumerate(groups):
            wd = nl.ndarray((len(grp) * I, H), dtype=w2.dtype, buffer=nl.sbuf, name=nm(f"{t}_wd{gi}"))
            for k, q in enumerate(grp):
                e_sb = ids[0:1, b * K + q:b * K + q + 1]
                nisa.dma_copy(dst=wd[k * I:(k + 1) * I, 0:H],  # dma-lint: allowed
                              src=w2.ap(pattern=[[H, I], [1, H]], offset=0, scalar_offset=e_sb),
                              **_hw_queue(q + 1))
            wds.append(wd)
        if s2 is not None:
            for q in range(K):
                st = nl.ndarray((P, J), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{t}_s2{q}"))
                e_sb = ids[0:1, b * K + q:b * K + q + 1]
                nisa.dma_copy(dst=st, src=s2.ap(pattern=[[J, P], [1, J]], offset=0, scalar_offset=e_sb))  # dma-lint: allowed
                s2s.append(st)
        if s13 is not None:
            sg = nl.ndarray((1, K * G), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{t}_s13"))
            for q in range(K):
                e_sb = ids[0:1, b * K + q:b * K + q + 1]
                nisa.dma_copy(dst=sg[0:1, q * G:(q + 1) * G],  # dma-lint: allowed
                              src=s13.ap(pattern=[[G, 1], [1, G]], offset=0, scalar_offset=e_sb))
        gu = nl.ndarray((1, K * G), dtype=nl.float32, buffer=nl.psum)
        for j in range(J):
            nisa.nc_matmul(dst=gu, stationary=xT[0:P, b * J + j:b * J + j + 1],
                           moving=wgu.ap(pattern=[[K * J * G, P], [J * G, K], [1, G]], offset=j * G),
                           accumulate=j > 0)
        if s13 is not None:
            gsc = nl.ndarray((1, K * G), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{t}_gsc"))
            nisa.tensor_tensor(gsc, gu, sg, nl.multiply)
            gu = gsc
        first = True
        for gi, grp in enumerate(groups):
            n = len(grp)
            act = nl.ndarray((1, n * I), dtype=nl.bfloat16, buffer=nl.sbuf, name=nm(f"{t}_act{gi}"))
            for k, q in enumerate(grp):
                c0 = q * G
                gs = nl.ndarray((1, I), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{t}_gs{q}"))
                nisa.tensor_scalar(gs, gu[0:1, c0:c0 + I], op0=nl.minimum, operand0=limit)
                nisa.activation(gs, op=nl.silu, data=gs)
                nisa.tensor_scalar(gs, gs, op0=nl.multiply, operand0=afs[0:1, b * K + q:b * K + q + 1])
                up = nl.ndarray((1, I), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{t}_up{q}"))
                nisa.tensor_scalar(up, gu[0:1, c0 + I:c0 + G], op0=nl.minimum, operand0=limit,
                                   op1=nl.maximum, operand1=-limit)
                nisa.tensor_tensor(act[0:1, k * I:(k + 1) * I], gs, up, nl.multiply)
            tp = nl.ndarray((n * I, 1), dtype=nl.bfloat16, buffer=nl.psum)
            nisa.nc_transpose(dst=tp, data=act)
            aT = nl.ndarray((n * I, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{t}_aT{gi}"))
            nisa.tensor_copy(dst=aT, src=tp)
            mv = nl.ndarray((n * I, n), dtype=nl.bfloat16, buffer=nl.sbuf, name=nm(f"{t}_mv{gi}"))
            nisa.tensor_scalar(mv, masks[n], op0=nl.multiply, operand0=aT)  # expert k's activation in column k
            ps = nl.ndarray((P, J * n), dtype=nl.float32, buffer=nl.psum)
            for j in range(J):
                # accumulate=False explicitly: each j writes its own columns of one PSUM tile; with the default
                # (None) the compiler infers "first write overwrites, later writes accumulate" per tile, so
                # j > 0 would add onto uninitialized PSUM (device only: the simulator's PSUM starts at zero)
                nisa.nc_matmul(dst=ps[0:P, j * n:(j + 1) * n],
                               stationary=wds[gi].ap(pattern=[[H, n * I], [J, P]], offset=j), moving=mv,
                               accumulate=False)
            for k, q in enumerate(grp):
                view = ps.ap(pattern=[[J * n, P], [n, J]], offset=k)  # expert q: [128, J], h = p*J + j
                dst = acc[0:P, b * J:(b + 1) * J]
                if s2 is not None:
                    if first:
                        nisa.tensor_tensor(dst, view, s2s[q], nl.multiply)
                    else:
                        sc = nl.ndarray((P, J), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{t}_y{q}"))
                        nisa.tensor_tensor(sc, view, s2s[q], nl.multiply)
                        nisa.tensor_tensor(dst, dst, sc, nl.add)
                elif first:
                    nisa.tensor_copy(dst=dst, src=view)
                else:
                    nisa.tensor_tensor(dst, dst, view, nl.add)
                first = False
    if o.dtype != nl.float32:  # a bf16 program tensor: cast once in SBUF instead of an HBM copy after the kernel
        ob = nl.ndarray((P, B * J), dtype=o.dtype, buffer=nl.sbuf, name=nm(f"{tag}_accb"))
        nisa.tensor_copy(dst=ob, src=acc)
        acc = ob
    # acc[p, b*J + j] -> o[b, p*J + j]: rows of J values
    nisa.dma_copy(dst=o.ap(pattern=[[J, P], [H, B], [1, J]], offset=0),  # dma-lint: allowed (one DMA, B * 20 KB)
                  src=acc.ap(pattern=[[B * J, P], [J, B], [1, J]], offset=0))


@nki.jit
def ds_experts_decode(xn, idx, wt, w13, w2, limit: float = 10.0, s13=None, s2=None, out=None):
    """HBM entry: this rank's routed-expert partial [B, H] fp32 (ds_experts_decode_hm), or written into the
    caller's bf16 / fp32 ``out``."""
    B, H = xn.shape
    o = into(out, (B, H), out.dtype if out is not None and out.dtype in (nl.bfloat16, nl.float32) else nl.float32)
    ds_experts_decode_hm(xn, idx, wt, w13, w2, o, limit, s13=s13, s2=s2)
    return o


@nki.jit
def ds_experts_decode_v1(xn, idx, wt, w13, w2, limit: float = 10.0, s13=None, s2=None):
    """HBM entry of ds_experts_decode_sb (the T008 device builds: s2 dequantized in SBUF)."""
    B, H = xn.shape
    y = ds_experts_decode_sb(xn, idx, wt, w13, w2, limit, s13=s13, s2=s2)
    o = nl.ndarray((B, H), dtype=nl.float32, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    nisa.dma_copy(dst=o, src=y)
    return o
