"""DeepSeek-V4.1 routed experts, decode, MXFP4 on trn3 (NeuronCore-v4): ``nc_matmul_mx`` on the checkpoint's
own fp4 weights and e8m0 scales (layout: ``mx_layout.py``), no requantization.

The reference expert GEMM (golden ``linear`` -> ``act_quant`` + ``fp4_gemm``) is MXFP8 x MXFP4: the
activation is quantized to e4m3fn with one ue8m0 scale per 32 inputs, the weight is e2m1 with one e8m0
scale per 32 inputs, fp32 accumulation. Here the activation goes through ``quantize_mx`` (Vector),
whose scale is up to 2x the reference's ``pow2ceil(amax / 448)``; the quantized values are the same
except in the e4m3 subnormal tail of a block (measured: 0 of 327,680 values on normal data, 3.6% of
values in blocks spanning 2^14, 6e-6 relative), so the result matches the reference to accumulation
order.

Per decode row b and pick j (expert e = idx[b, j], weight w = wt[b, j]), as golden ``Expert.forward``:
gate|up = bf16(x_b @ W13[e]); h = bf16(silu(min(gate, L)) * clip(up, -L, L) * w); y_b += bf16(h @ W2[e]).
The result is this rank's partial, fp32 [B, H].

Orientation: the quantized activations are the stationary operand (2 columns, row c and a zero column:
the stationary free size must be even and start 8-byte aligned; only PSUM row 0 is used), the fp4
weights the moving operand,
up to 512 fp32 columns per PSUM bank, accumulated over the contraction tiles. The activations reach
the [partition = 4 inputs] layout through HBM (an SBUF partition scatter is not expressible).
Simulator-validated only; no performance claim.
"""
from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl

from engines.deepseek_v4_1_flash.kernels.scope import nm
from engines.deepseek_v4_1_flash.mx_layout import k_tiles

P = 128
BANK = 512  # fp32 PSUM columns per bank
WCOLS = 2048  # weight columns per SBUF load (x4 data 4 KB + scales 2 KB per partition per contraction tile)


def _load_act(src, rows: int, k: int, tag: str):
    """src [rows, k] bf16 HBM -> (x4 data [128, T, 2 * rows], scales [128, T, 2 * rows]) quantized by
    quantize_mx; column 2c of tile t holds row c's inputs ``base_t + 4p .. + 4`` on partition p, column
    2c + 1 is zero: a matmul reads the pair (2c, 2c + 1), and the stationary must start at an even
    column (8-byte aligned; neuronx-cc trn3 rejects an odd start in LdweightsMX, the simulator does not)."""
    tiles = k_tiles(k)
    T, C = len(tiles), 2 * rows
    raw = nl.ndarray((P, T, rows, 2, 4), dtype=src.dtype, buffer=nl.sbuf, name=nm(f"{tag}_raw"))
    nisa.memset(dst=raw, value=0.0)
    nfull = sum(1 for _, p in tiles if p == P)
    if nfull:
        nisa.dma_copy(dst=raw[0:P, 0:nfull, 0:rows, 0:1, 0:4],
                      src=src.ap(pattern=[[4, P], [4 * P, nfull], [k, rows], [1, 1], [1, 4]], offset=0))
    for t in range(nfull, T):  # dma-lint: allowed (at most two tail tiles)
        base, p = tiles[t]
        nisa.dma_copy(dst=raw[0:p, t:t + 1, 0:rows, 0:1, 0:4],
                      src=src.ap(pattern=[[4, p], [1, 1], [k, rows], [1, 1], [1, 4]], offset=base))
    q = nl.ndarray((P, T, C), dtype=nl.float8_e4m3fn_x4, buffer=nl.sbuf, name=nm(f"{tag}_q"))
    s = nl.ndarray((P, T, C), dtype=nl.uint8, buffer=nl.sbuf, name=nm(f"{tag}_s"))
    nisa.quantize_mx(dst=q, src=raw.reshape((P, T, C * 4)), dst_scale=s)
    return q, s, tiles


def _load_w(w, ws, e_sb, T: int, N: int, c0: int, nc: int, tag: str):
    """Columns c0 .. c0 + nc of expert e's weight (w [E, 128, T, N] uint16, ws [E, 16, T, N] uint8) into
    SBUF: x4 data [128, T, nc] and scales [128, T, nc] with scale rows 4q .. 4q + 4 at partitions 32q."""
    d = nl.ndarray((P, T, nc), dtype=w.dtype, buffer=nl.sbuf, name=nm(f"{tag}_w"))
    nisa.dma_copy(dst=d, src=w.ap(pattern=[[T * N, P], [N, T], [1, nc]], offset=c0, scalar_offset=e_sb))
    s = nl.ndarray((P, T, nc), dtype=nl.uint8, buffer=nl.sbuf, name=nm(f"{tag}_ws"))
    for qd in range(4):  # dma-lint: allowed (scale rows land 4 per 32-partition quadrant: 4 DMAs is the floor)
        nisa.dma_copy(dst=s[32 * qd:32 * qd + 4, 0:T, 0:nc],
                      src=ws.ap(pattern=[[T * N, 4], [N, T], [1, nc]], offset=4 * qd * T * N + c0, scalar_offset=e_sb))
    return d.view(nl.float4_e2m1fn_x4), s


def _mm_row(ps, aq, asc, col: int, wd, wsc, tiles, n0: int, n: int):
    """ps[0:2, 0:n] = (activation row ``col``: columns 2 col, 2 col + 1) x (weight columns n0 .. n0 + n), over
    all tiles; PSUM row 0 is the result (row 1 multiplies the zero column)."""
    c = 2 * col
    for t, (_, p) in enumerate(tiles):
        nisa.nc_matmul_mx(dst=ps[0:2, 0:n], stationary=aq[0:p, t, c:c + 2], moving=wd[0:p, t, n0:n0 + n],
                          stationary_scale=asc[0:p, t, c:c + 2], moving_scale=wsc[0:p, t, n0:n0 + n],
                          accumulate=t > 0)


def ds_experts_decode_mx_body(xn, idx, wt, w13, w13_s, w2, w2_s, out, limit: float = 10.0, tag: str = "dmx"):  # dma-lint: budget=16400 (31 per pick at H 5120 / I 2304: 1 data + 4 quadrant-scale DMAs per 2048 weight columns, gate-up and down; correctness first, not coalesced)
    """xn [B, H] bf16 HBM; idx [B, K] int32 (local expert ids); wt [B, K] fp32; w13 [E, 128, T_H, 2I] /
    w13_s [E, 16, T_H, 2I] and w2 [E, 128, T_I, H] / w2_s [E, 16, T_I, H] (``mx_layout.mx_pack_experts``);
    out [B, H] fp32 HBM: this rank's partial."""
    B, H = xn.shape
    K = idx.shape[1]
    G = w13.shape[3]
    I = G // 2
    BK = B * K
    T_H, T_I = len(k_tiles(H)), len(k_tiles(I))
    assert w13.shape[1:3] == (P, T_H) and w2.shape[1:] == (P, T_I, H), (w13.shape, w2.shape, H, I)
    ids = nl.ndarray((1, BK), dtype=nl.int32, buffer=nl.sbuf, name=nm(f"{tag}_ids"))
    nisa.dma_copy(dst=ids, src=idx.reshape((1, BK)))
    afs = nl.ndarray((1, BK), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_afs"))
    nisa.dma_copy(dst=afs, src=wt.reshape((1, BK)))
    xq, xs, htiles = _load_act(xn, B, H, f"{tag}_x")
    hrow = nl.ndarray((BK, I), dtype=nl.bfloat16, buffer=nl.hbm, name=nm(f"{tag}_h"))

    # gate / up and the activation h of every pick, rows of hrow
    for b in range(B):
        for j in range(K):  # dma-lint: allowed (one expert's gate/up columns per pick)
            c = b * K + j
            e_sb = ids[0:1, c:c + 1]
            t = f"{tag}_g{c}"
            gu = nl.ndarray((1, G), dtype=nl.bfloat16, buffer=nl.sbuf, name=nm(f"{t}_gu"))  # bf16 like w1(x)
            for c0 in range(0, G, WCOLS):
                nc = min(WCOLS, G - c0)
                wd, wsc = _load_w(w13, w13_s, e_sb, T_H, G, c0, nc, f"{t}_{c0}")
                for n0 in range(0, nc, BANK):
                    n = min(BANK, nc - n0)
                    ps = nl.ndarray((2, BANK), dtype=nl.float32, buffer=nl.psum)
                    _mm_row(ps, xq, xs, b, wd, wsc, htiles, n0, n)
                    nisa.tensor_copy(dst=gu[0:1, c0 + n0:c0 + n0 + n], src=ps[0:1, 0:n])
            g = nl.ndarray((1, I), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{t}_g"))
            nisa.tensor_scalar(g, gu[0:1, 0:I], op0=nl.minimum, operand0=limit)
            nisa.activation(g, op=nl.silu, data=g)
            u = nl.ndarray((1, I), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{t}_u"))
            nisa.tensor_scalar(u, gu[0:1, I:G], op0=nl.minimum, operand0=limit, op1=nl.maximum, operand1=-limit)
            nisa.tensor_tensor(g, g, u, nl.multiply)
            h = nl.ndarray((1, I), dtype=nl.bfloat16, buffer=nl.sbuf, name=nm(f"{t}_hb"))
            nisa.tensor_scalar(h, g, op0=nl.multiply, operand0=afs[0:1, c:c + 1])
            nisa.dma_copy(dst=hrow[c:c + 1, 0:I], src=h)

    hq, hs, itiles = _load_act(hrow, BK, I, f"{tag}_hq")
    # down: y_b = sum_j bf16(h_bj @ W2[e_bj]), fp32
    for b in range(B):
        acc = nl.ndarray((1, H), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_acc{b}"))
        for j in range(K):  # dma-lint: allowed (one expert's down columns per pick)
            c = b * K + j
            e_sb = ids[0:1, c:c + 1]
            t = f"{tag}_d{c}"
            for c0 in range(0, H, WCOLS):
                nc = min(WCOLS, H - c0)
                wd, wsc = _load_w(w2, w2_s, e_sb, T_I, H, c0, nc, f"{t}_{c0}")
                for n0 in range(0, nc, BANK):
                    n = min(BANK, nc - n0)
                    ps = nl.ndarray((2, BANK), dtype=nl.float32, buffer=nl.psum)
                    _mm_row(ps, hq, hs, c, wd, wsc, itiles, n0, n)
                    yb = nl.ndarray((1, BANK), dtype=nl.bfloat16, buffer=nl.sbuf, name=nm(f"{t}_{c0}_{n0}_y"))
                    nisa.tensor_copy(dst=yb[0:1, 0:n], src=ps[0:1, 0:n])  # the expert output is bf16
                    dst = acc[0:1, c0 + n0:c0 + n0 + n]
                    if j == 0:
                        nisa.tensor_copy(dst=dst, src=yb[0:1, 0:n])
                    else:
                        nisa.tensor_tensor(dst, dst, yb[0:1, 0:n], nl.add)
        nisa.dma_copy(dst=out[b:b + 1, 0:H], src=acc)  # dma-lint: allowed (one row per decode row)
    return out


@nki.jit
def ds_experts_decode_mx(xn, idx, wt, w13, w13_s, w2, w2_s, limit: float = 10.0):
    """HBM entry: this rank's routed-expert partial [B, H] fp32 (trn3)."""
    B, H = xn.shape
    o = nl.ndarray((B, H), dtype=nl.float32, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    return ds_experts_decode_mx_body(xn, idx, wt, w13, w13_s, w2, w2_s, o, limit)
