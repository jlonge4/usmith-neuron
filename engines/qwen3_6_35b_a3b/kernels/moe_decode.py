"""Qwen3.6-35B-A3B decode MoE at TP8 / LNC1: top-8 routed experts + the gated shared expert, reading
the same export layout as the prefill kernel (``w_gu [E, H, 2, I]``, ``w_d [E, I, H]``).

Replaces moe_tkg's 256 one-column matmuls per expert, each fed by a 256 B-row DMA (issue #6, decode
proposal 1). Per decode row b and selected expert e:

* gate-up: ONE DMA of the expert's [H, 2I] slice as [128, 16 * 2I], partition p holding rows
  h = p * 16 + j (4 KB contiguous per partition), offset by e through ``scalar_offset`` (no 3D
  indirect target: T015's software-DGE trap);
* x^T for that row comes straight from HBM in the same h = p * 16 + j order ([128, 16], no transposes);
  16 matmuls (x^T column j stationary, the expert's 128 gate|up columns moving) accumulate [1, 2I];
* silu(gate) * up * affinity in SBUF, transposed to a [I, 1] column;
* down: the 8 routed experts and the shared expert accumulate into ONE PSUM [1, H] (4 banks), so the
  routed output never goes to HBM and back, and the shared expert is folded in (T012's goal).

Rows are independent (each picks its own experts), so the work is a loop over rows; B <= 8.
"""
from __future__ import annotations

import nki.isa as nisa
import nki.language as nl

P = 128


def moe_decode_experts(xn, idx, aff_k, w_gu, w_d, w_sgu, w_sd, w_sgate, tag: str = "md"):
    """xn [B, H] bf16 (HBM, post-norm), idx [B, K] int32, aff_k [B, K] f32 (renormalised top-K),
    w_gu [E, H, 2, I], w_d [E, I, H], w_sgu [H, 2I], w_sd [I, H], w_sgate [1, H] f32.
    Returns this rank's partial [B, H] bf16 as an SBUF tile (ready for the SBUF all-reduce)."""
    B, H = xn.shape
    K = idx.shape[1]
    I = w_d.shape[1]
    J = H // P
    G = 2 * I
    HB = 512
    out = nl.ndarray((B, H), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"{tag}_out")

    # shared expert weights, once
    wsgu = nl.ndarray((P, J * G), dtype=w_sgu.dtype, buffer=nl.sbuf, name=f"{tag}_wsgu")
    nisa.dma_copy(dst=wsgu, src=w_sgu.reshape((P, J * G)))
    wsd = nl.ndarray((I, H), dtype=w_sd.dtype, buffer=nl.sbuf, name=f"{tag}_wsd")
    nisa.dma_copy(dst=wsd, src=w_sd)

    # everything small for all B rows in one DMA each (no per-row / per-expert 4-byte loads)
    ids = nl.ndarray((1, B * K), dtype=nl.int32, buffer=nl.sbuf, name=f"{tag}_ids")
    nisa.dma_copy(dst=ids, src=idx.reshape((1, B * K)))
    afs = nl.ndarray((1, B * K), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_afs")
    nisa.dma_copy(dst=afs, src=aff_k.reshape((1, B * K)))
    xT = nl.ndarray((P, B * J), dtype=xn.dtype, buffer=nl.sbuf, name=f"{tag}_xT")  # column b*J + j: h = p*J + j
    nisa.dma_copy(dst=xT, src=xn.ap(pattern=[[J, P], [H, B], [1, J]], offset=0))  # dma-lint: allowed (B * 4 KB total)
    xr = nl.ndarray((1, B * H), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_xr")
    nisa.dma_copy(dst=xr, src=xn.reshape((1, B * H)))
    wg = nl.ndarray((1, H), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_wg")
    nisa.dma_copy(dst=wg, src=w_sgate)

    for b in range(B):
        t = f"{tag}_r{b}"
        # shared-expert gate sigmoid(x . w_sgate) on one partition
        xg = nl.ndarray((1, H), dtype=nl.float32, buffer=nl.sbuf, name=f"{t}_xg")
        nisa.tensor_tensor(xg, xr[0:1, b * H:(b + 1) * H], wg, nl.multiply)
        sg = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf, name=f"{t}_sg")
        nisa.tensor_reduce(dst=sg, op=nl.add, data=xg, axis=1)
        nisa.activation(sg, op=nl.sigmoid, data=sg)

        acts = []  # per expert: (act^T [I, 1] bf16, down weights [I, H])
        for k in range(K + 1):
            tk = f"{t}_e{k}"
            if k < K:
                # the expert's weights: the floor bytes, 4 KB per partition, two DMAs per (row, expert)
                e_sb = ids[0:1, b * K + k:b * K + k + 1]
                wgu = nl.ndarray((P, J * G), dtype=w_gu.dtype, buffer=nl.sbuf, name=f"{tk}_wgu")
                nisa.dma_copy(dst=wgu, src=w_gu.ap(pattern=[[J * G, P], [1, J * G]], offset=0,  # dma-lint: allowed
                                                   scalar_offset=e_sb))
                wd = nl.ndarray((I, H), dtype=w_d.dtype, buffer=nl.sbuf, name=f"{tk}_wd")
                nisa.dma_copy(dst=wd, src=w_d.ap(pattern=[[H, I], [1, H]], offset=0, scalar_offset=e_sb))  # dma-lint: allowed
                scale = afs[0:1, b * K + k:b * K + k + 1]
            else:
                wgu, wd, scale = wsgu, wsd, sg
            gu = nl.ndarray((1, G), dtype=nl.float32, buffer=nl.psum)
            for j in range(J):
                nisa.nc_matmul(dst=gu, stationary=xT[0:P, b * J + j:b * J + j + 1], moving=wgu[0:P, j * G:(j + 1) * G],
                               accumulate=j > 0)
            gs = nl.ndarray((1, I), dtype=nl.float32, buffer=nl.sbuf, name=f"{tk}_gs")
            nisa.activation(gs, op=nl.silu, data=gu[0:1, 0:I])
            nisa.tensor_scalar(gs, gs, op0=nl.multiply, operand0=scale)
            act = nl.ndarray((1, I), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"{tk}_act")
            nisa.tensor_tensor(act, gs, gu[0:1, I:G], nl.multiply)
            tp = nl.ndarray((I, 1), dtype=nl.bfloat16, buffer=nl.psum)
            nisa.nc_transpose(dst=tp, data=act)
            aT = nl.ndarray((I, 1), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"{tk}_aT")
            nisa.tensor_copy(dst=aT, src=tp)
            acts.append((aT, wd))

        # all K routed experts + the shared expert into one PSUM accumulation per 512-column bank
        for h0 in range(0, H, HB):
            ps = nl.ndarray((1, HB), dtype=nl.float32, buffer=nl.psum)
            for k, (aT, wd) in enumerate(acts):
                nisa.nc_matmul(dst=ps, stationary=aT, moving=wd[0:I, h0:h0 + HB], accumulate=k > 0)
            nisa.tensor_copy(dst=out[b:b + 1, h0:h0 + HB], src=ps)
    return out
