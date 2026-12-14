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

Routing stays off the weight-load path (issue #6, 2026-12-14 small-batch notes): ``moe_decode`` issues
every routing-independent load first (shared-expert weights, x^T, the gate row), then the router writes
its top-k indices and affinities straight to SBUF (no HBM store and reload), and each expert's two
weight DMAs take their offset from that SBUF tile. B = 1 needs no copy at all; B > 1 flattens the
[B, K] tiles to one partition with one SBUF-to-SBUF DMA each.
"""
from __future__ import annotations

import nki.isa as nisa
import nki.language as nl

P = 128


def _hw_queue(n: int):
    """Expert-weight loads on hardware DGE, alternating the Sync and Scalar queues: with the default
    (software DGE on GpSimd) every load of a B = 8 step shared one queue at ~140 GB/s (profile, 2026-12-14)."""
    return {"dge_mode": nisa.dge_mode.hwdge, "engine": nisa.engine.sync if n % 2 == 0 else nisa.engine.scalar}


def moe_decode_preload(xn, w_sgu, w_sd, w_sgate, tag: str = "md"):
    """Every load that does not depend on routing: shared-expert weights, x^T in h = p * J + j order,
    x as one row and the shared-gate row. Issue before the router so they overlap it."""
    B, H = xn.shape
    I = w_sd.shape[0]
    J, G = H // P, 2 * I
    wsgu = nl.ndarray((P, J * G), dtype=w_sgu.dtype, buffer=nl.sbuf, name=f"{tag}_wsgu")
    nisa.dma_copy(dst=wsgu, src=w_sgu.reshape((P, J * G)))
    wsd = nl.ndarray((I, H), dtype=w_sd.dtype, buffer=nl.sbuf, name=f"{tag}_wsd")
    nisa.dma_copy(dst=wsd, src=w_sd)
    xT = nl.ndarray((P, B * J), dtype=xn.dtype, buffer=nl.sbuf, name=f"{tag}_xT")  # column b*J + j: h = p*J + j
    nisa.dma_copy(dst=xT, src=xn.ap(pattern=[[J, P], [H, B], [1, J]], offset=0))  # dma-lint: allowed (B * 4 KB total)
    xr = nl.ndarray((1, B * H), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_xr")
    nisa.dma_copy(dst=xr, src=xn.reshape((1, B * H)))
    wg = nl.ndarray((1, H), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_wg")
    nisa.dma_copy(dst=wg, src=w_sgate)
    return {"wsgu": wsgu, "wsd": wsd, "xT": xT, "xr": xr, "wg": wg}


def _flat_row(t, B, K, dtype, name):
    """[B, K] routing tile (HBM, or SBUF with rows on partitions) -> SBUF [1, B * K] on partition 0, where
    scalar offsets and per-row scales are read. SBUF with B = 1 is already that: no copy. SBUF with B > 1:
    B one-hot selector matmuls (exact for expert ids < 2^24), no DMA."""
    if t.buffer != nl.sbuf:
        o = nl.ndarray((1, B * K), dtype=dtype, buffer=nl.sbuf, name=name)
        nisa.dma_copy(dst=o, src=t.reshape((1, B * K)))
        return o
    if B == 1:
        return t
    from engines.qwen3_6_35b_a3b.kernels.moe_prefill import _iota_f
    tf = nl.ndarray((B, K), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_f")
    nisa.tensor_copy(dst=tf, src=t)
    pcol = _iota_f((B, 1), [[0, 1]], 0, 1, f"{name}_p")  # value = partition index
    ps = nl.ndarray((1, B * K), dtype=nl.float32, buffer=nl.psum)
    for b in range(B):
        sel = nl.ndarray((B, 1), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_s{b}")
        nisa.tensor_scalar(sel, pcol, op0=nl.equal, operand0=float(b))
        nisa.nc_matmul(dst=ps[0:1, b * K:(b + 1) * K], stationary=sel, moving=tf)
    o = nl.ndarray((1, B * K), dtype=dtype, buffer=nl.sbuf, name=name)
    nisa.tensor_copy(dst=o, src=ps)
    return o


def _shared_all_rows(xn, xT, wsgu, wsd, w_sgate, B, H, I, J, G, HB, tag):
    """The shared expert for all B rows at once: x^T columns {b * J + j} are the stationary (B columns),
    so gate-up is J matmuls and down H / HB matmuls in total instead of per row. Returns
    sigmoid(x . w_sgate) * down(silu(gate) * up) as SBUF [B, H] fp32."""
    xs = nl.ndarray((B, H), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_shx")
    nisa.dma_copy(dst=xs, src=xn)
    ws = nl.ndarray((B, H), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_shw")
    nisa.dma_copy(dst=ws, src=w_sgate.ap(pattern=[[0, B], [1, H]], offset=0))
    nisa.tensor_tensor(xs, xs, ws, nl.multiply)
    sg = nl.ndarray((B, 1), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_shsg")
    nisa.tensor_reduce(dst=sg, op=nl.add, data=xs, axis=1)
    nisa.activation(sg, op=nl.sigmoid, data=sg)
    gu = nl.ndarray((B, G), dtype=nl.float32, buffer=nl.psum)
    for j in range(J):
        nisa.nc_matmul(dst=gu, stationary=xT.ap(pattern=[[B * J, P], [J, B]], offset=j),
                       moving=wsgu[0:P, j * G:(j + 1) * G], accumulate=j > 0)
    gs = nl.ndarray((B, I), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_shgs")
    nisa.activation(gs, op=nl.silu, data=gu[0:B, 0:I])
    nisa.tensor_scalar(gs, gs, op0=nl.multiply, operand0=sg)
    act = nl.ndarray((B, I), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"{tag}_sha")
    nisa.tensor_tensor(act, gs, gu[0:B, I:G], nl.multiply)
    tp = nl.ndarray((I, B), dtype=nl.bfloat16, buffer=nl.psum)
    nisa.nc_transpose(dst=tp, data=act)
    aT = nl.ndarray((I, B), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"{tag}_shaT")
    nisa.tensor_copy(dst=aT, src=tp)
    sh = nl.ndarray((B, H), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_sh")
    for h0 in range(0, H, HB):
        ps = nl.ndarray((B, HB), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=ps, stationary=aT, moving=wsd[0:I, h0:h0 + HB])
        nisa.tensor_copy(dst=sh[0:B, h0:h0 + HB], src=ps)
    return sh


def moe_decode_experts(xn, idx, aff_k, w_gu, w_d, w_sgu, w_sd, w_sgate, tag: str = "md", pre=None):
    """xn [B, H] bf16 (HBM, post-norm), idx [B, K] int32, aff_k [B, K] f32 (renormalised top-K; both in
    HBM, or SBUF with rows on partitions), w_gu [E, H, 2, I], w_d [E, I, H], w_sgu [H, 2I], w_sd [I, H],
    w_sgate [1, H] f32; ``pre`` from ``moe_decode_preload`` (loaded here if None).
    Returns this rank's partial [B, H] bf16 as an SBUF tile (ready for the SBUF all-reduce)."""
    B, H = xn.shape
    K = idx.shape[1]
    I = w_d.shape[1]
    J = H // P
    G = 2 * I
    HB = 512
    KQ = 4  # routed experts per gate-up matmul (KQ * 2I fp32 columns = one PSUM bank)
    assert K % KQ == 0 and KQ * G <= HB and 2 * I <= P
    out = nl.ndarray((B, H), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"{tag}_out")
    pre = pre or moe_decode_preload(xn, w_sgu, w_sd, w_sgate, tag)
    wsgu, wsd, xT, xr, wg = pre["wsgu"], pre["wsd"], pre["xT"], pre["xr"], pre["wg"]
    ids = _flat_row(idx, B, K, nl.int32, f"{tag}_ids")
    afs = _flat_row(aff_k, B, K, nl.float32, f"{tag}_afs")
    shared_rows = B > 1  # B > 1: the shared expert once for all rows, added after the routed rows
    if shared_rows:
        sh = _shared_all_rows(xn, xT, wsgu, wsd, w_sgate, B, H, I, J, G, HB, tag)
        acc = nl.ndarray((B, H), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_acc")

    for b in range(B):
        t = f"{tag}_r{b}"
        if not shared_rows:
            # shared-expert gate sigmoid(x . w_sgate) on one partition
            xg = nl.ndarray((1, H), dtype=nl.float32, buffer=nl.sbuf, name=f"{t}_xg")
            nisa.tensor_tensor(xg, xr[0:1, b * H:(b + 1) * H], wg, nl.multiply)
            sg = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf, name=f"{t}_sg")
            nisa.tensor_reduce(dst=sg, op=nl.add, data=xg, axis=1)
            nisa.activation(sg, op=nl.sigmoid, data=sg)

        acts = []  # per down matmul: (act^T [n, 1] bf16, down weights [n, H], n)
        for q0 in range(0, K, KQ):
            tq = f"{t}_q{q0}"
            # KQ experts' gate|up weights side by side (4 KB contiguous per partition each), so one matmul
            # per j covers KQ * 2I = 512 columns: x^T column j is the same stationary for every expert
            wgu = nl.ndarray((P, KQ * J * G), dtype=w_gu.dtype, buffer=nl.sbuf, name=f"{tq}_wgu")
            for q in range(KQ):
                e_sb = ids[0:1, b * K + q0 + q:b * K + q0 + q + 1]
                nisa.dma_copy(dst=wgu[0:P, q * J * G:(q + 1) * J * G],  # dma-lint: allowed
                              src=w_gu.ap(pattern=[[J * G, P], [1, J * G]], offset=0, scalar_offset=e_sb),
                              **_hw_queue(q))
            # down weights two experts to a tile, stacked on partitions [0, I) and [I, 2I)
            wds = []
            for pr in range(KQ // 2):
                wd = nl.ndarray((2 * I, H), dtype=w_d.dtype, buffer=nl.sbuf, name=f"{tq}_wd{pr}")
                for s2 in range(2):
                    e_sb = ids[0:1, b * K + q0 + 2 * pr + s2:b * K + q0 + 2 * pr + s2 + 1]
                    nisa.dma_copy(dst=wd[s2 * I:(s2 + 1) * I, 0:H],  # dma-lint: allowed
                                  src=w_d.ap(pattern=[[H, I], [1, H]], offset=0, scalar_offset=e_sb),
                                  **_hw_queue(s2 + 1))
                wds.append(wd)
            gu = nl.ndarray((1, KQ * G), dtype=nl.float32, buffer=nl.psum)
            for j in range(J):
                nisa.nc_matmul(dst=gu, stationary=xT[0:P, b * J + j:b * J + j + 1],
                               moving=wgu.ap(pattern=[[KQ * J * G, P], [J * G, KQ], [1, G]], offset=j * G),
                               accumulate=j > 0)
            for pr in range(KQ // 2):
                act = nl.ndarray((1, 2 * I), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"{tq}_act{pr}")
                for s2 in range(2):
                    q = 2 * pr + s2
                    c0 = q * G
                    gs = nl.ndarray((1, I), dtype=nl.float32, buffer=nl.sbuf, name=f"{tq}_gs{q}")
                    nisa.activation(gs, op=nl.silu, data=gu[0:1, c0:c0 + I])
                    nisa.tensor_scalar(gs, gs, op0=nl.multiply, operand0=afs[0:1, b * K + q0 + q:b * K + q0 + q + 1])
                    nisa.tensor_tensor(act[0:1, s2 * I:(s2 + 1) * I], gs, gu[0:1, c0 + I:c0 + G], nl.multiply)
                tp = nl.ndarray((2 * I, 1), dtype=nl.bfloat16, buffer=nl.psum)
                nisa.nc_transpose(dst=tp, data=act)
                aT = nl.ndarray((2 * I, 1), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"{tq}_aT{pr}")
                nisa.tensor_copy(dst=aT, src=tp)
                acts.append((aT, wds[pr], 2 * I))

        if not shared_rows:
            # the shared expert, scaled by its gate
            gu = nl.ndarray((1, G), dtype=nl.float32, buffer=nl.psum)
            for j in range(J):
                nisa.nc_matmul(dst=gu, stationary=xT[0:P, b * J + j:b * J + j + 1], moving=wsgu[0:P, j * G:(j + 1) * G],
                               accumulate=j > 0)
            gs = nl.ndarray((1, I), dtype=nl.float32, buffer=nl.sbuf, name=f"{t}_sh_gs")
            nisa.activation(gs, op=nl.silu, data=gu[0:1, 0:I])
            nisa.tensor_scalar(gs, gs, op0=nl.multiply, operand0=sg)
            act = nl.ndarray((1, I), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"{t}_sh_act")
            nisa.tensor_tensor(act, gs, gu[0:1, I:G], nl.multiply)
            tp = nl.ndarray((I, 1), dtype=nl.bfloat16, buffer=nl.psum)
            nisa.nc_transpose(dst=tp, data=act)
            aT = nl.ndarray((I, 1), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"{t}_sh_aT")
            nisa.tensor_copy(dst=aT, src=tp)
            acts.append((aT, wsd, I))

        # all K routed experts + the shared expert into one PSUM accumulation per 512-column bank;
        # engine ops may write a 1-partition slice only at partition 0/32/64/96 (compile error, not caught
        # by the simulator), so row b > 0 is built on partition 0 and placed by one 4 KB SBUF DMA
        dst_all = acc if shared_rows else out
        row = dst_all if b == 0 else nl.ndarray((1, H), dtype=dst_all.dtype, buffer=nl.sbuf, name=f"{t}_row")
        for h0 in range(0, H, HB):
            ps = nl.ndarray((1, HB), dtype=nl.float32, buffer=nl.psum)
            for k, (aT, wd, n) in enumerate(acts):
                nisa.nc_matmul(dst=ps, stationary=aT, moving=wd[0:n, h0:h0 + HB], accumulate=k > 0)
            nisa.tensor_copy(dst=row[0:1, h0:h0 + HB], src=ps)
        if b > 0:
            nisa.dma_copy(dst=dst_all[b:b + 1, 0:H], src=row)  # dma-lint: budget=7 (rows 1..7 at B = 8)
    if shared_rows:
        nisa.tensor_tensor(out, acc, sh, nl.add)
    return out


def moe_decode(xn, router_w, router_b, w_gu, w_d, w_sgu, w_sd, w_sgate, top_k: int = 8, tag: str = "md"):
    """Routing-independent loads, then the router (softmax top-k, renormalised) into SBUF, then the
    experts. xn [B <= 128, H] bf16 HBM. Returns this rank's partial [B, H] bf16 SBUF tile."""
    from nkilib.core.router_topk.router_topk import router_topk
    from nkilib.core.utils.common_types import RouterActFnType

    from usmith.kernels.nki_utils import private_shared_hbm, sbuf_name_scope

    B = xn.shape[0]
    E = router_w.shape[1]
    pre = moe_decode_preload(xn, w_sgu, w_sd, w_sgate, tag)
    logits = nl.ndarray((B, E), dtype=nl.float32, buffer=nl.hbm, name=f"{tag}_rl")
    aff = nl.ndarray((B, E), dtype=nl.float32, buffer=nl.hbm, name=f"{tag}_ra")
    idx = nl.ndarray((B, top_k), dtype=nl.int32, buffer=nl.sbuf, name=f"{tag}_ri")
    with private_shared_hbm(), sbuf_name_scope(f"{tag}_rt_"):
        outs = router_topk(x=xn, w=router_w, w_bias=router_b, router_logits=logits, expert_affinities=aff,
                           expert_index=idx, act_fn=RouterActFnType.SOFTMAX, k=top_k, x_hbm_layout=1,
                           x_sb_layout=0, router_pre_norm=True, norm_topk_prob=True, return_eager_affi=True,
                           skip_store_expert_affinities=True, skip_store_router_logits=True)
    aff_k = outs[-1]  # SBUF [B, top_k] eager affinities
    return moe_decode_experts(xn, idx, aff_k, w_gu, w_d, w_sgu, w_sd, w_sgate, tag, pre)
