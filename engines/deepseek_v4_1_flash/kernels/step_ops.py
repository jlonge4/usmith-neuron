"""Destination-passing step ops for usmith.graph.lower_nki (NKI_KERNELS in engine.py).

Each op has the lowering's calling convention ``op(*reads, *writes, tag, **attrs) -> None``: it calls the
kernel (a nested @nki.jit call, traced inline under the node's name scope so op names stay unique) and
copies the kernel's result into the program's write tensor, casting when the dtypes differ. The copy is
an extra HBM round trip per node; removing it (kernels writing the destination directly) is a device-phase
optimization. State tensors (caches) are passed twice (read and write, the same HBM tensor) and updated in
place.

Program layouts the ops translate: hc_fn [mix, hc * D] (the kernel's fnT layout is [hc * D, mix]: the op
uses the kernel's mix-major load), positions -> rope cos / sin computed on device (ds_rope_cs), the
compressed caches stored as bf16 (campaign option cache_dtype=bf16).
"""
from __future__ import annotations

import os

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from engines.deepseek_v4_1_flash.kernels import (
    attn_rows,
    collectives,
    engram,
    experts,
    experts_prefill,
    hc_apply,
    hc_mix,
    indexer,
    linear,
    norm_router,
    sparse_attn,
)
from engines.deepseek_v4_1_flash.kernels.compressor import (
    ds_compress_chunk,
    ds_compress_decode,
    ds_ring_write_decode,
)
from engines.deepseek_v4_1_flash.kernels.scope import into, nm, scope

P = 128
FB = 8192  # free-dim block of the copy / elementwise ops (fp32: 32 KiB per partition)
TWO_PI_HI = 6.28125  # 2 pi = TWO_PI_HI + TWO_PI_LO; k * TWO_PI_HI is exact in fp32 for k < 2^16
TWO_PI_LO = float(2 * np.pi - 6.28125)
RND = 1.5 * 2 ** 23  # x + RND - RND rounds x to the nearest integer (|x| < 2^22), as two fp32 stores


def _2d(t):
    sh = tuple(t.shape)
    return t.reshape((sh[0], int(np.prod(sh[1:])) if len(sh) > 1 else 1))


def _copy(dst, src, tag: str):
    """dst <- src (same element count, rows = first dim), through SBUF, cast to dst's dtype."""
    d2, s2 = _2d(dst), _2d(src)
    n, F = d2.shape
    if src.dtype == dst.dtype:  # one HBM -> HBM DMA per 128 rows (no SBUF round trip: half the DMAs)
        for r0 in range(0, n, P):
            tt = min(P, n - r0)
            nisa.dma_copy(dst=d2[r0:r0 + tt, 0:F], src=s2[r0:r0 + tt, 0:F])
        return
    for r0 in range(0, n, P):
        tt = min(P, n - r0)
        for c0 in range(0, F, FB):
            cb = min(FB, F - c0)
            g = f"{tag}_cp{r0}_{c0}"
            a = nl.ndarray((tt, cb), dtype=src.dtype, buffer=nl.sbuf, name=nm(f"{g}a"))
            nisa.dma_copy(dst=a, src=s2[r0:r0 + tt, c0:c0 + cb])
            if src.dtype != dst.dtype:
                b = nl.ndarray((tt, cb), dtype=dst.dtype, buffer=nl.sbuf, name=nm(f"{g}b"))
                nisa.tensor_copy(dst=b, src=a)
                a = b
            nisa.dma_copy(dst=d2[r0:r0 + tt, c0:c0 + cb], src=a)



def _put(out, y, tag: str):
    """After a kernel called with out=out: copy (and cast) only when the kernel could not write out in place
    (scope.into uses out exactly when the dtypes match)."""
    if y.dtype != out.dtype:
        _copy(out, y, tag)

# ------------------------------------------------------------------ rope cos / sin on device
@nki.jit
def ds_rope_cs(positions, freqs: tuple = (), shift: int = 0):
    """positions [n] int32 -> cos, sin [n, len(freqs)] fp32 of (p + shift) * f, the angle formed in fp32 as
    the reference does, reduced by 2 pi in two exact steps (Cody-Waite), then sin on [-pi, pi] and
    cos(r) = sin(pi / 2 - |r|)."""
    n = positions.shape[0]
    h = len(freqs)
    cos = nl.ndarray((n, h), dtype=nl.float32, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    sin = nl.ndarray((n, h), dtype=nl.float32, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    for r0 in range(0, n, P):
        tt = min(P, n - r0)
        g = f"cs{r0}"
        pi_ = nl.ndarray((tt, 1), dtype=nl.int32, buffer=nl.sbuf, name=nm(f"{g}_pi"))
        nisa.dma_copy(dst=pi_, src=positions.reshape((n, 1))[r0:r0 + tt, 0:1])
        pf = nl.ndarray((tt, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_pf"))
        nisa.tensor_copy(dst=pf, src=pi_)
        if shift:
            nisa.tensor_scalar(pf, pf, op0=nl.add, operand0=float(shift))
        fr = nl.ndarray((tt, h), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_fr"))
        for j, f in enumerate(freqs):
            nisa.memset(dst=fr[0:tt, j:j + 1], value=float(np.float32(f)))
        a = nl.ndarray((tt, h), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_a"))
        nisa.tensor_scalar(a, fr, op0=nl.multiply, operand0=pf)
        k = nl.ndarray((tt, h), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_k"))
        nisa.tensor_scalar(k, a, op0=nl.multiply, operand0=float(1 / (2 * np.pi)), op1=nl.add, operand1=RND)
        nisa.tensor_scalar(k, k, op0=nl.subtract, operand0=RND)
        r = nl.ndarray((tt, h), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_r"))
        nisa.scalar_tensor_tensor(dst=r, data=k, op0=nl.multiply, operand0=-TWO_PI_HI, op1=nl.add, operand1=a)
        nisa.scalar_tensor_tensor(dst=r, data=k, op0=nl.multiply, operand0=-TWO_PI_LO, op1=nl.add, operand1=r)
        s = nl.ndarray((tt, h), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_s"))
        nisa.activation(s, op=nl.sin, data=r)
        nr = nl.ndarray((tt, h), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_nr"))
        nisa.tensor_scalar(nr, r, op0=nl.multiply, operand0=-1.0)
        nisa.tensor_tensor(nr, nr, r, nl.maximum)  # |r|
        nisa.tensor_scalar(nr, nr, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=float(np.pi / 2))
        c = nl.ndarray((tt, h), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}_c"))
        nisa.activation(c, op=nl.sin, data=nr)
        nisa.dma_copy(dst=cos[r0:r0 + tt, 0:h], src=c)
        nisa.dma_copy(dst=sin[r0:r0 + tt, 0:h], src=s)
    return cos, sin


_CS = {}  # (id(positions), freqs, shift) -> (positions, cos, sin) within one step trace


def _cs(positions, freqs, tag, shift=0):
    """cos / sin of (positions + shift) * freqs, computed once per step: every layer with the same rope
    frequencies and shift reads the tensors of its first use (the values are identical). The entry holds the
    positions tensor itself, so an id is not reused while cached and a new trace (new positions) recomputes."""
    fr = tuple(float(f) for f in freqs)
    key = (id(positions), fr, int(shift))
    hit = _CS.get(key)
    if hit is not None and hit[0] is positions:
        return hit[1], hit[2]
    with scope(f"{tag}::cs"):
        cos, sin = ds_rope_cs(positions, freqs=fr, shift=shift)
    _CS[key] = (positions, cos, sin)
    return cos, sin


# ------------------------------------------------------------------ small elementwise kernels
@nki.jit
def ds_embed_hc(tokens, embed, hc: int = 4, out=None):
    """tokens [n] int32, embed [V, D] -> [n, hc, D] bf16 (the row repeated hc times)."""
    n = tokens.shape[0]
    _V, D = embed.shape
    out = into(out, (n, hc, D), nl.bfloat16)
    o2 = out.reshape((n, hc * D))
    for r0 in range(0, n, P):
        tt = min(P, n - r0)
        ti = nl.ndarray((tt, 1), dtype=nl.int32, buffer=nl.sbuf, name=nm(f"e{r0}_t"))
        nisa.dma_copy(dst=ti, src=tokens.reshape((n, 1))[r0:r0 + tt, 0:1])
        row = nl.ndarray((tt, D), dtype=embed.dtype, buffer=nl.sbuf, name=nm(f"e{r0}_r"))
        nisa.dma_copy(dst=row, src=embed.ap(pattern=[[D, tt], [1, D]], offset=0, vector_offset=ti, indirect_dim=0),
                      dge_mode=nisa.dge_mode.swdge)
        rb = nl.ndarray((tt, D), dtype=nl.bfloat16, buffer=nl.sbuf, name=nm(f"e{r0}_b"))
        nisa.tensor_copy(dst=rb, src=row)
        for j in range(hc):
            nisa.dma_copy(dst=o2[r0:r0 + tt, j * D:(j + 1) * D], src=rb)
    return out


@nki.jit
def ds_swiglu(gu, limit: float = 10.0, out=None):
    """gu [n, 2 I] = [gate | up] -> [n, I] bf16: silu(min(gate, limit)) * clip(up, -limit, limit)."""
    n, I2 = gu.shape
    I = I2 // 2
    out = into(out, (n, I), nl.bfloat16)
    for r0 in range(0, n, P):
        tt = min(P, n - r0)
        g_ = nl.ndarray((tt, I), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"sw{r0}_g"))
        u = nl.ndarray((tt, I), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"sw{r0}_u"))
        nisa.dma_copy(dst=g_, src=gu[r0:r0 + tt, 0:I])
        nisa.dma_copy(dst=u, src=gu[r0:r0 + tt, I:I2])
        nisa.tensor_scalar(g_, g_, op0=nl.minimum, operand0=limit)
        nisa.tensor_scalar(u, u, op0=nl.minimum, operand0=limit, op1=nl.maximum, operand1=-limit)
        nisa.activation(g_, op=nl.silu, data=g_)
        y = nl.ndarray((tt, I), dtype=nl.bfloat16, buffer=nl.sbuf, name=nm(f"sw{r0}_y"))
        nisa.tensor_tensor(y, g_, u, nl.multiply)
        nisa.dma_copy(dst=out[r0:r0 + tt, 0:I], src=y)
    return out


def _add_into(a, b, out, tag):
    a2, b2, o2 = _2d(a), _2d(b), _2d(out)
    n, F = o2.shape
    for r0 in range(0, n, P):
        tt = min(P, n - r0)
        for c0 in range(0, F, FB):
            cb = min(FB, F - c0)
            g = f"{tag}_ad{r0}_{c0}"
            x = nl.ndarray((tt, cb), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}x"))
            y = nl.ndarray((tt, cb), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}y"))
            nisa.dma_copy(dst=x, src=a2[r0:r0 + tt, c0:c0 + cb])
            nisa.dma_copy(dst=y, src=b2[r0:r0 + tt, c0:c0 + cb])
            z = nl.ndarray((tt, cb), dtype=out.dtype, buffer=nl.sbuf, name=nm(f"{g}z"))
            nisa.tensor_tensor(z, x, y, nl.add)
            nisa.dma_copy(dst=o2[r0:r0 + tt, c0:c0 + cb], src=z)


def _argmax_into(x, out, tag):
    """out[r] = first index of the max of x[r, :] (rows on partitions; 8-wide max per block, then the best)."""
    n, V = x.shape
    assert n <= P
    nb = -(-V // FB)
    best = nl.ndarray((n, nb), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_best"))
    bidx = nl.ndarray((n, nb), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_bidx"))
    for b in range(nb):
        c0 = b * FB
        cb = min(FB, V - c0)
        g = f"{tag}_am{b}"
        xs = nl.ndarray((n, cb), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}x"))
        nisa.dma_copy(dst=xs, src=x[0:n, c0:c0 + cb])
        m8 = nl.ndarray((n, 8), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}m8"))
        nisa.max8(dst=m8, src=xs)
        i8 = nl.ndarray((n, 8), dtype=nl.uint32, buffer=nl.sbuf, name=nm(f"{g}i8"))
        nisa.nc_find_index8(dst=i8, data=xs, vals=m8)
        nisa.tensor_copy(dst=best[0:n, b:b + 1], src=m8[0:n, 0:1])
        fi = nl.ndarray((n, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{g}fi"))
        nisa.tensor_copy(dst=fi, src=i8[0:n, 0:1])
        nisa.tensor_scalar(bidx[0:n, b:b + 1], fi, op0=nl.add, operand0=float(c0))
    # the best block: the first block holding the overall max
    mx = nl.ndarray((n, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_mx"))
    nisa.tensor_reduce(dst=mx, data=best, op=nl.maximum, axis=1)
    eq = nl.ndarray((n, nb), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_eq"))
    nisa.tensor_scalar(eq, best, op0=nl.equal, operand0=mx)
    # candidate = idx where eq else V; take the min
    cand = nl.ndarray((n, nb), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_cand"))
    nisa.tensor_scalar(cand, bidx, op0=nl.subtract, operand0=float(V))
    nisa.tensor_tensor(cand, cand, eq, nl.multiply)
    nisa.tensor_scalar(cand, cand, op0=nl.add, operand0=float(V))
    r = nl.ndarray((n, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_r"))
    nisa.tensor_reduce(dst=r, data=cand, op=nl.minimum, axis=1)
    ri = nl.ndarray((n, 1), dtype=nl.int32, buffer=nl.sbuf, name=nm(f"{tag}_ri"))
    nisa.tensor_copy(dst=ri, src=r)
    nisa.dma_copy(dst=out.reshape((n, 1)), src=ri)


def _argmax_local_into(x, out, tag):
    """out[r] = (max of x[r, :], first index of it) as fp32 [n, 2]: this rank's vocabulary shard (T013)."""
    n, F = x.shape
    assert n <= P and F <= FB
    xs = nl.ndarray((n, F), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_x"))
    nisa.dma_copy(dst=xs, src=x[0:n, 0:F])
    m8 = nl.ndarray((n, 8), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_m8"))
    nisa.max8(dst=m8, src=xs)
    i8 = nl.ndarray((n, 8), dtype=nl.uint32, buffer=nl.sbuf, name=nm(f"{tag}_i8"))
    nisa.nc_find_index8(dst=i8, data=xs, vals=m8)
    pr = nl.ndarray((n, 2), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_pr"))
    nisa.tensor_copy(dst=pr[0:n, 0:1], src=m8[0:n, 0:1])
    nisa.tensor_copy(dst=pr[0:n, 1:2], src=i8[0:n, 0:1])
    nisa.dma_copy(dst=out, src=pr)


def _argmax_pairs_into(pairs, out, tag, F):
    """pairs [n, 2W] = W rank-major (max, local index) pairs; out[r] = token of the first rank holding the max
    (ranks own vocabulary in order, so this is the first index of the global max: np.argmax tie semantics)."""
    n, W2 = pairs.shape
    W = W2 // 2
    V = float(W * F)
    v = nl.ndarray((n, W), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_v"))
    nisa.dma_copy(dst=v, src=pairs.ap(pattern=[[W2, n], [2, W]], offset=0))
    ix = nl.ndarray((n, W), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_ix"))
    nisa.dma_copy(dst=ix, src=pairs.ap(pattern=[[W2, n], [2, W]], offset=1))
    bi = nl.ndarray((n, W), dtype=nl.int32, buffer=nl.sbuf, name=nm(f"{tag}_bi"))
    nisa.iota(bi, [[F, W]], offset=0, channel_multiplier=0)  # r * F: the shard's first token
    tok = nl.ndarray((n, W), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_tok"))
    nisa.tensor_copy(dst=tok, src=bi)
    nisa.tensor_tensor(tok, tok, ix, nl.add)  # < 2^24: exact in fp32
    mx = nl.ndarray((n, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_mx"))
    nisa.tensor_reduce(dst=mx, data=v, op=nl.maximum, axis=1)
    eq = nl.ndarray((n, W), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_eq"))
    nisa.tensor_scalar(eq, v, op0=nl.equal, operand0=mx)
    nisa.tensor_scalar(tok, tok, op0=nl.subtract, operand0=V)  # candidate = tok where eq else V; then min
    nisa.tensor_tensor(tok, tok, eq, nl.multiply)
    nisa.tensor_scalar(tok, tok, op0=nl.add, operand0=V)
    r = nl.ndarray((n, 1), dtype=nl.float32, buffer=nl.sbuf, name=nm(f"{tag}_r"))
    nisa.tensor_reduce(dst=r, data=tok, op=nl.minimum, axis=1)
    ri = nl.ndarray((n, 1), dtype=nl.int32, buffer=nl.sbuf, name=nm(f"{tag}_ri"))
    nisa.tensor_copy(dst=ri, src=r)
    nisa.dma_copy(dst=out.reshape((n, 1)), src=ri)


# ------------------------------------------------------------------ the ops (lower_nki calling convention)
def op_embed_hc(tokens, embed, out, tag, hc=4):
    with scope(tag):
        _put(out, ds_embed_hc(tokens, embed, hc=hc, out=out), tag)


def op_onehot_pre(h, out, tag):
    n, hc = out.shape
    tt = min(P, n)
    with scope(tag):
        ci = nl.ndarray((tt, hc), dtype=nl.int32, buffer=nl.sbuf, name=nm("ci"))
        nisa.iota(ci, [[1, hc]], offset=0, channel_multiplier=0)
        cf = nl.ndarray((tt, hc), dtype=nl.float32, buffer=nl.sbuf, name=nm("cf"))
        nisa.tensor_copy(dst=cf, src=ci)
        nisa.tensor_scalar(cf, cf, op0=nl.equal, operand0=0.0)
        for r0 in range(0, n, P):
            nisa.dma_copy(dst=out[r0:r0 + min(P, n - r0), 0:hc], src=cf[0:min(P, n - r0), 0:hc])


def op_hc_mix(x, fn, scale, base, pre, post, comb, tag, iters=20, hc_eps=1e-6, eps=1e-20):
    with scope(tag):
        r = hc_mix.ds_hc_mix(x, fn, scale, base, iters=iters, hc_eps=hc_eps, norm_eps=eps, mix_major=True,
                             outs=(pre, post, comb))
        for i, (d, s) in enumerate(zip((pre, post, comb), r)):
            _put(d, s, f"{tag}_{i}")


def op_hc_pre(x, pre, out, tag):
    with scope(tag):
        _put(out, hc_apply.ds_hc_pre(x, pre, out=out), tag)


def op_hc_post(y, res, post, comb, out, tag):
    with scope(tag):
        _put(out, hc_apply.ds_hc_post(y, res, post, comb, out=out), tag)


def op_rmsnorm(x, w, out, tag, eps=1e-6):
    with scope(tag):
        _put(out, norm_router.ds_rmsnorm(x, w, eps=eps, out=out), tag)


def op_linear(x, w, out, tag, label=None):
    with scope(tag):
        _put(out, linear.ds_linear(x, w, out=out), tag)


def op_linear_fp8dr(x, w, s, out, tag, label=None):
    with scope(tag):
        _put(out, linear.ds_linear_fp8dr(x, w, s, out=out), tag)


def op_grouped_linear(x, w, out, tag, label=None):
    G, din, dout = w.shape
    assert G == 1, "grouped wo_a with more than one group per rank is not written yet"
    with scope(tag):
        _put(out, linear.ds_linear(x, w.reshape((din, dout)), out=out), tag)


def op_rope_heads(x, positions, out, tag, d=512, rd=64, freqs=()):
    cos, sin = _cs(positions, freqs, tag)
    with scope(tag):
        _put(out, attn_rows.ds_rope_heads(x, cos, sin, d=d, out=out), tag)


def op_kv_new(kv, w, positions, out, tag, eps=1e-20, rd=64, freqs=()):
    cos, sin = _cs(positions, freqs, tag)
    with scope(tag):
        _put(out, attn_rows.ds_kv_new(kv, w, cos, sin, eps=eps, out=out), tag)


def op_o_post(o, positions, out, tag, d=512, rd=64, freqs=()):
    cos, sin = _cs(positions, freqs, tag)
    with scope(tag):
        _put(out, attn_rows.ds_o_post(o, cos, sin, out=out), tag)


def op_sparse_attn(*args, tag, ratio=0, topk=512, d=512, chunk=False):
    if ratio:
        q, kv_new, win, ckv, idx, sink, pos, slots, nvalid, out = args
    else:
        (q, kv_new, win, sink, pos, slots, nvalid, out), ckv, idx = args, None, None
    with scope(tag):
        if chunk:  # idx is the selection mask [n, Lc]
            y = sparse_attn.ds_sparse_attn_chunk(q, kv_new, win, sink, pos, slots, nvalid, ckv=ckv, sel=idx, out=out)
        else:
            y = sparse_attn.ds_sparse_attn_decode(q, kv_new, win, sink, pos, slots, ckv=ckv, idx=idx, out=out)
        _put(out, y, tag)


def op_ring_write(kv, pos, slots, nvalid, ring_r, ring_w, tag, chunk=False):
    with scope(tag):
        ds_ring_write_decode(kv, pos, slots, nvalid, ring_w, chunk=chunk)


def op_all_reduce(x, out, tag, world=64, wire_dtype=None):
    with scope(tag):
        if wire_dtype == "fp32" and x.dtype != nl.float32:  # add the partials in fp32
            xf = nl.ndarray(x.shape, dtype=nl.float32, buffer=nl.hbm, name=nm(f"{tag}_xf"))
            _copy(xf, x, f"{tag}_in")
            x = xf
        _put(out, collectives.ds_all_reduce(x, world=world, out=out), tag)


def op_all_gather(x, out, tag, world=64):
    with scope(tag):
        if collectives._form("AG") == "sb" or (
                tag.startswith("head_ag") and os.environ.get("USMITH_HEAD_AG", "hbm") == "sb"):
            # the T008 SBUF column-block gather (the a759614 NEFFs that passed the rollout) instead of the one
            # HBM gather of 2b334c4 / 6624203: USMITH_AG=sb for every all-gather, USMITH_HEAD_AG=sb for the logits
            _put(out, collectives.ds_all_gather_sb(x, world=world, out=out), tag)
            return
        _put(out, collectives.ds_all_gather(x, world=world, out=out), tag)


def op_router(x, gate, bias, idx, wt, tag, top_k=6, route_scale=1.5):
    with scope(tag):
        i, w = norm_router.ds_router(x, gate, bias, top_k=top_k, route_scale=route_scale, outs=(idx, wt))
        _put(idx, i, f"{tag}_i")
        _put(wt, w, f"{tag}_w")


def op_experts(*args, tag, e_first=0, limit=10.0, top_k=6, ep_groups=1, scale_per_value=0.0):
    """reads x, idx, wt, w13, w2 [, s13, s2 (per-output-channel scales)], then out."""
    assert e_first == 0 and ep_groups == 1 and not scale_per_value, "experts TP layout only (T001)"
    x, idx, wt, w13, w2 = args[:5]
    s13, s2 = (args[5], args[6]) if len(args) == 8 else (None, None)
    out = args[-1]
    with scope(tag):
        if x.shape[0] > 32 and x.shape[0] % 128 == 0:  # a prefill chunk: 128-token blocks per expert
            _put(out, experts_prefill.ds_experts_prefill(x, idx, wt, w13, w2, limit=limit, s13=s13, s2=s2, out=out), tag)
        else:
            if os.environ.get("USMITH_EXPERTS", "hm") == "v1":  # the T008 device form (pre-bf5609e)
                _copy(out, experts.ds_experts_decode_v1(x, idx, wt, w13, w2, limit=limit, s13=s13, s2=s2), tag)
            else:
                _put(out, experts.ds_experts_decode(x, idx, wt, w13, w2, limit=limit, s13=s13, s2=s2, out=out), tag)


def op_swiglu(gu, out, tag, limit=10.0):
    with scope(tag):
        _put(out, ds_swiglu(gu, limit=limit, out=out), tag)


def op_add(a, b, out, tag):
    with scope(tag):
        _add_into(a, b, out, tag)


def op_argmax(x, out, tag):
    with scope(tag):
        _argmax_into(x, out, tag)


def op_argmax_local(x, out, tag):
    with scope(tag):
        _argmax_local_into(x, out, tag)


def op_argmax_pairs(pairs, out, tag, F):
    with scope(tag):
        _argmax_pairs_into(pairs, out, tag, F)


def op_take_row(x, nvalid, out, tag):
    """out [1, ...] <- x[nvalid - 1] (the last real row of a back-padded chunk)."""
    x2, o2 = _2d(x), _2d(out)
    F = x2.shape[1]
    with scope(tag):
        r = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf, name=nm(f"{tag}_r"))
        nisa.dma_copy(dst=r, src=nvalid.reshape((1, 1)))
        nisa.tensor_scalar(r, r, op0=nl.subtract, operand0=1, op1=nl.maximum, operand1=0)
        t = nl.ndarray((1, F), dtype=x.dtype, buffer=nl.sbuf, name=nm(f"{tag}_t"))
        nisa.dma_copy(dst=t, src=x2.ap(pattern=[[F, 1], [1, F]], offset=0, scalar_offset=r[0:1, 0:1]))
        if out.dtype != x.dtype:
            b = nl.ndarray((1, F), dtype=out.dtype, buffer=nl.sbuf, name=nm(f"{tag}_b"))
            nisa.tensor_copy(dst=b, src=t)
            t = b
        nisa.dma_copy(dst=o2, src=t)


def op_slice_ids(eids, out, tag, k=0):
    n, L, c = eids.shape
    with scope(tag):
        for r0 in range(0, n, P):
            tt = min(P, n - r0)
            t = nl.ndarray((tt, c), dtype=nl.int32, buffer=nl.sbuf, name=nm(f"ids{r0}"))
            nisa.dma_copy(dst=t, src=eids.ap(pattern=[[L * c, tt], [1, c]], offset=(r0 * L + k) * c))
            nisa.dma_copy(dst=out[r0:r0 + tt, 0:c], src=t)


def op_engram_gather(ids, table, row0, out, tag, row_first=0, world=1, k=0):
    with scope(tag):
        _put(out, engram.ds_engram_gather(ids, table, row0, row0_index=k, out=out), tag)


def op_engram_gate(h, kv, qk, out, tag, eps=1e-20):
    with scope(tag):
        _put(out, engram.ds_engram_gate(h, kv, qk, eps=eps, out=out), tag)


def op_compress(*args, tag, ratio=2, owns_k=False, eps=1e-20, rd=64, freqs=(), chunk=False, proj_in=False):
    """reads: x, wkv, [wgate], c_norm, [wk, knorm], pos, slots, nvalid, then the states (ckv, [idxk],
    [c_kv, c_score]) as reads and again as writes (updated in place)."""
    assert not proj_in, "column-split compressor projections are not written yet"
    it = iter(args)
    x, wkv = next(it), next(it)
    wgate = next(it) if ratio > 1 else None
    c_norm = next(it)
    wk, knorm = (next(it), next(it)) if owns_k else (None, None)
    pos, slots, nvalid = next(it), next(it), next(it)
    ckv = next(it)
    idxk = next(it) if owns_k else None
    c_kv, c_score = (next(it), next(it)) if ratio > 1 else (None, None)
    cos, sin = _cs(pos, freqs, tag, shift=1 - ratio)
    with scope(tag):
        (ds_compress_chunk if chunk else ds_compress_decode)(
            x, wkv, c_norm, pos, slots, nvalid, cos, sin, ckv, wgate=wgate, c_kv=c_kv, c_score=c_score, wk=wk,
            knorm=knorm, idxk=idxk, ratio=ratio, eps=eps)


def op_index_score(x, qr, wq, wproj, idxk, pos, slots, out, tag, ih=1, d=128, ratio=2, n_heads=32, rd=64,
                   freqs=(), chunk=False):
    cos, sin = _cs(pos, freqs, tag)
    k = indexer.ds_index_score_chunk if chunk else indexer.ds_index_score_decode
    with scope(tag):
        _put(out, k(x, qr, wq, wproj, idxk, cos, sin, pos, slots, ratio=ratio, n_heads=n_heads, out=out), tag)


def op_index_select(*args, tag, ratio=2, topk=512, cand_source=False, cand_blocks=2048, cand_bs=8, uses_cand=False,
                    chunk=False):
    nw = 2 if cand_source else 1
    reads, writes = args[:-nw], args[-nw:]
    score, pos = reads[0], reads[1]
    cand = reads[2] if len(reads) > 2 else None
    with scope(tag):
        r = indexer.ds_index_select_decode(score, pos, cand, ratio=ratio, topk=topk, cand_source=cand_source,
                                           mask_out=chunk, outs=(writes[0], writes[1] if nw == 2 else None))
        r = r if isinstance(r, tuple) else (r,)
        for i, (w, v) in enumerate(zip(writes, r)):
            _put(w, v, f"{tag}_{i}")
