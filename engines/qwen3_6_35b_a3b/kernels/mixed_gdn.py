"""Fused mixed Gated DeltaNet mixer (decode rows + one prefill chunk) for Qwen3.6 TP8.

One kernel per layer type. This is the DeltaNet mixer only: raw qkv/z/b/a
projections are inputs (the linear kernels are separate nodes), and the output
is the pre-out_proj mixer result, exactly what ``mixed_gdn_ref.mixed_step``
returns in ``y_dec`` / ``y_chunk``.

Decode rows go through ``gdn_conv1d_decode`` + ``gdn_tkg`` (which folds the
l2norm, gates, delta rule and gated norm). The chunk path is added next.

Real TP8 per-rank shapes: Hk=2, Hv=4, Dk=Dv=128, conv channels 1024, K=4.
"""
from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl

from usmith.kernels.nki_utils import private_shared_hbm


def _conv_decode_rows(qkv, conv_state, conv_w, bsz: int, cc: int, conv_new, tag: str):
    """Depthwise causal conv1d decode update + silu for all rows at once, rows on partitions.

    nkilib's gdn_conv1d_decode loops rows x 128-channel tiles with five small DMAs each (64 serial
    iterations at B = 8, ~620 us; profile 2026-12-14). Here: one DMA each for the state, x and the
    row-broadcast taps, then the K-tap dot product over [B, C, K] on B partitions.
    out[b, c] = silu(sum_j w[c, j] * hs[b, c, j]) with hs = [state[b, c, 0:K-1], x[b, c]];
    the new state is hs[:, :, 1:K]. Writes conv_new [B, C, K-1] and returns out [B, C, 1] (HBM)."""
    K = conv_w.shape[1]
    st = nl.ndarray((bsz, cc, K - 1), dtype=conv_state.dtype, buffer=nl.sbuf, name=f"{tag}_cst")
    nisa.dma_copy(dst=st, src=conv_state)
    xs = nl.ndarray((bsz, cc, 1), dtype=qkv.dtype, buffer=nl.sbuf, name=f"{tag}_cx")
    nisa.dma_copy(dst=xs, src=qkv.reshape((bsz, cc, 1)))
    wb = nl.ndarray((bsz, cc, K), dtype=conv_w.dtype, buffer=nl.sbuf, name=f"{tag}_cw")
    nisa.dma_copy(dst=wb, src=conv_w.ap(pattern=[[0, bsz], [K, cc], [1, K]], offset=0))  # dma-lint: allowed (B x 8 KB)
    hs = nl.ndarray((bsz, cc, K), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_chs")
    nisa.tensor_copy(dst=hs[0:bsz, 0:cc, 0:K - 1], src=st)
    nisa.tensor_copy(dst=hs[0:bsz, 0:cc, K - 1:K], src=xs)
    ns = nl.ndarray((bsz, cc, K - 1), dtype=conv_new.dtype, buffer=nl.sbuf, name=f"{tag}_cns")
    nisa.tensor_copy(dst=ns, src=hs[0:bsz, 0:cc, 1:K])
    nisa.dma_copy(dst=conv_new, src=ns)
    prod = nl.ndarray((bsz, cc, K), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_cpr")
    nisa.tensor_tensor(prod, hs, wb, nl.multiply)
    acc = nl.ndarray((bsz, cc), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_cac")
    nisa.tensor_reduce(dst=acc, op=nl.add, data=prod, axis=2)
    o = nl.ndarray((bsz, cc), dtype=qkv.dtype, buffer=nl.sbuf, name=f"{tag}_co")
    nisa.activation(o, op=nl.silu, data=acc)
    out = nl.ndarray((bsz, cc, 1), dtype=qkv.dtype, buffer=nl.hbm, name=f"{tag}_cout")
    nisa.dma_copy(dst=out.reshape((bsz, cc)), src=o)
    return out


def _gdn_tkg(*args):
    from engines.qwen3_6_35b_a3b.kernels.gdn_tkg import (
        gdn_tkg,  # vendored: silu hoisted
    )
    with private_shared_hbm():
        return gdn_tkg(*args)


def _split_and_expand(conv_out, bsz, hk, hv, dk, dv, rep, tag):
    """conv_out [B, C] -> raw q/k GQA-expanded [B*Hv, Dk], v [B*Hv, Dv].

    One load of conv_out to SBUF (rows on partitions), the head repeat as free-axis copies, then one
    store each: 4 DMAs for any B and head count (was 6 per row per head, issue #6 decode proposal 2).
    Row b's heads are contiguous, so [B, Hv * D] is [B * Hv, D] in HBM."""
    cc = 2 * hk * dk + hv * dv
    src = nl.ndarray((bsz, cc), dtype=conv_out.dtype, buffer=nl.sbuf, name=f"{tag}_cv")
    nisa.dma_copy(dst=src, src=conv_out.reshape((bsz, cc)))
    q = nl.ndarray((bsz * hv, dk), dtype=conv_out.dtype, buffer=nl.hbm, name=f"{tag}_q")
    k = nl.ndarray((bsz * hv, dk), dtype=conv_out.dtype, buffer=nl.hbm, name=f"{tag}_k")
    v = nl.ndarray((bsz * hv, dv), dtype=conv_out.dtype, buffer=nl.hbm, name=f"{tag}_v")
    for name, base, dst in (("q", 0, q), ("k", hk * dk, k)):
        e = nl.ndarray((bsz, hv * dk), dtype=conv_out.dtype, buffer=nl.sbuf, name=f"{tag}_{name}x")
        for h in range(hv):
            kh = h // rep
            nisa.tensor_copy(dst=e[0:bsz, h * dk:(h + 1) * dk], src=src[0:bsz, base + kh * dk:base + (kh + 1) * dk])
        nisa.dma_copy(dst=dst.reshape((bsz, hv * dk)), src=e)
    nisa.dma_copy(dst=v.reshape((bsz, hv * dv)), src=src[0:bsz, 2 * hk * dk:cc])
    return q, k, v


@nki.jit
def gdn_decode_mixer(qkv, z, b, a, conv_w, dt_bias, a_log, norm_w, conv_state, rec_state,
                     bsz: int, hk: int, hv: int, dk: int, dv: int):
    """Fused decode-only mixer for B rows; returns (y [B,Hv*Dv], conv_state, rec_state)."""
    return gdn_decode_body(qkv, z, b, a, conv_w, dt_bias, a_log, norm_w, conv_state, rec_state,
                           bsz, hk, hv, dk, dv, "d")


def _slot_state_dma(rec_state, slot_sb, S_all, bsz, hv, dk, dv, store):
    """Row b's recurrent state, slot slot_sb[0, b] of ``rec_state`` [S, Hv, Dk, Dv] (fp32 HBM), to or
    from S_all[:, b * Hv * Dv:(b + 1) * Hv * Dv] in gdn_tkg_heads' layout (partition k, columns h * Dv
    + v): one dynamic-offset DMA of Dk x Hv rows of Dv per row, in place in the slot tensor."""
    n = hv * dk * dv
    total = 1
    for d in rec_state.shape:
        total *= d
    flat = rec_state.reshape((total // n, n))
    for b in range(bsz):
        hbm = flat.ap(pattern=[[dv, dk], [dk * dv, hv], [1, dv]], offset=0,
                      scalar_offset=slot_sb.ap(pattern=[[bsz, 1], [1, 1]], offset=b))
        sb = S_all[0:dk, b * hv * dv:(b + 1) * hv * dv].reshape_dim(1, (hv, dv))
        if store:
            nisa.dma_copy(dst=hbm, src=sb, dge_mode=nisa.dge_mode.hwdge)  # dma-lint: allowed (B x 256 KB)
        else:
            nisa.dma_copy(dst=sb, src=hbm, dge_mode=nisa.dge_mode.hwdge)  # dma-lint: allowed (B x 256 KB)


def gdn_decode_body(qkv, z, b, a, conv_w, dt_bias, a_log, norm_w, conv_state, rec_state,
                    bsz: int, hk: int, hv: int, dk: int, dv: int, tag: str, state_slots=None,
                    gate: str = "silu"):
    """The decode mixer as a traced body; ``tag`` prefixes its buffer names so a step program can
    call it once per layer. Called from a step kernel inside ``private_shared_hbm``, its outputs are
    private HBM.

    With ``state_slots`` ([B] int32), ``rec_state`` is the whole slot tensor [S, Hv, Dk, Dv]: row b's
    state is read from slot state_slots[b] straight into SBUF and written back there in place, and
    the returned rec_state is None. Without it, ``rec_state`` is [B * Hv, Dk, Dv] and a new state is
    returned. ``gate``: the output-norm activation, "silu" or "sigmoid" (Qwen4)."""
    cc = 2 * hk * dk + hv * dv
    rep = hv // hk

    if state_slots is not None:  # start the 2 MB (B = 8) state load first; it needs only the slot ids
        S_all = nl.ndarray((dk, bsz * hv * dv), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_S")
        slot_sb = nl.ndarray((1, bsz), dtype=nl.int32, buffer=nl.sbuf, name=f"{tag}_slot")
        nisa.dma_copy(dst=slot_sb, src=state_slots.reshape((1, bsz)))
        _slot_state_dma(rec_state, slot_sb, S_all, bsz, hv, dk, dv, store=False)

    conv_new = nl.ndarray((bsz, cc, 3), dtype=qkv.dtype, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    conv_out = _conv_decode_rows(qkv, conv_state, conv_w, bsz, cc, conv_new, tag)

    q, k, v = _split_and_expand(conv_out, bsz, hk, hv, dk, dv, rep, tag)

    # z [B, Hv*Dv], b/a [B, Hv] already are gdn_tkg's [B*Hv, Dv] / [B*Hv] in HBM: views, no DMAs
    zf, bf, af = z.reshape((bsz * hv, dv)), b.reshape((bsz * hv,)), a.reshape((bsz * hv,))

    if state_slots is not None:
        from engines.qwen3_6_35b_a3b.kernels.gdn_tkg import gdn_tkg_heads
        y = nl.ndarray((bsz, hv * dv), dtype=nl.bfloat16, buffer=nl.shared_hbm)  # hbm-lint: allowed (private: called inside private_shared_hbm)
        gdn_tkg_heads(S_all, q, k, v, bf, af, a_log, dt_bias, zf, norm_w, y.reshape((bsz * hv, dv)), gate=gate)
        _slot_state_dma(rec_state, slot_sb, S_all, bsz, hv, dk, dv, store=True)
        return y, conv_new, None

    out, rec_new = _gdn_tkg(q, k, v, bf, af, a_log, dt_bias, zf, norm_w,
                           rec_state.reshape((bsz * hv, dk, dv)), gate)

    y = nl.ndarray((bsz, hv * dv), dtype=out.dtype, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    ys = nl.ndarray((bsz * hv, dv), dtype=out.dtype, buffer=nl.sbuf, name=f"{tag}_ys")
    nisa.dma_copy(dst=ys, src=out)  # [B*Hv, Dv] is y's [B, Hv*Dv]: one load, one store
    nisa.dma_copy(dst=y.reshape((bsz * hv, dv)), src=ys)

    # The nested kernels run in the private context, so their state outputs are private HBM;
    # NEFF entry arguments must be shared_hbm, so copy them out.
    rec_out = nl.ndarray((bsz * hv, dk, dv), dtype=nl.float32, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    nisa.dma_copy(dst=rec_out, src=rec_new)
    return y, conv_new, rec_out


# ------------------------------------------------------------------ chunk path helpers
def _conv_prefill(*args):
    from nkilib.experimental.gdn import gdn_conv1d_prefill
    with private_shared_hbm():
        return gdn_conv1d_prefill(*args)


def _gdn_cte(*args, **kwargs):
    from nkilib.experimental.gdn import gdn_cte
    with private_shared_hbm():
        return gdn_cte(*args, **kwargs)


def _norm_tile(x, red, d, eps, rms=True):
    """x [tile, d] in SBUF, normalised in place; red is a [tile, 1] scratch.

    rms=True divides by d (RMSNorm, the gated-norm epilogue); rms=False is the
    plain L2 norm gdn_cte requires for q/k (norm ~ 1, so q.k stays in [-1, 1]).
    """
    sq = nl.ndarray(x.shape, dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation_reduce(sq, op=nl.square, data=x, reduce_op=nl.add, reduce_res=red)
    nisa.activation(red, op=nl.rsqrt, data=red, scale=(1.0 / d) if rms else 1.0, bias=eps)
    nisa.tensor_scalar(x, x, op0=nl.multiply, operand0=red)
    return x


def _load_tokens_major(flat, c0, total, s0, tile, d, dtype):
    """[tile tokens, d channels] SBUF tile from the channel-major conv output (row = channel, length
    ``total``): one contiguous load of d channel rows x tile tokens, then a tensor-engine transpose.
    (A token-major DMA straight from the channel-major rows moves one 2-byte element per descriptor:
    ~2.5 ms per layer at C = 1024, profile 2026-12-14.)"""
    xc = nl.ndarray((d, tile), dtype=flat.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=xc, src=flat.ap(pattern=[[total, d], [1, tile]], offset=c0 * total + 3 + s0))
    tp = nl.ndarray((tile, d), dtype=flat.dtype, buffer=nl.psum)
    nisa.nc_transpose(dst=tp, data=xc)
    x = nl.ndarray((tile, d), dtype=dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=x, src=tp)
    return x


def _norm_heads(conv_c, c0, heads, total, chunk, d, dst, eps, tile_max, name):
    """[tile, d] per head from the channel-major conv output, l2-normalised, stored token-major."""
    flat = conv_c.reshape((conv_c.shape[1], conv_c.shape[2]))
    for h in nl.affine_range(heads):
        for s0 in nl.affine_range(0, chunk, tile_max):
            tile = min(tile_max, chunk - s0)
            x = _load_tokens_major(flat, c0 + h * d, 3 + chunk, s0, tile, d, nl.float32)
            _norm_tile(x, nl.ndarray((tile, 1), dtype=nl.float32, buffer=nl.sbuf), d, eps, rms=False)
            nisa.dma_copy(dst=dst[0, h, s0:s0 + tile, 0:d], src=x)


def _copy_heads(conv_c, c0, heads, chunk, d, dst, tile_max):
    flat = conv_c.reshape((conv_c.shape[1], conv_c.shape[2]))
    for h in nl.affine_range(heads):
        for s0 in nl.affine_range(0, chunk, tile_max):
            tile = min(tile_max, chunk - s0)
            x = _load_tokens_major(flat, c0 + h * d, 3 + chunk, s0, tile, d, conv_c.dtype)
            nisa.dma_copy(dst=dst[0, h, s0:s0 + tile, 0:d], src=x)


def _real_mask(chunk_len, s0, tile):
    """[tile, 1] f32: 1 where token s0 + p < chunk_len (a [1, 1] int32 HBM tensor), else 0."""
    li = nl.ndarray((tile, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=li, src=chunk_len.ap(pattern=[[0, tile], [1, 1]], offset=0))
    lf = nl.ndarray((tile, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=lf, src=li)
    pi = nl.ndarray((tile, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(pi, [[0, 1]], offset=s0, channel_multiplier=1)
    m = nl.ndarray((tile, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=m, src=pi)
    nisa.tensor_tensor(m, m, lf, nl.less)
    return m


def _gates(b_c, a_c, dt_bias, a_log, hv, chunk, g_out, beta_out, tile_max, chunk_len=None):
    """beta = sigmoid(b), g = -exp(A_log) * softplus(a + dt_bias). With ``chunk_len``, both are 0 on
    pad rows (T010): g = 0 keeps the state (no decay) and beta = 0 makes the delta update zero, so the
    recurrent state passes through the pad unchanged."""
    for h in nl.affine_range(hv):
        for s0 in nl.affine_range(0, chunk, tile_max):
            tile = min(tile_max, chunk - s0)
            m = _real_mask(chunk_len, s0, tile) if chunk_len is not None else None
            bt = nl.ndarray((tile, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=bt, src=b_c[s0:s0 + tile, h:h + 1])
            nisa.activation(bt, op=nl.sigmoid, data=bt)
            if m is not None:
                nisa.tensor_tensor(bt, bt, m, nl.multiply)
            nisa.dma_copy(dst=beta_out[0, h, s0:s0 + tile].reshape((tile, 1)), src=bt)
            at = nl.ndarray((tile, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=at, src=a_c[s0:s0 + tile, h:h + 1])
            dt = nl.ndarray((tile, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=dt, src=dt_bias.ap(pattern=[[0, tile], [1, 1]], offset=h))
            nisa.tensor_tensor(at, at, dt, nl.add)
            nisa.activation(at, op=nl.softplus, data=at)
            al = nl.ndarray((tile, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=al, src=a_log.ap(pattern=[[0, tile], [1, 1]], offset=h))
            nisa.activation(al, op=nl.exp, data=al)
            nisa.tensor_scalar(at, at, op0=nl.multiply, operand0=al)
            nisa.tensor_scalar(at, at, op0=nl.multiply, operand0=-1.0)
            if m is not None:
                nisa.tensor_tensor(at, at, m, nl.multiply)
            nisa.dma_copy(dst=g_out[0, h, s0:s0 + tile].reshape((tile, 1)), src=at)


def _gated_norm(o, z, norm_w, hv, chunk, dv, y, eps, tile_max, gate="silu"):
    for h in nl.affine_range(hv):
        for s0 in nl.affine_range(0, chunk, tile_max):
            tile = min(tile_max, chunk - s0)
            x = nl.ndarray((tile, dv), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=x, src=o[0, h, s0:s0 + tile, 0:dv])
            _norm_tile(x, nl.ndarray((tile, 1), dtype=nl.float32, buffer=nl.sbuf), dv, eps, rms=True)
            w = nl.ndarray((tile, dv), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=w, src=norm_w.ap(pattern=[[0, tile], [1, dv]], offset=0))
            nisa.tensor_tensor(x, x, w, nl.multiply)
            zt = nl.ndarray((tile, dv), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=zt, src=z[s0:s0 + tile, h * dv:(h + 1) * dv])
            nisa.activation(zt, op=nl.sigmoid if gate == "sigmoid" else nl.silu, data=zt)
            nisa.tensor_tensor(x, x, zt, nl.multiply)
            nisa.dma_copy(dst=y[s0:s0 + tile, h * dv:(h + 1) * dv], src=x)


@nki.jit
def gdn_mixed_mixer(qkv_c, z_c, b_c, a_c, qkv_d, z_d, b_d, a_d, conv_w, dt_bias, a_log, norm_w,
                    conv_state_c, rec_state_c, conv_state_d, rec_state_d, mask_pack, chunk_len,
                    chunk: int, bsz: int, hk: int, hv: int, dk: int, dv: int):
    """One GDN layer's mixer for a chunk + B decode rows; returns outputs then updated states.

    ``chunk_len`` [1, 1] int32: the chunk's real length (<= chunk, the bucket). Pad rows leave both
    states alone (T010): their gates are zeroed and the conv state is the last 3 real raw inputs.
    Pad-row outputs are not meaningful."""
    y_d, conv_d_new, rec_d_new = gdn_decode_mixer(
        qkv_d, z_d, b_d, a_d, conv_w, dt_bias, a_log, norm_w, conv_state_d, rec_state_d,
        bsz, hk, hv, dk, dv)

    y_c, conv_c_new, rec_c_out = gdn_chunk_body(qkv_c, z_c, b_c, a_c, conv_w, dt_bias, a_log, norm_w,
                                                conv_state_c, rec_state_c, mask_pack, chunk_len,
                                                chunk, hk, hv, dk, dv, "c")
    return y_c, y_d, conv_c_new, rec_c_out, conv_d_new, rec_d_new


def gdn_chunk_body(qkv_c, z_c, b_c, a_c, conv_w, dt_bias, a_log, norm_w, conv_state_c, rec_state_c,
                   mask_pack, chunk_len, chunk: int, hk: int, hv: int, dk: int, dv: int, tag: str,
                   gate: str = "silu"):
    """The chunk path as a traced body: conv prefill (continuing from the 3-token state) -> L2-norm q/k
    -> gates (zeroed past ``chunk_len``, T010) -> gdn_cte -> gated norm. Returns (y [chunk, Hv*Dv],
    conv_state [cc, 3], rec_state [1, Hv, Dk, Dv]). ``tag`` prefixes its buffer names; called from a step
    kernel inside ``private_shared_hbm`` its outputs are private HBM. ``gate``: the output-norm activation,
    "silu" or "sigmoid" (Qwen4)."""
    cc = 2 * hk * dk + hv * dv
    # raw conv input: the chunk continues from the 3-token state
    ext = nl.ndarray((1, cc, 3 + chunk), dtype=qkv_c.dtype, buffer=nl.hbm, name=f"{tag}_ext")
    nisa.dma_copy(dst=ext[0, 0:cc, 0:3], src=conv_state_c)
    qkv_flat = qkv_c.reshape((chunk, cc))
    for t0 in nl.affine_range(0, chunk, 128):  # token-major rows -> channel-major, by tensor-engine transposes
        tt = min(128, chunk - t0)
        xr = nl.ndarray((tt, cc), dtype=qkv_c.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=xr, src=qkv_flat[t0:t0 + tt, 0:cc])
        for ct in nl.affine_range(cc // 128):
            tp = nl.ndarray((128, tt), dtype=qkv_c.dtype, buffer=nl.psum)
            nisa.nc_transpose(dst=tp, data=xr[0:tt, ct * 128:(ct + 1) * 128])
            xt = nl.ndarray((128, tt), dtype=qkv_c.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=xt, src=tp)
            nisa.dma_copy(dst=ext[0, ct * 128:(ct + 1) * 128, 3 + t0:3 + t0 + tt], src=xt)
    conv_c, _new4_c = _conv_prefill(ext, conv_w)

    q = nl.ndarray((1, hk, chunk, dk), dtype=qkv_c.dtype, buffer=nl.hbm, name=f"{tag}_q")
    k = nl.ndarray((1, hk, chunk, dk), dtype=qkv_c.dtype, buffer=nl.hbm, name=f"{tag}_k")
    v = nl.ndarray((1, hv, chunk, dv), dtype=qkv_c.dtype, buffer=nl.hbm, name=f"{tag}_v")
    _norm_heads(conv_c, 0, hk, 3 + chunk, chunk, dk, q, 1e-6, 128, "q")
    _norm_heads(conv_c, hk * dk, hk, 3 + chunk, chunk, dk, k, 1e-6, 128, "k")
    _copy_heads(conv_c, 2 * hk * dk, hv, chunk, dv, v, 128)

    g = nl.ndarray((1, hv, chunk), dtype=nl.float32, buffer=nl.hbm, name=f"{tag}_g")
    beta = nl.ndarray((1, hv, chunk), dtype=nl.float32, buffer=nl.hbm, name=f"{tag}_beta")
    _gates(b_c, a_c, dt_bias, a_log, hv, chunk, g, beta, 128, chunk_len)
    o_c, rec_c_new = _gdn_cte(q, k, v, g, beta, scale=dk ** -0.5, mask_pack=mask_pack,
                              recurrent_state=rec_state_c.reshape((1, hv, dk, dv)))

    y_c = nl.ndarray((chunk, hv * dv), dtype=qkv_c.dtype, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    _gated_norm(o_c, z_c, norm_w, hv, chunk, dv, y_c, 1e-6, 128, gate)
    conv_c_new = nl.ndarray((cc, 3), dtype=qkv_c.dtype, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    # conv state = raw inputs of the last 3 real tokens: rows [len, len + 3) of the token-major
    # [old state (3 rows) | chunk] staging buffer (covers len < 3, where old state rows remain)
    seq = nl.ndarray((3 + chunk, cc), dtype=qkv_c.dtype, buffer=nl.hbm, name=f"{tag}_seq")
    old = nl.ndarray((3, cc), dtype=qkv_c.dtype, buffer=nl.sbuf, name=f"{tag}_old")
    nisa.dma_copy(dst=old, src=conv_state_c.ap(pattern=[[1, 3], [3, cc]], offset=0))
    nisa.dma_copy(dst=seq[0:3, 0:cc], src=old)
    for s0 in range(0, chunk, 128):
        tl = min(128, chunk - s0)
        rows = nl.ndarray((tl, cc), dtype=qkv_c.dtype, buffer=nl.sbuf, name=f"{tag}_rows{s0}")
        nisa.dma_copy(dst=rows, src=qkv_flat[s0:s0 + tl, 0:cc])
        nisa.dma_copy(dst=seq[3 + s0:3 + s0 + tl, 0:cc], src=rows)
    li = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf, name=f"{tag}_len")
    nisa.dma_copy(dst=li, src=chunk_len)
    last = nl.ndarray((3, cc), dtype=qkv_c.dtype, buffer=nl.sbuf, name=f"{tag}_last")
    nisa.dma_copy(dst=last, src=seq.ap(pattern=[[cc, 3], [1, cc]], offset=0, scalar_offset=li))
    nisa.dma_copy(dst=conv_c_new.ap(pattern=[[1, 3], [3, cc]], offset=0), src=last)
    rec_c_out = nl.ndarray((1, hv, dk, dv), dtype=nl.float32, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    nisa.dma_copy(dst=rec_c_out, src=rec_c_new)
    return y_c, conv_c_new, rec_c_out
