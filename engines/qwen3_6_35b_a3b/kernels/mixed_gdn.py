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


def _conv_decode(*args):
    from nkilib.experimental.gdn import gdn_conv1d_decode
    with private_shared_hbm():
        return gdn_conv1d_decode(*args)


def _gdn_tkg(*args):
    from nkilib.experimental.gdn import gdn_tkg
    with private_shared_hbm():
        return gdn_tkg(*args)


def _split_and_expand(conv_out, bsz, hk, hv, dk, dv, rep, tag):
    """conv_out [B, C] -> raw q/k GQA-expanded [B*Hv, Dk], v [B*Hv, Dv]."""
    q = nl.ndarray((bsz * hv, dk), dtype=conv_out.dtype, buffer=nl.hbm, name=f"{tag}_q")
    k = nl.ndarray((bsz * hv, dk), dtype=conv_out.dtype, buffer=nl.hbm, name=f"{tag}_k")
    v = nl.ndarray((bsz * hv, dv), dtype=conv_out.dtype, buffer=nl.hbm, name=f"{tag}_v")
    for i in nl.affine_range(bsz):
        for h in nl.affine_range(hv):
            kh = h // rep
            row = nl.ndarray((1, dk), dtype=conv_out.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=row, src=conv_out[i, kh * dk:(kh + 1) * dk].reshape((1, dk)))
            nisa.dma_copy(dst=q[i * hv + h, 0:dk], src=row)
            nisa.dma_copy(dst=row, src=conv_out[i, hk * dk + kh * dk:hk * dk + (kh + 1) * dk].reshape((1, dk)))
            nisa.dma_copy(dst=k[i * hv + h, 0:dk], src=row)
            vr = nl.ndarray((1, dv), dtype=conv_out.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=vr, src=conv_out[i, 2 * hk * dk + h * dv:2 * hk * dk + (h + 1) * dv].reshape((1, dv)))
            nisa.dma_copy(dst=v[i * hv + h, 0:dv], src=vr)
    return q, k, v


@nki.jit
def gdn_decode_mixer(qkv, z, b, a, conv_w, dt_bias, a_log, norm_w, conv_state, rec_state,
                     bsz: int, hk: int, hv: int, dk: int, dv: int):
    """Fused decode-only mixer for B rows; returns (y [B,Hv*Dv], conv_state, rec_state)."""
    return gdn_decode_body(qkv, z, b, a, conv_w, dt_bias, a_log, norm_w, conv_state, rec_state,
                           bsz, hk, hv, dk, dv, "d")


def gdn_decode_body(qkv, z, b, a, conv_w, dt_bias, a_log, norm_w, conv_state, rec_state,
                    bsz: int, hk: int, hv: int, dk: int, dv: int, tag: str):
    """The decode mixer as a traced body; ``tag`` prefixes its buffer names so a step program can
    call it once per layer. Called from a step kernel inside ``private_shared_hbm``, its outputs are
    private HBM."""
    cc = 2 * hk * dk + hv * dv
    rep = hv // hk

    # nkilib's decode convolution window is K=4 with the current token included;
    # prepend one zero to the golden's K-1=3 state so the window is the same.
    state4 = nl.ndarray((bsz, cc, 4), dtype=qkv.dtype, buffer=nl.hbm, name=f"{tag}_state4")
    zero = nl.ndarray((128, cc, 1), dtype=qkv.dtype, buffer=nl.sbuf)
    nisa.memset(zero, value=0)
    nisa.dma_copy(dst=state4[0:bsz, 0:cc, 0:1], src=zero[0:bsz, 0:cc, 0:1])
    nisa.dma_copy(dst=state4[0:bsz, 0:cc, 1:4], src=conv_state)
    conv_out, new4 = _conv_decode(qkv.reshape((bsz, cc, 1)), state4, conv_w)

    q, k, v = _split_and_expand(conv_out, bsz, hk, hv, dk, dv, rep, tag)

    zf = nl.ndarray((bsz * hv, dv), dtype=z.dtype, buffer=nl.hbm, name=f"{tag}_z")
    bf = nl.ndarray((bsz * hv,), dtype=b.dtype, buffer=nl.hbm, name=f"{tag}_b")
    af = nl.ndarray((bsz * hv,), dtype=a.dtype, buffer=nl.hbm, name=f"{tag}_a")
    for i in nl.affine_range(bsz):
        for h in nl.affine_range(hv):
            r = nl.ndarray((1, dv), dtype=z.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=r, src=z[i, h * dv:(h + 1) * dv].reshape((1, dv)))
            nisa.dma_copy(dst=zf[i * hv + h, 0:dv], src=r)
            s = nl.ndarray((1, 1), dtype=b.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=s, src=b[i:i + 1, h:h + 1])
            nisa.dma_copy(dst=bf[i * hv + h:i * hv + h + 1].reshape((1, 1)), src=s)
            nisa.dma_copy(dst=s, src=a[i:i + 1, h:h + 1])
            nisa.dma_copy(dst=af[i * hv + h:i * hv + h + 1].reshape((1, 1)), src=s)

    out, rec_new = _gdn_tkg(q, k, v, bf, af, a_log, dt_bias, zf, norm_w,
                           rec_state.reshape((bsz * hv, dk, dv)))

    y = nl.ndarray((bsz, hv * dv), dtype=out.dtype, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    for i in nl.affine_range(bsz):
        for h in nl.affine_range(hv):
            r = nl.ndarray((1, dv), dtype=out.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=r, src=out[i * hv + h, 0:dv].reshape((1, dv)))
            nisa.dma_copy(dst=y[i, h * dv:(h + 1) * dv], src=r)

    conv_new = nl.ndarray((bsz, cc, 3), dtype=qkv.dtype, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    nisa.dma_copy(dst=conv_new, src=new4[0:bsz, 0:cc, 1:4])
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


def _norm_heads(conv_c, c0, heads, total, chunk, d, dst, eps, tile_max, name):
    """Load [tile, d] from the channel-major conv output with a strided DMA, l2-normalise, store."""
    flat = conv_c.reshape((conv_c.shape[1], conv_c.shape[2]))
    for h in nl.affine_range(heads):
        for s0 in nl.affine_range(0, chunk, tile_max):
            tile = min(tile_max, chunk - s0)
            x = nl.ndarray((tile, d), dtype=nl.float32, buffer=nl.sbuf)
            off = (c0 + h * d) * (3 + chunk) + 3 + s0
            nisa.dma_copy(dst=x, src=flat.ap(pattern=[[1, tile], [3 + chunk, d]], offset=off))
            _norm_tile(x, nl.ndarray((tile, 1), dtype=nl.float32, buffer=nl.sbuf), d, eps, rms=False)
            nisa.dma_copy(dst=dst[0, h, s0:s0 + tile, 0:d], src=x)


def _copy_heads(conv_c, c0, heads, chunk, d, dst, tile_max):
    flat = conv_c.reshape((conv_c.shape[1], conv_c.shape[2]))
    for h in nl.affine_range(heads):
        for s0 in nl.affine_range(0, chunk, tile_max):
            tile = min(tile_max, chunk - s0)
            x = nl.ndarray((tile, d), dtype=conv_c.dtype, buffer=nl.sbuf)
            off = (c0 + h * d) * (3 + chunk) + 3 + s0
            nisa.dma_copy(dst=x, src=flat.ap(pattern=[[1, tile], [3 + chunk, d]], offset=off))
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


def _gated_norm(o, z, norm_w, hv, chunk, dv, y, eps, tile_max):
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
            nisa.activation(zt, op=nl.silu, data=zt)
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
                   mask_pack, chunk_len, chunk: int, hk: int, hv: int, dk: int, dv: int, tag: str):
    """The chunk path as a traced body: conv prefill (continuing from the 3-token state) -> L2-norm q/k
    -> gates (zeroed past ``chunk_len``, T010) -> gdn_cte -> gated norm. Returns (y [chunk, Hv*Dv],
    conv_state [cc, 3], rec_state [1, Hv, Dk, Dv]). ``tag`` prefixes its buffer names; called from a step
    kernel inside ``private_shared_hbm`` its outputs are private HBM."""
    cc = 2 * hk * dk + hv * dv
    # raw conv input: the chunk continues from the 3-token state
    ext = nl.ndarray((1, cc, 3 + chunk), dtype=qkv_c.dtype, buffer=nl.hbm, name=f"{tag}_ext")
    nisa.dma_copy(dst=ext[0, 0:cc, 0:3], src=conv_state_c)
    qkv_flat = qkv_c.reshape((chunk, cc))
    for ct in nl.affine_range(cc // 128):
        xt = nl.ndarray((128, chunk), dtype=qkv_c.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=xt, src=qkv_flat.ap(pattern=[[1, 128], [cc, chunk]], offset=ct * 128))
        nisa.dma_copy(dst=ext[0, ct * 128:(ct + 1) * 128, 3:3 + chunk], src=xt)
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
    _gated_norm(o_c, z_c, norm_w, hv, chunk, dv, y_c, 1e-6, 128)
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
