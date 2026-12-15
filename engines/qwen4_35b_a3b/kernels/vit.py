"""Qwen4 vision encoder (``Qwen4MoeVisionModel``) on one TP rank, LNC1. Reference: ``usmith.kernels.vision``.

TP8 per rank: 2 of 16 heads (d 72), 538 of 4304 MLP columns, 576 of 4608 merger fc1 columns. Every block
runs on nkilib kernels; the step all-reduces each returned partial and adds the residual:

* ``embed`` (replicated): nkilib ``qkv`` (no norm, BSD) as the patch-embed GEMM + bias [1536 -> 1152], then
  ``pos_embed_rows`` (new): 4 bilinear taps of the position table per patch, gathered by indirect DMA.

* ``attn_partial``: nkilib ``qkv`` (LayerNorm fused, bias) -> split into q / k / v [2, S, 72] with the 2D
  RoPE applied in fp32 from host cos/sin [S, 72] -> nkilib ``attention_cte`` (non-causal, per-image ``bound_min`` /
  ``bound_max``) -> nkilib ``output_projection_cte`` (BNSd) + proj bias. The weights are the checkpoint's
  (no scale folded in: re-rounding the scaled q weights to bf16 raised the 27-block p90 error from 3.7e-2 to
  4.5e-2 on real weights). One image: ``attention_cte(scale=72^-0.5)``. Packed with bounds, which requires
  scale 1.0: q is scaled in SBUF while it is split out.
* the MLP: the vendored nkilib CTE MLP (``vit_mlp.mlp``), non-gated, LayerNorm fused, tanh GELU.
* ``merger_partial``: ``layernorm_rows`` (1152 per patch; new), a free [n, 1152] -> [n/4, 4608] view,
  nkilib ``qkv`` (no norm, BSD) as fc1 + bias, ``gelu_rows`` (erf GELU; new), ``output_projection_cte``
  for fc2 (K 576 = 8 heads x 72). nkilib's MLP needs out width == in width, so the 4608 -> 2048 merger is two projections
  (STATUS decision, option b).

Row-parallel bias (proj, fc2, merger fc2) is the real bias on rank 0 and zeros elsewhere, so the
all-reduce adds it once. Packed lengths with bounds are padded to a multiple of 128 (``pad_len``); pad
rows get bounds [0, 0) and are dropped. Row-parallel partials can come out in fp32 (``out_dtype``) so the
all-reduce sums unrounded partials. Neuron host only: imports nki.
"""
from __future__ import annotations

import contextlib

import nki
import nki.isa as nisa
import nki.language as nl
from nki.isa.constants import oob_mode
from nkilib.core.attention.attention_cte import attention_cte
from nkilib.core.output_projection.output_projection_cte.output_projection_cte import (
    output_projection_cte,
)
from nkilib.core.qkv.qkv import qkv
from nkilib.core.utils.common_types import (
    ActFnType,
    NormType,
    OProjAttentionLayout,
    QKVOutputLayout,
)

from engines.qwen3_6_35b_a3b.kernels.mixed_attention import _op_name_scope
from engines.qwen4_35b_a3b.kernels.vit_mlp import mlp
from usmith.kernels.nki_utils import private_shared_hbm, sbuf_name_scope

P = 128
EPS = 1e-6


@contextlib.contextmanager
def lib(tag: str):
    """Around every nkilib call: its ``shared_hbm`` intermediates become private HBM (two LNC1 ranks of an
    HBM pair would race on them), and its fixed buffer and op names get ``tag`` so 27 blocks trace into one
    program."""
    with private_shared_hbm(), sbuf_name_scope(f"{tag}_"), _op_name_scope(f"{tag}_"):
        yield


def pad_len(n: int) -> int:
    return -(-n // P) * P


def layernorm_rows(x, g, b, out, n, H, name):
    """out[r] = (x[r] - mean) / sqrt(var + eps) * g + b over H, rows tiled by 128. x, out [n, H] HBM; g, b [1, H]."""
    gt = nl.ndarray((P, H), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_g")
    bt = nl.ndarray((P, H), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_b")
    nisa.dma_copy(dst=gt, src=g.ap(pattern=[[0, P], [1, H]], offset=0))
    nisa.dma_copy(dst=bt, src=b.ap(pattern=[[0, P], [1, H]], offset=0))
    for t, r0 in enumerate(range(0, n, P)):
        tt = min(P, n - r0)
        xt = nl.ndarray((tt, H), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_x{t}")
        nisa.dma_copy(dst=xt, src=x[r0:r0 + tt, 0:H])
        junk = nl.ndarray((tt, H), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_j{t}")
        mean = nl.ndarray((tt, 1), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_m{t}")
        nisa.activation_reduce(junk, op=nl.copy, data=xt, reduce_op=nl.add, reduce_res=mean, scale=1.0 / H)
        nisa.tensor_scalar(xt, xt, op0=nl.subtract, operand0=mean)
        var = nl.ndarray((tt, 1), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_v{t}")
        nisa.activation_reduce(junk, op=nl.square, data=xt, reduce_op=nl.add, reduce_res=var)
        nisa.activation(var, op=nl.rsqrt, data=var, scale=1.0 / H, bias=EPS)
        nisa.tensor_scalar(xt, xt, op0=nl.multiply, operand0=var)
        nisa.tensor_tensor(xt, xt, gt[0:tt, 0:H], nl.multiply)
        ot = nl.ndarray((tt, H), dtype=out.dtype, buffer=nl.sbuf, name=f"{name}_o{t}")
        nisa.tensor_tensor(ot, xt, bt[0:tt, 0:H], nl.add)
        nisa.dma_copy(dst=out[r0:r0 + tt, 0:H], src=ot)


def gelu_rows(x, out, n, F, name):
    """out = gelu(x) (erf form, nn.GELU()), rows tiled by 128. x, out [n, F] HBM."""
    for t, r0 in enumerate(range(0, n, P)):
        tt = min(P, n - r0)
        xt = nl.ndarray((tt, F), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_x{t}")
        nisa.dma_copy(dst=xt, src=x[r0:r0 + tt, 0:F])
        ot = nl.ndarray((tt, F), dtype=out.dtype, buffer=nl.sbuf, name=f"{name}_o{t}")
        nisa.activation(ot, op=nl.gelu, data=xt)
        nisa.dma_copy(dst=out[r0:r0 + tt, 0:F], src=ot)


def _rope_rows(src, c0, r0, tl, d, cs, sn, scale, dst, dt, tag):
    """dst[r0:r0+tl] = rope(src[r0:r0+tl, c0:c0+d]) * scale, in fp32, rounded once to ``dt`` (as HF's vision
    RoPE: q and k upcast, rotated with fp32 cos/sin, cast back). cs, sn: fp32 SBUF [tl, d] for these rows."""
    h = d // 2
    xb = nl.ndarray((tl, d), dtype=dt, buffer=nl.sbuf, name=f"{tag}_xb")
    nisa.dma_copy(dst=xb, src=src[r0:r0 + tl, c0:c0 + d])
    x = nl.ndarray((tl, d), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_x")
    nisa.tensor_copy(dst=x, src=xb)
    y = nl.ndarray((tl, d), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_y")
    nisa.tensor_tensor(y, x, cs, nl.multiply)
    r = nl.ndarray((tl, d), dtype=nl.float32, buffer=nl.sbuf, name=f"{tag}_r")
    nisa.tensor_tensor(r[0:tl, 0:h], x[0:tl, h:d], sn[0:tl, 0:h], nl.multiply)   # rotate_half: [-x2, x1]
    nisa.tensor_tensor(r[0:tl, h:d], x[0:tl, 0:h], sn[0:tl, h:d], nl.multiply)
    nisa.tensor_tensor(y[0:tl, h:d], y[0:tl, h:d], r[0:tl, h:d], nl.add)
    nisa.tensor_tensor(y[0:tl, 0:h], y[0:tl, 0:h], r[0:tl, 0:h], nl.subtract)
    o = nl.ndarray((tl, d), dtype=dt, buffer=nl.sbuf, name=f"{tag}_o")
    nisa.tensor_scalar(o, y, op0=nl.multiply, operand0=scale)
    nisa.dma_copy(dst=dst, src=o)


def attn_partial(x, w_qkv, b_qkv, g1, b1, cos, sin, bmin, bmax, w_o, b_o, heads, d, packed: bool, name="attn",
                 out_dtype=None):
    """One rank's attention-branch partial [1, S, H] (before the all-reduce and residual).

    x [1, S, H] bf16; w_qkv [H, 3*h*d]; b_qkv [1, 3*h*d]; g1, b1 [1, H]; cos, sin [1, S, d] (fp32 for the
    fp32 RoPE); bmin, bmax [h, S, 1] int32 (used when ``packed``); w_o [h*d, H]; b_o [1, H].

    nkilib ``qkv`` does LN + projection + bias only; RoPE runs here in fp32 while q and k are split out
    (nkilib's fused RoPE rotates in bf16, which put the 27-block p90 error over bf16 transformers')."""
    _, S, _ = x.shape
    with lib(f"{name}_qkv"):
        qkv_o = qkv(x, w_qkv, output_layout=QKVOutputLayout.BSD, bias=b_qkv, fused_norm_type=NormType.LAYER_NORM,
                    gamma_norm_weights=g1, layer_norm_bias=b1, norm_eps=EPS)
    qkv2 = qkv_o.reshape((S, 3 * heads * d))
    cos2, sin2 = cos.reshape((S, d)), sin.reshape((S, d))
    sc = d ** -0.5
    q, k, v = (nl.ndarray((heads, S, d), dtype=x.dtype, buffer=nl.hbm, name=f"{name}_{nm}") for nm in "qkv")
    for hh in range(heads):
        nisa.dma_copy(dst=v[hh, 0:S, 0:d], src=qkv2[0:S, (2 * heads + hh) * d:(2 * heads + hh + 1) * d])
    for t_, r0 in enumerate(range(0, S, P)):
        tl = min(P, S - r0)
        cs = nl.ndarray((tl, d), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_cs{t_}")
        sn = nl.ndarray((tl, d), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_sn{t_}")
        if cos.dtype == nl.float32:
            nisa.dma_copy(dst=cs, src=cos2[r0:r0 + tl, 0:d])
            nisa.dma_copy(dst=sn, src=sin2[r0:r0 + tl, 0:d])
        else:
            cb = nl.ndarray((tl, d), dtype=cos.dtype, buffer=nl.sbuf, name=f"{name}_cb{t_}")
            sb = nl.ndarray((tl, d), dtype=cos.dtype, buffer=nl.sbuf, name=f"{name}_sb{t_}")
            nisa.dma_copy(dst=cb, src=cos2[r0:r0 + tl, 0:d])
            nisa.dma_copy(dst=sb, src=sin2[r0:r0 + tl, 0:d])
            nisa.tensor_copy(dst=cs, src=cb)
            nisa.tensor_copy(dst=sn, src=sb)
        for hh in range(heads):
            # the bounds path needs attention scale 1.0, so q carries the 72^-0.5 there
            _rope_rows(qkv2, hh * d, r0, tl, d, cs, sn, sc if packed else 1.0, q[hh, r0:r0 + tl, 0:d], x.dtype,
                       f"{name}_q{hh}_{t_}")
            _rope_rows(qkv2, (heads + hh) * d, r0, tl, d, cs, sn, 1.0, k[hh, r0:r0 + tl, 0:d], x.dtype,
                       f"{name}_k{hh}_{t_}")
    with lib(f"{name}_fa"):
        o = attention_cte(q, k, v, scale=1.0 if packed else sc, causal_mask=False, tp_q=True, tp_k=True,
                          bound_min=bmin if packed else None, bound_max=bmax if packed else None)
    with lib(f"{name}_o"):
        return output_projection_cte(o.reshape((1, heads, S, d)), w_o, b_o, output_dtype=out_dtype,
                                     attention_layout=OProjAttentionLayout.BNSd)


def mlp_partial(x, g2, b2, w1, b1, w2, b2_fc, name="mlp", out_dtype=None):
    """One rank's MLP-branch partial [1, S, H]: LN2 + fc1 + bias + tanh GELU + fc2 + bias (rank-0 bias)."""
    with lib(name):
        return mlp(x, w1, w1, w2, normalization_weights_tensor=g2, normalization_bias_tensor=b2, up_proj_bias_tensor=b1,
                   down_proj_bias_tensor=b2_fc, activation_fn=ActFnType.GELU_Tanh_Approx,
                   normalization_type=NormType.LAYER_NORM, skip_gate_proj=True, force_cte_mode=True, eps=EPS,
                   output_dtype=out_dtype)[0]


def merger_partial(x, g, b, w1, b1, w2, b2, merge: int = 2, name="merger", out_dtype=None):
    """One rank's merger partial [1, n/m^2, out]: LN(1152) per patch, 2x2 view, fc1 + bias, erf GELU, fc2 + bias.

    x [n, H] bf16 (the residual after the last block); g, b [1, H]; w1 [m^2*H, F]; b1 [1, F]; w2 [F, out];
    b2 [1, out] (rank-0 bias)."""
    n, H = x.shape
    m2 = merge * merge
    rows, K = n // m2, m2 * H
    hn = nl.ndarray((n, H), dtype=x.dtype, buffer=nl.hbm, name=f"{name}_ln")
    layernorm_rows(x, g, b, hn, n, H, f"{name}_ln")
    F = w1.shape[1]
    # fc1 on nkilib qkv as a plain x @ W + b (NO_NORM, BSD); output_projection_cte allows at most 17 heads
    # of D <= 128, so it cannot take K = 4608.
    with lib(f"{name}_fc1"):
        u = qkv(hn.reshape((1, rows, K)), w1, output_layout=QKVOutputLayout.BSD, bias=b1)
    a = nl.ndarray((rows, F), dtype=x.dtype, buffer=nl.hbm, name=f"{name}_gelu")
    gelu_rows(u.reshape((rows, F)), a, rows, F, f"{name}_gelu")
    d2 = _head_split(F)
    with lib(f"{name}_fc2"):
        return output_projection_cte(a.reshape((1, rows, F // d2, d2)), w2, b2, output_dtype=out_dtype,
                                     attention_layout=OProjAttentionLayout.BSNd)


def pos_embed_rows(x, table, idx, wts, out, n, D, name):
    """out[r] = x[r] + sum_j wts[r, j] * table[idx[r, j]] (bilinear, 4 taps), rows tiled by 128.

    x, out [n, D] HBM; table [P_pos, D]; idx [n, 4] int32; wts [n, 4] fp32. Each tap's rows come in by one
    indirect DMA (``vector_offset``, as nkilib ``experimental/misc/gather``)."""
    taps = idx.shape[1]
    for t, r0 in enumerate(range(0, n, P)):
        tt = min(P, n - r0)
        acc = nl.ndarray((tt, D), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_a{t}")
        nisa.dma_copy(dst=acc, src=x[r0:r0 + tt, 0:D])
        for j in range(taps):
            it = nl.ndarray((tt, 1), dtype=idx.dtype, buffer=nl.sbuf, name=f"{name}_i{t}_{j}")
            nisa.dma_copy(dst=it, src=idx.ap(pattern=[[taps, tt], [1, 1]], offset=r0 * taps + j))
            wt = nl.ndarray((tt, 1), dtype=nl.float32, buffer=nl.sbuf, name=f"{name}_w{t}_{j}")
            nisa.dma_copy(dst=wt, src=wts.ap(pattern=[[taps, tt], [1, 1]], offset=r0 * taps + j))
            rows = nl.ndarray((tt, D), dtype=table.dtype, buffer=nl.sbuf, name=f"{name}_r{t}_{j}")
            nisa.dma_copy(dst=rows, src=table.ap(pattern=[[D, tt], [1, D]], offset=0, vector_offset=it,
                                                 indirect_dim=0), oob_mode=oob_mode.error)
            # acc += rows * w (per-row scalar)
            nisa.scalar_tensor_tensor(dst=acc, data=rows, op0=nl.multiply, operand0=wt, op1=nl.add, operand1=acc)
        ot = nl.ndarray((tt, D), dtype=out.dtype, buffer=nl.sbuf, name=f"{name}_o{t}")
        nisa.tensor_copy(dst=ot, src=acc)
        nisa.dma_copy(dst=out[r0:r0 + tt, 0:D], src=ot)


def embed(pixels, w_patch, b_patch, table, idx, wts, out=None, name="embed"):
    """Patch embed + position embedding [n, D]: nkilib ``qkv`` (no norm, BSD) as ``pixels @ W + b``, then
    ``pos_embed_rows``. pixels [n, C*T*p*p] bf16 (merge-block order); w_patch [C*T*p*p, D]; b_patch [1, D].
    ``out``: [n, D] HBM to write (default: new private HBM)."""
    n, K = pixels.shape
    D = w_patch.shape[1]
    with lib(f"{name}_pe"):
        x = qkv(pixels.reshape((1, n, K)), w_patch, output_layout=QKVOutputLayout.BSD, bias=b_patch)
    if out is None:
        out = nl.ndarray((n, D), dtype=pixels.dtype, buffer=nl.hbm, name=f"{name}_out")
    pos_embed_rows(x.reshape((n, D)), table, idx, wts, out, n, D, f"{name}_pos")
    return out


def _head_split(F: int) -> int:
    """Largest divisor of F that is <= 128 (output_projection folds K into N heads of D <= 128)."""
    for dd in range(min(P, F), 0, -1):
        if F % dd == 0:
            return dd
    return 1


@nki.jit
def k_embed(pixels, w_patch, b_patch, table, idx, wts):
    n, D = pixels.shape[0], w_patch.shape[1]
    out = nl.ndarray((n, D), dtype=pixels.dtype, buffer=nl.shared_hbm, name="embed_ret")  # hbm-lint: allowed (NEFF entry argument)
    return embed(pixels, w_patch, b_patch, table, idx, wts, out=out)


@nki.jit
def k_attn(x, w_qkv, b_qkv, g1, b1, cos, sin, bmin, bmax, w_o, b_o, heads: int, d: int, packed: bool):
    return attn_partial(x, w_qkv, b_qkv, g1, b1, cos, sin, bmin, bmax, w_o, b_o, heads, d, packed)


@nki.jit
def k_merger(x, g, b, w1, b1, w2, b2):
    return merger_partial(x, g, b, w1, b1, w2, b2)
