"""Reference kernels for a ViT image encoder (the Qwen-VL family: 2D RoPE, learned position grid, 2x2 merger).

NumPy, fp32 math: the semantic definitions the NKI kernels are tested against, and the kernels the CPU
executor runs. Shapes are one rank's share. Patches arrive in spatial-merge-block order (the processor
emits them that way), so the merger's 2x2 grouping is a row reshape.

* ``layernorm``      (x, w, b) -> LayerNorm over the last dim.
* ``linear_bias``    (x, W, b) -> act(x @ W + b), ``act`` in {None, "gelu_pytorch_tanh", "gelu"} (fused epilogue).
                     Column-parallel under TP: W and b are the rank's columns.
* ``bias_residual``  (y, b[, res]) -> y + b (+ res). Follows a row-parallel ``linear`` (and its all-reduce),
                     so the bias is added once, after the sum.
* ``pos_embed_add``  (x, table, idx, w) -> x + sum_k w[:, k] * table[idx[:, k]]. Bilinear interpolation of a
                     learned square grid as 4 host-computed taps per patch.
* ``vit_attention``  (qkv, cos, sin) -> non-causal attention within each image (``seq_lens``), 2D RoPE fused.
                     ``qkv`` [n, 3*h*d] holds the rank's q heads, then k, then v; rotate_half over d in fp32.
* ``merge_rows``     (x [n, D]) -> [n/m, m*D] (m = merge**2). A view; costs nothing.
"""
from __future__ import annotations

import math

import numpy as np

from .. import roofline as rl
from . import reference as _ref  # noqa: F401  (linear, all_reduce, all_gather)
from .registry import register

F32 = np.float32
_ERF = np.frompyfunc(math.erf, 1, 1)


def gelu_tanh(x):
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)))


def gelu_erf(x):
    return 0.5 * x * (1.0 + _ERF(x / math.sqrt(2.0)).astype(F32))


# Keys are transformers ``hidden_act`` names.
ACTS = {None: lambda x: x, "gelu_pytorch_tanh": gelu_tanh, "gelu": gelu_erf}


def _small(name, spec):
    return rl.Transfer(name, rl.DTYPE_BYTES[spec[1]] * int(np.prod(spec[0])), mandatory=True)


def _same_as_first(a, x, *rest):
    return [(x[0], x[1])]


# ------------------------------------------------------------------ layernorm
def _layernorm_ref(a, ins, outs):
    x, w, b = (t.astype(F32) for t in ins)
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return [(x - mu) / np.sqrt(var + a.get("eps", 1e-6)) * w + b]


def _layernorm_cost(a, ins, outs):
    shape, dt = ins[0]
    op = rl.elementwise(int(np.prod(shape)), 1, 1, dt, name="layernorm")
    op.transfers += [_small("w", ins[1]), _small("b", ins[2])]
    return op


register("layernorm", infer=_same_as_first, ref=_layernorm_ref, cost=_layernorm_cost, doc="LayerNorm with bias")


# ------------------------------------------------------------------ linear + bias (+ activation)
def _linear_bias_infer(a, x, w, b):
    (*lead, D), dt = x
    D2, F = w[0]
    if D != D2 or b[0] != (F,):
        raise ValueError(f"linear_bias: x {x[0]}, W {w[0]}, b {b[0]}")
    if a.get("act") not in ACTS:
        raise ValueError(f"linear_bias: unknown act {a.get('act')!r}")
    return [((*lead, F), dt)]


def _linear_bias_ref(a, ins, outs):
    x, w, b = (t.astype(F32) for t in ins)
    return [ACTS[a.get("act")](x @ w + b).astype(F32)]


def _linear_bias_cost(a, ins, outs):
    (*lead, D), dt = ins[0]
    F = ins[1][0][1]
    op = rl.linear(int(np.prod(lead)) if lead else 1, D, F, dt, weight_dtype=ins[1][1], name=a.get("label", "linear"))
    op.transfers.append(_small("b", ins[2]))
    return op


register("linear_bias", infer=_linear_bias_infer, ref=_linear_bias_ref, cost=_linear_bias_cost,
         doc="x @ W + b with an optional fused GELU epilogue")


# ------------------------------------------------------------------ bias (+ residual) after a row-parallel linear
def _bias_res_infer(a, y, b, *res):
    if b[0] != (y[0][-1],) or (res and res[0][0] != y[0]):
        raise ValueError(f"bias_residual: y {y[0]}, b {b[0]}, res {[r[0] for r in res]}")
    return [(y[0], y[1])]


def _bias_res_ref(a, ins, outs):
    out = ins[0].astype(F32) + ins[1].astype(F32)
    if len(ins) > 2:
        out = out + ins[2].astype(F32)
    return [out]


def _bias_res_cost(a, ins, outs):
    shape, dt = ins[0]
    op = rl.elementwise(int(np.prod(shape)), 1 + (len(ins) > 2), 1, dt, name="bias_residual")
    op.transfers.append(_small("b", ins[1]))
    return op


register("bias_residual", infer=_bias_res_infer, ref=_bias_res_ref, cost=_bias_res_cost,
         doc="y + b (+ residual), after the all-reduce of a row-parallel linear")


# ------------------------------------------------------------------ learned position grid, bilinear taps
def _pos_infer(a, x, table, idx, w):
    if idx[0] != w[0] or idx[0][0] != x[0][0] or table[0][1] != x[0][1]:
        raise ValueError(f"pos_embed_add: x {x[0]}, table {table[0]}, idx {idx[0]}, w {w[0]}")
    return [(x[0], x[1])]


def _pos_ref(a, ins, outs):
    x, table, idx, w = ins
    rows = table.astype(F32)[idx.astype(np.int64)]            # [n, taps, D]
    return [x.astype(F32) + (rows * w.astype(F32)[:, :, None]).sum(1)]


def _pos_cost(a, ins, outs):
    (n, D), dt = ins[0]
    (P, _), tdt = ins[1]
    taps = ins[2][0][1]
    p = rl.DTYPE_BYTES[tdt]
    # Mandatory: each table row the taps touch, at most the whole table once.
    op = rl.elementwise(n * D, 1, 1, dt, name="pos_embed_add")
    op.transfers += [rl.Transfer("table rows", p * D, min(n * taps, P), mandatory=True),
                     rl.Transfer("idx+w", (rl.DTYPE_BYTES[ins[2][1]] + rl.DTYPE_BYTES[ins[3][1]]) * n * taps)]
    return op


register("pos_embed_add", infer=_pos_infer, ref=_pos_ref, cost=_pos_cost,
         doc="add the bilinear-interpolated learned position embedding (host taps and weights)")


# ------------------------------------------------------------------ attention within each image, 2D RoPE fused
def _rotate_half(x):
    h = x.shape[-1] // 2
    return np.concatenate([-x[..., h:], x[..., :h]], axis=-1)


def _seq_lens(a, n):
    lens = tuple(int(s) for s in a["seq_lens"])
    if sum(lens) != n:
        raise ValueError(f"vit_attention: seq_lens {lens} sum to {sum(lens)}, not {n} rows")
    return lens


def _attn_infer(a, qkv, cos, sin):
    (n, w3), dt = qkv
    h, d = a["heads"], a["head_dim"]
    if w3 != 3 * h * d or cos[0] != (n, d) or sin[0] != (n, d):
        raise ValueError(f"vit_attention: qkv {qkv[0]}, cos {cos[0]}, heads {h} x {d}")
    _seq_lens(a, n)
    return [((n, h * d), dt)]


def _attn_ref(a, ins, outs):
    qkv, cos, sin = (t.astype(F32) for t in ins)
    n = qkv.shape[0]
    h, d = a["heads"], a["head_dim"]
    q, k, v = qkv.reshape(n, 3, h, d).transpose(1, 0, 2, 3)
    c, s = cos[:, None, :], sin[:, None, :]
    q = q * c + _rotate_half(q) * s
    k = k * c + _rotate_half(k) * s
    out = np.zeros((n, h, d), F32)
    start = 0
    for L in _seq_lens(a, n):
        sl = slice(start, start + L)
        sc = np.einsum("qhd,khd->hqk", q[sl], k[sl]) / math.sqrt(d)
        sc = np.exp(sc - sc.max(-1, keepdims=True))
        out[sl] = np.einsum("hqk,khd->qhd", sc / sc.sum(-1, keepdims=True), v[sl])
        start += L
    return [out.reshape(n, h * d)]


def _attn_cost(a, ins, outs):
    (n, _), dt = ins[0]
    h, d = a["heads"], a["head_dim"]
    p, pc = rl.DTYPE_BYTES[dt], rl.DTYPE_BYTES[ins[1][1]]
    pairs = sum(L * L for L in _seq_lens(a, n))  # non-causal, block-diagonal over images
    return rl.OpCost("vit_attention", 4.0 * h * d * pairs,
                     [rl.Transfer("qkv", p * n * 3 * h * d), rl.Transfer("cos,sin", pc * n * d, 2),
                      rl.Transfer("o", p * n * h * d, direction="store")], dt)


register("vit_attention", infer=_attn_infer, ref=_attn_ref, cost=_attn_cost,
         doc="bidirectional attention within each image of a packed patch sequence, 2D RoPE fused")


# ------------------------------------------------------------------ 2x2 merge (a view)
def _merge_infer(a, x):
    (n, D), dt = x
    m = a["merge"] ** 2
    if n % m:
        raise ValueError(f"merge_rows: {n} rows not a multiple of {m}")
    return [((n // m, m * D), dt)]


def _merge_ref(a, ins, outs):
    x = ins[0]
    m = a["merge"] ** 2
    return [x.reshape(x.shape[0] // m, m * x.shape[1]).astype(F32)]


register("merge_rows", infer=_merge_infer, ref=_merge_ref,
         cost=lambda a, ins, outs: rl.OpCost("merge_rows", 0.0, []),
         doc="group each spatial-merge block of rows into one row (a view)")
