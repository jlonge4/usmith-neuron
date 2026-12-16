"""NumPy fp32 math of DeepSeek-V4.1 (the model repo's inference/model.py, revision 314113f8).

Shared by the registered reference kernels (``ref_kernels.py``) and the tests. Every function here
cites the reference function it reproduces. Quantize-dequantize steps (fp8 window KV, fp4 compressed
KV and indexer q/k, fp8 attention output) are part of the forward and are reproduced exactly.
"""
from __future__ import annotations

import functools
import math

import numpy as np

F32 = np.float32
FP8_MAX = 448.0  # e4m3fn
FP4_MAX = 6.0
_FP4_GRID = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], F32)


# ------------------------------------------------------------------ rounding
def round_fp8(x: np.ndarray) -> np.ndarray:
    """Round to float8_e4m3fn (round to nearest even), as a float32 array."""
    import ml_dtypes
    return np.asarray(x, F32).astype(ml_dtypes.float8_e4m3fn).astype(F32)


def round_fp4(x: np.ndarray) -> np.ndarray:
    """Round to float4_e2m1 on its grid {0, .5, 1, 1.5, 2, 3, 4, 6}, ties to even mantissa."""
    x = np.asarray(x, F32)
    a = np.minimum(np.abs(x), FP4_MAX)
    # index of the grid value just below a, and the gap to the next one
    lo = np.searchsorted(_FP4_GRID, a, side="right") - 1
    lo = np.clip(lo, 0, len(_FP4_GRID) - 2)
    g0, g1 = _FP4_GRID[lo], _FP4_GRID[lo + 1]
    d0, d1 = a - g0, g1 - a
    # even mantissa: grid index even (0, 1.0, 2.0, 4.0 have mantissa bit 0; 0.5, 1.5, 3, 6 odd)
    up = (d1 < d0) | ((d1 == d0) & (lo % 2 == 1))
    r = np.where(up, g1, g0)
    r = np.where(a >= FP4_MAX, FP4_MAX, r)
    return np.copysign(r, x).astype(F32)


def _pow2_ceil(v: np.ndarray) -> np.ndarray:
    """2 ** ceil(log2 v) for v > 0 (kernel.py fast_round_scale)."""
    m, e = np.frexp(v.astype(F32))
    e = np.where(m > 0.5, e, e - 1)
    return np.ldexp(np.ones_like(v, F32), e).astype(F32)


def fp8_qdq(x: np.ndarray, block: int = 32) -> np.ndarray:
    """act_quant(x, block, "ue8m0", e8m0, inplace=True): per-block power-of-2 scale, e4m3fn values."""
    x = np.asarray(x, F32)
    shp = x.shape
    b = x.reshape(*shp[:-1], shp[-1] // block, block)
    amax = np.maximum(np.abs(b).max(-1, keepdims=True), 1e-4)
    s = _pow2_ceil(amax / FP8_MAX)
    y = round_fp8(np.clip(b / s, -FP8_MAX, FP8_MAX)) * s
    return y.reshape(shp).astype(F32)


def fp4_qdq(x: np.ndarray, block: int, scale: str) -> np.ndarray:
    """fp4_act_quant(x, block, inplace=True, scale_dtype): ``scale`` "e8m0" (indexer) or "e4m3" (compressed KV)."""
    x = np.asarray(x, F32)
    shp = x.shape
    b = x.reshape(*shp[:-1], shp[-1] // block, block)
    amax = np.abs(b).max(-1, keepdims=True)
    if scale == "e4m3":
        amax = np.maximum(amax, FP4_MAX * 2.0 ** -9)
        s = round_fp8(amax / FP4_MAX)
    else:
        amax = np.maximum(amax, FP4_MAX * 2.0 ** -126)
        s = _pow2_ceil(amax / FP4_MAX)
    y = round_fp4(np.clip(b / s, -FP4_MAX, FP4_MAX)) * s
    return y.reshape(shp).astype(F32)


# ------------------------------------------------------------------ norms, rope
def rms(x, w, eps):
    x = np.asarray(x, F32)
    y = x / np.sqrt(np.mean(x * x, -1, keepdims=True) + eps)
    return y * np.asarray(w, F32) if w is not None else y


@functools.lru_cache(maxsize=64)
def rope_freqs(dim: int, base: float, original_seq_len: int, factor: float, beta_fast: int,
               beta_slow: int) -> np.ndarray:
    """Per-pair angular frequencies (precompute_freqs_cis without the outer product), fp32 as the reference."""
    freqs = (1.0 / (F32(base) ** (np.arange(0, dim, 2, dtype=F32) / F32(dim)))).astype(F32)
    if original_seq_len > 0:
        def corrected_dim(rot):
            return dim * math.log(original_seq_len / (rot * 2 * math.pi)) / (2 * math.log(base))
        low = max(math.floor(corrected_dim(beta_fast)), 0)
        high = min(math.ceil(corrected_dim(beta_slow)), dim - 1)
        ramp = np.clip((np.arange(dim // 2, dtype=F32) - F32(low)) / F32(max(high - low, 1e-3)), 0, 1).astype(F32)
        smooth = (1 - ramp).astype(F32)
        freqs = (freqs / F32(factor) * (1 - smooth) + freqs * smooth).astype(F32)
    freqs.setflags(write=False)
    return freqs


def rope_cos_sin(freqs: np.ndarray, positions: np.ndarray):
    """cos/sin [n, dim/2]; the reference forms the angle as fp32 outer(position, freq)."""
    ang = np.asarray(positions, F32)[:, None] * freqs[None, :]
    return np.cos(ang).astype(F32), np.sin(ang).astype(F32)


def rope_pairs(x: np.ndarray, cos: np.ndarray, sin: np.ndarray, inverse: bool = False) -> np.ndarray:
    """apply_rotary_emb on the last dim of x [n, ..., rd]: adjacent (even, odd) pairs as complex numbers.
    cos/sin are [n, rd/2] and broadcast over the middle dims."""
    x = np.asarray(x, F32)
    re, im = x[..., 0::2], x[..., 1::2]
    shape = (cos.shape[0],) + (1,) * (x.ndim - 2) + (cos.shape[1],)
    c, s = cos.reshape(shape), sin.reshape(shape)
    if inverse:
        s = -s
    out = np.empty_like(x)
    out[..., 0::2] = re * c - im * s
    out[..., 1::2] = re * s + im * c
    return out


def layer_rope(cfg, i: int) -> np.ndarray:
    """The rotary frequencies of layer i's attention (and its indexer): compressed layers use
    compress_rope_theta with YaRN, window-only layers rope_theta without it."""
    if cfg.ratio(i):
        return rope_freqs(cfg.rope_dim, cfg.compress_rope_theta, cfg.original_seq_len, cfg.rope_factor,
                          cfg.beta_fast, cfg.beta_slow)
    return rope_freqs(cfg.rope_dim, cfg.rope_theta, 0, cfg.rope_factor, cfg.beta_fast, cfg.beta_slow)


# ------------------------------------------------------------------ hyper-connections
def hc_split_sinkhorn(mixes, scale, base, hc, iters, eps):
    """kernel.py hc_split_sinkhorn_kernel. mixes [n, (2+hc)*hc] -> pre [n,hc], post [n,hc], comb [n,hc,hc]."""
    m = np.asarray(mixes, F32)
    pre = 1.0 / (1.0 + np.exp(-(m[:, :hc] * scale[0] + base[:hc]))) + eps
    post = 2.0 / (1.0 + np.exp(-(m[:, hc:2 * hc] * scale[1] + base[hc:2 * hc])))
    comb = (m[:, 2 * hc:] * scale[2] + base[2 * hc:]).reshape(-1, hc, hc)
    comb = np.exp(comb - comb.max(-1, keepdims=True))
    comb = comb / comb.sum(-1, keepdims=True) + eps
    comb = comb / (comb.sum(-2, keepdims=True) + eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(-1, keepdims=True) + eps)
        comb = comb / (comb.sum(-2, keepdims=True) + eps)
    return pre.astype(F32), post.astype(F32), comb.astype(F32)


def hc_mixes(x, fn, scale, base, hc, iters, hc_eps, norm_eps):
    """Block.hc_mixes. x [n, hc, D]; fn [(2+hc)*hc, hc*D]."""
    xf = np.asarray(x, F32).reshape(x.shape[0], -1)
    r = 1.0 / np.sqrt(np.mean(xf * xf, -1, keepdims=True) + norm_eps)
    mixes = (xf @ np.asarray(fn, F32).T) * r
    return hc_split_sinkhorn(mixes, np.asarray(scale, F32), np.asarray(base, F32), hc, iters, hc_eps)


def hc_pre(x, pre):
    return np.sum(np.asarray(pre, F32)[..., None] * np.asarray(x, F32), axis=1)


def hc_post(y, residual, post, comb):
    """y_k = post_k * y + sum_j comb[j, k] * residual_j."""
    return (np.asarray(post, F32)[..., None] * np.asarray(y, F32)[:, None, :]
            + np.einsum("njk,njd->nkd", np.asarray(comb, F32), np.asarray(residual, F32)))


# ------------------------------------------------------------------ attention pieces
def sparse_attn_rows(q, keys, valid, sink, scale):
    """kernel.py sparse_attn for one query row: q [h, d], keys [m, d] (K = V), valid [m] bool, sink [h]."""
    q = np.asarray(q, F32)
    h = q.shape[0]
    if not valid.any():
        return np.zeros_like(q)
    k = np.asarray(keys, F32)[valid]
    s = (q @ k.T) * scale  # [h, m]
    mx = s.max(-1, keepdims=True)
    e = np.exp(s - mx)
    den = e.sum(-1) + np.exp(np.asarray(sink, F32).reshape(h) - mx[:, 0])
    return (e @ k) / den[:, None]


def select_candidate_blocks(logits, compress_len, topk_blocks, block_size):
    """model.py select_candidate_blocks for one row: logits [W] with unreachable positions at -inf."""
    w = logits.shape[-1]
    pad = -w % block_size
    sc = np.concatenate([logits, np.full(pad, -np.inf, F32)]).reshape(-1, block_size).max(-1)
    nb = sc.shape[0]
    last = (compress_len - 1) // block_size
    if 0 <= last < nb:
        sc[last] = np.inf
    k = min(topk_blocks, nb)
    order = np.argsort(-sc, kind="stable")[:k]
    keep = np.zeros(nb, bool)
    keep[order] = sc[order] > -np.inf
    return np.repeat(keep, block_size)[:w]


def topk_positions(score, valid, k):
    """Indices of the top-k scores among ``valid`` positions, ascending; -1 pads (Indexer.forward)."""
    cand = np.nonzero(valid & np.isfinite(score))[0]
    out = np.full(k, -1, np.int32)
    if cand.size == 0:
        return out
    sel = cand[np.argsort(-score[cand], kind="stable")[:k]]
    sel = np.sort(sel)
    out[:sel.size] = sel
    return out


# ------------------------------------------------------------------ MoE, engram
def sqrtsoftplus(x):
    x = np.asarray(x, F32)
    return np.sqrt(np.logaddexp(0.0, x)).astype(F32)


def swiglu_clamped(gate, up, limit):
    gate = np.asarray(gate, F32)
    up = np.asarray(up, F32)
    if limit > 0:
        up = np.clip(up, -limit, limit)
        gate = np.minimum(gate, limit)
    return gate / (1.0 + np.exp(-gate)) * up


def engram_gate(h, kv, qk_weight, eps):
    """Engram.forward after wkv: h [n, hc, D], kv [n, (hc+1)*D], qk_weight [hc, D] (q_weight * k_weight)."""
    n, hc, D = h.shape
    key = np.asarray(kv[:, :hc * D], F32).reshape(n, hc, D)
    value = np.asarray(kv[:, hc * D:], F32)
    h = np.asarray(h, F32)
    rstd = 1.0 / np.sqrt(np.mean(h * h, -1) + eps) / np.sqrt(np.mean(key * key, -1) + eps)
    dot = (h * qk_weight[None] * key).sum(-1) * rstd * D ** -0.5
    g = np.sign(dot) * np.sqrt(np.maximum(np.abs(dot), 1e-6))
    g = np.where(dot == 0, np.sqrt(1e-6), g)  # torch.copysign(+x, 0.0) keeps the + sign
    gate = 1.0 / (1.0 + np.exp(-g))
    return h + gate[..., None] * value[:, None, :]
