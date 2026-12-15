"""Vision-encoder patch + position embedding, attention block and patch merger (``kernels/vit.py``) in ``nki.simulate`` at TP8 per-rank
shapes, all 8 ranks summed as the step's all-reduce does, vs the TP1 reference kernels
(``usmith.kernels.vision``) on the same bf16 weights.

Attention: one 784-patch image, and two images packed with per-image bounds (padded to a multiple of 128).
The residual is added after the all-reduce, outside the kernel, as the step does.
"""
import numpy as np
import pytest

nki = pytest.importorskip("nki", reason="needs NKI (the Neuron SDK, or the NKI CPU simulator)")
pytest.importorskip("nkilib.core.attention.attention_cte", reason="needs nkilib")

import ml_dtypes

from engines.qwen4_35b_a3b.kernels.vit import (
    fold_q_scale,
    k_attn,
    k_embed,
    k_merger,
    pad_len,
)
from usmith.kernels import registry
from usmith.kernels import vision as _vk  # noqa: F401
from usmith.models.vision import VisionConfig, pos_taps, rope_cos_sin, shard_weights

TP = 8
CFG = VisionConfig(depth=1, hidden=1152, heads=16, intermediate=4304, patch_size=16, temporal_patch_size=2,
                   in_channels=3, spatial_merge_size=2, out_hidden=2048, num_position_embeddings=2304,
                   hidden_act="gelu_pytorch_tanh", rope_theta=10000.0)
BF = ml_dtypes.bfloat16


def bf(x):
    return np.asarray(x, np.float32).astype(BF)


def f32(x):
    return np.asarray(x).astype(np.float32)


def _ref(kernel, attrs, *ins):
    return registry.get(kernel).ref(attrs, [f32(t) for t in ins], [])[0]


def _rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _weights(rng):
    D, M = CFG.hidden, CFG.merge_dim

    def lin(i, o):
        return bf(rng.normal(size=(i, o)) / np.sqrt(i)), bf(0.1 * rng.normal(size=o))

    w = {}
    w["v0.norm1_w"], w["v0.norm1_b"] = bf(1 + 0.1 * rng.normal(size=D)), bf(0.1 * rng.normal(size=D))
    w["v0.qkv_w"], w["v0.qkv_b"] = lin(D, 3 * D)
    w["v0.proj_w"], w["v0.proj_b"] = lin(D, D)
    w["v0.fc1_w"], w["v0.fc1_b"] = lin(D, CFG.intermediate)
    w["v0.fc2_w"], w["v0.fc2_b"] = lin(CFG.intermediate, D)
    w["merger.norm_w"], w["merger.norm_b"] = bf(1 + 0.1 * rng.normal(size=D)), bf(0.1 * rng.normal(size=D))
    w["merger.fc1_w"], w["merger.fc1_b"] = lin(M, M)
    w["merger.fc2_w"], w["merger.fc2_b"] = lin(M, CFG.out_hidden)
    return w


def _grid(lens):
    """cos/sin [n, d] for images of square grids (each len a square of an even side)."""
    cs = [rope_cos_sin(CFG, round(L ** 0.5), round(L ** 0.5)) for L in lens]
    return np.concatenate([c for c, _ in cs]), np.concatenate([s for _, s in cs])


@pytest.mark.parametrize("lens", [[784], [256, 784]])
def test_vit_attention_ranks_sum_to_tp1(lens):
    rng = np.random.default_rng(len(lens))
    w = _weights(rng)
    n, D, d = sum(lens), CFG.hidden, CFG.head_dim
    x = bf(rng.normal(size=(n, D)))
    cos, sin = _grid(lens)
    h = _ref("layernorm", {"eps": 1e-6}, x, w["v0.norm1_w"], w["v0.norm1_b"])
    qkv = _ref("linear_bias", {"act": None}, h, w["v0.qkv_w"], w["v0.qkv_b"])
    a = _ref("vit_attention", {"heads": CFG.heads, "head_dim": d, "seq_lens": lens}, qkv, cos, sin)
    want = _ref("bias_residual", {}, _ref("linear", {}, a, w["v0.proj_w"]), w["v0.proj_b"], x)

    packed = len(lens) > 1
    S = pad_len(n) if packed else n
    hr = CFG.shard(TP)["h"]
    xp = bf(np.zeros((S, D)))
    xp[:n] = x
    cp, sp = np.ones((S, d), np.float32), np.zeros((S, d), np.float32)
    cp[:n], sp[:n] = cos, sin
    starts = np.cumsum([0] + lens[:-1])
    lo = np.zeros(S, np.int32)
    hi = np.zeros(S, np.int32)
    lo[:n] = np.concatenate([np.full(L, s0) for L, s0 in zip(lens, starts)])
    hi[:n] = lo[:n] + np.concatenate([np.full(L, L) for L in lens])
    bmin = np.ascontiguousarray(np.broadcast_to(lo[None, :, None], (hr, S, 1)))
    bmax = np.ascontiguousarray(np.broadcast_to(hi[None, :, None], (hr, S, 1)))

    total = np.zeros((S, D), np.float32)
    for r in range(TP):
        s = shard_weights(CFG, w, TP, r)
        wq, bq = fold_q_scale(s["v0.qkv_w"], s["v0.qkv_b"], hr, d)
        bo = w["v0.proj_b"] if r == 0 else np.zeros(D)
        out = nki.simulate(k_attn)(
            xp[None], bf(wq), bf(bq)[None], w["v0.norm1_w"][None], w["v0.norm1_b"][None],
            bf(cp)[None], bf(sp)[None], bmin, bmax, np.ascontiguousarray(s["v0.proj_w"]), bf(bo)[None],
            heads=hr, d=d, packed=packed)
        total += f32(out)[0]
    got = total[:n] + f32(x)
    assert not np.isnan(total).any()
    assert _rel(got - f32(x), want - f32(x)) <= 2e-2
    assert _rel(got, want) <= 2e-2


def test_vit_merger_ranks_sum_to_tp1():
    rng = np.random.default_rng(7)
    w = _weights(rng)
    n, D = 784, CFG.hidden
    x = bf(rng.normal(size=(n, D)))
    h = _ref("merge_rows", {"merge": 2}, _ref("layernorm", {"eps": 1e-6}, x, w["merger.norm_w"], w["merger.norm_b"]))
    u = _ref("linear_bias", {"act": "gelu"}, h, w["merger.fc1_w"], w["merger.fc1_b"])
    want = _ref("bias_residual", {}, _ref("linear", {}, u, w["merger.fc2_w"]), w["merger.fc2_b"])

    total = np.zeros_like(want)
    for r in range(TP):
        s = shard_weights(CFG, w, TP, r)
        b2 = w["merger.fc2_b"] if r == 0 else np.zeros(CFG.out_hidden)
        out = nki.simulate(k_merger)(
            x, w["merger.norm_w"][None], w["merger.norm_b"][None], np.ascontiguousarray(s["merger.fc1_w"]),
            np.ascontiguousarray(s["merger.fc1_b"])[None], np.ascontiguousarray(s["merger.fc2_w"]), bf(b2)[None])
        total += f32(out).reshape(want.shape)
    assert _rel(total, want) <= 2e-2


@pytest.mark.parametrize("grids", [[(28, 28)], [(28, 28), (16, 20)]])
def test_vit_embed_matches_reference(grids):
    """Patch embed GEMM + bias, then the 4-tap bilinear position rows by indirect DMA (replicated, no TP)."""
    rng = np.random.default_rng(len(grids))
    taps = [pos_taps(CFG, gh, gw) for gh, gw in grids]
    idx = np.concatenate([i for i, _ in taps]).astype(np.int32)
    tw = np.concatenate([w for _, w in taps]).astype(np.float32)
    n, K, D = idx.shape[0], CFG.patch_dim, CFG.hidden
    pix = bf(rng.normal(size=(n, K)))
    wp, bp = bf(rng.normal(size=(K, D)) / np.sqrt(K)), bf(0.1 * rng.normal(size=D))
    table = bf(0.5 * rng.normal(size=(CFG.num_position_embeddings, D)))
    want = _ref("pos_embed_add", {}, _ref("linear_bias", {"act": None}, pix, wp, bp), table, idx, tw)
    got = f32(nki.simulate(k_embed)(pix, wp, bp[None], table, idx, tw))
    assert _rel(got, want) <= 2e-2
    pos_only = _ref("pos_embed_add", {}, np.zeros((n, D)), table, idx, tw)
    got0 = f32(nki.simulate(k_embed)(pix, bf(np.zeros((K, D))), bf(np.zeros((1, D))), table, idx, tw))
    assert _rel(got0, pos_only) <= 1e-2
