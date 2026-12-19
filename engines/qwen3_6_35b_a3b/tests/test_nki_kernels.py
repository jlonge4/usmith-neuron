"""Step 2: NKI kernels in ``nki.simulate`` at real Qwen3.6 TP8 per-rank shapes.

The GDN decode/chunk kernels and the depthwise conv are nkilib's
``experimental.gdn`` kernels (Apache-2.0); the wrapper sequences them the way
the engine does. Each check compares with the CPU golden in
``engines/qwen3_6_35b_a3b/mixed_gdn_ref.py`` (which transformers validates).

Shapes: hidden 2048, 2 key / 4 value heads per rank, Dk=Dv=128, conv K=4.
Chunk S=128 (the CTE kernel requires a multiple of 128). BF16 inputs, fp32
recurrent state, bf16 tolerances.
"""
import warnings
from typing import Any

import numpy as np
import pytest

nki = pytest.importorskip("nki", reason="needs NKI (the Neuron SDK, or the NKI CPU simulator)")
pytest.importorskip("nkilib", reason="needs nkilib (shipped with the Neuron SDK)")
torch = pytest.importorskip("torch")

import ml_dtypes
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl
from nkilib.experimental.gdn import (
    gdn_conv1d_decode,
    gdn_conv1d_prefill,
    gdn_cte,
    gdn_tkg,
)
from nkilib.experimental.gdn.gdn_cte_utils import build_mask_pack

from engines.qwen3_6_35b_a3b.mixed_gdn_ref import (
    QWEN36_35B_A3B,
    GdnRankWeights,
    _conv_seq,
    _delta_step,
    _project,
    _split_heads,
    zero_states,
)

warnings.filterwarnings("ignore", category=FutureWarning)
TP = 8
DIMS = QWEN36_35B_A3B
HK, HV, C = DIMS.per_rank(TP)
D = DIMS.hidden
TOL: dict[str, Any] = {"rtol": 3e-2, "atol": 2e-3}


def bf(t):
    if hasattr(t, "detach"):
        t = t.detach().float().numpy()
    return np.asarray(t, dtype=np.float32).astype(ml_dtypes.bfloat16)


def layer_weights(seed=0):
    torch.manual_seed(seed)
    return GdnRankWeights(
        w_qkv=torch.randn(C, D) * 0.02, w_z=torch.randn(HV * DIMS.dv, D) * 0.02,
        w_b=torch.randn(HV, D) * 0.02, w_a=torch.randn(HV, D) * 0.02,
        conv_w=torch.randn(C, DIMS.conv_k) * 0.1, dt_bias=torch.randn(HV),
        a_log=torch.randn(HV), norm_w=torch.rand(DIMS.dv) + 0.5,
        w_out=torch.randn(D, HV * DIMS.dv) * 0.02)


def goldens(w, x, conv_state, rec_state):
    """Reference per-row: conv -> GQA -> delta rule; returns conv y, normed out, states."""
    qkv, z, b, a = _project(w, x)
    bsz = x.shape[0]
    y_conv = torch.zeros(bsz, C)
    o = torch.zeros(bsz, HV * DIMS.dv)
    conv_new, rec_new = conv_state.clone(), rec_state.clone()
    for i in range(bsz):
        yi, conv_new[i] = _conv_seq(w.conv_w, qkv[i:i + 1], conv_state[i])
        y_conv[i] = yi[0]
        q, k, v = _split_heads(DIMS, TP, yi)
        g = -torch.exp(w.a_log) * torch.nn.functional.softplus(a[i] + w.dt_bias)
        rec_new[i], out = _delta_step(rec_state[i], q[0], k[0], v[0], g, torch.sigmoid(b[i]))
        zz = z[i].reshape(HV, DIMS.dv)
        o[i] = (out * torch.rsqrt(out.pow(2).mean(-1, keepdim=True) + DIMS.eps) * w.norm_w
                * torch.nn.functional.silu(zz)).reshape(-1)
    return y_conv, o, conv_new, rec_new


def gqa_expand(y_conv):
    bsz = y_conv.shape[0]
    q = y_conv[:, :HK * DIMS.dk].reshape(bsz, HK, DIMS.dk)
    k = y_conv[:, HK * DIMS.dk:2 * HK * DIMS.dk].reshape(bsz, HK, DIMS.dk)
    v = y_conv[:, 2 * HK * DIMS.dk:].reshape(bsz, HV, DIMS.dv)
    rep = HV // HK
    return (q.repeat_interleave(rep, dim=1).reshape(bsz * HV, DIMS.dk),
            k.repeat_interleave(rep, dim=1).reshape(bsz * HV, DIMS.dk),
            v.reshape(bsz * HV, DIMS.dv))


@pytest.mark.parametrize("batch", [1, 8])
def test_gdn_decode_matches_golden(batch):
    """gdn_tkg folds l2norm, gates, delta rule and the gated norm (not out_proj)."""
    w = layer_weights()
    x = torch.randn(batch, D)
    conv0, rec0 = zero_states(DIMS, TP, batch)
    y_conv, o_ref, _, rec_ref = goldens(w, x, conv0, rec0)

    # nkilib's decode conv window is K=4 with the current token included; prepend one zero
    # to the golden's K-1=3 state so the sliding window sees the same three past tokens.
    qkv = _project(w, x)[0]
    nk_state = torch.cat([torch.zeros(batch, C, 1), conv0], dim=-1)
    conv_out, _ = nki.simulate(gdn_conv1d_decode)(x=bf(qkv[..., None]), conv_state=bf(nk_state),
                                                  conv_weight=bf(w.conv_w))
    conv_out = np.asarray(conv_out).astype(np.float32).reshape(batch, C)
    np.testing.assert_allclose(conv_out, y_conv.numpy(), **TOL)

    q, k, v = gqa_expand(torch.from_numpy(conv_out))
    z = (x @ w.w_z.T).reshape(batch * HV, DIMS.dv)
    bb = (x @ w.w_b.T).reshape(batch * HV)
    aa = (x @ w.w_a.T).reshape(batch * HV)
    out, state = nki.simulate(gdn_tkg)(
        q=bf(q), k=bf(k), v=bf(v), b=bb.float().numpy(), a=aa.float().numpy(),
        A_log=w.a_log.numpy(), dt_bias=w.dt_bias.numpy(), z=bf(z), norm_weight=bf(w.norm_w),
        state_in=rec0.reshape(batch * HV, DIMS.dk, DIMS.dv).numpy().astype(np.float32))
    np.testing.assert_allclose(np.asarray(out).astype(np.float32),
                               o_ref.reshape(batch * HV, DIMS.dv).numpy(), **TOL)
    np.testing.assert_allclose(np.asarray(state).astype(np.float32),
                               rec_ref.reshape(batch * HV, DIMS.dk, DIMS.dv).numpy(),
                               rtol=5e-2, atol=5e-3)


def test_conv_chunk_continues_state():
    """A chunk continues from the 3-token state by prepending it to the raw input."""
    w = layer_weights()
    t = 128
    x = torch.randn(1, t, D)
    qkv = (x @ w.w_qkv.T)[0]  # [T, C]
    state3 = torch.randn(1, C, DIMS.conv_k - 1) * 0.1
    ext = torch.cat([state3, qkv.T[None]], dim=-1)  # [1, C, 3+T]
    hist = ext[0]
    ref = torch.nn.functional.silu(sum(hist[:, j:j + t] * w.conv_w[:, j][:, None]
                                       for j in range(DIMS.conv_k)))
    out, new = nki.simulate(gdn_conv1d_prefill)(mixed=bf(ext), conv_weight=bf(w.conv_w))
    # B=1: the simulator returns [1, C, T] or [C, T]; either way the channel axis is C.
    out = np.asarray(out).astype(np.float32).reshape(C, ext.shape[-1])[..., DIMS.conv_k - 1:]
    new = np.asarray(new).astype(np.float32).reshape(C, DIMS.conv_k)
    np.testing.assert_allclose(out, ref.numpy(), **TOL)
    # the kernel's K-wide window ends with the chunk's last K raw tokens
    np.testing.assert_allclose(new[..., -3:], hist[:, -3:].numpy(), rtol=2e-2, atol=2e-3)


def test_gdn_chunk_matches_golden():
    """gdn_cte with a carried recurrent state against token-by-token recurrence."""
    torch.manual_seed(2)
    s = 128
    q = torch.randn(1, HK, s, DIMS.dk)
    q = q / q.norm(dim=-1, keepdim=True)
    k = torch.randn(1, HK, s, DIMS.dk)
    k = k / k.norm(dim=-1, keepdim=True)
    v = torch.randn(1, HV, s, DIMS.dv)
    g = -torch.nn.functional.softplus(torch.randn(1, HV, s))
    beta = torch.sigmoid(torch.randn(1, HV, s))
    state0 = torch.randn(1, HV, DIMS.dk, DIMS.dv) * 0.01
    rep, scale = HV // HK, DIMS.dk ** -0.5

    state, o_ref = state0.clone(), torch.zeros(1, HV, s, DIMS.dv)
    for t in range(s):
        qe = q[:, :, t].repeat_interleave(rep, 1) * scale
        ke = k[:, :, t].repeat_interleave(rep, 1)
        st = state * torch.exp(g[:, :, t])[..., None, None]
        kv = torch.einsum("bhkv,bhk->bhv", st, ke)
        st = st + ke[:, :, :, None] * ((v[:, :, t] - kv) * beta[:, :, t][..., None])[:, :, None, :]
        o_ref[:, :, t] = torch.einsum("bhkv,bhk->bhv", st, qe)
        state = st

    out, st = nki.simulate(gdn_cte)(
        query=bf(q), key=bf(k), value=bf(v), g_log=g.numpy(), beta=beta.numpy(), scale=scale,
        mask_pack=build_mask_pack().astype(np.float32),
        recurrent_state=state0.numpy().astype(np.float32))
    np.testing.assert_allclose(np.asarray(out).astype(np.float32), o_ref.numpy(), **TOL)
    np.testing.assert_allclose(np.asarray(st).astype(np.float32), state.numpy(), rtol=5e-2, atol=5e-3)


@nki.jit
def _all_reduce(x):
    # The engine's path (kernels/step.py all_reduce_residual): the collective runs on SBUF tiles
    src = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=src, src=x)
    s = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.sbuf)
    ncc.all_reduce(srcs=[src], dsts=[s], replica_group=ncc.ReplicaGroup([list(range(TP))]), op=nl.add)
    out = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=s)
    return out


def test_collective_all_reduce_multi_rank():
    xs = [(np.arange(2 * 128, dtype=np.float32).reshape(2, 128) + r).astype(ml_dtypes.bfloat16)
          for r in range(TP)]
    outs = nki.multi_rank_simulate(_all_reduce, world_size=TP, per_rank_inputs=[((x,), {}) for x in xs])
    expected = np.sum(np.stack([x.astype(np.float32) for x in xs]), axis=0)
    np.testing.assert_allclose(np.asarray(outs[0]).astype(np.float32), expected,
                               rtol=2e-2, atol=1e-1)


# ------------------------------------------------------------------ attention core
# nkilib's attention_tkg needs q/k pre-loaded in SBUF for its block-KV path, so it cannot be
# called standalone from HBM. attention_cte takes dense K/V (prior + active) and accepts
# seqlen_q=1, which covers both the chunk and a decode row at real TP8 shapes.
def _attn_ref(q, k_prior, v_prior, k_active, v_active, scale):
    K = torch.cat([k_prior[0], k_active[0]], dim=0)
    V = torch.cat([v_prior[0], v_active[0]], dim=0)
    n_q, n_prior = q.shape[1], k_prior.shape[1]
    key_pos = torch.arange(K.shape[0])
    query_pos = n_prior + torch.arange(n_q)
    mask = key_pos[None, :] <= query_pos[:, None]
    sc = torch.einsum("hqd,kd->hqk", q, K) * scale
    p = torch.softmax(sc.masked_fill(~mask[None], float("-inf")).float(), -1)
    return torch.einsum("hqk,kd->hqd", p, V)


def test_attention_prefill_with_prefix():
    from nkilib.core.attention.attention_cte import attention_cte

    torch.manual_seed(7)
    h, s, d, prior = 2, 128, 256, 128
    q = torch.randn(h, s, d) * 0.1
    kp, vp = torch.randn(1, prior, d) * 0.1, torch.randn(1, prior, d) * 0.1
    ka, va = torch.randn(1, s, d) * 0.1, torch.randn(1, s, d) * 0.1
    ref = _attn_ref(q, kp, vp, ka, va, d ** -0.5)
    out = nki.simulate(attention_cte)(
        q=bf(q), k=bf(ka), v=bf(va), scale=d ** -0.5, causal_mask=True, tp_k=True,
        k_prior=bf(kp), v_prior=bf(vp), prior_used_len=np.array([prior], np.int32))
    np.testing.assert_allclose(np.asarray(out).astype(np.float32), ref.numpy(), **TOL)


def test_attention_decode_row_with_prefix():
    from nkilib.core.attention.attention_cte import attention_cte

    torch.manual_seed(8)
    h, d, prior = 2, 256, 128
    q = torch.randn(h, 1, d) * 0.1
    kp, vp = torch.randn(1, prior, d) * 0.1, torch.randn(1, prior, d) * 0.1
    ka, va = torch.randn(1, 1, d) * 0.1, torch.randn(1, 1, d) * 0.1
    ref = _attn_ref(q, kp, vp, ka, va, d ** -0.5)
    out = nki.simulate(attention_cte)(
        q=bf(q), k=bf(ka), v=bf(va), scale=d ** -0.5, causal_mask=True, tp_k=True,
        k_prior=bf(kp), v_prior=bf(vp), prior_used_len=np.array([prior], np.int32))
    np.testing.assert_allclose(np.asarray(out).astype(np.float32), ref.numpy(), **TOL)


# ------------------------------------------------------------------ MoE (TP8 per-rank expert slice)
@pytest.mark.parametrize("tokens", [8])
def test_moe_tkg_matches_reference(tokens):
    """nkilib's selective-expert moe_tkg with all 256 experts sliced to I/tp=64 columns per rank."""
    from nkilib.core.moe.moe_tkg.moe_tkg import moe_tkg
    from nkilib.core.utils.common_types import ActFnType, ExpertAffinityScaleMode

    rng = np.random.default_rng(0)
    H, I, E, K = D, 64, 256, 8
    x = (rng.standard_normal((tokens, H)) * 0.02).astype(np.float32)
    wgu = (rng.standard_normal((E, H, 2, I)) * 0.02).astype(np.float32)
    wd = (rng.standard_normal((E, I, H)) * 0.02).astype(np.float32)
    idx = np.stack([rng.choice(E, size=K, replace=False) for _ in range(tokens)]).astype(np.int32)
    logits = rng.standard_normal((tokens, E)).astype(np.float32)
    p = np.exp(logits - logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    w = np.take_along_axis(p, idx, 1)
    w = w / w.sum(1, keepdims=True)
    aff = np.zeros((tokens, E), np.float32)
    for t in range(tokens):
        aff[t, idx[t]] = w[t]

    silu = lambda z: z / (1 + np.exp(-z))
    ref = np.zeros((tokens, H), np.float32)
    for t in range(tokens):
        for k in range(K):
            e = int(idx[t, k])
            gu = x[t] @ wgu[e].reshape(H, 2 * I)
            ref[t] += (silu(gu[:I]) * gu[I:]) @ wd[e] * w[t, k]

    out = nki.simulate(moe_tkg)(
        hidden_input=x.astype(ml_dtypes.bfloat16),
        expert_gate_up_weights=wgu.astype(ml_dtypes.bfloat16),
        expert_down_weights=wd.astype(ml_dtypes.bfloat16),
        expert_affinities=aff, expert_index=idx, is_all_expert=False,
        expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
        activation_fn=ActFnType.SiLU)
    np.testing.assert_allclose(np.asarray(out).astype(np.float32), ref, rtol=5e-2, atol=1e-5)


# ------------------------------------------------------------------ q/k norm + partial rotary
def _qkn_inputs(tokens, dtype, seed=9):
    from engines.qwen3_6_35b_a3b.ref_kernels import _qkn_gated_ref

    rng = np.random.default_rng(seed)
    D, hq, hkv, rot = 256, 2, 1, 64
    qgate = (rng.standard_normal((tokens, hq * 2 * D)) * 0.2).astype(np.float32)
    k = (rng.standard_normal((tokens, hkv * D)) * 0.2).astype(np.float32)
    q_w = (rng.random(D) + 0.5).astype(np.float32)
    k_w = (rng.random(D) + 0.5).astype(np.float32)
    pos = np.arange(tokens)
    inv = 1.0 / (1e7 ** (np.arange(0, rot, 2) / rot))
    f = pos[:, None] * inv[None, :]
    c, s = np.cos(f).astype(np.float32), np.sin(f).astype(np.float32)
    attrs = {"hq": hq, "hkv": hkv, "d": D, "rotary_dim": rot, "rope_theta": 1e7, "eps": 1e-6}
    rq, rk, rg = _qkn_gated_ref(attrs, (qgate, k, q_w, k_w, pos), None)
    args = {"qgate": qgate.astype(dtype), "k": k.astype(dtype), "q_w": q_w.astype(dtype),
                "k_w": k_w.astype(dtype), "cos": c, "sin": s, "eps": 1e-6}
    return args, (rq.reshape(tokens, hq * D), rk.reshape(tokens, hkv * D), rg)


@pytest.mark.parametrize("tokens", [8, 128])
def test_qk_norm_rope_gated_bf16(tokens):
    from engines.qwen3_6_35b_a3b.kernels.qk_norm_rope import qk_norm_rope_gated

    args, ref = _qkn_inputs(tokens, ml_dtypes.bfloat16)
    out = nki.simulate(qk_norm_rope_gated)(**args)
    for o, r in zip(out, ref):
        np.testing.assert_allclose(np.asarray(o).astype(np.float32), r, rtol=2e-2, atol=2e-2)


def test_qk_norm_rope_gated_fp32_exact():
    from engines.qwen3_6_35b_a3b.kernels.qk_norm_rope import qk_norm_rope_gated

    args, ref = _qkn_inputs(8, np.float32)
    out = nki.simulate(qk_norm_rope_gated)(**args)
    for o, r in zip(out, ref):
        np.testing.assert_allclose(np.asarray(o).astype(np.float32), r, rtol=1e-5, atol=1e-5)


# ------------------------------------------------------------------ paged-cache gather
def test_paged_cache_gather():
    """Dense K/V rows for attention_cte from the paged cache (slot indices from the runtime)."""
    from nkilib.experimental.misc.gather import gather

    torch.manual_seed(10)
    slots, d, page, length = 512, 256, 32, 256
    cache = torch.randn(slots, d) * 0.1
    block_table = torch.randperm(slots // page)[: length // page] * page
    index = (block_table[torch.arange(length) // page] + torch.arange(length) % page).to(torch.int32)
    out = nki.simulate(gather)(input=bf(cache), dim=0, index=index.numpy())
    np.testing.assert_allclose(np.asarray(out).astype(np.float32), cache[index.long()].numpy(),
                               rtol=2e-2, atol=1e-3)


@nki.jit
def _all_gather(x):
    # The engine's lm_head gather (kernels/step.py): SBUF tiles, gathered along the free dim
    src = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=src, src=x)
    g = nl.ndarray((x.shape[0], x.shape[1] * TP), dtype=x.dtype, buffer=nl.sbuf)
    ncc.all_gather(srcs=[src], dsts=[g], replica_group=ncc.ReplicaGroup([list(range(TP))]), collective_dim=1)
    out = nl.ndarray(g.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=g)
    return out


def test_collective_all_gather_multi_rank():
    """lm_head's vocab-parallel gather: each rank contributes [32, 2], all ranks see [32, 2 * TP]."""
    xs = [(np.arange(32 * 2, dtype=np.float32).reshape(32, 2) + 10 * r).astype(ml_dtypes.bfloat16)
          for r in range(TP)]
    outs = nki.multi_rank_simulate(_all_gather, world_size=TP, per_rank_inputs=[((x,), {}) for x in xs])
    expected = np.concatenate([x.astype(np.float32) for x in xs], axis=1)
    np.testing.assert_allclose(np.asarray(outs[0]).astype(np.float32), expected, rtol=2e-2, atol=1e-1)


# ------------------------------------------------------------------ paged KV write
def test_paged_kv_write():
    from engines.qwen3_6_35b_a3b.kernels.kv_write import kv_write

    torch.manual_seed(11)
    slots_n, d, rows = 512, 256, 256
    kc, vc = torch.randn(slots_n, d) * 0.1, torch.randn(slots_n, d) * 0.1
    kn, vn = torch.randn(rows, d) * 0.1, torch.randn(rows, d) * 0.1
    slots = torch.randperm(slots_n)[:rows].to(torch.int32)
    refk, refv = kc.clone(), vc.clone()
    refk[slots.long()] = kn
    refv[slots.long()] = vn
    ok, ov = nki.simulate(kv_write)(k_new=bf(kn), v_new=bf(vn), slots=slots.numpy(),
                                    k_cache=bf(kc), v_cache=bf(vc))
    np.testing.assert_allclose(np.asarray(ok).astype(np.float32), refk.numpy(), rtol=2e-2, atol=2e-3)
    np.testing.assert_allclose(np.asarray(ov).astype(np.float32), refv.numpy(), rtol=2e-2, atol=2e-3)


# ------------------------------------------------------------------ MoE router
def test_router_topk():
    """Softmax over 256 experts, top-8, renormalized (norm_topk_prob)."""
    from nkilib.core.router_topk.router_topk import router_topk
    from nkilib.core.utils.common_types import RouterActFnType

    rng = np.random.default_rng(12)
    t, h, e, k = 8, D, 256, 8
    x = (rng.standard_normal((t, h)) * 0.02).astype(np.float32)
    w = (rng.standard_normal((h, e)) * 0.02).astype(np.float32)
    logits = x @ w
    p = np.exp(logits - logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    idx = np.argsort(-p, 1)[:, :k]
    val = np.take_along_axis(p, idx, 1)
    val = val / val.sum(1, keepdims=True)
    aff = np.zeros((t, e), np.float32)
    for i in range(t):
        aff[i, idx[i]] = val[i]
    r_logits, r_idx, r_aff = nki.simulate(router_topk)(
        x=bf(x), w=bf(w), w_bias=np.zeros((1, e), np.float32),
        router_logits=np.zeros((t, e), np.float32), expert_affinities=np.zeros((t, e), np.float32),
        expert_index=np.zeros((t, k), np.int32), act_fn=RouterActFnType.SOFTMAX, k=k,
        x_hbm_layout=1, x_sb_layout=0, router_pre_norm=True, norm_topk_prob=True)
    assert np.array_equal(np.asarray(r_idx), idx)
    np.testing.assert_allclose(np.asarray(r_aff).astype(np.float32), aff, rtol=5e-2, atol=1e-6)
    np.testing.assert_allclose(np.asarray(r_logits).astype(np.float32), logits, rtol=5e-2, atol=1e-4)
