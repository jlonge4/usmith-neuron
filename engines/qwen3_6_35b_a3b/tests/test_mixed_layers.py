"""Step 3: fused mixed layer programs against the goldens.

The Gated DeltaNet mixed mixer (chunk + decode rows in one kernel) is validated
at real TP8 per-rank shapes. Attention and MoE mixed layers follow the same
pattern; see STATUS for what remains.
"""
import warnings
from typing import Any

import numpy as np
import pytest

nki = pytest.importorskip("nki", reason="needs NKI")
pytest.importorskip("nkilib", reason="needs nkilib")
torch = pytest.importorskip("torch")

import ml_dtypes
from nkilib.experimental.gdn.gdn_cte_utils import build_mask_pack

from engines.qwen3_6_35b_a3b.kernels.mixed_gdn import gdn_mixed_mixer
from engines.qwen3_6_35b_a3b.mixed_gdn_ref import (
    QWEN36_35B_A3B,
    GdnRankWeights,
    _conv_seq,
    _delta_step,
    _project,
    _split_heads,
    zero_states,
)

warnings.filterwarnings("ignore")
TP = 8
DIMS = QWEN36_35B_A3B
HK, HV, C = DIMS.per_rank(TP)
D, DV = DIMS.hidden, DIMS.dv


def bf(a):
    if hasattr(a, "detach"):
        a = a.detach().float().numpy()
    return np.asarray(a, dtype=np.float32).astype(ml_dtypes.bfloat16)


def weights(seed=1):
    torch.manual_seed(seed)
    return GdnRankWeights(
        w_qkv=torch.randn(C, D) * 0.02, w_z=torch.randn(HV * DV, D) * 0.02,
        w_b=torch.randn(HV, D) * 0.02, w_a=torch.randn(HV, D) * 0.02,
        conv_w=torch.randn(C, DIMS.conv_k) * 0.1, dt_bias=torch.randn(HV),
        a_log=torch.randn(HV), norm_w=torch.rand(DV) + 0.5,
        w_out=torch.randn(D, HV * DV) * 0.02)


def golden(w, x_dec, conv_d, rec_d, x_chunk, conv_c, rec_c):
    """Pre-out_proj mixer output and carried states, token by token (the exact recurrence)."""
    bsz, t = x_dec.shape[0], x_chunk.shape[0]
    qkv, z, b, a = _project(w, torch.cat([x_dec, x_chunk]))
    y_d, y_c = torch.zeros(bsz, HV * DV), torch.zeros(t, HV * DV)
    cd, rd, cc, rc = conv_d.clone(), rec_d.clone(), conv_c.clone(), rec_c.clone()

    def one(qkv_i, z_i, b_i, a_i, conv_i, rec_i):
        yi, cn = _conv_seq(w.conv_w, qkv_i[None], conv_i)
        q, k, v = _split_heads(DIMS, TP, yi)
        g = -torch.exp(w.a_log) * torch.nn.functional.softplus(a_i + w.dt_bias)
        rn, o = _delta_step(rec_i, q[0], k[0], v[0], g, torch.sigmoid(b_i))
        zz = z_i.reshape(HV, DV)
        y = (o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + DIMS.eps) * w.norm_w
             * torch.nn.functional.silu(zz)).reshape(-1)
        return y, cn, rn

    for i in range(bsz):
        y_d[i], cd[i], rd[i] = one(qkv[i], z[i], b[i], a[i], conv_d[i], rec_d[i])
    for j in range(t):
        y_c[j], cc, rc = one(qkv[bsz + j], z[bsz + j], b[bsz + j], a[bsz + j], cc, rc)
    return y_d, y_c, cd, rd, cc, rc


@pytest.mark.parametrize("bsz", [1])
def test_fused_gdn_mixed_layer(bsz):
    w = weights()
    chunk = 128
    x_dec, x_chunk = torch.randn(bsz, D), torch.randn(chunk, D)
    conv_d, rec_d = zero_states(DIMS, TP, bsz)
    conv_c, rec_c = zero_states(DIMS, TP)
    qkvd, zd, bd, ad = _project(w, x_dec)
    qkvc, zc, bc, ac = _project(w, x_chunk)
    y_d, y_c, cd, rd, cc, rc = golden(w, x_dec, conv_d, rec_d, x_chunk, conv_c, rec_c)

    out = nki.simulate(gdn_mixed_mixer)(
        bf(qkvc), bf(zc), bc.float(), ac.float(), bf(qkvd), bf(zd), bd.float(), ad.float(),
        bf(w.conv_w), w.dt_bias.float(), w.a_log.float(), bf(w.norm_w),
        bf(conv_c), rec_c.numpy().astype(np.float32),
        bf(conv_d), rec_d.numpy().astype(np.float32),
        build_mask_pack().astype(np.float32), np.array([[chunk]], np.int32), chunk, bsz, HK, HV, DIMS.dk, DV)
    got = [x.float().numpy() if hasattr(x, "float") else np.asarray(x, dtype=np.float32) for x in out]
    yc, yd, cn_c, rn_c, cn_d, rn_d = got
    wide: dict[str, Any] = {"rtol": 5e-2, "atol": 5e-2}   # outputs have a scale of ~5; bf16 ULP ~0.03
    state: dict[str, Any] = {"rtol": 5e-2, "atol": 2e-3}
    np.testing.assert_allclose(yc, y_c.numpy(), **wide)
    np.testing.assert_allclose(yd, y_d.numpy(), **wide)
    np.testing.assert_allclose(cn_c, cc.numpy(), **wide)
    np.testing.assert_allclose(cn_d, cd.numpy(), **wide)
    np.testing.assert_allclose(rn_c.reshape(rc.shape), rc.numpy(), **state)
    np.testing.assert_allclose(rn_d.reshape(rd.shape), rd.numpy(), **state)
    # bf16 global sanity: every output within 2% of its reference max
    for name, got_, ref_ in (("y_chunk", yc, y_c.numpy()), ("y_dec", yd, y_d.numpy())):
        assert np.abs(got_ - ref_).max() / max(np.abs(ref_).max(), 1e-9) < 2e-2, name


def _attn_weights(seed=5):
    from engines.qwen3_6_35b_a3b.ref_attention import AttentionRankWeights
    torch.manual_seed(seed)
    hq, hd, hid = 2, 256, D   # Hq = 2 and one replicated KV head: the TP8 attention shard
    wo = torch.zeros(hq * hd, hid)
    wo[torch.arange(hq * hd), torch.arange(hq * hd)] = 1.0   # golden returns pre-o_proj
    return AttentionRankWeights(
        wqgate=torch.randn(hid, hq * 2 * hd) * 0.02, wk=torch.randn(hid, hd) * 0.02,
        wv=torch.randn(hid, hd) * 0.02, wo=wo,
        q_norm=torch.rand(hd) + 0.5, k_norm=torch.rand(hd) + 0.5)


def test_fused_attention_mixed_layer():
    """qk-norm/rope + paged KV + prefix gather + attention_cte + gate, chunk and decode rows."""
    from types import SimpleNamespace

    from engines.qwen3_6_35b_a3b.kernels.mixed_attention import attention_mixed_mixer
    from engines.qwen3_6_35b_a3b.ref_attention import mixed_step as attn_mixed_step
    from engines.qwen3_6_35b_a3b.ref_common import rope_cos_sin

    w = _attn_weights()
    hq, hd, rot, prior, chunk, bsz, page = 2, 256, 64, 128, 128, 1, 32
    hid = D
    cfg = SimpleNamespace(hidden=hid, hq=hq, hkv=1, head_dim=hd, rotary_dim=rot,
                          rope_theta=1e7, eps=DIMS.eps, page_size=page)
    pos_c = torch.arange(prior, prior + chunk)
    pos_d = torch.tensor([prior])
    bt_c = torch.arange(16)
    bt_d = bt_c[None].repeat(bsz, 1)

    prior_k, prior_v = torch.randn(prior, hd) * 0.1, torch.randn(prior, hd) * 0.1
    cache_c = torch.zeros(512, 2, hd)
    cache_d = torch.zeros(512, 2, hd)
    cache_c[:prior, 0], cache_c[:prior, 1] = prior_k, prior_v
    cache_d[:prior, 0], cache_d[:prior, 1] = prior_k, prior_v

    x_c, x_d = torch.randn(chunk, hid), torch.randn(bsz, hid)
    y_d, y_c, cache_d_ref, cache_c_ref = attn_mixed_step(
        w, cfg, x_d, cache_d.clone(), bt_d, pos_d, torch.tensor([prior + 1], dtype=torch.long),
        x_c, cache_c.clone(), bt_c, pos_c)

    def proj(x, mat):  # [n, D] @ [D, hq*2*hd] is the kernel's q|gate layout
        return x.float() @ mat

    cos_c, sin_c = rope_cos_sin(pos_c, rot, 1e7)
    cos_d, sin_d = rope_cos_sin(pos_d, rot, 1e7)
    q_idx = np.arange(prior, dtype=np.int32)
    out = nki.simulate(attention_mixed_mixer)(
        bf(proj(x_c, w.wqgate)), bf(proj(x_c, w.wk)), bf(proj(x_c, w.wv)),
        np.arange(prior, prior + chunk, dtype=np.int32),
        q_idx, np.array([prior], np.int32),
        bf(proj(x_d, w.wqgate)), bf(proj(x_d, w.wk)), bf(proj(x_d, w.wv)),
        np.array([prior], np.int32),
        q_idx[None], np.array([prior], np.int32),
        bf(w.q_norm), bf(w.k_norm),
        cos_c[:, :rot // 2].numpy(), sin_c[:, :rot // 2].numpy(),
        cos_d[:, :rot // 2].numpy(), sin_d[:, :rot // 2].numpy(),
        bf(cache_c[:, 0]), bf(cache_c[:, 1]), bf(cache_d[:, 0]), bf(cache_d[:, 1]),
        chunk, bsz, hq, hd, prior, prior)

    got = [np.asarray(x, dtype=np.float32) for x in out]
    yc, yd, kc, vc_, kd, vd = got
    wide: dict[str, Any] = {"rtol": 5e-2, "atol": 5e-2}   # bf16: k rows are RMS-normalized to ~1, outputs ~0.3
    ref_c, ref_d = y_c[:, :hq * hd].numpy(), y_d[:, :hq * hd].numpy()
    np.testing.assert_allclose(yc, ref_c, **wide)
    np.testing.assert_allclose(yd, ref_d, **wide)
    # the caches carry the new rows at the right slots, prefix untouched
    np.testing.assert_allclose(kc[prior:prior + chunk], cache_c_ref[prior:prior + chunk, 0], **wide)
    np.testing.assert_allclose(vc_[prior:prior + chunk], cache_c_ref[prior:prior + chunk, 1], **wide)
    np.testing.assert_allclose(kd[prior], cache_d_ref[prior, 0], **wide)
    np.testing.assert_allclose(vd[prior], cache_d_ref[prior, 1], **wide)
    np.testing.assert_allclose(kc[:prior], prior_k, **wide)
    # bf16 global sanity: 2% for the chunk; the decode row averages 129 bf16 keys into a
    # small output, so its relative error runs higher (measured ~2%).
    for name, got_, ref_, bound in (("y_chunk", yc, ref_c, 2e-2), ("y_dec", yd, ref_d, 5e-2)):
        assert np.abs(got_ - ref_).max() / max(np.abs(ref_).max(), 1e-9) < bound, name


def test_fused_moe_mixed_layer():
    """Router top-8 + selected experts for a chunk and the decode rows, TP8 partials."""
    from engines.qwen3_6_35b_a3b.kernels.mixed_moe import moe_mixed_mixer

    torch.manual_seed(6)
    _hq_dummy, _hd, hid = 2, 256, D            # hid = 2048, experts sliced to 64 columns per rank
    e, k, il = 256, 8, 64
    chunk, bsz = 8, 2
    x_c = torch.randn(chunk, hid)            # unit-scale activations, like the real model
    x_d = torch.randn(bsz, hid)
    router_w = torch.randn(hid, e) * 0.02
    w_gu = torch.randn(e, hid, 2, il) * 0.02
    w_d = torch.randn(e, il, hid) * 0.02
    w_bias = torch.zeros(1, e)

    def golden(x):
        logits = x.float() @ router_w
        p = torch.softmax(logits, -1)
        val, idx = p.topk(k, dim=-1)
        val = val / val.sum(-1, keepdim=True)
        out = torch.zeros(x.shape[0], hid)
        for i in range(x.shape[0]):
            for j in range(k):
                ei = int(idx[i, j])
                gu = x[i].float() @ w_gu[ei].reshape(hid, 2 * il)
                out[i] += ((gu[:il] / (1 + torch.exp(-gu[:il]))) * gu[il:]) @ w_d[ei] * val[i, j]
        return out

    ref_c, ref_d = golden(x_c), golden(x_d)
    yc, yd = nki.simulate(moe_mixed_mixer)(
        bf(x_c), bf(x_d), bf(router_w), w_bias.numpy().astype(np.float32),
        bf(w_gu), bf(w_d), chunk, bsz, hid, e, k)
    yc, yd = np.asarray(yc, np.float32), np.asarray(yd, np.float32)
    # bf16: the partial output is ~0.1 in scale, so its ULP covers most of atol.
    tol: dict[str, Any] = {"rtol": 5e-2, "atol": 1e-3}
    np.testing.assert_allclose(yc, ref_c.numpy(), **tol)
    np.testing.assert_allclose(yd, ref_d.numpy(), **tol)
    for name, got_, ref_ in (("chunk", yc, ref_c.numpy()), ("decode", yd, ref_d.numpy())):
        assert np.abs(got_ - ref_).max() / max(np.abs(ref_).max(), 1e-9) < 2e-2, name
