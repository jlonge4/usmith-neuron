"""Step 3: fused mixed layer programs against the goldens.

The Gated DeltaNet mixed mixer (chunk + decode rows in one kernel) is validated
at real TP8 per-rank shapes. Attention and MoE mixed layers follow the same
pattern; see STATUS for what remains.
"""
import warnings

import numpy as np
import pytest

nki = pytest.importorskip("nki", reason="needs NKI")
pytest.importorskip("nkilib", reason="needs nkilib")
torch = pytest.importorskip("torch")

import ml_dtypes  # noqa: E402

from engines.qwen38_27b.mixed_gdn_ref import (  # noqa: E402
    QWEN36_35B_A3B, GdnRankWeights, _conv_seq, _delta_step, _project, _split_heads, zero_states,
)
from engines.qwen3_6_35b_a3b.kernels.mixed_gdn import gdn_mixed_mixer  # noqa: E402
from nkilib.experimental.gdn.gdn_cte_utils import build_mask_pack  # noqa: E402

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
        build_mask_pack().astype(np.float32), chunk, bsz, HK, HV, DIMS.dk, DV)
    got = [x.float().numpy() if hasattr(x, "float") else np.asarray(x, dtype=np.float32) for x in out]
    yc, yd, cn_c, rn_c, cn_d, rn_d = got
    wide = dict(rtol=5e-2, atol=5e-2)   # outputs have a scale of ~5; bf16 ULP ~0.03
    state = dict(rtol=5e-2, atol=2e-3)
    np.testing.assert_allclose(yc, y_c.numpy(), **wide)
    np.testing.assert_allclose(yd, y_d.numpy(), **wide)
    np.testing.assert_allclose(cn_c, cc.numpy(), **wide)
    np.testing.assert_allclose(cn_d, cd.numpy(), **wide)
    np.testing.assert_allclose(rn_c.reshape(rc.shape), rc.numpy(), **state)
    np.testing.assert_allclose(rn_d.reshape(rd.shape), rd.numpy(), **state)
    # bf16 global sanity: every output within 2% of its reference max
    for name, got_, ref_ in (("y_chunk", yc, y_c.numpy()), ("y_dec", yd, y_d.numpy())):
        assert np.abs(got_ - ref_).max() / max(np.abs(ref_).max(), 1e-9) < 2e-2, name
