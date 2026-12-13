"""Validation of the Gated DeltaNet mixer kernels beyond the step-2/3 checks.

The step-2/3 tests start every state at zero, use 128-token chunks and one decode row, and compare
with tolerances near the signal size. These tests close those gaps:

* realistic inputs: unit-normal hidden states, per-head decays from slow (g ~ -0.01) to fast;
* nonzero carried states, produced by running the golden over earlier tokens (a real state);
* B = 8 decode rows with different histories, and chunks of 128 and 1024 tokens (cross-chunk scan);
* a padded chunk whose real length is shorter than the bucket;
* a 256-step decode rollout that feeds the kernel its own states (methodology/DEVICE.md);
* relative-L2 error checks, with negative controls that show each check can fail.

Every test runs the engine's kernels (`gdn_decode_mixer`, `gdn_mixed_mixer`) through
`nki.simulate`; the same file runs on a NeuronCore by swapping the simulator for the device.
"""
import warnings

import numpy as np
import pytest

nki = pytest.importorskip("nki", reason="needs NKI")
pytest.importorskip("nkilib", reason="needs nkilib")
torch = pytest.importorskip("torch")

import ml_dtypes  # noqa: E402

from engines.qwen38_27b.mixed_gdn_ref import (  # noqa: E402
    QWEN36_35B_A3B, GdnRankWeights, _conv_seq, _delta_step, _project, _split_heads,
)
from engines.qwen3_6_35b_a3b.kernels.mixed_gdn import gdn_decode_mixer, gdn_mixed_mixer  # noqa: E402
from nkilib.experimental.gdn.gdn_cte_utils import build_mask_pack  # noqa: E402

warnings.filterwarnings("ignore")
TP = 8
DIMS = QWEN36_35B_A3B
HK, HV, C = DIMS.per_rank(TP)
D, DK, DV = DIMS.hidden, DIMS.dk, DIMS.dv
# bf16 inputs, fp32 recurrence: per-element input rounding is 2^-9 relative, so a correct kernel
# lands near 1e-3 relative L2. The bounds leave ~5x headroom and still fail the negative controls.
OUT_TOL, STATE_TOL = 1e-2, 5e-3


def bf(a):
    if hasattr(a, "detach"):
        a = a.detach().float().numpy()
    return np.asarray(a, dtype=np.float32).astype(ml_dtypes.bfloat16)


def rbf(t):
    """Round a torch tensor to bf16 and back, so the golden sees exactly the kernel's inputs."""
    return t.to(torch.bfloat16).float()


def f32(x):
    if hasattr(x, "detach"):
        return x.detach().float().numpy()
    return np.asarray(x).astype(np.float32)


def rel_l2(got, ref):
    got, ref = f32(got).ravel(), f32(ref).ravel()
    return float(np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1e-30))


def weights(seed=11):
    """Weights at trained-like scales; the 4 value heads span slow to fast decay."""
    torch.manual_seed(seed)
    return GdnRankWeights(
        w_qkv=rbf(torch.randn(C, D) * 0.02), w_z=rbf(torch.randn(HV * DV, D) * 0.02),
        w_b=rbf(torch.randn(HV, D) * 0.02), w_a=rbf(torch.randn(HV, D) * 0.02),
        conv_w=rbf(torch.randn(C, DIMS.conv_k) * 0.3), dt_bias=torch.tensor([-4.0, -2.0, 0.0, 1.0]),
        a_log=torch.log(torch.tensor([0.02, 0.2, 1.0, 8.0])), norm_w=rbf(torch.rand(DV) + 0.5),
        w_out=torch.zeros(D, HV * DV))


def proj(w, x):
    """Kernel inputs for tokens x: bf16 qkv and z, fp32 b and a (as the engine passes them)."""
    qkv, z, b, a = _project(w, x)
    return rbf(qkv), rbf(z), b.float(), a.float()


def step_golden(w, qkv, z, b, a, conv, rec):
    """One token of the mixer from precomputed projections; returns (y [Hv*Dv], conv, rec)."""
    yi, cn = _conv_seq(w.conv_w, qkv[None], conv)
    q, k, v = _split_heads(DIMS, TP, yi)
    g = -torch.exp(w.a_log) * torch.nn.functional.softplus(a + w.dt_bias)
    rn, o = _delta_step(rec, q[0], k[0], v[0], g, torch.sigmoid(b))
    y = (o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + DIMS.eps) * w.norm_w
         * torch.nn.functional.silu(z.reshape(HV, DV))).reshape(-1)
    return y, cn, rn


def run_golden(w, qkv, z, b, a, conv, rec):
    ys = []
    for t in range(qkv.shape[0]):
        y, conv, rec = step_golden(w, qkv[t], z[t], b[t], a[t], conv, rec)
        ys.append(y)
    return torch.stack(ys), conv, rec


def warm_state(w, tokens, seed):
    """A real carried state: the golden run from zero over `tokens` random tokens."""
    torch.manual_seed(seed)
    qkv, z, b, a = proj(w, torch.randn(tokens, D))
    conv0, rec0 = torch.zeros(C, DIMS.conv_k - 1), torch.zeros(HV, DK, DV)
    _, conv, rec = run_golden(w, qkv, z, b, a, conv0, rec0)
    return rbf(conv), rec  # the engine stores the conv state in bf16


def decode_call(w, qkv, z, b, a, conv, rec):
    bsz = qkv.shape[0]
    return nki.simulate(gdn_decode_mixer)(
        bf(qkv), bf(z), f32(b), f32(a), bf(w.conv_w), f32(w.dt_bias), f32(w.a_log), bf(w.norm_w),
        bf(conv), f32(rec), bsz, HK, HV, DK, DV)


def mixed_call(w, chunk_in, dec_in, conv_c, rec_c, conv_d, rec_d, chunk):
    qc, zc, bc, ac = chunk_in
    qd, zd, bd, ad = dec_in
    return nki.simulate(gdn_mixed_mixer)(
        bf(qc), bf(zc), f32(bc), f32(ac), bf(qd), bf(zd), f32(bd), f32(ad),
        bf(w.conv_w), f32(w.dt_bias), f32(w.a_log), bf(w.norm_w),
        bf(conv_c), f32(rec_c), bf(conv_d), f32(rec_d),
        build_mask_pack().astype(np.float32), chunk, qd.shape[0], HK, HV, DK, DV)


def report(name, err, tol):
    print(f"{name}: rel L2 {err:.2e} (bound {tol:.0e})")
    assert err < tol, f"{name}: rel L2 {err:.3e} >= {tol:.0e}"


def test_state_matters_negative_control():
    """The checks can fail: dropping the carried state or a 5% decay error exceeds the bounds."""
    w = weights()
    conv, rec = warm_state(w, 256, seed=1)
    torch.manual_seed(2)
    qkv, z, b, a = proj(w, torch.randn(1, D))
    y, _, r = step_golden(w, qkv[0], z[0], b[0], a[0], conv, rec)
    y0, _, r0 = step_golden(w, qkv[0], z[0], b[0], a[0], torch.zeros_like(conv), torch.zeros_like(rec))
    w5 = GdnRankWeights(**{**w.__dict__, "a_log": w.a_log + np.log(1.05)})
    y5, _, r5 = step_golden(w5, qkv[0], z[0], b[0], a[0], conv, rec)
    assert rel_l2(y0, y) > 10 * OUT_TOL and rel_l2(r0, r) > 10 * STATE_TOL
    # one step of a 5% decay error moves the state of the fast-decay heads beyond the bound
    assert rel_l2(r5, r) > STATE_TOL, rel_l2(r5, r)


@pytest.mark.parametrize("bsz", [1, 8])
def test_decode_rows_with_distinct_states(bsz):
    """B decode rows, each continuing its own warmed state, one step."""
    w = weights()
    states = [warm_state(w, 64 + 37 * i, seed=100 + i) for i in range(bsz)]
    conv = torch.stack([s[0] for s in states])
    rec = torch.stack([s[1] for s in states])
    torch.manual_seed(3)
    qkv, z, b, a = proj(w, torch.randn(bsz, D))
    y, cn, rn = decode_call(w, qkv, z, b, a, conv, rec)
    ref = [step_golden(w, qkv[i], z[i], b[i], a[i], conv[i], rec[i]) for i in range(bsz)]
    report(f"decode y B={bsz}", rel_l2(y, torch.stack([r[0] for r in ref])), OUT_TOL)
    report(f"decode rec B={bsz}", rel_l2(f32(rn).reshape(bsz, HV, DK, DV), torch.stack([r[2] for r in ref])),
           STATE_TOL)
    assert np.array_equal(bf(f32(cn).reshape(bsz, C, 3)), bf(torch.stack([r[1] for r in ref]))), "conv state"
    for i in range(bsz):  # per row: a row-indexing bug shows up as one bad row
        report(f"decode y row {i}", rel_l2(f32(y).reshape(bsz, -1)[i], ref[i][0]), OUT_TOL)


@pytest.mark.parametrize("chunk,bsz", [(128, 8), (1024, 1)])
def test_mixed_chunk_continues_warm_state(chunk, bsz):
    """A chunk (one 128-token block, or 8 blocks of the cross-chunk scan) plus B decode rows."""
    w = weights()
    conv_c, rec_c = warm_state(w, 300, seed=7)
    dec = [warm_state(w, 50 + 11 * i, seed=200 + i) for i in range(bsz)]
    conv_d, rec_d = torch.stack([s[0] for s in dec]), torch.stack([s[1] for s in dec])
    torch.manual_seed(4)
    chunk_in = proj(w, torch.randn(chunk, D))
    dec_in = proj(w, torch.randn(bsz, D))
    yc, yd, cn_c, rn_c, cn_d, rn_d = mixed_call(w, chunk_in, dec_in, conv_c, rec_c, conv_d, rec_d, chunk)
    y_ref, c_ref, r_ref = run_golden(w, *chunk_in, conv_c, rec_c)
    report(f"chunk {chunk} y", rel_l2(yc, y_ref), OUT_TOL)
    report(f"chunk {chunk} y last 128", rel_l2(f32(yc)[-128:], y_ref[-128:]), OUT_TOL)
    report(f"chunk {chunk} rec", rel_l2(f32(rn_c).reshape(HV, DK, DV), r_ref), STATE_TOL)
    assert np.array_equal(bf(f32(cn_c).reshape(C, 3)), bf(c_ref)), "chunk conv state"
    ref_d = [step_golden(w, dec_in[0][i], dec_in[1][i], dec_in[2][i], dec_in[3][i], conv_d[i], rec_d[i])
             for i in range(bsz)]
    report(f"mixed decode y B={bsz}", rel_l2(yd, torch.stack([r[0] for r in ref_d])), OUT_TOL)
    report(f"mixed decode rec B={bsz}",
           rel_l2(f32(rn_d).reshape(bsz, HV, DK, DV), torch.stack([r[2] for r in ref_d])), STATE_TOL)


@pytest.mark.parametrize("pad", ["junk", "zero"])
def test_padded_chunk_leaves_state_of_real_tokens(pad):
    """A 128-token bucket holding a 100-token chunk: the carried states must be those of the 100 tokens.

    The engine pads a chunk to its bucket. The kernel has no chunk-length input, so padded rows run
    through the conv and the recurrence. Zero pad rows still decay the state (g = -exp(A_log) *
    softplus(dt_bias) is not 0), so zeroing the pad does not make it inert either.
    """
    w = weights()
    conv_c, rec_c = warm_state(w, 300, seed=8)
    n, chunk = 100, 128
    torch.manual_seed(5)
    x = torch.randn(chunk, D)
    if pad == "zero":
        x[n:] = 0
    chunk_in = proj(w, x)
    dec_in = proj(w, torch.randn(1, D))
    conv_d, rec_d = warm_state(w, 40, seed=9)
    yc, _, cn_c, rn_c, _, _ = mixed_call(w, chunk_in, dec_in, conv_c, rec_c, conv_d[None], rec_d[None], chunk)
    real = tuple(t[:n] for t in chunk_in)
    y_ref, c_ref, r_ref = run_golden(w, *real, conv_c, rec_c)
    report("padded chunk y (real rows)", rel_l2(f32(yc)[:n], y_ref), OUT_TOL)
    report("padded chunk rec", rel_l2(f32(rn_c).reshape(HV, DK, DV), r_ref), STATE_TOL)
    assert np.array_equal(bf(f32(cn_c).reshape(C, 3)), bf(c_ref)), "padded chunk conv state"


def test_decode_rollout_256_steps():
    """256 decode steps for 8 rows, the kernel fed its own states; error must stay bounded."""
    w = weights()
    bsz, steps = 8, 256
    dec = [warm_state(w, 32 + 9 * i, seed=300 + i) for i in range(bsz)]
    kc, kr = torch.stack([s[0] for s in dec]), torch.stack([s[1] for s in dec])
    gc, gr = kc.clone(), kr.clone()
    torch.manual_seed(6)
    errs_y, errs_r = [], []
    for t in range(steps):
        qkv, z, b, a = proj(w, torch.randn(bsz, D))
        y, cn, rn = decode_call(w, qkv, z, b, a, kc, kr)
        kc = torch.from_numpy(f32(cn).reshape(bsz, C, 3))
        kr = torch.from_numpy(f32(rn).reshape(bsz, HV, DK, DV))
        ref = [step_golden(w, qkv[i], z[i], b[i], a[i], gc[i], gr[i]) for i in range(bsz)]
        gc = rbf(torch.stack([r[1] for r in ref]))
        gr = torch.stack([r[2] for r in ref])
        errs_y.append(rel_l2(y, torch.stack([r[0] for r in ref])))
        errs_r.append(rel_l2(kr, gr))
    q = steps // 4
    early, late = float(np.mean(errs_r[q:2 * q])), float(np.mean(errs_r[-q:]))
    print(f"rollout {steps} steps: y rel L2 first {np.mean(errs_y[:q]):.2e} last {np.mean(errs_y[-q:]):.2e} "
          f"max {max(errs_y):.2e}; rec first {np.mean(errs_r[:q]):.2e} last {late:.2e} max {max(errs_r):.2e}; "
          f"rec growth (last/second quarter) {late / max(early, 1e-30):.2f}x")
    assert max(errs_y[q:]) < OUT_TOL
    assert max(errs_r[q:]) < STATE_TOL
    assert late / max(early, 1e-30) < 2.0, "recurrent-state error still growing"
