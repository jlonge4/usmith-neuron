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

import ml_dtypes
import nki.isa as nisa
import nki.language as nl
from nkilib.experimental.gdn.gdn_cte_utils import build_mask_pack

from engines.qwen3_6_35b_a3b.kernels.mixed_gdn import (
    gdn_decode_mixer,
    gdn_mixed_mixer,
)
from engines.qwen3_6_35b_a3b.mixed_gdn_ref import (
    QWEN36_35B_A3B,
    GdnRankWeights,
    _conv_seq,
    _delta_step,
    _project,
    _split_heads,
)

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
    """fp32 numpy copy. A copy, because gdn_mixed_mixer writes the chunk's new recurrent state into
    its rec_state_c input in place (besides returning it); a shared buffer would advance the
    golden's state too."""
    if hasattr(x, "detach"):
        return np.array(x.detach().float().numpy(), dtype=np.float32, copy=True)
    return np.array(x, dtype=np.float32, copy=True)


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


def _split_bf16(yi):
    """_split_heads with q, k (after the L2 norm) and v rounded to bf16, as the chunk kernel stores
    them before gdn_cte (a bf16 model does the same)."""
    rep = HV // HK
    q, k, v = torch.split(yi, [HK * DK, HK * DK, HV * DV], dim=-1)
    l2 = lambda t: t * torch.rsqrt((t * t).sum(-1, keepdim=True) + 1e-6)
    q = rbf(l2(q.reshape(-1, HK, DK))).repeat_interleave(rep, dim=1) / DK ** 0.5
    k = rbf(l2(k.reshape(-1, HK, DK))).repeat_interleave(rep, dim=1)
    return q, k, rbf(v.reshape(-1, HV, DV))


def step_golden(w, qkv, z, b, a, conv, rec, chunk_precision=False):
    """One token of the mixer from precomputed projections; returns (y [Hv*Dv], conv, rec)."""
    yi, cn = _conv_seq(w.conv_w, qkv[None], conv)
    q, k, v = (_split_bf16 if chunk_precision else lambda t: _split_heads(DIMS, TP, t))(yi)
    g = -torch.exp(w.a_log) * torch.nn.functional.softplus(a + w.dt_bias)
    rn, o = _delta_step(rec, q[0], k[0], v[0], g, torch.sigmoid(b))
    y = (o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + DIMS.eps) * w.norm_w
         * torch.nn.functional.silu(z.reshape(HV, DV))).reshape(-1)
    return y, cn, rn


def run_golden(w, qkv, z, b, a, conv, rec, chunk_precision=False):
    ys = []
    for t in range(qkv.shape[0]):
        y, conv, rec = step_golden(w, qkv[t], z[t], b[t], a[t], conv, rec, chunk_precision)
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


def mixed_call(w, chunk_in, dec_in, conv_c, rec_c, conv_d, rec_d, chunk, n=None):
    qc, zc, bc, ac = chunk_in
    qd, zd, bd, ad = dec_in
    return nki.simulate(gdn_mixed_mixer)(
        bf(qc), bf(zc), f32(bc), f32(ac), bf(qd), bf(zd), f32(bd), f32(ad),
        bf(w.conv_w), f32(w.dt_bias), f32(w.a_log), bf(w.norm_w),
        bf(conv_c), f32(rec_c), bf(conv_d), f32(rec_d),
        build_mask_pack().astype(np.float32), np.array([[chunk if n is None else n]], np.int32),
        chunk, qd.shape[0], HK, HV, DK, DV)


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
    assert rel_l2(y0, y) > 10 * OUT_TOL and rel_l2(r0, r) > 10 * STATE_TOL
    # a 5% decay error over 64 tokens moves the state beyond the bound (one step does not: 3e-3)
    w5 = GdnRankWeights(**{**w.__dict__, "a_log": w.a_log + np.log(1.05)})
    seq = proj(w, torch.randn(64, D))
    _, _, r_ok = run_golden(w, *seq, conv, rec)
    _, _, r_bad = run_golden(w5, *seq, conv, rec)
    print(f"5% decay error over 64 tokens: state rel L2 {rel_l2(r_bad, r_ok):.2e}")
    assert rel_l2(r_bad, r_ok) > STATE_TOL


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


# nkilib gdn_cte's own error grows with the scan (fed the golden's exact bf16 q/k/v: 3.27e-3 at 128
# tokens, 4.03e-3 at 1024; the engine adds a ~constant 1.1-1.3e-3 from bf16 conv/norm staging, see
# test_chunk_state_error_over_gdn_cte_floor). The chunk state bound follows the scan length: 5e-3 was
# sized at 128 tokens and 1024 reaches 5.3e-3 (device 5.4e-3). Resolved 2026-12-14.
CHUNK_STATE_TOL = {128: STATE_TOL, 1024: 7e-3}
ENGINE_OVER_CTE = 2e-3  # the engine's added state error over gdn_cte alone, any length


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
    y_ref, c_ref, r_ref = run_golden(w, *chunk_in, conv_c, rec_c, chunk_precision=True)
    yc, yd, cn_c, rn_c, _cn_d, rn_d = mixed_call(w, chunk_in, dec_in, conv_c, rec_c, conv_d, rec_d, chunk)
    report(f"chunk {chunk} y", rel_l2(yc, y_ref), OUT_TOL)
    report(f"chunk {chunk} y last 128", rel_l2(f32(yc)[-128:], y_ref[-128:]), OUT_TOL)
    report(f"chunk {chunk} rec", rel_l2(f32(rn_c).reshape(HV, DK, DV), r_ref), CHUNK_STATE_TOL[chunk])
    assert np.array_equal(bf(f32(cn_c).reshape(C, 3)), bf(c_ref)), "chunk conv state"
    ref_d = [step_golden(w, dec_in[0][i], dec_in[1][i], dec_in[2][i], dec_in[3][i], conv_d[i], rec_d[i])
             for i in range(bsz)]
    report(f"mixed decode y B={bsz}", rel_l2(yd, torch.stack([r[0] for r in ref_d])), OUT_TOL)
    report(f"mixed decode rec B={bsz}",
           rel_l2(f32(rn_d).reshape(bsz, HV, DK, DV), torch.stack([r[2] for r in ref_d])), STATE_TOL)


def _cte_alone(w, chunk):
    """nkilib gdn_cte fed the golden's own per-token bf16 q/k/v and fp32 g/beta from the warm state of
    test_mixed_chunk_continues_warm_state: returns (gdn_cte rec, golden rec, engine-kernel rec)."""
    from nkilib.experimental.gdn import gdn_cte

    from usmith.kernels.nki_utils import private_shared_hbm
    conv0, rec0 = warm_state(w, 300, seed=7)
    torch.manual_seed(4)
    chunk_in = proj(w, torch.randn(chunk, D))
    qkv, _z, b, a = chunk_in
    conv, rec = conv0, rec0.clone()
    qs, ks, vs, gs, bs = [], [], [], [], []
    for t in range(chunk):
        yi, conv = _conv_seq(w.conv_w, qkv[t][None], conv)
        q, k, v = _split_bf16(yi)
        g = -torch.exp(w.a_log) * torch.nn.functional.softplus(a[t] + w.dt_bias)
        be = torch.sigmoid(b[t])
        rec, _ = _delta_step(rec, q[0], k[0], v[0], g, be)
        qs.append(q[0] * DK ** 0.5), ks.append(k[0]), vs.append(v[0]), gs.append(g), bs.append(be)
    rep = HV // HK
    q, k = torch.stack(qs)[:, ::rep], torch.stack(ks)[:, ::rep]  # undo the head repeat: [T, HK, DK]
    v, g, be = torch.stack(vs), torch.stack(gs), torch.stack(bs)

    @nki.jit
    def k_cte(q, k, v, g, beta, mp, r):
        with private_shared_hbm():
            _o, rn = gdn_cte(q, k, v, g, beta, scale=DK ** -0.5, mask_pack=mp, recurrent_state=r)
        n = HV * DK * DV // 128
        out = nl.ndarray((128, n), dtype=nl.float32, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
        t = nl.ndarray((128, n), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=t, src=rn.reshape((128, n)))
        nisa.dma_copy(dst=out, src=t)
        return out

    r_cte = nki.simulate(k_cte)(bf(q.permute(1, 0, 2)[None]), bf(k.permute(1, 0, 2)[None]),
                                bf(v.permute(1, 0, 2)[None]), f32(g.T[None]), f32(be.T[None]),
                                build_mask_pack().astype(np.float32), f32(rec0[None]))
    dec_in = proj(w, torch.randn(1, D))
    outs = mixed_call(w, chunk_in, dec_in, conv0, rec0, torch.zeros(1, C, 3), torch.zeros(1, HV, DK, DV), chunk)
    return (np.asarray(r_cte, np.float32).reshape(HV, DK, DV), rec,
            f32(outs[3]).reshape(HV, DK, DV))


@pytest.mark.parametrize("chunk", [128, 1024])
def test_chunk_state_error_over_gdn_cte_floor(chunk):
    """The chunk state error is nkilib gdn_cte's floor plus a bounded engine share: gdn_cte alone on the
    golden's exact inputs vs the engine kernel, both against the fp32 golden."""
    r_cte, r_ref, r_eng = _cte_alone(weights(), chunk)
    e_cte, e_eng = rel_l2(r_cte, r_ref), rel_l2(r_eng, r_ref)
    print(f"chunk {chunk}: gdn_cte alone {e_cte:.2e}, engine {e_eng:.2e}, engine adds {e_eng - e_cte:.2e}")
    assert e_eng - e_cte < ENGINE_OVER_CTE, (e_cte, e_eng)
    assert e_eng < CHUNK_STATE_TOL[chunk]


def test_mixed_kernel_updates_chunk_state_in_place():
    """The chunk's recurrent state is an in/out buffer: nkilib gdn_cte documents ``recurrent_state`` as
    "OPTIONAL MUTABLE IN/OUT", and every engine state is updated in place (step.slot_store; the step
    and prefill programs pass gdn_chunk_body a gathered copy of the slot rows, so a slot is written only
    by slot_store). Contract: after the call the input buffer holds the new state, equal to the returned
    one, and differs from the old state. (Was test_mixed_kernel_does_not_change_its_inputs, which
    asserted the opposite and failed since validation; resolved 2026-12-14.)"""
    w = weights()
    conv_c, rec_c = warm_state(w, 100, seed=12)
    chunk_in, dec_in = proj(w, torch.randn(128, D)), proj(w, torch.randn(1, D))
    rec_in = rec_c.numpy().astype(np.float32)  # passed without a copy
    qc, zc, bc, ac = chunk_in
    qd, zd, bd, ad = dec_in
    outs = nki.simulate(gdn_mixed_mixer)(
        bf(qc), bf(zc), f32(bc), f32(ac), bf(qd), bf(zd), f32(bd), f32(ad), bf(w.conv_w), f32(w.dt_bias),
        f32(w.a_log), bf(w.norm_w), bf(conv_c), rec_in, bf(torch.zeros(1, C, 3)),
        f32(torch.zeros(1, HV, DK, DV)), build_mask_pack().astype(np.float32), np.array([[128]], np.int32), 128, 1, HK, HV, DK, DV)
    rn_c = np.asarray(outs[3], np.float32).reshape(HV, DK, DV)
    assert not np.array_equal(rn_c, rec_c.numpy()), "the chunk did not change the state"
    assert np.array_equal(rec_in.reshape(HV, DK, DV), rn_c), "input state buffer != returned new state"


@pytest.mark.parametrize("pad,n", [("junk", 100), ("zero", 100), ("junk", 2)])
def test_padded_chunk_leaves_state_of_real_tokens(pad, n):
    """A 128-token bucket holding a 100-token chunk: the carried states must be those of the 100 tokens.

    The engine pads a chunk to its bucket. Before the chunk-length input (T010) pad rows ran through
    the recurrence: junk pad gave state error 0.60, zero pad 0.24 (zero rows still decay the state:
    g = -exp(A_log) * softplus(dt_bias) is not 0). The kernel now zeroes g and beta on pad rows and
    takes the conv state from the last 3 real tokens.
    """
    w = weights()
    conv_c, rec_c = warm_state(w, 300, seed=8)
    chunk = 128  # n = 2: the new conv state keeps one row of the old state
    torch.manual_seed(5)
    x = torch.randn(chunk, D)
    if pad == "zero":
        x[n:] = 0
    chunk_in = proj(w, x)
    dec_in = proj(w, torch.randn(1, D))
    conv_d, rec_d = warm_state(w, 40, seed=9)
    real = tuple(t[:n] for t in chunk_in)
    y_ref, c_ref, r_ref = run_golden(w, *real, conv_c, rec_c, chunk_precision=True)
    yc, _, cn_c, rn_c, _, _ = mixed_call(w, chunk_in, dec_in, conv_c, rec_c, conv_d[None], rec_d[None], chunk, n)
    report("padded chunk y (real rows)", rel_l2(f32(yc)[:n], y_ref), OUT_TOL)
    report("padded chunk rec", rel_l2(f32(rn_c).reshape(HV, DK, DV), r_ref), STATE_TOL)
    assert np.array_equal(bf(f32(cn_c).reshape(C, 3)), bf(c_ref)), "padded chunk conv state"


@pytest.mark.parametrize("bsz", [1, 8])
def test_decode_rollout_256_steps(bsz):
    """256 decode steps for B rows, the kernel fed its own states; error must stay bounded."""
    w = weights()
    steps = 256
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
