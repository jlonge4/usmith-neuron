"""The mixed step's single DeltaNet pass (``gdn_ragged_body``: one conv over [chunk | decode segments], the
chunk's gdn_cte and the decode rows' recurrent step from their slots) against the token-by-token fp32
golden of test_validate_gdn, in the NKI simulator, at the real TP8 per-rank shapes (Hk=2, Hv=4, Dk=Dv=128,
conv 1024 channels, K=4).

Every carried state is warm (a golden run over its own history), decode rows use distinct non-identity
slots of a slot tensor, and the slots no row owns must come back unchanged. A decode row that read a
neighbour's segment or the chunk's tail in the shared conv fails its conv-state and y checks.
"""
import os
import warnings

import numpy as np
import pytest

nki = pytest.importorskip("nki", reason="needs NKI")
pytest.importorskip("nkilib", reason="needs nkilib")
torch = pytest.importorskip("torch")

from nkilib.experimental.gdn.gdn_cte_utils import build_mask_pack

from engines.qwen3_6_35b_a3b.kernels.mixed_gdn import gdn_ragged_mixer
from engines.qwen3_6_35b_a3b.tests.test_validate_gdn import (
    CHUNK_STATE_TOL,
    DK,
    DV,
    HK,
    HV,
    OUT_TOL,
    STATE_TOL,
    C,
    D,
    bf,
    f32,
    proj,
    rbf,
    rel_l2,
    report,
    run_golden,
    step_golden,
    warm_state,
    weights,
)

warnings.filterwarnings("ignore")
N_SLOTS = 20  # > 2 * B + 1: the decode slots N_SLOTS - 1 - 2i stay in range at B = 8


def run(chunk, n, bsz, seed=4):
    w = weights()
    conv_c, rec_c = warm_state(w, 300, seed=7)
    dec = [warm_state(w, 40 + 13 * i, seed=300 + i) for i in range(bsz)]
    slots = np.array([N_SLOTS - 1 - 2 * i for i in range(bsz)], np.int32)  # 19, 17, 15, ...: not the identity
    rng = np.random.default_rng(seed)
    rec_slots = rng.standard_normal((N_SLOTS, HV, DK, DV)).astype(np.float32)  # other slots: junk, must survive
    for i in range(bsz):
        rec_slots[slots[i]] = f32(dec[i][1])
    conv_d = torch.stack([s[0] for s in dec])
    torch.manual_seed(seed)
    chunk_in = proj(w, torch.randn(chunk, D))
    dec_in = proj(w, torch.randn(bsz, D))
    qc, zc, bc, ac = chunk_in
    qd, zd, bd, ad = dec_in
    before = rec_slots.copy()
    yc, yd, cn_c, rn_c, cn_d, rs = nki.simulate(gdn_ragged_mixer)(
        bf(qc), bf(zc), f32(bc), f32(ac), bf(qd), bf(zd), f32(bd), f32(ad),
        bf(w.conv_w), f32(w.dt_bias), f32(w.a_log), bf(w.norm_w),
        bf(conv_c), f32(rec_c[None]), bf(conv_d), rec_slots, slots,
        build_mask_pack().astype(np.float32), np.array([[n]], np.int32), chunk, bsz, HK, HV, DK, DV)
    real = tuple(t[:n] for t in chunk_in)
    y_ref, c_ref, r_ref = run_golden(w, *real, conv_c, rec_c, chunk_precision=True)
    report(f"chunk {chunk} (real {n}) y", rel_l2(f32(yc)[:n], y_ref), OUT_TOL)
    report(f"chunk {chunk} rec", rel_l2(f32(rn_c).reshape(HV, DK, DV), r_ref), CHUNK_STATE_TOL.get(chunk, STATE_TOL))
    assert np.array_equal(bf(f32(cn_c).reshape(C, 3)), bf(c_ref)), "chunk conv state"
    rs = np.asarray(rs, np.float32)
    for i in range(bsz):
        y_r, c_r, r_r = step_golden(w, qd[i], zd[i], bd[i], ad[i], conv_d[i], dec[i][1])
        report(f"decode row {i} y", rel_l2(f32(yd)[i], y_r), OUT_TOL)
        report(f"decode row {i} rec (slot {slots[i]})", rel_l2(rs[slots[i]], r_r), STATE_TOL)
        assert np.array_equal(bf(f32(cn_d)[i]), bf(c_r)), f"decode row {i} conv state"
    others = np.setdiff1d(np.arange(N_SLOTS), slots)
    assert np.array_equal(rs[others], before[others]), "a slot no row owns changed"


@pytest.mark.parametrize("chunk,n,bsz", [(128, 128, 8), (128, 100, 2), (128, 2, 1), (256, 200, 3)],
                         ids=["c128_b8", "pad100_b2", "pad2_b1", "c256_pad200_b3"])
def test_ragged_gdn(chunk, n, bsz):
    """``pad2_b1``: the chunk's new conv state keeps one row of its old state."""
    run(chunk, n, bsz)


@pytest.mark.skipif(os.environ.get("USMITH_SIM_ROLLOUT") != "1",
                    reason="256 simulator calls (~4 s each): set USMITH_SIM_ROLLOUT=1, no 60 s timeout")
def test_ragged_gdn_rollout_256_steps():
    """256 mixed steps: each a 128-token chunk continuing one sequence plus B = 2 decode rows, every state
    (chunk conv/rec, decode conv rows, decode slots) fed back from the kernel's own outputs; the golden
    carries its own. Errors must stay bounded and not grow (CLAUDE.md: stateful kernels, 256-step rollout)."""
    w = weights()
    steps, chunk, bsz = int(os.environ.get("USMITH_SIM_ROLLOUT_STEPS", "256")), 128, 2
    conv_c, rec_c = warm_state(w, 64, seed=7)
    dec = [warm_state(w, 32 + 9 * i, seed=300 + i) for i in range(bsz)]
    slots = np.array([5, 2], np.int32)
    rec_slots = np.zeros((8, HV, DK, DV), np.float32)
    for i in range(bsz):
        rec_slots[slots[i]] = f32(dec[i][1])
    kc_c, kr_c, kc_d = conv_c, rec_c, torch.stack([s[0] for s in dec])
    gc_c, gr_c = conv_c, rec_c.clone()
    gc_d, gr_d = kc_d.clone(), torch.stack([s[1] for s in dec])
    torch.manual_seed(6)
    errs = {"chunk y": [], "chunk rec": [], "decode y": [], "decode rec": []}
    for _ in range(steps):
        qc, zc, bc, ac = proj(w, torch.randn(chunk, D))
        qd, zd, bd, ad = proj(w, torch.randn(bsz, D))
        yc, yd, cn_c, rn_c, cn_d, rs = nki.simulate(gdn_ragged_mixer)(
            bf(qc), bf(zc), f32(bc), f32(ac), bf(qd), bf(zd), f32(bd), f32(ad),
            bf(w.conv_w), f32(w.dt_bias), f32(w.a_log), bf(w.norm_w),
            bf(kc_c), f32(kr_c[None]), bf(kc_d), rec_slots, slots,
            build_mask_pack().astype(np.float32), np.array([[chunk]], np.int32), chunk, bsz, HK, HV, DK, DV)
        kc_c = torch.from_numpy(f32(cn_c).reshape(C, 3))
        kr_c = torch.from_numpy(f32(rn_c).reshape(HV, DK, DV))
        kc_d = torch.from_numpy(f32(cn_d).reshape(bsz, C, 3))
        rec_slots = np.asarray(rs, np.float32).copy()
        y_ref, gc_c, gr_c = run_golden(w, qc, zc, bc, ac, gc_c, gr_c, chunk_precision=True)
        gc_c = rbf(gc_c)
        ref = [step_golden(w, qd[i], zd[i], bd[i], ad[i], gc_d[i], gr_d[i]) for i in range(bsz)]
        gc_d = rbf(torch.stack([r[1] for r in ref]))
        gr_d = torch.stack([r[2] for r in ref])
        errs["chunk y"].append(rel_l2(yc, y_ref))
        errs["chunk rec"].append(rel_l2(kr_c, gr_c))
        errs["decode y"].append(rel_l2(yd, torch.stack([r[0] for r in ref])))
        errs["decode rec"].append(rel_l2(rec_slots[slots], gr_d))
    q = steps // 4
    for name, e in errs.items():
        early, late = float(np.mean(e[q:2 * q])), float(np.mean(e[-q:]))
        print(f"{name}: first {np.mean(e[:q]):.2e} last {late:.2e} max {max(e):.2e}; "
              f"growth (last/second quarter) {late / max(early, 1e-30):.2f}x")
        # the chunk state is a chained scan of 128-token chunks: test_validate_gdn's long-scan bound (1024 tokens,
        # gdn_cte floor plus the engine's share; the chunk path is the prefill program's code)
        bound = OUT_TOL if name.endswith(" y") else (CHUNK_STATE_TOL[1024] if name == "chunk rec" else STATE_TOL)
        assert max(e[q:]) < bound, (name, max(e[q:]))
        assert late / max(early, 1e-30) < 2.0, f"{name}: error still growing"
