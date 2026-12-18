"""The mixed step program (kernels/mixed_step.py): one prefill chunk + B decode rows in one NEFF, in
``nki.multi_rank_simulate`` against a composed golden. Same sizing as test_prefill.py (TP=2, 128 experts,
real per-rank shapes otherwise): a 256-row bucket with n=200 real chunk tokens continuing a 128-token
prefix / warm DeltaNet slot, plus B=2 decode rows, each with its own 64-token prefix and warm state.

Checks: the hidden-state change of the real chunk rows and of the decode rows, every carried DeltaNet
state (chunk slot and both decode slots), the new K/V rows (chunk and decode), and the next tokens of
the last real chunk row and the decode rows. Router near-tie rows are excluded (T011).
"""
import os
import warnings

import numpy as np
import pytest

nki = pytest.importorskip("nki", reason="needs NKI")
pytest.importorskip("nkilib", reason="needs nkilib")
torch = pytest.importorskip("torch")

from engines.qwen3_6_35b_a3b.tests import test_prefill as TP_
from engines.qwen3_6_35b_a3b.tests.test_prefill import (
    CHUNK,
    CONV,
    DK,
    DV,
    HD,
    HQ,
    HV,
    N_REAL,
    PRIOR,
    SCRATCH,
    SLOT,
    TPS,
    D,
    Model,
    V,
    bf,
    dh_tol,
    f32,
    moe_golden,
    rbf,
)
from engines.qwen3_6_35b_a3b.tests.test_step import norm_1p_head, rms1p, rope
from engines.qwen3_6_35b_a3b.tests.test_validate_gdn import (
    proj,
    rel_l2,
    run_golden,
    step_golden,
    warm_state,
)

warnings.filterwarnings("ignore")
B, PRIOR_D = 2, 64
D_SLOTS = [1, 2]                                    # decode rows' DeltaNet state slots (chunk: SLOT = 3)
# decode prefixes as the engine sends them: whole 32-row pages (row = page * 32 + p % 32); row 1's two
# pages out of order, so the kernel's page indirection is exercised. Away from the chunk's new rows.
D_PRIOR = [np.arange(352, 352 + PRIOR_D, dtype=np.int32),
           np.concatenate([np.arange(448, 480), np.arange(384, 416)]).astype(np.int32)]
# each decode row's new K/V slot: position PRIOR_D = 64 is offset 0 of the row's third page (13 / 15, free
# pages; the ragged kernel reads it back through the page table)
D_NEW = [416, 480]
D_TABLES = np.array([[11, 12, 13], [14, 12, 15]], np.int32)  # decode page tables (D_PRIOR's pages, then D_NEW's)
OUT_TOL, STATE_TOL = 1e-2, 1e-2
IMPL = os.environ.get("USMITH_Q36_MIXED", "ragged")


class Checks:
    """Every check prints; the test fails at the end with all failures (one bad number rarely explains
    itself without the others)."""
    def __init__(self):
        self.bad = []

    def __call__(self, name, err, tol):
        print(f"{name}: rel L2 {err:.2e} (bound {tol:.0e})")
        if not err < tol:
            self.bad.append(f"{name}: {err:.3e} >= {tol:.0e}")


def decode_states(m):
    """Per layer, per rank, per decode row: a warm (conv, rec) state of its own history."""
    for i, L in enumerate(m.layers):
        if L["kind"] == "g":
            L["dstate"] = [[warm_state(L["gdn"][r][0], 40 + 13 * b, seed=800 + 20 * i + 3 * r + b)
                            for b in range(B)] for r in range(TPS)]


def golden(m, tokens_c, tokens_d, moe=True):
    n = N_REAL
    hc, hd = m.embed[tokens_c[:n].long()], m.embed[tokens_d.long()]
    cc, sc = m.cos[PRIOR:PRIOR + n], m.sin[PRIOR:PRIOR + n]
    cd, sd = m.cos[PRIOR_D].expand(B, -1), m.sin[PRIOR_D].expand(B, -1)
    h0c, h0d = hc, hd
    ok = np.ones(n + B, bool)
    states, rows = [], []
    for L in m.layers:
        xc, xd = rms1p(hc, L["ln1"]), rms1p(hd, L["ln1"])
        pc, pd = torch.zeros(n, D), torch.zeros(B, D)
        if L["kind"] == "g":
            st = []
            for r in range(TPS):
                w, _w_in, w_out = L["gdn"][r]
                conv, rec = L["state"][r]
                yc, cn, rn = run_golden(w, *proj(w, xc), conv, rec, chunk_precision=True)
                pc = rbf(pc + rbf(rbf(yc.reshape(n, -1)) @ w_out))
                dq, dz, db, da = proj(w, xd)
                ys, ds = [], []
                for b in range(B):
                    y, c2, r2 = step_golden(w, dq[b], dz[b], db[b], da[b], *L["dstate"][r][b])
                    ys.append(y), ds.append((rbf(c2), r2))
                pd = rbf(pd + rbf(rbf(torch.stack(ys)) @ w_out))
                st.append(((rbf(cn), rn), ds))
            states.append(st)
            rows.append(None)
        else:
            rr = []
            for r in range(TPS):
                w_qkv, qn, kn, w_o = L["attn"][r]
                kcache, vcache = L["cache"][r]
                out = []
                for x, cos, sin, priors, causal in ((xc, cc, sc, [np.arange(PRIOR)] * n, True),
                                                    (xd, cd, sd, D_PRIOR, False)):
                    p = rbf(x @ w_qkv)
                    t_n = x.shape[0]
                    qg = p[:, :HQ * 2 * HD].reshape(t_n, HQ, 2, HD)
                    q = rbf(rope(norm_1p_head(qg[:, :, 0], qn), cos[:, None], sin[:, None]))
                    k = rbf(rope(norm_1p_head(p[:, HQ * 2 * HD:HQ * 2 * HD + HD], kn), cos, sin))
                    v = p[:, HQ * 2 * HD + HD:]
                    ys = []
                    for t in range(t_n):
                        pi = torch.from_numpy(priors[t]).long()
                        K = torch.cat([kcache[pi], k[:t + 1] if causal else k[t:t + 1]])
                        Vv = torch.cat([vcache[pi], v[:t + 1] if causal else v[t:t + 1]])
                        att = torch.softmax((q[t] @ K.T) * HD ** -0.5, dim=-1) @ Vv
                        ys.append(rbf((att * torch.sigmoid(qg[t, :, 1])).reshape(-1)))
                    out.append((rbf(torch.stack(ys) @ w_o), k, v))
                pc, pd = rbf(pc + out[0][0]), rbf(pd + out[1][0])
                rr.append(((out[0][1], out[0][2]), (out[1][1], out[1][2])))
            rows.append(rr)
            states.append(None)
        hc, hd = rbf(hc + rbf(pc)), rbf(hd + rbf(pd))
        if moe:
            y, clear = moe_golden(torch.cat([rms1p(hc, L["ln2"]), rms1p(hd, L["ln2"])]), L)
            ok &= clear
            hc, hd = rbf(hc + rbf(y[:n])), rbf(hd + rbf(y[n:]))
    xl = rms1p(torch.cat([hc[n - 1:n], hd]), m.final_norm)
    logits = torch.cat([xl @ m.lm_head[r] for r in range(TPS)], dim=1)
    return logits, (h0c, hc, h0d, hd), states, rows, ok


def rank_inputs(m, r, tokens_c, tokens_d, moe=True):
    from nkilib.experimental.gdn.gdn_cte_utils import build_mask_pack
    slots_c = np.full(CHUNK, SCRATCH, np.int32)
    slots_c[:N_REAL] = np.arange(PRIOR, PRIOR + N_REAL)
    a = [tokens_c.numpy().astype(np.int32), np.arange(PRIOR, PRIOR + CHUNK, dtype=np.int32),
         np.array([[N_REAL]], np.int32), slots_c, np.arange(PRIOR, dtype=np.int32), np.array([PRIOR], np.int32),
         np.array([SLOT], np.int32), build_mask_pack().astype(np.float32),
         tokens_d.numpy().astype(np.int32), np.full(B, PRIOR_D, np.int32), np.array(D_NEW, np.int32),
         np.stack(D_PRIOR), np.full(B, PRIOR_D, np.int32), np.array(D_SLOTS, np.int32),
         bf(m.embed), f32(m.cos), f32(m.sin)]
    if IMPL == "ragged" and "a" in m.kinds:  # the chunk's page table (rows 0..PRIOR + CHUNK) and the decode rows'
        a += [np.arange((PRIOR + CHUNK) // 32, dtype=np.int32).reshape(1, -1), D_TABLES]
    a += [f32(m.final_norm), bf(m.lm_head[r]), np.full((1, 1), r * (V // TPS), np.float32)]
    base = TP_.rank_inputs(m, r, tokens_c)
    weights_states = base[14:]  # test_prefill's layout: 14 prefill/head inputs, then weights + states
    nw = sum((7 if L["kind"] == "g" else 5) + 8 for L in m.layers)
    weights_, states = weights_states[:nw], weights_states[nw:]
    if not moe:  # no MoE blocks in the program: 1 x 1 placeholders for their (still declared) weights
        weights_, j = list(weights_), 0
        for L in m.layers:
            j += 7 if L["kind"] == "g" else 5
            weights_[j:j + 8] = [np.zeros((1, 1), w.dtype) for w in weights_[j:j + 8]]
            j += 8
    for k, L in enumerate(m.layers):  # states are [conv, rec] or [k_cache, v_cache] per layer
        if L["kind"] == "g":
            cs, rs = states[2 * k].copy(), states[2 * k + 1].copy()
            for b in range(B):
                conv, rec = L["dstate"][r][b]
                cs[D_SLOTS[b]] = bf(conv.reshape(CONV, 3))
                rs[D_SLOTS[b]] = f32(rec.reshape(HV, DK, DV))
            states[2 * k], states[2 * k + 1] = cs, rs
    return a + weights_ + states


@pytest.mark.parametrize("kinds", [("g",), ("a",)])
def test_mixed_step(kinds, tmp_path):
    check_mixed_step(kinds, tmp_path, moe=True)


@pytest.mark.parametrize("kinds", [("g",), ("a",)])
def test_mixed_step_mixers(kinds, tmp_path):
    """The mixers, all-reduces and the head of the mixed program without its MoE blocks (``skip_moe``):
    test_mixed_step's 128-expert weights alone outlast a 60 s simulator budget on a small CPU host."""
    check_mixed_step(kinds, tmp_path, moe=False)


def check_mixed_step(kinds, tmp_path, moe):
    from engines.qwen3_6_35b_a3b.kernels.mixed_step import load_mixed
    m = Model(list(kinds))
    decode_states(m)
    torch.manual_seed(42)
    tokens_c = torch.randint(0, V, (CHUNK,), dtype=torch.int32)
    tokens_d = torch.randint(0, V, (B,), dtype=torch.int32)
    kernel = load_mixed(m.kinds, CHUNK, B, PRIOR, PRIOR_D, tmp_path, tp=TPS, impl=IMPL, skip_moe=not moe)
    per_rank = [(tuple(rank_inputs(m, r, tokens_c, tokens_d, moe)), {}) for r in range(TPS)]
    outs = nki.multi_rank_simulate(kernel, world_size=TPS, per_rank_inputs=per_rank)
    logits, (h0c, hc, h0d, hd), states, rows, ok = golden(m, tokens_c, tokens_d, moe)
    assert len(m.kinds) == 1, "near-tie row exclusion assumes the MoE is the last op"
    assert ok.mean() > 0.9, f"too many router near-ties ({int((~ok).sum())} rows)"
    okc, okd = ok[:N_REAL], ok[N_REAL:]
    report = Checks()

    for r in range(TPS):
        nt = np.asarray(outs[r][0]).reshape(-1).astype(np.int64)
        gc = np.asarray(outs[r][1]).astype(np.float32)[:N_REAL]
        gd = np.asarray(outs[r][2]).astype(np.float32)
        report(f"rank {r} chunk h - embed", rel_l2((gc - f32(h0c))[okc], f32(hc - h0c)[okc]),
               dh_tol(f32(hc)[okc], f32(hc - h0c)[okc]))
        for b in range(B):
            if okd[b]:
                report(f"rank {r} decode row {b} h - embed", rel_l2(gd[b] - f32(h0d[b]), f32(hd[b] - h0d[b])),
                       dh_tol(f32(hd[b]), f32(hd[b] - h0d[b])))
        for j, row_ok in enumerate([okc[-1], *okd]):
            top2 = torch.topk(logits[j], 2).values
            if row_ok and float(top2[0] - top2[1]) > 1e-2 * float(top2[0].abs()):
                assert nt[j] == int(torch.argmax(logits[j])), (j, nt[j], int(torch.argmax(logits[j])))
        st = list(outs[r][3:])
        for L, s, rw in zip(m.layers, states, rows):
            a, b_ = np.asarray(st.pop(0), np.float32), np.asarray(st.pop(0), np.float32)
            if L["kind"] == "g":
                (cn, rn), ds = s[r]
                report(f"rank {r} chunk conv", rel_l2(a[SLOT], f32(cn.reshape(CONV, 3))), 5e-3)
                report(f"rank {r} chunk rec", rel_l2(b_[SLOT], f32(rn.reshape(HV, DK, DV))), STATE_TOL)
                for bi in range(B):
                    report(f"rank {r} decode {bi} conv", rel_l2(a[D_SLOTS[bi]], f32(ds[bi][0].reshape(CONV, 3))), 5e-3)
                    report(f"rank {r} decode {bi} rec",
                           rel_l2(b_[D_SLOTS[bi]], f32(ds[bi][1].reshape(HV, DK, DV))), STATE_TOL)
                assert np.array_equal(a[0], np.asarray(per_rank[r][0][-2], np.float32)[0]), "untouched slot 0 changed"
            else:
                (kc, vc), (kd, vd) = rw[r]
                report(f"rank {r} chunk K rows", rel_l2(a[PRIOR:PRIOR + N_REAL], f32(kc)), OUT_TOL)
                report(f"rank {r} chunk V rows", rel_l2(b_[PRIOR:PRIOR + N_REAL], f32(vc)), OUT_TOL)
                report(f"rank {r} decode K rows", rel_l2(a[D_NEW], f32(kd)), OUT_TOL)
                report(f"rank {r} decode V rows", rel_l2(b_[D_NEW], f32(vd)), OUT_TOL)
    assert not report.bad, report.bad
