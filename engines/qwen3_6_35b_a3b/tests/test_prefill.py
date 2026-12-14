"""The prefill step program (kernels/prefill.py) in ``nki.multi_rank_simulate`` against a composed golden.

Sized for the 1 GB CPU box: TP=2 ranks and 128 experts (the MoE kernels are generic in E; every other
per-rank shape is the real TP8 one: hidden 2048, DeltaNet 2/4 heads of 128, attention 2 q + 1 KV head of
256). One sequence, a 256-token bucket holding n=200 real tokens (pad rows must be inert), continuing a
128-token prefix (attention) or a warm DeltaNet state (at slot 3 of 4, junk elsewhere).

Checks: the hidden-state change over the real rows, the carried DeltaNet states, the new K/V cache rows,
and the next token from the last real row. The router is peaked (std 0.2) and the golden asserts an
8th/9th gap so expert choice is determined (T011).
"""
import warnings

import numpy as np
import pytest

nki = pytest.importorskip("nki", reason="needs NKI")
pytest.importorskip("nkilib", reason="needs nkilib")
torch = pytest.importorskip("torch")

import ml_dtypes  # noqa: E402

from engines.qwen3_6_35b_a3b.ref_common import rope_cos_sin  # noqa: E402
from engines.qwen3_6_35b_a3b.tests.test_step import (  # noqa: E402
    attn_rank,
    gdn_rank,
    norm1p,
    norm_1p_head,
    rms1p,
    rope,
    silu,
)
from engines.qwen3_6_35b_a3b.tests.test_validate_gdn import proj, rel_l2, run_golden, warm_state  # noqa: E402

warnings.filterwarnings("ignore")
TPS, D = 2, 2048
HV, DK, DV, CONV = 4, 128, 128, 1024
HQ, HD, ROT = 2, 256, 64
E, TOPK, IE = 128, 8, 64
V, MAX_POS, SLOTS, SCRATCH = 4096, 512, 512, 511
CHUNK, N_REAL, PRIOR = 256, 200, 128
STATE_SLOTS, SLOT = 4, 3
OUT_TOL, STATE_TOL = 1e-2, 1e-2
BF = ml_dtypes.bfloat16


def bf(a):
    if hasattr(a, "detach"):
        a = a.detach().float().numpy()
    return np.asarray(a, dtype=np.float32).astype(BF)


def f32(x):
    return np.array(x.detach().float().numpy() if hasattr(x, "detach") else x, dtype=np.float32, copy=True)


def rbf(t):
    return t.to(torch.bfloat16).float()


class Model:
    def __init__(self, kinds, seed=0):
        self.kinds = kinds
        gen = torch.Generator().manual_seed(seed)
        rng = np.random.default_rng(seed)
        self.embed = rbf(torch.randn(V, D, generator=gen) * 0.5)
        self.final_norm = norm1p(gen)
        self.lm_head = [rbf(torch.randn(D, V // TPS, generator=gen) * 0.02) for _ in range(TPS)]
        c, s = rope_cos_sin(torch.arange(MAX_POS), ROT, 1e7)
        self.cos, self.sin = c[:, :ROT // 2].contiguous(), s[:, :ROT // 2].contiguous()
        self.layers = []
        for i, kind in enumerate(kinds):
            L = {"kind": kind, "ln1": norm1p(gen), "ln2": norm1p(gen),
                 "router": rbf(torch.randn(D, E, generator=gen) * 0.2),
                 "sgate": (torch.randn(1, D, generator=gen) * 0.02).float(),
                 # bf16 numpy only (memory): [E + 1] with the shared expert last
                 "moe": [((rng.standard_normal((E + 1, D, 2, IE), np.float32) * 0.02).astype(BF),
                          (rng.standard_normal((E + 1, IE, D), np.float32) * 0.02).astype(BF)) for _ in range(TPS)]}
            if kind == "g":
                L["gdn"] = [gdn_rank(100 * i + r) for r in range(TPS)]
                L["state"] = [warm_state(L["gdn"][r][0], 60 + 7 * r, seed=700 + 10 * i + r) for r in range(TPS)]
            else:
                L["attn"] = [attn_rank(gen) for _ in range(TPS)]
                kv = (rbf(torch.randn(SLOTS, HD, generator=gen)), rbf(torch.randn(SLOTS, HD, generator=gen) * 0.5))
                L["cache"] = [kv for _ in range(TPS)]  # one KV head, replicated
            self.layers.append(L)


def moe_golden(xn, L):
    n = xn.shape[0]
    probs = torch.softmax(xn @ L["router"], dim=-1)
    top = probs.topk(TOPK + 1, dim=-1)
    gap = (top.values[:, TOPK - 1] - top.values[:, TOPK]) / top.values[:, TOPK - 1]
    clear = (gap > 0.005).numpy()  # a near-tie can flip between bf16 and fp32 (T011): that row is not determined
    print(f"router 8th/9th min relative gap {float(gap.min()):.4f}, near-tie rows {int((~clear).sum())}")
    val = top.values[:, :TOPK] / top.values[:, :TOPK].sum(-1, keepdim=True)
    idx = top.indices[:, :TOPK]
    sg = torch.sigmoid(xn @ L["sgate"][0])
    part = torch.zeros(n, D)
    for r in range(TPS):
        w_gu, w_d = L["moe"][r]
        out = torch.zeros(n, D)
        for e in range(E + 1):
            if e < E:
                rows, js = torch.nonzero(idx == e, as_tuple=True)
                if len(rows) == 0:
                    continue
                wt = val[rows, js]
            else:
                rows, wt = torch.arange(n), sg
            gu = xn[rows] @ torch.from_numpy(w_gu[e].astype(np.float32)).reshape(D, 2 * IE)
            out[rows] += ((silu(gu[:, :IE]) * gu[:, IE:]) @ torch.from_numpy(w_d[e].astype(np.float32))) * wt[:, None]
        part = rbf(part + rbf(out))
    return part, clear


def golden(m, tokens):
    """Real rows only. Returns (logits of the last real row, h per layer boundary, states, new K/V rows)."""
    n = N_REAL
    h = m.embed[tokens[:n].long()]
    pos = torch.arange(PRIOR, PRIOR + n)
    cos, sin = m.cos[pos], m.sin[pos]
    hs, states, rows = [h], [], []
    ok = np.ones(n, bool)
    for L in m.layers:
        xn = rms1p(h, L["ln1"])
        part = torch.zeros(n, D)
        if L["kind"] == "g":
            st = []
            for r in range(TPS):
                w, _w_in, w_out = L["gdn"][r]
                conv, rec = L["state"][r]
                qkv, z, b, a = proj(w, xn)
                y, cn, rn = run_golden(w, qkv, z, b, a, conv, rec, chunk_precision=True)
                part = rbf(part + rbf(rbf(y.reshape(n, -1)) @ w_out))
                st.append((rbf(cn), rn))
            states.append(st)
            rows.append(None)
        else:
            nk = []
            for r in range(TPS):
                w_qkv, qn, kn, w_o = L["attn"][r]
                kc, vc = L["cache"][r]
                p = rbf(xn @ w_qkv)
                qg = p[:, :HQ * 2 * HD].reshape(n, HQ, 2, HD)
                q = rbf(rope(norm_1p_head(qg[:, :, 0], qn), cos[:, None], sin[:, None]))
                gate = qg[:, :, 1]
                k = rbf(rope(norm_1p_head(p[:, HQ * 2 * HD:HQ * 2 * HD + HD], kn), cos, sin))
                v = p[:, HQ * 2 * HD + HD:]
                ys = []
                for t in range(n):
                    K = torch.cat([kc[:PRIOR], k[:t + 1]])
                    Vv = torch.cat([vc[:PRIOR], v[:t + 1]])
                    att = torch.softmax((q[t] @ K.T) * HD ** -0.5, dim=-1) @ Vv
                    ys.append(rbf((att * torch.sigmoid(gate[t])).reshape(-1)))
                part = rbf(part + rbf(torch.stack(ys) @ w_o))
                nk.append((k, v))
            rows.append(nk)
            states.append(None)
        h = rbf(h + rbf(part))
        moe, clear = moe_golden(rms1p(h, L["ln2"]), L)
        ok &= clear  # one layer per test: the MoE is the last op, so a near-tie only touches its own row
        h = rbf(h + rbf(moe))
        hs.append(h)
    xl = rms1p(h[n - 1:n], m.final_norm)
    logits = torch.cat([xl @ m.lm_head[r] for r in range(TPS)], dim=1)
    return logits[0], hs, states, rows, ok


def rank_inputs(m, r, tokens):
    from nkilib.experimental.gdn.gdn_cte_utils import build_mask_pack
    slots = np.full(CHUNK, SCRATCH, np.int32)
    slots[:N_REAL] = np.arange(PRIOR, PRIOR + N_REAL)
    a = [tokens.numpy().astype(np.int32), np.arange(PRIOR, PRIOR + CHUNK, dtype=np.int32),
         np.array([[N_REAL]], np.int32), bf(m.embed), f32(m.cos), f32(m.sin), slots,
         np.arange(PRIOR, dtype=np.int32), np.array([PRIOR], np.int32), np.array([SLOT], np.int32),
         build_mask_pack().astype(np.float32),
         f32(m.final_norm), bf(m.lm_head[r]), np.full((1, 1), r * (V // TPS), np.float32)]
    weights_, states = [], []
    for L in m.layers:
        if L["kind"] == "g":
            w, w_in, w_out = L["gdn"][r]
            weights_ += [f32(L["ln1"]), bf(w_in), bf(w.conv_w), f32(w.dt_bias), f32(w.a_log), bf(w.norm_w), bf(w_out)]
            conv, rec = L["state"][r]
            gen = torch.Generator().manual_seed(900 + r)
            cs = rbf(torch.randn(STATE_SLOTS, CONV, 3, generator=gen))
            rs = torch.randn(STATE_SLOTS, HV, DK, DV, generator=gen)
            cs[SLOT], rs[SLOT] = conv.reshape(CONV, 3), rec.reshape(HV, DK, DV)
            states += [bf(cs), f32(rs)]
        else:
            w_qkv, qn, kn, w_o = L["attn"][r]
            weights_ += [f32(L["ln1"]), bf(w_qkv), bf(qn), bf(kn), bf(w_o)]
            kc, vc = L["cache"][r]
            states += [bf(kc), bf(vc)]
        w_gu, w_d = L["moe"][r]
        weights_ += [f32(L["ln2"]), bf(L["router"]), np.zeros((1, E), np.float32), w_gu[:E], w_d[:E],
                     w_gu[E].reshape(D, 2 * IE), w_d[E], f32(L["sgate"])]
    return a + weights_ + states


def dh_tol(h, dh):
    """Bound for rel L2 of the residual change dh = h - embed. h is stored in bf16 after each residual
    add, so kernel and golden round it independently: ~one bf16 ulp of |h| per row, i.e. a floor of
    2^-8 * |h| / |dh| on the relative error of dh. A layer whose update is small next to its input
    (attention here: |h|/|dh| up to ~5) sits near 1e-2 from rounding alone; measured 2026-12-14, the
    attention output itself is within 2.6e-3. Bound: OUT_TOL + that floor."""
    return OUT_TOL + 2.0 ** -8 * float(np.linalg.norm(h) / np.linalg.norm(dh))


def report(name, err, tol):
    print(f"{name}: rel L2 {err:.2e} (bound {tol:.0e})")
    assert err < tol, f"{name}: rel L2 {err:.3e} >= {tol:.0e}"


@pytest.mark.parametrize("kinds", [("g",), ("a",)])
def test_prefill_step(kinds, tmp_path):
    from engines.qwen3_6_35b_a3b.kernels.prefill import load_prefill
    m = Model(list(kinds))
    torch.manual_seed(42)
    tokens = torch.randint(0, V, (CHUNK,), dtype=torch.int32)
    kernel = load_prefill(m.kinds, CHUNK, PRIOR, tmp_path, tp=TPS)
    per_rank = [(tuple(rank_inputs(m, r, tokens)), {}) for r in range(TPS)]
    outs = nki.multi_rank_simulate(kernel, world_size=TPS, per_rank_inputs=per_rank)
    logits, hs, states, rows, ok = golden(m, tokens)
    assert len(m.kinds) == 1, "near-tie row exclusion assumes the MoE is the last op"
    assert ok.mean() > 0.95, f"too many router near-ties ({int((~ok).sum())} rows)"

    for r in range(TPS):
        nt, h = int(np.asarray(outs[r][0]).reshape(-1)[0]), np.asarray(outs[r][1]).astype(np.float32)
        dh, ref = (h[:N_REAL] - f32(hs[0]))[ok], f32(hs[-1] - hs[0])[ok]
        row = np.linalg.norm(dh - ref, axis=1) / np.linalg.norm(ref, axis=1)
        print(f"rank {r} per-row rel err: median {np.median(row):.2e}, max {row.max():.2e} at row {row.argmax()}, "
              f"rows > 3e-2: {int((row > 3e-2).sum())}")
        report(f"rank {r} h - embed (real rows)", rel_l2(dh, ref), dh_tol(f32(hs[-1])[ok], ref))
        top2 = torch.topk(logits, 2).values
        if ok[-1] and float(top2[0] - top2[1]) > 1e-2 * float(top2[0].abs()):
            assert nt == int(torch.argmax(logits)), (nt, int(torch.argmax(logits)))
        st = list(outs[r][2:])
        for L, s, rw in zip(m.layers, states, rows):
            a, b = st.pop(0), st.pop(0)
            if L["kind"] == "g":
                cn, rn = s[r]
                # raw qkv of the last 3 real tokens, out of the kernel's GEMM: a different fp32 accumulation
                # order can round an element to the neighbouring bf16 value, so not bit-exact here
                got, ref = np.asarray(a, np.float32)[SLOT], f32(cn.reshape(CONV, 3))
                print(f"rank {r} conv state: {int((bf(got) != bf(ref)).sum())} of {ref.size} elements differ")
                report(f"rank {r} conv state", rel_l2(got, ref), 5e-3)
                report(f"rank {r} rec state", rel_l2(np.asarray(b, np.float32)[SLOT], f32(rn.reshape(HV, DK, DV))), STATE_TOL)
            else:
                k, v = rw[r]
                report(f"rank {r} new K rows", rel_l2(np.asarray(a, np.float32)[PRIOR:PRIOR + N_REAL], f32(k)), OUT_TOL)
                report(f"rank {r} new V rows", rel_l2(np.asarray(b, np.float32)[PRIOR:PRIOR + N_REAL], f32(v)), OUT_TOL)
