"""The TP8 decode step kernel (kernels/step.py) against a golden composed from the layer goldens.

Eight ranks run in ``nki.multi_rank_simulate``, so the all-reduces and the head's all-gather are real
collectives. Each rank gets its own random shard of every weight (the golden sums the rank partials,
which is the full model with those shards concatenated). The golden is fp32 and rounds to bf16 where
the kernel stores bf16, so the bounds can be tight:

* each layer's change to the hidden state (h_out - h_in), relative L2 < 1e-2;
* the DeltaNet recurrent state < 5e-3 and the conv state exact (bf16), the new K/V cache rows < 1e-2;
* the next token equals the golden argmax unless the golden top-2 logits are within the kernel's
  logit error.

Layer kinds run alone (one DeltaNet, one attention layer, each with its MoE) and together, which is
the N-layer build the device timing uses. A smaller vocab (4096) keeps the simulator fast; the head
code is the same at the real 31040 columns per rank.
"""
import warnings

import numpy as np
import pytest

nki = pytest.importorskip("nki", reason="needs NKI")
pytest.importorskip("nkilib", reason="needs nkilib")
torch = pytest.importorskip("torch")

import ml_dtypes

from engines.qwen3_6_35b_a3b.ref_common import rope_cos_sin
from engines.qwen3_6_35b_a3b.tests.test_validate_gdn import (
    proj,
    rel_l2,
    step_golden,
    warm_state,
    weights,
)

warnings.filterwarnings("ignore")
TP, D, EPS = 8, 2048, 1e-6
HK, HV, DK, DV, CONV = 2, 4, 128, 128, 1024
HQ, HD, ROT = 2, 256, 64
E, TOPK, IE = 256, 8, 64
V, MAX_POS, SLOTS = 4096, 512, 512
STATE_SLOTS = 9  # DeltaNet state rows per layer: slot 0 scratch, then one per decode row


def state_slot_ids(bsz):
    """Slot of each decode row: not the row index, so a row/slot mix-up fails."""
    return np.array([(3 + 2 * b) % (STATE_SLOTS - 1) + 1 for b in range(bsz)], np.int32)
OUT_TOL, STATE_TOL = 1e-2, 5e-3


def bf(a):
    if hasattr(a, "detach"):
        a = a.detach().float().numpy()
    return np.asarray(a, dtype=np.float32).astype(ml_dtypes.bfloat16)


def rbf(t):
    return t.to(torch.bfloat16).float()


def f32(x):
    return np.array(x.detach().float().numpy() if hasattr(x, "detach") else x, dtype=np.float32, copy=True)


def rms1p(x, w1p):
    x = x.float()
    return rbf(x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w1p)


def silu(x):
    return x * torch.sigmoid(x)


# ------------------------------------------------------------------ weights
def norm1p(gen):
    return (1.0 + 0.1 * torch.randn(1, D, generator=gen)).float()


def gdn_rank(seed):
    w = weights(seed)
    w_in = torch.cat([w.w_qkv.T, w.w_z.T, w.w_b.T, w.w_a.T], dim=1)  # [D, 1544]
    torch.manual_seed(seed + 1000)
    w_out = rbf(torch.randn(HV * DV, D) * 0.02)
    return w, rbf(w_in), w_out


def attn_rank(gen):
    w_qkv = rbf(torch.randn(D, HQ * 2 * HD + 2 * HD, generator=gen) * 0.02)
    q_norm = rbf(torch.rand(HD, generator=gen) * 0.2)
    k_norm = rbf(torch.rand(HD, generator=gen) * 0.2)
    w_o = rbf(torch.randn(HQ * HD, D, generator=gen) * 0.02)
    return w_qkv, q_norm, k_norm, w_o


def moe_rank(gen):
    w_gu = rbf(torch.randn(E + 1, D, 2, IE, generator=gen) * 0.02)
    w_d = rbf(torch.randn(E + 1, IE, D, generator=gen) * 0.02)
    return w_gu, w_d


class Model:
    """Random per-rank shards for the layer kinds, plus replicated embedding, router and norms."""

    def __init__(self, kinds, bsz, prior, seed=0):
        self.kinds, self.bsz, self.prior = kinds, bsz, prior
        gen = torch.Generator().manual_seed(seed)
        self.embed = rbf(torch.randn(V, D, generator=gen) * 0.5)
        self.final_norm = norm1p(gen)
        self.lm_head = [rbf(torch.randn(D, V // TP, generator=gen) * 0.02) for _ in range(TP)]
        c, s = rope_cos_sin(torch.arange(MAX_POS), ROT, 1e7)
        self.cos, self.sin = c[:, :ROT // 2].contiguous(), s[:, :ROT // 2].contiguous()
        self.layers = []
        for i, kind in enumerate(kinds):
            L = {"kind": kind, "ln1": norm1p(gen), "ln2": norm1p(gen),
                 "router": rbf(torch.randn(D, E, generator=gen) * 0.1),  # peaked like a trained router; 0.02 gave 8th/9th near-ties
                 "sgate": (torch.randn(1, D, generator=gen) * 0.02).float(),
                 "moe": [moe_rank(gen) for _ in range(TP)]}
            if kind == "g":
                L["gdn"] = [gdn_rank(100 * i + r) for r in range(TP)]
                L["state"] = []
                for r in range(TP):
                    st = [warm_state(L["gdn"][r][0], 40 + 13 * b, seed=500 + 50 * i + 8 * r + b) for b in range(bsz)]
                    L["state"].append((torch.stack([x[0] for x in st]), torch.stack([x[1] for x in st])))
            else:
                L["attn"] = [attn_rank(gen) for _ in range(TP)]
                # one replicated KV head per rank (rank r holds head r // 4): ranks 0-3 and 4-7 share caches
                kv = [(rbf(torch.randn(SLOTS, HD, generator=gen)), rbf(torch.randn(SLOTS, HD, generator=gen) * 0.5))
                      for _ in range(2)]
                L["cache"] = [kv[r // 4] for r in range(TP)]
            self.layers.append(L)


# ------------------------------------------------------------------ golden
def rope(x, c, s):
    h = ROT // 2
    x1, x2 = x[..., :h], x[..., h:ROT]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s, x[..., ROT:]], dim=-1)


def norm_1p_head(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * (1.0 + w)


def golden(m, tokens, positions, slots, shared=True):
    """Returns (logits [B, V], h per layer boundary, states per layer, new cache rows per layer)."""
    B = m.bsz
    h = m.embed[tokens.long()]
    hs, states, rows = [h], [], []
    cos, sin = m.cos[positions.long()], m.sin[positions.long()]
    for L in m.layers:
        xn = rms1p(h, L["ln1"])
        part = torch.zeros(B, D)
        if L["kind"] == "g":
            st = []
            for r in range(TP):
                w, _w_in, w_out = L["gdn"][r]
                conv, rec = L["state"][r]
                ys, cs, rs = [], [], []
                for b in range(B):
                    qkv, z, bb, a = proj(w, xn[b:b + 1])
                    y, cn, rn = step_golden(w, qkv[0], z[0], bb[0], a[0], conv[b], rec[b])
                    ys.append(y), cs.append(rbf(cn)), rs.append(rn)
                part = rbf(part + rbf(rbf(torch.stack(ys)) @ w_out))  # the all-reduce adds in bf16
                st.append((torch.stack(cs), torch.stack(rs)))
            states.append(st)
            rows.append(None)
        else:
            rr = []
            for r in range(TP):
                w_qkv, qn, kn, w_o = L["attn"][r]
                kc, vc = L["cache"][r]
                p = rbf(xn @ w_qkv)
                ys, nk = [], []
                for b in range(B):
                    qg = p[b, :HQ * 2 * HD].reshape(HQ, 2, HD)
                    q, gate = qg[:, 0], qg[:, 1]
                    k, v = p[b, HQ * 2 * HD:HQ * 2 * HD + HD], p[b, HQ * 2 * HD + HD:]
                    q = rbf(rope(norm_1p_head(q, qn), cos[b], sin[b]))
                    k = rbf(rope(norm_1p_head(k, kn), cos[b], sin[b]))
                    K = torch.cat([kc[:m.prior], k[None]])
                    Vv = torch.cat([vc[:m.prior], v[None]])
                    att = torch.softmax((q @ K.T) * HD ** -0.5, dim=-1) @ Vv
                    ys.append(rbf((att * torch.sigmoid(gate)).reshape(-1)))
                    nk.append((k, v))
                part = rbf(part + rbf(torch.stack(ys) @ w_o))
                rr.append(nk)
            rows.append(rr)
            states.append(None)
        h = rbf(h + rbf(part))
        xn = rms1p(h, L["ln2"])
        probs = torch.softmax(xn @ L["router"], dim=-1)
        val, idx = probs.topk(TOPK, dim=-1)
        top9 = probs.topk(TOPK + 1, dim=-1).values
        gap = float(((top9[:, TOPK - 1] - top9[:, TOPK]) / top9[:, TOPK - 1]).min())
        print(f"router 8th/9th relative gap {gap:.3f}")
        # a near-tie lets the device's lower-precision router pick the 9th expert (validation, 2026-12-13)
        assert gap > 0.02, "router near-tie: the golden's expert choice is not determined"
        val = val / val.sum(-1, keepdim=True)
        sg = torch.sigmoid(xn @ L["sgate"][0])
        part = torch.zeros(B, D)
        for r in range(TP):
            w_gu, w_d = L["moe"][r]
            out = torch.zeros(B, D)
            for b in range(B):
                sel = [(int(idx[b, j]), float(val[b, j])) for j in range(TOPK)]
                if shared:
                    sel.append((E, float(sg[b])))
                for e, wt in sel:
                    gu = xn[b] @ w_gu[e].reshape(D, 2 * IE)
                    out[b] += (silu(gu[:IE]) * gu[IE:]) @ w_d[e] * wt
            part = rbf(part + rbf(out))
        h = rbf(h + rbf(part))
        hs.append(h)
    xn = rms1p(h, m.final_norm)
    logits = torch.cat([xn @ m.lm_head[r] for r in range(TP)], dim=1)
    return logits, hs, states, rows


# ------------------------------------------------------------------ kernel inputs
def slot_states(m, r, conv, rec):
    """[STATE_SLOTS, ...] state tensors: row b's state at its slot, fixed junk in every other slot."""
    gen = torch.Generator().manual_seed(900 + r)
    cs = rbf(torch.randn(STATE_SLOTS, CONV, 3, generator=gen))
    rs = torch.randn(STATE_SLOTS, HV, DK, DV, generator=gen)
    sid = torch.from_numpy(state_slot_ids(m.bsz)).long()
    cs[sid], rs[sid] = conv, rec
    return f32(cs), f32(rs)



def rank_inputs(m, r, tokens, positions, slots, prior_idx, prior_len):
    a = [tokens.numpy().astype(np.int32), positions.numpy().astype(np.int32), bf(m.embed),
         f32(m.cos), f32(m.sin), slots.numpy().astype(np.int32), prior_idx, prior_len, state_slot_ids(m.bsz),
         f32(m.final_norm), bf(m.lm_head[r]), np.full((1, 1), r * (V // TP), np.float32)]
    weights_, states = [], []
    for L in m.layers:
        if L["kind"] == "g":
            w, w_in, w_out = L["gdn"][r]
            weights_ += [f32(L["ln1"]), bf(w_in), bf(w.conv_w), f32(w.dt_bias), f32(w.a_log), bf(w.norm_w), bf(w_out)]
            conv, rec = L["state"][r]
            cs, rs = slot_states(m, r, conv, rec)
            states += [bf(cs), rs]
        else:
            w_qkv, qn, kn, w_o = L["attn"][r]
            weights_ += [f32(L["ln1"]), bf(w_qkv), bf(qn), bf(kn), bf(w_o)]
            kc, vc = L["cache"][r]
            states += [bf(kc), bf(vc)]
        w_gu, w_d = L["moe"][r]
        weights_ += [f32(L["ln2"]), bf(L["router"]), np.zeros((1, E), np.float32), bf(w_gu[:E]), bf(w_d[:E]),
                     bf(w_gu[E].reshape(D, 2 * IE)), bf(w_d[E]), f32(L["sgate"])]
    return a + weights_ + states


def run_step(m, tmp_path):
    from engines.qwen3_6_35b_a3b.kernels.step import load_step
    B = m.bsz
    torch.manual_seed(42)
    tokens = torch.randint(0, V, (B,), dtype=torch.int32)
    positions = torch.full((B,), m.prior, dtype=torch.int32)
    slots = torch.arange(m.prior, m.prior + B, dtype=torch.int32)  # each row attends to the shared prefix
    prior_idx = np.tile(np.arange(m.prior, dtype=np.int32), (B, 1))
    prior_len = np.full((B,), m.prior, np.int32)
    kernel = load_step(m.kinds, B, m.prior, tmp_path)
    per_rank = [(tuple(rank_inputs(m, r, tokens, positions, slots, prior_idx, prior_len)), {}) for r in range(TP)]
    outs = nki.multi_rank_simulate(kernel, world_size=TP, per_rank_inputs=per_rank)
    return outs, (tokens, positions, slots)


def report(name, err, tol):
    print(f"{name}: rel L2 {err:.2e} (bound {tol:.0e})")
    assert err < tol, f"{name}: rel L2 {err:.3e} >= {tol:.0e}"


@pytest.mark.parametrize("kinds", [("g",), ("a",), ("g", "a")])
def test_decode_step_b1(kinds, tmp_path):
    check_decode_step(kinds, 1, tmp_path)


def test_decode_step_gdn_slots_b4(tmp_path):
    """Four rows in four distinct slots (not the row index): every row's DeltaNet state is read from
    and written back to its own slot, and the other slots stay unchanged."""
    check_decode_step(("g",), 4, tmp_path)


def check_decode_step(kinds, bsz, tmp_path):
    m = Model(list(kinds), bsz=bsz, prior=128)
    outs, (tokens, positions, slots) = run_step(m, tmp_path)
    logits, hs, states, rows = golden(m, tokens, positions, slots)
    r0 = outs[0]
    token, h = np.asarray(r0[0]).reshape(-1), f32(np.asarray(r0[1], dtype=np.float32))
    report(f"{''.join(kinds)} step h - embed", rel_l2(h - f32(hs[0]), f32(hs[-1] - hs[0])), OUT_TOL)
    k = 2
    for li, L in enumerate(m.layers):
        for r in range(TP):
            got = outs[r][k:k + 2]
            if L["kind"] == "g":
                conv, rec = states[li][r]
                sid = state_slot_ids(m.bsz)
                gc = f32(np.asarray(got[0], np.float32)).reshape(STATE_SLOTS, CONV, 3)
                gr = np.asarray(got[1], np.float32).reshape(STATE_SLOTS, HV, DK, DV)
                if m.bsz == 1:
                    assert np.array_equal(bf(gc[sid]), bf(conv)), f"L{li} r{r} conv"
                else:  # more rows, more in-proj outputs near a bf16 tie (base code too: one bf16 step, r6)
                    report(f"L{li} r{r} conv", rel_l2(gc[sid], conv), 1e-3)
                report(f"L{li} r{r} rec", rel_l2(gr[sid], rec), STATE_TOL)
                c0, r0_ = slot_states(m, r, *L["state"][r])
                other = [j for j in range(STATE_SLOTS) if j not in set(sid.tolist())]
                assert np.array_equal(bf(gc[other]), bf(c0[other])) and np.array_equal(gr[other], r0_[other]), \
                    f"L{li} r{r}: a slot no row owns changed"
            else:
                kn, vn = rows[li][r][0]
                s = int(slots[0])
                report(f"L{li} r{r} k row", rel_l2(np.asarray(got[0], np.float32)[s], kn), OUT_TOL)
                report(f"L{li} r{r} v row", rel_l2(np.asarray(got[1], np.float32)[s], vn), OUT_TOL)
        k += 2
    g = logits[0]
    best = int(g.argmax())
    gap = float(g.topk(2).values[0] - g.topk(2).values[1])
    print(f"token kernel {int(token[0])} golden {best} (top-2 gap {gap:.3e})")
    assert int(token[0]) == best or float(g[best] - g[int(token[0])]) < 2e-2 * float(g.abs().max()), "next token"
    for r in range(1, TP):
        assert np.array_equal(np.asarray(outs[r][0]).reshape(-1), token), f"rank {r} token differs"


def test_shared_expert_negative_control():
    """Dropping the shared expert moves the step's hidden-state change beyond OUT_TOL."""
    m = Model(["g"], bsz=1, prior=128)
    tokens, positions = torch.tensor([7], dtype=torch.int32), torch.tensor([128], dtype=torch.int32)
    _, hs, _, _ = golden(m, tokens, positions, None)
    _, hs0, _, _ = golden(m, tokens, positions, None, shared=False)
    err = rel_l2(f32(hs0[-1] - hs0[0]), f32(hs[-1] - hs[0]))
    print(f"no shared expert: rel L2 {err:.2e}")
    assert err > OUT_TOL
