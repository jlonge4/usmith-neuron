"""Each registered ds_* reference kernel (ref_kernels.py) against the matching piece of the golden
(golden/model.py) on the same random weights. The golden runs in fp32 here (same weights, fp32
activations), so every comparison is tight; the quantize-dequantize steps are exact on both sides.
Weights reach the kernels through ``loader.program_weights``, so the weight mapping is checked too."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ml_dtypes")
pytest.importorskip("sympy")

from engines.deepseek_v4_1_flash import ref_kernels  # noqa: F401  (registers the kernels)
from engines.deepseek_v4_1_flash.golden import kernel_cpu as K
from engines.deepseek_v4_1_flash.golden import loader as L
from engines.deepseek_v4_1_flash.golden import model as G
from engines.deepseek_v4_1_flash.model import DEFAULT_OPTS, build_decode
from engines.deepseek_v4_1_flash.ref_math import layer_rope
from engines.deepseek_v4_1_flash.tests import harness as H
from usmith.kernels import registry

F32 = np.float32
S = 2  # state slots: 0 scratch, 1 the sequence
SLOT = 1
SEQ = 13  # prefill length: longer than the window (8), odd (a ratio-2 group left open)


def run(name, attrs, ins, outs=None):
    return registry.get(name).ref(attrs, ins, outs or [])


def close(a, b, tol=2e-5):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    assert a.shape == b.shape, (a.shape, b.shape)
    err = np.abs(a - b).max() / max(np.abs(b).max(), 1e-30)
    assert err <= tol, err


class Gold:
    def __init__(self, cfg):
        model, _, self.cfg = L.build_golden(cfg, 0)
        self.m = L.to_fp32(model)
        prog = build_decode(self.cfg, H.LAYOUT, 1, 0, S, DEFAULT_OPTS)
        self.W = L.program_weights(self.m, self.cfg, prog)
        self.prog = prog
        self.rng = torch.Generator().manual_seed(11)

    def randn(self, *shape, scale=1.0):
        return torch.randn(*shape, generator=self.rng) * scale

    def ra(self, i):
        return {"freqs": tuple(float(f) for f in layer_rope(self.cfg, i)), "rd": self.cfg.rope_dim}

    def state(self, name):
        t = self.prog.tensors[name]
        return np.zeros(t.shape, F32)


@pytest.fixture(scope="module")
def ga():
    return Gold(H.CFG_A)


@pytest.fixture(scope="module")
def gb():
    return Gold(H.CFG_B)


def _np(t):
    return t.detach().float().numpy()


def _rows(n, start=0):
    return (np.arange(start, start + n, dtype=np.int32), np.full(n, SLOT, np.int32), np.array([n], np.int32))


# ------------------------------------------------------------------ embedding, hyper-connections
def test_embed_hc(ga):
    tok = np.array([3, 7, 200, 0], np.int32)
    (h,) = run("ds_embed_hc", {"hc": ga.cfg.hc}, [tok, ga.W["embed"]])
    ref = ga.m.embed(torch.as_tensor(tok, dtype=torch.long)[None]).unsqueeze(2).repeat(1, 1, ga.cfg.hc, 1)[0]
    close(h, _np(ref), 0)
    (pre,) = run("ds_onehot_pre", {}, [h])
    close(pre, _np(G.make_identity_pre_mix(ref[None], ga.cfg.hc)[0]), 0)


@pytest.mark.parametrize("which", ["attn", "ffn"])
def test_hc_mix_pre_post(ga, which):
    cfg, blk = ga.cfg, ga.m.layers[1]
    x = ga.randn(1, 5, cfg.hc, cfg.dim, scale=2.0)
    fn, sc, base = (getattr(blk, f"hc_{which}_{k}") for k in ("fn", "scale", "base"))
    ref = blk.hc_mixes(x, fn, sc, base)
    a = {"iters": cfg.hc_iters, "hc_eps": cfg.hc_eps, "eps": cfg.eps}
    W = [ga.W[f"l1.hc_{which}_{k}"] for k in ("fn", "scale", "base")]
    got = run("ds_hc_mix", a, [_np(x[0])] + W)
    for g_, r_ in zip(got, ref):
        close(g_, _np(r_[0]))
    # the K-split variant (T001 "shard=hc"): partial projections over 4 slices, summed, then the split
    tp, k = 4, cfg.hc * cfg.dim // 4
    part = sum(run("ds_hc_mix_part", {"k0": r * k}, [_np(x[0]), W[0][:, r * k:(r + 1) * k]])[0] for r in range(tp))
    fin = run("ds_hc_mix_fin", {"hc": cfg.hc, "dim": cfg.dim, **a}, [part, W[1], W[2]])
    for g_, r_ in zip(fin, ref):
        close(g_, _np(r_[0]))
    pre, post, comb = ref
    (y,) = run("ds_hc_pre", {}, [_np(x[0]), _np(pre[0])])
    close(y, _np(blk.hc_pre(x, pre)[0]))
    sub = ga.randn(1, 5, cfg.dim)
    (z,) = run("ds_hc_post", {}, [_np(sub[0]), _np(x[0]), _np(post[0]), _np(comb[0])])
    close(z, _np(blk.hc_post(sub, x, post, comb)[0]))


# ------------------------------------------------------------------ rope, window KV
@pytest.mark.parametrize("layer", [0, 1])  # rope_theta without YaRN; compress_rope_theta with YaRN
def test_rope_heads(ga, layer):
    cfg, at = ga.cfg, ga.m.layers[layer].attn
    n = 6
    x = ga.randn(1, n, cfg.n_heads * cfg.head_dim)
    pos = np.arange(3, 3 + n, dtype=np.int32)
    q = x.view(1, n, cfg.n_heads, cfg.head_dim).clone()
    G.apply_rotary_emb(q[..., -cfg.rope_dim:], at.freqs_cis[3:3 + n])
    (got,) = run("ds_rope_heads", {"d": cfg.head_dim, **ga.ra(layer)}, [_np(x[0]), pos])
    close(got, _np(q[0]))
    # the indexer's q: the same rotation, then fp4 qdq in 32-blocks with e8m0 scales
    xi = ga.randn(1, n, 4 * cfg.index_dim)
    qi = xi.view(1, n, 4, cfg.index_dim).clone()
    G.apply_rotary_emb(qi[..., -cfg.rope_dim:], at.freqs_cis[3:3 + n])
    K.fp4_act_quant(qi, 32, True)
    (gi,) = run("ds_rope_heads", {"d": cfg.index_dim, "fp4_block": 32, **ga.ra(layer)}, [_np(xi[0]), pos])
    close(gi, _np(qi[0]), 1e-5)


def test_kv_new_and_ring_write(ga):
    cfg, i = ga.cfg, 1
    at = ga.m.layers[i].attn
    x = ga.randn(1, SEQ, cfg.dim)
    kv_ref, _ = at._window_kv(x, at.freqs_cis[:SEQ], 0)
    pos, sl, nv = _rows(SEQ)
    (kvn,) = run("ds_kv_new", {"eps": cfg.eps, **ga.ra(i)}, [_np(x[0]) @ ga.W[f"l{i}.wkv"], ga.W[f"l{i}.kv_norm"], pos])
    close(kvn, _np(kv_ref[0]), 1e-5)
    ring = ga.state(f"l{i}.win")
    run("ds_ring_write", {"chunk": True}, [kvn, pos, sl, nv, ring], [ring])
    close(ring[SLOT], _np(at.window_kv_cache[0]), 1e-5)
    for p in range(SEQ, SEQ + 3):  # decode rows
        x1 = ga.randn(1, 1, cfg.dim)
        at._window_kv(x1, at.freqs_cis[p:p + 1], p)
        ps, s1, n1 = _rows(1, p)
        (k1,) = run("ds_kv_new", {"eps": cfg.eps, **ga.ra(i)}, [_np(x1[0]) @ ga.W[f"l{i}.wkv"],
                                                            ga.W[f"l{i}.kv_norm"], ps])
        run("ds_ring_write", {}, [k1, ps, s1, n1, ring], [ring])
        close(ring[SLOT], _np(at.window_kv_cache[0]), 1e-5)


# ------------------------------------------------------------------ compressor, indexer
def _compress_states(g, i):
    cfg = g.cfg
    r, owns = cfg.ratio(i), cfg.is_index_source(i)
    names = [f"l{i}.ckv"] + ([f"l{i}.idxk"] if owns else []) + ([f"l{i}.c_kv", f"l{i}.c_score"] if r > 1 else [])
    return names, {n: g.state(n) for n in names}


def _us_compress(g, i, x, pos, sl, nv, st):
    cfg = g.cfg
    r, owns = cfg.ratio(i), cfg.is_index_source(i)
    L_ = f"l{i}"
    reads = [x, g.W[f"{L_}.c_wkv"]] + ([g.W[f"{L_}.c_wgate"]] if r > 1 else []) + [g.W[f"{L_}.c_norm"]]
    reads += [g.W[f"{L_}.i_wk"], g.W[f"{L_}.i_knorm"]] if owns else []
    names = list(st)
    run("ds_compress", {"ratio": r, "owns_k": owns, "eps": cfg.eps, **g.ra(i)}, reads + [pos, sl, nv] +
        [st[n] for n in names], [st[n] for n in names])


def _us_index(g, i, ksrc, x, qr, pos, sl, st_k, cand=None, cand_source=False):
    cfg = g.cfg
    (sc,) = run("ds_index_score", {"ih": cfg.index_heads, "d": cfg.index_dim, "ratio": cfg.ratio(i),
                                   "n_heads": cfg.index_heads, **g.ra(i)},
                [x, qr, g.W[f"l{i}.i_wq"], g.W[f"l{i}.i_wproj"], st_k, pos, sl])
    a = {"ratio": cfg.ratio(i), "topk": cfg.index_topk}
    ins = [sc, pos]
    if cand is not None:
        ins.append(cand)
        a["uses_cand"] = True
    if cand_source:
        a.update(cand_source=True, cand_blocks=cfg.candidate_blocks, cand_bs=cfg.candidate_block_size)
    return run("ds_index_select", a, ins)


def _same_sets(got_idx, ref_idx, offset):
    """usmith top-k rows (-1 padded) vs the golden's (offset added, -1 for unreachable)."""
    ref = ref_idx[0].numpy()
    for r in range(got_idx.shape[0]):
        g_ = sorted(int(v) for v in got_idx[r] if v >= 0)
        f_ = sorted(int(v) - offset for v in (ref[r] if r < ref.shape[0] else []) if v >= 0)
        assert g_ == f_, (r, g_, f_)


@pytest.mark.parametrize("layer", [1, 3])  # ratio 2 and ratio 1 KV + index sources
def test_compress_index_keys_and_topk(ga, layer):
    cfg, i = ga.cfg, layer
    at = ga.m.layers[i].attn
    _, st = _compress_states(ga, i)
    x = ga.randn(1, SEQ, cfg.dim)
    qr = at.q_norm(at.wq_a(x))
    _, idx_ref = at._compress_kv(x, qr, 0, SEQ)
    pos, sl, nv = _rows(SEQ)
    _us_compress(ga, i, _np(x[0]), pos, sl, nv, st)
    r = cfg.ratio(i)
    Lc = SEQ // r
    close(st[f"l{i}.ckv"][SLOT, :Lc], _np(at.compress_kv_cache[0, :Lc]), 1e-5)
    close(st[f"l{i}.idxk"][SLOT, :Lc], _np(at.indexer.k_cache[0, :Lc]), 1e-5)
    if r > 1:
        rem = SEQ % r
        close(st[f"l{i}.c_kv"][SLOT, :rem], _np(at.compressor.kv_state[0, :rem]))
        close(st[f"l{i}.c_score"][SLOT, :rem], _np(at.compressor.score_state[0, :rem]))
    (idx,) = _us_index(ga, i, i, _np(x[0]), _np(qr[0]), pos, sl, st[f"l{i}.idxk"])
    _same_sets(idx, idx_ref, SEQ)
    for p in range(SEQ, SEQ + 4):  # decode: groups complete on every r-th step
        x1 = ga.randn(1, 1, cfg.dim)
        q1 = at.q_norm(at.wq_a(x1))
        _, idx_ref = at._compress_kv(x1, q1, p, cfg.window)
        ps, s1, n1 = _rows(1, p)
        _us_compress(ga, i, _np(x1[0]), ps, s1, n1, st)
        Lc = (p + 1) // r
        close(st[f"l{i}.ckv"][SLOT, :Lc], _np(at.compress_kv_cache[0, :Lc]), 1e-5)
        close(st[f"l{i}.idxk"][SLOT, :Lc], _np(at.indexer.k_cache[0, :Lc]), 1e-5)
        (idx,) = _us_index(ga, i, i, _np(x1[0]), _np(q1[0]), ps, s1, st[f"l{i}.idxk"])
        _same_sets(idx, idx_ref, cfg.window)


def test_candidate_blocks_and_reader_indexer(gb):
    """Config B: layer 2 is the candidate source (ratio 1, owns the index keys), layer 3 an index
    source that reads layer 2's keys and masks its scores to the candidate blocks."""
    cfg = gb.cfg
    a2, a3 = gb.m.layers[2].attn, gb.m.layers[3].attn
    _, st = _compress_states(gb, 2)
    n = 21  # 21 compressed positions, 6 blocks of 4: two kept, so the mask binds
    x = gb.randn(1, n, cfg.dim)
    q2, q3 = a2.q_norm(a2.wq_a(x)), a3.q_norm(a3.wq_a(x))
    _, idx2_ref = a2._compress_kv(x, q2, 0, n)
    cand_ref = G.shared_attn.candidates[0].numpy()  # ty: ignore[not-subscriptable]
    _, idx3_ref = a3._compress_kv(x, q3, 0, n)
    pos, sl, nv = _rows(n)
    _us_compress(gb, 2, _np(x[0]), pos, sl, nv, st)
    idx2, cand = _us_index(gb, 2, 2, _np(x[0]), _np(q2[0]), pos, sl, st["l2.idxk"], cand_source=True)
    reach = np.arange(n)[None, :] < ((pos + 1) // cfg.ratio(2))[:, None]  # past a row's reach both sides are -inf
    assert np.array_equal(cand[:, :n].astype(bool)[reach], cand_ref[reach])
    assert (~cand_ref[reach]).any()  # the candidate mask binds on some rows
    _same_sets(idx2, idx2_ref, n)
    (idx3,) = _us_index(gb, 3, 2, _np(x[0]), _np(q3[0]), pos, sl, st["l2.idxk"], cand=cand)
    _same_sets(idx3, idx3_ref, n)


# ------------------------------------------------------------------ sparse attention, output path
def _ring_from(kv_hist, p0, W):
    ring = np.zeros((S, W, kv_hist.shape[-1]), F32)
    for q in range(max(0, p0 - W), p0):
        ring[SLOT, q % W] = kv_hist[q]
    return ring


@pytest.mark.parametrize("ratio", [0, 2])
def test_sparse_attn_prefill_and_decode(ga, ratio):
    cfg = ga.cfg
    W, d, h = cfg.window, cfg.head_dim, cfg.n_heads
    i = 0 if ratio == 0 else 1
    sink = ga.W[f"l{i}.attn_sink"]
    Lmax = H.LAYOUT.page_size * H.LAYOUT.max_pages_per_seq
    T_ = SEQ + 3
    kv_hist = _np(ga.randn(T_, d))
    ckv = np.zeros((S, Lmax // max(ratio, 1), d), F32)
    nc = T_ // max(ratio, 1)
    ckv[SLOT, :nc] = _np(ga.randn(nc, d))
    a = {"ratio": ratio, "topk": cfg.index_topk, "d": d}

    def topk_for(p, rng):
        L_ = (p + 1) // ratio if ratio else 0
        k = min(cfg.index_topk, L_)
        sel = np.sort(rng.choice(L_, k, replace=False)) if k else np.zeros(0, int)
        out = np.full(cfg.index_topk, -1, np.int32)
        out[:k] = sel
        return out

    rng = np.random.default_rng(0)
    # prefill rows 0..SEQ-1 of one chunk
    q = _np(ga.randn(SEQ, h, d))
    idx = np.stack([topk_for(p, rng) for p in range(SEQ)])
    pos, sl, nv = _rows(SEQ)
    sel = np.zeros((SEQ, ckv.shape[1]), np.int32) if ratio else None  # a chunk reads the selection as a mask
    if ratio:
        for r in range(SEQ):
            sel[r, idx[r][idx[r] >= 0]] = 1  # ty: ignore[invalid-assignment]
    ins = [q, kv_hist[:SEQ], np.zeros((S, W, d), F32)] + ([ckv, sel] if ratio else []) + [sink, pos, sl, nv]
    (o,) = run("ds_sparse_attn", {**a, "chunk": True}, ins)
    kvg = torch.from_numpy(kv_hist[:SEQ])[None]
    tk = G.get_window_topk_idxs(W, 1, SEQ, 0)
    if ratio:
        kvg = torch.cat([kvg, torch.from_numpy(ckv[SLOT, :SEQ // ratio])[None]], 1)
        cidx = torch.from_numpy(np.where(idx >= 0, idx + SEQ, -1).astype(np.int32))[None]
        tk = torch.cat([tk, cidx], -1)
    ref = K.sparse_attn(torch.from_numpy(q)[None], kvg, torch.from_numpy(sink), tk, d ** -0.5)
    close(o, _np(ref[0]))
    # decode rows at SEQ .. SEQ+2: the ring holds the W-1 previous positions
    for p in range(SEQ, T_):
        q1 = _np(ga.randn(1, h, d))
        i1 = topk_for(p, rng)[None]
        ring = _ring_from(kv_hist, p, W)
        ps, s1, n1 = _rows(1, p)
        ins = [q1, kv_hist[p:p + 1], ring] + ([ckv, i1] if ratio else []) + [sink, ps, s1, n1]
        (o1,) = run("ds_sparse_attn", a, ins)
        cache = ring[SLOT].copy()
        cache[p % W] = kv_hist[p]
        kvg = torch.from_numpy(cache)[None]
        tk = G.get_window_topk_idxs(W, 1, 1, p)
        if ratio:
            kvg = torch.cat([kvg, torch.from_numpy(ckv[SLOT, :(p + 1) // ratio])[None]], 1)
            tk = torch.cat([tk, torch.from_numpy(np.where(i1 >= 0, i1 + W, -1).astype(np.int32))[None]], -1)
        ref = K.sparse_attn(torch.from_numpy(q1)[None], kvg, torch.from_numpy(sink), tk, d ** -0.5)
        close(o1, _np(ref[0]))


def test_o_post_and_grouped_wo_a(ga):
    cfg, i = ga.cfg, 1
    at = ga.m.layers[i].attn
    n = 5
    o = ga.randn(1, n, cfg.n_heads, cfg.head_dim)
    ref = o.clone()
    G.apply_rotary_emb(ref[..., -cfg.rope_dim:], at.freqs_cis[2:2 + n], True)
    ref = ref.view(1, n, cfg.o_groups, -1)
    K.act_quant(ref, 32, "ue8m0", torch.float8_e8m0fnu, True)
    (got,) = run("ds_o_post", {"d": cfg.head_dim, **ga.ra(i)}, [_np(o[0]), np.arange(2, 2 + n, dtype=np.int32)])
    close(got, _np(ref[0].flatten(1)), 1e-5)
    wo_a = at.wo_a.weight.view(cfg.o_groups, cfg.o_lora, -1)
    z_ref = torch.einsum("bsgd,grd->bsgr", ref, wo_a).flatten(2)
    (z,) = run("ds_grouped_linear", {}, [got, ga.W[f"l{i}.wo_a"]])
    close(z, _np(z_ref[0]), 1e-5)
    close(z @ ga.W[f"l{i}.wo_b"], _np(at.wo_b(z_ref)[0]), 1e-5)


# ------------------------------------------------------------------ MoE
def test_router_experts_shared(ga):
    cfg, i = ga.cfg, 2
    moe = ga.m.layers[i].ffn
    x = ga.randn(9, cfg.dim)
    w_ref, i_ref = moe.gate(x)
    a = {"top_k": cfg.top_k, "route_scale": cfg.route_scale}
    idx, wt = run("ds_router", a, [_np(x), ga.W[f"l{i}.gate"], ga.W[f"l{i}.gate_bias"]])
    assert np.array_equal(np.sort(idx, -1), np.sort(i_ref.numpy(), -1))
    order = np.argsort(idx, -1)
    close(np.take_along_axis(wt, order, -1), np.take_along_axis(_np(w_ref), np.argsort(i_ref.numpy(), -1), -1))
    idx2, wt2 = run("ds_router_logits", a, [_np(x) @ ga.W[f"l{i}.gate"], ga.W[f"l{i}.gate_bias"]])
    assert np.array_equal(idx2, idx) and np.allclose(wt2, wt)
    (ye,) = run("ds_experts", {"e_first": 0, "limit": cfg.swiglu_limit, "top_k": cfg.top_k, "ep_groups": 1},
                [_np(x), idx, wt, ga.W[f"l{i}.w13"], ga.W[f"l{i}.w2"]])
    shared_ref = moe.shared_experts(x)
    close(ye, _np(moe(x) - shared_ref), 1e-5)
    (u,) = run("ds_swiglu", {"limit": cfg.swiglu_limit}, [_np(x) @ ga.W[f"l{i}.s_w13"]])
    close(u @ ga.W[f"l{i}.s_w2"], _np(shared_ref), 1e-5)
    # expert-parallel slices: each group's partial sums to the whole
    half = cfg.experts // 2
    parts = [run("ds_experts", {"e_first": g * half, "limit": cfg.swiglu_limit, "top_k": cfg.top_k, "ep_groups": 2},
                 [_np(x), idx, wt, ga.W[f"l{i}.w13"][g * half:(g + 1) * half],
                  ga.W[f"l{i}.w2"][g * half:(g + 1) * half]])[0] for g in range(2)]
    close(parts[0] + parts[1], ye, 1e-6)


# ------------------------------------------------------------------ engram
def test_engram_gather_and_gate(ga):
    cfg, i = ga.cfg, 2
    en = ga.m.layers[i].engram
    k = cfg.engram_layers.index(i)
    toks = np.random.default_rng(3).integers(0, cfg.vocab, 10)
    ids_all = L.engram_ids(ga.m, toks)  # [T, n_engram_layers, cols]
    (ids,) = run("ds_slice_ids", {"k": k}, [ids_all])
    (vals,) = run("ds_engram_gather", {"row_first": 0, "world": 1}, [ids, ga.W[f"l{i}.e_table"]])
    ids_t = torch.as_tensor(ids, dtype=torch.long)[None]
    close(vals, _np(en.embed(ids_t).flatten(-2)[0]), 0)
    # a row-sharded table: two halves, zeros outside each, summed
    rows = ga.W[f"l{i}.e_table"].shape[0]
    hr = -(-rows // 2)
    halves = [run("ds_engram_gather", {"row_first": r * hr}, [ids, ga.W[f"l{i}.e_table"][r * hr:(r + 1) * hr]])[0]
              for r in range(2)]
    close(halves[0] + halves[1], vals, 0)
    h = ga.randn(1, 10, cfg.hc, cfg.dim)
    ref = en(h, ids_t)
    (got,) = run("ds_engram_gate", {"eps": cfg.eps}, [_np(h[0]), vals @ ga.W[f"l{i}.e_wkv"], ga.W[f"l{i}.e_qk"]])
    close(got, _np(ref[0]), 1e-5)


# ------------------------------------------------------------------ small row / column helpers
def test_take_row_rows_cols(ga):
    x = np.arange(24, dtype=F32).reshape(6, 4)
    (r,) = run("ds_take_row", {}, [x, np.array([4], np.int32)])
    assert np.array_equal(r, x[3:4])  # the last real row of a back-padded chunk (ParallelHead x[:, -1])
    parts = [run("ds_rows", {"dp": 3, "g": g}, [x])[0] for g in range(3)]
    assert np.array_equal(np.concatenate(parts), x)
    cols = [run("ds_cols", {"parts": 2, "part": p}, [x])[0] for p in range(2)]
    assert np.array_equal(np.concatenate(cols, -1), x)
    (y,) = run("all_gather_rows", {"world": 1}, [x])
    assert np.array_equal(y, x)
