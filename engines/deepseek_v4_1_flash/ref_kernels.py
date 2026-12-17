"""Reference kernels of the DeepSeek-V4.1 engine: infer, NumPy ref (the pyref executor) and W/Q cost.

AGENTS OWN THIS FILE. Semantics: ``ref_math`` (the model repo's inference/model.py at 314113f8).

Conventions
* Linear weights are ``[in, out]``. Rows of a step are either decode rows (one token each, its own
  sequence slot) or the rows of one prefill chunk (one slot, consecutive positions). Every stateful
  kernel takes ``positions [n]``, ``slots [n]`` and ``nvalid [1]``: rows at or past ``nvalid`` are
  padding and write nothing; slot 0 is a scratch slot that padded decode rows use.
* Per-sequence state is slot-indexed: the sliding window ring ``[S, W, 512]`` (position p at
  ``p % W``), the compressed KV ``[S, L/r, 512]``, the index keys ``[S, L/r, 128]`` and the
  compressor's unfinished group ``[S, r, 512]`` (kv and score).
* Quantized storage (fp8 window KV, fp4 compressed KV and index keys) is held dequantized in the
  CPU arrays; the declared dtype prices the bytes. Scale bytes are added in the costs.
"""
from __future__ import annotations

import numpy as np

from usmith import roofline as rl
from usmith.kernels import reference  # noqa: F401  (registers linear, rmsnorm, add, collectives, argmax)
from usmith.kernels.registry import has, register

from . import ref_math as M

F32 = np.float32
B = rl.DTYPE_BYTES
# scale bytes per stored value: fp8 32-blocks with e8m0, fp4 16-blocks with e4m3, fp4 32-blocks with e8m0
SCALE_PER_VALUE = {"fp8": 1 / 32, "fp4": 1 / 16, "fp4-index": 1 / 32, "bf16": 0.0, "fp32": 0.0}


def _reg(name, **kw):
    if not has(name):
        register(name, **kw)


def _rows(spec):
    return int(np.prod(spec[0][:-1])) if len(spec[0]) > 1 else 1


def _ew(name, n_bytes_in, n_bytes_out, engine="ve", mandatory=0.0):
    tr = [rl.Transfer("in", n_bytes_in), rl.Transfer("out", n_bytes_out, direction="store")]
    if mandatory:
        tr.append(rl.Transfer("weights", mandatory, mandatory=True))
    return rl.OpCost(name, 0.0, tr, "bf16", engine=engine)


def _wbytes(spec):
    shape, dt = spec
    return int(np.prod(shape)) * B[dt]


def _freqs(a):
    return np.asarray(a["freqs"], F32)


# ------------------------------------------------------------------ embedding -> hc copies
def _embed_hc_ref(a, ins, outs):
    tok, table = ins
    h = np.asarray(table, F32)[np.asarray(tok, np.int64)]
    return [np.repeat(h[:, None, :], a["hc"], axis=1)]


_reg("ds_embed_hc",
     infer=lambda a, t, w: [((t[0][0], a["hc"], w[0][1]), "bf16")],
     ref=_embed_hc_ref,
     cost=lambda a, ins, outs: rl.OpCost("ds_embed_hc", 0.0, [
         rl.Transfer("rows", B[ins[1][1]] * ins[1][0][1], ins[0][0][0], mandatory=True),
         rl.Transfer("h", 2 * ins[0][0][0] * a["hc"] * ins[1][0][1], direction="store")], "bf16", engine="dma"),
     doc="embedding rows, repeated into hc_mult residual copies (Transformer.forward)")


# ------------------------------------------------------------------ hyper-connections
def _hc_mix_infer(a, x, fn, scale, base):
    (n, hc, _), _ = x
    return [((n, hc), "fp32"), ((n, hc), "fp32"), ((n, hc, hc), "fp32")]


def _hc_mix_ref(a, ins, outs):
    x, fn, scale, base = ins
    return list(M.hc_mixes(x, fn, scale, base, x.shape[1], a["iters"], a["hc_eps"], a["eps"]))


def _hc_mix_cost(a, ins, outs):
    (n, hc, D), dt = ins[0]
    mix = ins[1][0][0]
    return rl.OpCost("ds_hc_mix", 2.0 * n * mix * hc * D, [
        rl.Transfer("x", B[dt] * n * hc * D),
        rl.Transfer("hc_fn", _wbytes(ins[1]), mandatory=True),
        rl.Transfer("pre/post/comb", 4 * n * (2 * hc + hc * hc), direction="store")], "bf16",
        note="fp32 operands priced at the bf16 TE rate (W is small)")


_reg("ds_hc_mix", infer=_hc_mix_infer, ref=_hc_mix_ref, cost=_hc_mix_cost,
     doc="Block.hc_mixes: RMS-scaled [hc*D -> (2+hc)*hc] projection + Sinkhorn split (fp32)")

_reg("ds_hc_pre",
     infer=lambda a, x, pre: [((x[0][0], x[0][2]), "bf16")],
     ref=lambda a, ins, outs: [M.hc_pre(ins[0], ins[1])],
     cost=lambda a, ins, outs: _ew("ds_hc_pre", B[ins[0][1]] * int(np.prod(ins[0][0])),
                                   2 * ins[0][0][0] * ins[0][0][2]),
     doc="Block.hc_pre: weighted sum of the hc copies")

_reg("ds_hc_post",
     infer=lambda a, y, res, post, comb: [(res[0], res[1])],
     ref=lambda a, ins, outs: [M.hc_post(*ins)],
     cost=lambda a, ins, outs: _ew("ds_hc_post", B[ins[1][1]] * int(np.prod(ins[1][0])) + 2 * _rows(ins[0]) *
                                   ins[0][0][-1], B[ins[1][1]] * int(np.prod(ins[1][0]))),
     doc="Block.hc_post: post * y + comb^T residual")


# ------------------------------------------------------------------ rope on heads
def _rope_heads_infer(a, x, pos):
    (n, w), dt = x
    return [((n, w // a["d"], a["d"]), dt)]


def _rope_heads_ref(a, ins, outs):
    x, pos = ins
    d, rd = a["d"], a["rd"]
    x = np.asarray(x, F32).reshape(x.shape[0], -1, d).copy()
    c, s = M.rope_cos_sin(_freqs(a), pos)
    x[..., d - rd:] = M.rope_pairs(x[..., d - rd:], c, s)
    if a.get("fp4_block"):
        x = M.fp4_qdq(x, a["fp4_block"], "e8m0")
    return [x]


_reg("ds_rope_heads", infer=_rope_heads_infer, ref=_rope_heads_ref,
     cost=lambda a, ins, outs: _ew("ds_rope_heads", 2 * int(np.prod(ins[0][0])), 2 * int(np.prod(ins[0][0])), "act"),
     doc="split heads, rotate the last rd dims as adjacent pairs; optional fp4 qdq (indexer q)")


# ------------------------------------------------------------------ new window KV rows
def _kv_new_ref(a, ins, outs):
    kv, w, pos = ins
    kv = M.rms(kv, w, a["eps"]).copy()
    rd = a["rd"]
    c, s = M.rope_cos_sin(_freqs(a), pos)
    kv[:, -rd:] = M.rope_pairs(kv[:, None, -rd:], c, s)[:, 0]
    return [M.fp8_qdq(kv, 32)]


_reg("ds_kv_new", infer=lambda a, kv, w, pos: [(kv[0], kv[1])], ref=_kv_new_ref,
     cost=lambda a, ins, outs: _ew("ds_kv_new", 2 * int(np.prod(ins[0][0])), 2 * int(np.prod(ins[0][0])), "act"),
     doc="Attention._window_kv: kv_norm, rope on the tail, fp8 qdq (32-blocks, ue8m0)")


def _ring_write_ref(a, ins, outs):
    kv, pos, slots, nvalid, ring_in = ins
    ring = outs[0] if outs and outs[0] is not None else np.asarray(ring_in, F32)
    W = ring.shape[1]
    for r in range(min(int(nvalid[0]), kv.shape[0])):
        ring[int(slots[r]), int(pos[r]) % W] = kv[r]
    return [ring]


def _ring_write_cost(a, ins, outs):
    (n, d), _ = ins[0]
    p = B[ins[4][1]] + SCALE_PER_VALUE.get(ins[4][1], 0)
    W = ins[4][0][1]
    rows = min(n, W) if a.get("chunk") else n
    return rl.OpCost("ds_ring_write", 0.0, [rl.Transfer("kv rows", 2 * n * d),
                                           rl.Transfer("ring store", p * rows * d, direction="store",
                                                       mandatory=True)], "bf16", engine="dma")


_reg("ds_ring_write", infer=lambda a, kv, pos, slots, nv, ring: [(ring[0], ring[1])], ref=_ring_write_ref,
     cost=_ring_write_cost, inplace_writes=True, doc="write new window KV rows into the per-slot ring")


# ------------------------------------------------------------------ compressor (+ index keys)
def _compress_ref(a, ins, outs):
    """Compressor.forward + the index-key append of Indexer.forward, token by token per slot."""
    ratio, owns = a["ratio"], a["owns_k"]
    it = iter(ins)
    if a.get("proj_in"):  # projections computed outside (column-split + all-gather)
        kv_all = np.asarray(next(it), F32)
        sc_all = np.asarray(next(it), F32) if ratio > 1 else None
        x = kv_all
    else:
        x, wkv = np.asarray(next(it), F32), next(it)
        wgate = next(it) if ratio > 1 else None
        kv_all = x @ np.asarray(wkv, F32)
        sc_all = x @ np.asarray(wgate, F32) if ratio > 1 else None
    norm = next(it)
    wk, knorm = (next(it), next(it)) if owns else (None, None)
    pos, slots, nvalid = next(it), next(it), next(it)
    ckv = outs[0]
    k = 1
    idxk = outs[k] if owns else None
    k += owns
    cst_kv, cst_sc = (outs[k], outs[k + 1]) if ratio > 1 else (None, None)
    eps, rd = a["eps"], a["rd"]
    freqs = _freqs(a)
    for r in range(min(int(nvalid[0]), x.shape[0])):
        s, p = int(slots[r]), int(pos[r])
        if ratio == 1:
            lat = kv_all[r]
        else:
            cst_kv[s, p % ratio] = kv_all[r]  # ty: ignore[invalid-assignment]
            cst_sc[s, p % ratio] = sc_all[r]  # ty: ignore[invalid-assignment, not-subscriptable]
            if (p + 1) % ratio:
                continue
            sc = cst_sc[s]  # ty: ignore[not-subscriptable]
            e = np.exp(sc - sc.max(0, keepdims=True))
            lat = (cst_kv[s] * (e / e.sum(0, keepdims=True))).sum(0)  # ty: ignore[not-subscriptable]
        lat = M.rms(lat[None], norm, eps)  # [1, 512], pre-rope
        j = (p + 1) // ratio - 1
        c, sn = M.rope_cos_sin(freqs, np.array([p + 1 - ratio]))
        if owns:
            kk = M.rms(lat @ np.asarray(wk, F32), knorm, eps)
            kk[:, -rd:] = M.rope_pairs(kk[:, None, -rd:], c, sn)[:, 0]
            idxk[s, j] = M.fp4_qdq(kk, 32, "e8m0")[0]  # ty: ignore[invalid-assignment]
        lk = lat.copy()
        lk[:, -rd:] = M.rope_pairs(lk[:, None, -rd:], c, sn)[:, 0]
        ckv[s, j] = M.fp4_qdq(lk, 16, "e4m3")[0]
    res = [ckv] + ([idxk] if owns else []) + ([cst_kv, cst_sc] if ratio > 1 else [])
    return res


def _compress_infer(a, *ins):
    k = (0 if a.get("proj_in") else 1) + 1 + (1 if a["ratio"] > 1 else 0) + 1 + (2 if a["owns_k"] else 0) + 3
    states = ins[k:]
    return [(s[0], s[1]) for s in states]


def _compress_cost(a, ins, outs):
    ratio, owns = a["ratio"], a["owns_k"]
    if a.get("proj_in"):
        (n, d), dt = ins[0]
        flops, tr = 0.0, [rl.Transfer("projections", 4 * n * d * (2 if ratio > 1 else 1))]
        k_wk = 2 + (1 if ratio > 1 else 0)
    else:
        (n, D), dt = ins[0]
        d = ins[1][0][1]
        wts = [ins[1]] + ([ins[2]] if ratio > 1 else [])
        flops = 2.0 * n * D * d * len(wts)
        tr = [rl.Transfer("x", B[dt] * n * D)]
        tr += [rl.Transfer(f"w{i}", _wbytes(w), mandatory=True) for i, w in enumerate(wts)]
        k_wk = 3 + (1 if ratio > 1 else 0)
    d = ins[k_wk - 1][0][0]  # c_norm length = head_dim
    groups = n if ratio == 1 else -(-n // ratio)
    tr.append(rl.Transfer("compressed kv store", (0.5 + 1 / 16) * groups * d, direction="store", mandatory=True))
    if owns:
        di = ins[k_wk][0][1]
        flops += 2.0 * groups * d * di
        tr.append(rl.Transfer("wk", _wbytes(ins[k_wk]), mandatory=True))
        tr.append(rl.Transfer("index key store", (0.5 + 1 / 32) * groups * di, direction="store", mandatory=True))
    if ratio > 1:
        tr.append(rl.Transfer("group state", 2 * 4 * ratio * d * min(n, 64), 2))
    return rl.OpCost("ds_compress", flops, tr, "bf16")


_reg("ds_compress", infer=_compress_infer, ref=_compress_ref, cost=_compress_cost, inplace_writes=True,
     doc="Compressor (ratio 1: norm(wkv x); ratio r: softmax-pooled groups of r) + index keys; cache writes")


# ------------------------------------------------------------------ indexer
def _index_score_ref(a, ins, outs):
    x, qr, wq, wproj, idxk, pos, slots = ins
    ih, d, rd, ratio = a["ih"], a["d"], a["rd"], a["ratio"]
    q = np.asarray(qr, F32) @ np.asarray(wq, F32)
    q = q.reshape(q.shape[0], ih, d)
    c, s = M.rope_cos_sin(_freqs(a), pos)
    q[..., d - rd:] = M.rope_pairs(q[..., d - rd:], c, s)
    q = M.fp4_qdq(q, 32, "e8m0")
    w = (np.asarray(x, F32) @ np.asarray(wproj, F32)) * (d ** -0.5 * a["n_heads"] ** -0.5)
    n, Lc = q.shape[0], idxk.shape[1]
    out = np.zeros((n, Lc), F32)
    for r in range(n):
        L = (int(pos[r]) + 1) // ratio
        if L == 0:
            continue
        k = np.asarray(idxk[int(slots[r]), :L], F32)  # [L, d]
        sc = np.maximum(q[r] @ k.T, 0.0)  # [ih, L]
        out[r, :L] = (sc * w[r][:, None]).sum(0)
    return [out]


def _index_score_cost(a, ins, outs):
    (n, D), dt = ins[0]
    ql, F = ins[2][0]
    ih, d, ratio = a["ih"], a["d"], a["ratio"]
    L = max(1, (a.get("kv_len", 1) if not a.get("chunk") else a.get("prefix", 0) + n) // ratio)
    keys = L
    rows = n
    return rl.OpCost("ds_index_score", 2.0 * n * ql * F + 2.0 * n * D * ih + 2.0 * rows * ih * keys * d, [
        rl.Transfer("x, qr", B[dt] * n * (D + ql)),
        rl.Transfer("wq_b", _wbytes(ins[2]), mandatory=True),
        rl.Transfer("weights_proj", _wbytes(ins[3]), mandatory=True),
        rl.Transfer("index keys", (0.5 + 1 / 32) * keys * d, 1 if a.get("chunk") else n, mandatory=True),
        rl.Transfer("score", 4 * n * keys, direction="store")], "bf16")


_reg("ds_index_score",
     infer=lambda a, x, qr, wq, wp, k, pos, sl: [((x[0][0], k[0][1]), "fp32")],
     ref=_index_score_ref, cost=_index_score_cost,
     doc="Indexer scores of this rank's heads: sum_h relu(q_h . k) * w_h (partial; all-reduce over ranks)")


def _index_select_infer(a, score, pos, *cand):
    (n, Lc), _ = score
    out = [((n, Lc) if a.get("chunk") else (n, a["topk"]), "int32")]
    if a.get("cand_source"):
        out.append(((n, Lc), "int32"))
    return out


def _index_select_ref(a, ins, outs):
    score, pos = ins[0], ins[1]
    cand_in = ins[2] if a.get("uses_cand") else None
    ratio, k = a["ratio"], a["topk"]
    n, Lc = score.shape
    idx = np.full((n, k), -1, np.int32)
    cand_out = np.zeros((n, Lc), np.int32)
    for r in range(n):
        L = (int(pos[r]) + 1) // ratio
        valid = np.arange(Lc) < L
        sc = np.where(valid, score[r], -np.inf).astype(F32)
        if a.get("cand_source"):
            keep = M.select_candidate_blocks(sc[:max(L, 1)] if L else sc[:1], L, a["cand_blocks"], a["cand_bs"])
            cand_out[r, :keep.size] = keep
        if cand_in is not None:
            valid = valid & (cand_in[r] != 0)
        idx[r] = M.topk_positions(sc, valid, k)
    if a.get("chunk"):  # the selection as a mask over the compressed positions
        sel = np.zeros((n, Lc), np.int32)
        for r in range(n):
            sel[r, idx[r][idx[r] >= 0]] = 1
        idx = sel
    return [idx, cand_out] if a.get("cand_source") else [idx]


_reg("ds_index_select", infer=_index_select_infer, ref=_index_select_ref,
     cost=lambda a, ins, outs: _ew("ds_index_select", 4 * int(np.prod(ins[0][0])), 4 * ins[0][0][0] * a["topk"]),
     doc="top-k compressed positions per row (candidate blocks at the source layer; masked after it)")


# ------------------------------------------------------------------ sparse attention
def _window_keys(ring, kv_new, pos, slots, nvalid, r, W):
    """Keys of row r's window: old ring entries before this step's first row of the slot, plus this step's rows."""
    s, p = int(slots[r]), int(pos[r])
    nv = min(int(nvalid[0]), kv_new.shape[0])
    same = [j for j in range(nv) if int(slots[j]) == s] if r < nv else [r]
    p0 = min(int(pos[j]) for j in same)
    keys, kpos = [], []
    for q in range(max(0, p - W + 1), p0):  # old entries
        keys.append(ring[s, q % W])
        kpos.append(q)
    for j in same:
        if p - W < int(pos[j]) <= p:
            keys.append(kv_new[j])
            kpos.append(int(pos[j]))
    return np.asarray(keys, F32).reshape(-1, kv_new.shape[1])


def _attn_ref(a, ins, outs):
    it = iter(ins)
    q, kv_new, ring = next(it), next(it), next(it)
    ckv, idx = (next(it), next(it)) if a["ratio"] else (None, None)
    sink, pos, slots, nvalid = next(it), next(it), next(it), next(it)
    W, scale = ring.shape[1], a["d"] ** -0.5
    n, hq, d = q.shape
    out = np.zeros((n, hq, d), F32)
    for r in range(n):
        if a.get("chunk") and r >= int(nvalid[0]):
            continue  # a chunk's padded rows: 0 (nothing reads them)
        keys = _window_keys(ring, kv_new, pos, slots, nvalid, r, W)
        if ckv is not None:
            sel = np.nonzero(idx[r])[0] if a.get("chunk") else idx[r][idx[r] >= 0]  # ty: ignore[not-subscriptable]  # chunk: a selection mask
            keys = np.concatenate([keys, np.asarray(ckv[int(slots[r]), sel], F32)], 0)
        out[r] = M.sparse_attn_rows(q[r], keys, np.ones(keys.shape[0], bool), sink, scale)
    return [out]


def _attn_infer(a, q, *rest):
    return [(q[0], q[1])]


def _attn_cost(a, ins, outs):
    (n, hq, d), dt = ins[0]
    W = ins[2][0][1]
    chunk = a.get("chunk", False)
    kv_len = a.get("kv_len", 1)
    win = min(W, kv_len) if not chunk else W
    comp = a["topk"] if a["ratio"] else 0
    if a["ratio"]:
        comp = min(comp, max(1, (kv_len if not chunk else a.get("prefix", 0) + n) // a["ratio"]))
    keys = win + comp
    pw = B[ins[2][1]] + SCALE_PER_VALUE["fp8"]
    tr = [rl.Transfer("q", B[dt] * n * hq * d),
          rl.Transfer("o", B[dt] * n * hq * d, direction="store")]
    if chunk:  # the chunk's own window rows are on chip; the prefix window and the selected latents are read
        tr.append(rl.Transfer("window prefix", pw * W * d, mandatory=True))
        if comp:
            tr.append(rl.Transfer("selected latents", (0.5 + 1 / 16) * min(n * comp, max(1, (a.get("prefix", 0)
                                  + n) // a["ratio"])) * d, mandatory=True))
    else:
        tr.append(rl.Transfer("window", pw * win * d, n, mandatory=True))
        if comp:
            tr.append(rl.Transfer("selected latents", (0.5 + 1 / 16) * comp * d, n, mandatory=True))
    return rl.OpCost("ds_sparse_attn", 4.0 * n * hq * keys * d, tr, dt)


_reg("ds_sparse_attn", infer=_attn_infer, ref=_attn_ref, cost=_attn_cost,
     doc="sparse_attn over the sliding window plus the selected compressed latents (K = V), with sinks")


def _o_post_ref(a, ins, outs):
    o, pos = ins
    d, rd = a["d"], a["rd"]
    o = np.asarray(o, F32).copy()
    c, s = M.rope_cos_sin(_freqs(a), pos)
    o[..., d - rd:] = M.rope_pairs(o[..., d - rd:], c, s, inverse=True)
    return [M.fp8_qdq(o.reshape(o.shape[0], -1), 32)]


_reg("ds_o_post", infer=lambda a, o, pos: [((o[0][0], o[0][1] * o[0][2]), o[1])], ref=_o_post_ref,
     cost=lambda a, ins, outs: _ew("ds_o_post", 2 * int(np.prod(ins[0][0])), 2 * int(np.prod(ins[0][0])), "act"),
     doc="inverse rope on the output tail, fp8 qdq before wo_a")


def _grouped_linear_ref(a, ins, outs):
    x, w = ins
    G, din, dout = w.shape
    x = np.asarray(x, F32).reshape(x.shape[0], G, din)
    return [np.einsum("ngd,gdr->ngr", x, np.asarray(w, F32)).reshape(x.shape[0], G * dout)]


def _grouped_linear_cost(a, ins, outs):
    (n, _), dt = ins[0]
    G, din, dout = ins[1][0]
    return rl.OpCost(a.get("label", "grouped_linear"), 2.0 * n * G * din * dout, [
        rl.Transfer("x", B[dt] * n * G * din), rl.Transfer("W", _wbytes(ins[1]), mandatory=True),
        rl.Transfer("y", B[dt] * n * G * dout, direction="store")], dt)


_reg("ds_grouped_linear", infer=lambda a, x, w: [((x[0][0], w[0][0] * w[0][2]), x[1])],
     ref=_grouped_linear_ref, cost=_grouped_linear_cost, doc="block-diagonal linear (wo_a over o_groups)")


# ------------------------------------------------------------------ MoE
def _router_ref(a, ins, outs):
    x, w, bias = ins
    s = M.sqrtsoftplus(np.asarray(x, F32) @ np.asarray(w, F32))
    k = a["top_k"]
    idx = np.argsort(-(s + np.asarray(bias, F32)), axis=-1, kind="stable")[:, :k]
    wt = np.take_along_axis(s, idx, -1)
    if k > 1:
        wt = wt / (wt.sum(-1, keepdims=True) + 1e-20)
    return [idx.astype(np.int32), (wt * a["route_scale"]).astype(F32)]


def _router_cost(a, ins, outs):
    (n, D), dt = ins[0]
    E = ins[1][0][1]
    return rl.OpCost("ds_router", 2.0 * n * D * E, [
        rl.Transfer("x", B[dt] * n * D), rl.Transfer("gate", _wbytes(ins[1]), mandatory=True),
        rl.Transfer("bias", _wbytes(ins[2]), mandatory=True),
        rl.Transfer("idx, w", 8 * n * a["top_k"], direction="store")], "bf16")


_reg("ds_router", infer=lambda a, x, w, b: [((x[0][0], a["top_k"]), "int32"), ((x[0][0], a["top_k"]), "fp32")],
     ref=_router_ref, cost=_router_cost,
     doc="Gate: sqrtsoftplus scores, bias-selected top-k, unbiased normalized weights x route_scale")


def _experts_ref(a, ins, outs):
    """ins: x, idx, wt, w13, w2 and, with per-output-channel scales, s13 [E, 2I] and s2 [E, H] (fp32):
    gate|up = (x @ w13[e]) * s13[e], y += (h @ w2[e]) * s2[e]."""
    x, idx, wt, w13, w2 = ins[:5]
    s13, s2 = (ins[5], ins[6]) if len(ins) > 5 else (None, None)
    e0, E_loc, lim = a["e_first"], w13.shape[0], a["limit"]
    I = w2.shape[1]
    x = np.asarray(x, F32)
    y = np.zeros_like(x)
    for r in range(x.shape[0]):
        for j in range(idx.shape[1]):
            e = int(idx[r, j]) - e0
            if not 0 <= e < E_loc:
                continue
            gu = x[r] @ np.asarray(w13[e], F32)
            if s13 is not None:
                gu = gu * np.asarray(s13[e], F32)
            h = M.swiglu_clamped(gu[:I], gu[I:], lim) * wt[r, j]
            d = h @ np.asarray(w2[e], F32)
            y[r] += d * np.asarray(s2[e], F32) if s2 is not None else d
    return [y]


def _experts_cost(a, ins, outs):
    """Floor of the busiest rank: picks spread evenly over the ep groups (min(E_local, picks) experts read)."""
    (n, D), dt = ins[0]
    E_loc, _, I2 = ins[3][0]
    I = I2 // 2
    picks = -(-n * a["top_k"] // a["ep_groups"])
    used = min(E_loc, picks)
    pw = B[ins[3][1]] + a.get("scale_per_value", 0.0)
    return rl.OpCost("ds_experts", picks * 6.0 * D * I, [
        rl.Transfer("x", B[dt] * n * D),
        rl.Transfer("w13", pw * D * 2 * I, used, mandatory=True),
        rl.Transfer("w2", pw * I * D, used, mandatory=True),
        rl.Transfer("y", 2 * n * D, direction="store")], "fp8" if ins[3][1] in ("fp8", "fp4") else dt,
        note=f"{used} experts read, {picks} picks")


_reg("ds_experts", infer=lambda a, x, i, w, w13, w2, *scales: [(x[0], x[1])], ref=_experts_ref, cost=_experts_cost,
     doc="this rank's routed experts (its EP group, its TP column slice) for the rows routed to them")

_reg("ds_swiglu",
     infer=lambda a, gu: [((*gu[0][:-1], gu[0][-1] // 2), gu[1])],
     ref=lambda a, ins, outs: [M.swiglu_clamped(ins[0][..., :ins[0].shape[-1] // 2],
                                                ins[0][..., ins[0].shape[-1] // 2:], a["limit"])],
     cost=lambda a, ins, outs: _ew("ds_swiglu", 2 * int(np.prod(ins[0][0])), int(np.prod(ins[0][0])), "act"),
     doc="clamped SwiGLU over packed [gate | up]")


# ------------------------------------------------------------------ engram
def _engram_gather_ref(a, ins, outs):
    ids, table = ins[0], ins[1]  # ins[2] (engram_row0, a per-rank input) carries row_first on device
    r0 = a["row_first"]
    R, d = table.shape
    n, c = ids.shape
    out = np.zeros((n, c, d), F32)
    loc = np.asarray(ids, np.int64) - r0
    ok = (loc >= 0) & (loc < R)
    out[ok] = np.asarray(table, F32)[loc[ok]]
    return [out.reshape(n, c * d)]


_reg("ds_engram_gather",
     infer=lambda a, ids, t, *row0: [((ids[0][0], ids[0][1] * t[0][1]), "bf16")],
     ref=_engram_gather_ref,
     cost=lambda a, ins, outs: rl.OpCost("ds_engram_gather", 0.0, [
         rl.Transfer("rows (this rank's share)", (B[ins[1][1]] + 1 / 32) * ins[1][0][1] *
                     -(-ins[0][0][0] * ins[0][0][1] // a.get("world", 1)), mandatory=True),
         rl.Transfer("values", 2 * ins[0][0][0] * ins[0][0][1] * ins[1][0][1], direction="store")],
         "bf16", engine="dma"),
     doc="engram table rows this rank owns (row-sharded table); zeros elsewhere, summed by all-reduce")

_reg("ds_engram_gate",
     infer=lambda a, h, kv, qk: [(h[0], h[1])],
     ref=lambda a, ins, outs: [M.engram_gate(ins[0], ins[1], np.asarray(ins[2], F32), a["eps"])],
     cost=lambda a, ins, outs: _ew("ds_engram_gate", 2 * int(np.prod(ins[0][0])) + 2 * int(np.prod(ins[1][0])),
                                   2 * int(np.prod(ins[0][0])), mandatory=_wbytes(ins[2])),
     doc="Engram gate per hc copy and the shared value added into the residual stream")


# ------------------------------------------------------------------ misc
def _take_row_ref(a, ins, outs):
    x, nvalid = ins
    r = max(0, int(nvalid[0]) - 1)
    return [np.asarray(x, F32)[r:r + 1]]


_reg("ds_take_row", infer=lambda a, x, nv: [((1, *x[0][1:]), x[1])], ref=_take_row_ref,
     cost=lambda a, ins, outs: rl.OpCost("ds_take_row", 0.0, []),
     doc="the last real row of a back-padded prefill chunk")


def _argmax_local_ref(a, ins, outs):
    x = np.asarray(ins[0], F32)
    return [np.stack([x.max(-1), np.argmax(x, -1).astype(F32)], -1)]


def _argmax_pairs_ref(a, ins, outs):
    pr = np.asarray(ins[0], F32)
    v, ix = pr[:, 0::2], pr[:, 1::2]
    r = np.argmax(v, -1)  # first rank holding the max = first global index (ranks own vocabulary in order)
    return [(r * int(a["F"]) + ix[np.arange(len(r)), r]).astype(np.int32)]


_reg("ds_argmax_local", infer=lambda a, x: [((x[0][0], 2), "fp32")], ref=_argmax_local_ref,
     cost=lambda a, ins, outs: _ew("ds_argmax_local", int(np.prod(ins[0][0])) * rl.DTYPE_BYTES[ins[0][1]], 8 * ins[0][0][0]),
     doc="T013: (max, first index) of this rank's vocabulary shard of the logits, fp32 [n, 2]")
_reg("ds_argmax_pairs", infer=lambda a, x: [((x[0][0],), "int32")], ref=_argmax_pairs_ref,
     cost=lambda a, ins, outs: _ew("ds_argmax_pairs", 4 * int(np.prod(ins[0][0])), 4 * ins[0][0][0]),
     doc="T013: the greedy token from the gathered per-rank (max, index) pairs; attr F = columns per rank")


def _onehot_ref(a, ins, outs):
    (h,) = ins
    pre = np.zeros(h.shape[:2], F32)
    pre[:, 0] = 1.0
    return [pre]


_reg("ds_onehot_pre", infer=lambda a, h: [((h[0][0], h[0][1]), "fp32")], ref=_onehot_ref,
     cost=lambda a, ins, outs: rl.OpCost("ds_onehot_pre", 0.0, []), doc="make_identity_pre_mix")

_reg("ds_slice_ids", infer=lambda a, e: [((e[0][0], e[0][2]), e[1])],
     ref=lambda a, ins, outs: [np.asarray(ins[0])[:, a["k"], :]],
     cost=lambda a, ins, outs: rl.OpCost("ds_slice_ids", 0.0, []), doc="engram ids of one engram layer")


# ------------------------------------------------------------------ sharded variants (T001 candidates)
def _hc_part_ref(a, ins, outs):
    x, fn = ins  # fn is this rank's K slice [mix, hc*D/tp]
    xf = np.asarray(x, F32).reshape(x.shape[0], -1)[:, a["k0"]:a["k0"] + fn.shape[1]]
    return [np.concatenate([xf @ np.asarray(fn, F32).T, (xf * xf).sum(-1, keepdims=True)], -1)]


def _hc_part_cost(a, ins, outs):
    (n, _hc, _D), dt = ins[0]
    mix, k = ins[1][0]
    return rl.OpCost("ds_hc_mix_part", 2.0 * n * mix * k, [
        rl.Transfer("x slice", B[dt] * n * k), rl.Transfer("hc_fn slice", _wbytes(ins[1]), mandatory=True),
        rl.Transfer("partials", 4 * n * (mix + 1), direction="store")], "bf16")


_reg("ds_hc_mix_part", infer=lambda a, x, fn: [((x[0][0], fn[0][0] + 1), "fp32")], ref=_hc_part_ref,
     cost=_hc_part_cost, doc="hc mixes over this rank's slice of hc*D: partial projection and sum of squares")


def _hc_fin_ref(a, ins, outs):
    part, scale, base = ins
    hc, D = a["hc"], a["dim"]
    r = 1.0 / np.sqrt(part[:, -1:] / (hc * D) + a["eps"])
    return list(M.hc_split_sinkhorn(part[:, :-1] * r, np.asarray(scale, F32), np.asarray(base, F32), hc,
                                    a["iters"], a["hc_eps"]))


_reg("ds_hc_mix_fin",
     infer=lambda a, part, s, b: [((part[0][0], a["hc"]), "fp32"), ((part[0][0], a["hc"]), "fp32"),
                                  ((part[0][0], a["hc"], a["hc"]), "fp32")],
     ref=_hc_fin_ref, cost=lambda a, ins, outs: rl.OpCost("ds_hc_mix_fin", 0.0, []),
     doc="Sinkhorn split of the all-reduced hc partials")


def _rows_ref(a, ins, outs):
    (x,) = ins
    n = x.shape[0] // a["dp"]
    return [np.asarray(x)[a["g"] * n:(a["g"] + 1) * n]]


_reg("ds_rows", infer=lambda a, x: [((x[0][0] // a["dp"], *x[0][1:]), x[1])], ref=_rows_ref,
     cost=lambda a, ins, outs: rl.OpCost("ds_rows", 0.0, []), doc="this attention-DP group's rows")


def _gather_rows_cost(a, ins, outs):
    shape, dt = ins[0]
    nbytes = B[dt] * int(np.prod(shape))
    w = a["world"]
    return rl.OpCost("all_gather_rows", 0.0, [rl.Transfer("link bytes", nbytes * (w - 1))], dt, engine="cc",
                     latency_key="all_gather", world=w)


def _gather_rows_ref(a, ins, outs):
    if a.get("world", 1) != 1:
        raise NotImplementedError("CPU executor simulates world=1 only")
    return [np.asarray(ins[0], F32)]


_reg("all_gather_rows", infer=lambda a, x: [((x[0][0] * a["world"], *x[0][1:]), x[1])], ref=_gather_rows_ref,
     cost=_gather_rows_cost, doc="concatenate rows across the attention-DP groups")


def _cols_ref(a, ins, outs):
    (x,) = ins
    w = x.shape[-1] // a["parts"]
    return [np.asarray(x)[..., a["part"] * w:(a["part"] + 1) * w]]


_reg("ds_cols", infer=lambda a, x: [((*x[0][:-1], x[0][-1] // a["parts"]), x[1])], ref=_cols_ref,
     cost=lambda a, ins, outs: rl.OpCost("ds_cols", 0.0, []), doc="this rank's slice of the last dim")


def _router_logits_ref(a, ins, outs):
    lg, bias = ins
    s = M.sqrtsoftplus(lg)
    k = a["top_k"]
    idx = np.argsort(-(s + np.asarray(bias, F32)), axis=-1, kind="stable")[:, :k]
    wt = np.take_along_axis(s, idx, -1)
    if k > 1:
        wt = wt / (wt.sum(-1, keepdims=True) + 1e-20)
    return [idx.astype(np.int32), (wt * a["route_scale"]).astype(F32)]


_reg("ds_router_logits",
     infer=lambda a, lg, b: [((lg[0][0], a["top_k"]), "int32"), ((lg[0][0], a["top_k"]), "fp32")],
     ref=_router_logits_ref, cost=lambda a, ins, outs: rl.OpCost("ds_router_logits", 0.0, []),
     doc="router top-k from all-gathered logits (column-split gate)")


# ------------------------------------------------------------------ fp8 double-row dense linear (lin_dtype=fp8dr)
E4M3_MAX = 240.0  # trn2 fp8 e4m3 (IEEE style)


def act_quant_rows(x):
    """Per-row power-of-two scale s (|x / s| <= 240) and x / s rounded to trn2 e4m3 (as kernels/linear.py
    ds_linear_fp8dr). Returns (q as fp32 values, s [rows, 1] fp32)."""
    import ml_dtypes
    x = np.asarray(x, F32)
    amax = np.abs(x).max(-1, keepdims=True)
    s = np.exp2(np.ceil(np.log2(np.maximum(amax, 1e-30) / E4M3_MAX))).astype(F32)
    return (x / s).astype(ml_dtypes.float8_e4m3).astype(F32), s


def _linear_fp8dr_ref(a, ins, outs):
    x, w, s = ins
    lead = x.shape[:-1]
    q, sx = act_quant_rows(x.reshape(-1, x.shape[-1]))
    y = (q @ np.asarray(w, F32)) * sx * np.asarray(s, F32)[None, :]
    return [y.reshape(*lead, -1).astype(F32)]


def _linear_fp8dr_cost(a, ins, outs):
    (*lead, D), dt = ins[0]
    F = ins[1][0][1]
    B = int(np.prod(lead)) if lead else 1
    return rl.linear(B, D, F, dt, weight_dtype="fp8", name=a.get("label", "linear_fp8dr"))


_reg("linear_fp8dr", infer=lambda a, x, w, s: [((*x[0][:-1], w[0][1]), x[1])], ref=_linear_fp8dr_ref,
     cost=_linear_fp8dr_cost,
     doc="x @ W with W trn2 e4m3 times a per-column pow2 scale and x quantized per row (pow2 scale, e4m3)")
