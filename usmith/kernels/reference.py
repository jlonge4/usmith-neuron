"""Reference kernels for decoder-only transformers (Qwen3 family).

NumPy, fp32 math. These are the *semantic* definitions every Neuron kernel is
tested against, and the unfused starting point of a campaign. Each kernel also
registers its W/Q cost as written (unfused), so the entitlement report shows
what fusion would buy.

Layouts (chosen for the engine, not inherited from HF):
  * linear weights are stored [in, out]  (y = x @ W)
  * KV cache per layer is a flat slot array [num_slots, Hkv, d] where
    slot = page * page_size + offset; pages are handed out by the runtime.
"""
from __future__ import annotations

import numpy as np

from .. import roofline as rl
from .registry import register

F32 = np.float32


def _dt(spec):
    return spec[1]


# ------------------------------------------------------------------ embed
def _embed_infer(a, tokens, table):
    return [((tokens[0][0], table[0][1]), a.get("act_dtype", "bf16"))]


def _embed_ref(a, ins, outs):
    tokens, table = ins
    return [table[tokens.astype(np.int64)].astype(F32)]


def _embed_cost(a, ins, outs):
    (n,), _ = ins[0]
    D = ins[1][0][1]
    p = rl.DTYPE_BYTES[ins[1][1]]
    return rl.OpCost("embed", 0.0, [rl.Transfer("rows", p * D, n, mandatory=True), rl.Transfer("h", p * n * D, direction="store")])


register("embed", infer=_embed_infer, ref=_embed_ref, cost=_embed_cost, doc="row gather from the embedding table")


# ------------------------------------------------------------------ rmsnorm
def _rms(x, w, eps):
    x = x.astype(F32)
    var = np.mean(x * x, axis=-1, keepdims=True)
    return (x / np.sqrt(var + eps)) * w.astype(F32)


def _same_as_first(a, x, *rest):
    return [(x[0], x[1])]


def _rmsnorm_ref(a, ins, outs):
    x, w = ins
    return [_rms(x, w, a.get("eps", 1e-6))]


def _ew_cost(name, n_in, n_out):
    def cost(a, ins, outs):
        shape, dt = ins[0]
        n = int(np.prod(shape))
        op = rl.elementwise(n, n_in, n_out, dt, name=name)
        if len(ins) > n_in:  # small weight vectors
            for extra in ins[n_in:]:
                op.transfers.append(rl.Transfer("w", rl.DTYPE_BYTES[extra[1]] * int(np.prod(extra[0])), mandatory=True))
        return op
    return cost


register("rmsnorm", infer=_same_as_first, ref=_rmsnorm_ref, cost=_ew_cost("rmsnorm", 1, 1))


# ------------------------------------------------------------------ add
def _add_ref(a, ins, outs):
    return [ins[0].astype(F32) + ins[1].astype(F32)]


def _add_cost(a, ins, outs):
    shape, dt = ins[0]
    return rl.elementwise(int(np.prod(shape)), 2, 1, dt, name="add")


register("add", infer=_same_as_first, ref=_add_ref, cost=_add_cost)


# ------------------------------------------------------------------ add_rmsnorm (fused example)
def _add_rmsnorm_infer(a, x, r, w):
    return [(x[0], x[1]), (x[0], x[1])]


def _add_rmsnorm_ref(a, ins, outs):
    x, r, w = ins
    s = x.astype(F32) + r.astype(F32)
    return [s, _rms(s, w, a.get("eps", 1e-6))]


def _add_rmsnorm_cost(a, ins, outs):
    shape, dt = ins[0]
    n = int(np.prod(shape))
    op = rl.elementwise(n, 2, 2, dt, name="add_rmsnorm")
    op.transfers.append(rl.Transfer("w", rl.DTYPE_BYTES[ins[2][1]] * int(np.prod(ins[2][0])), mandatory=True))
    return op


register("add_rmsnorm", infer=_add_rmsnorm_infer, ref=_add_rmsnorm_ref, cost=_add_rmsnorm_cost,
         doc="fused residual add + RMSNorm: one read of each input instead of add's write+read")


# ------------------------------------------------------------------ linear
def _linear_infer(a, x, w):
    (*lead, D), dt = x
    D2, F = w[0]
    if D != D2:
        raise ValueError(f"linear: x has D={D}, W is {w[0]}")
    return [((*lead, F), dt)]


def _linear_ref(a, ins, outs):
    x, w = ins
    return [x.astype(F32) @ w.astype(F32)]


def _linear_cost(a, ins, outs):
    (*lead, D), dt = ins[0]
    F = ins[1][0][1]
    B = int(np.prod(lead)) if lead else 1
    return rl.linear(B, D, F, dt, weight_dtype=ins[1][1], name=a.get("label", "linear"))


register("linear", infer=_linear_infer, ref=_linear_ref, cost=_linear_cost)


# ------------------------------------------------------------------ qk_norm_rope
def rope_cos_sin(positions, d, theta):
    inv = 1.0 / (theta ** (np.arange(0, d, 2, dtype=np.float64) / d))
    f = positions.astype(np.float64)[:, None] * inv[None, :]
    emb = np.concatenate([f, f], axis=-1)
    return np.cos(emb).astype(F32), np.sin(emb).astype(F32)


def _rotate_half(x):
    h = x.shape[-1] // 2
    return np.concatenate([-x[..., h:], x[..., :h]], axis=-1)


def _qknr_infer(a, qkv, qn, kn, pos):
    (n, _), dt = qkv
    hq, hkv, d = a["hq"], a["hkv"], a["d"]
    return [((n, hq, d), dt), ((n, hkv, d), dt), ((n, hkv, d), dt)]


def _qknr_ref(a, ins, outs):
    qkv, qn, kn, pos = ins
    hq, hkv, d, eps = a["hq"], a["hkv"], a["d"], a.get("eps", 1e-6)
    n = qkv.shape[0]
    q = qkv[:, : hq * d].reshape(n, hq, d)
    k = qkv[:, hq * d: (hq + hkv) * d].reshape(n, hkv, d)
    v = qkv[:, (hq + hkv) * d:].reshape(n, hkv, d).astype(F32)
    q = _rms(q, qn, eps)
    k = _rms(k, kn, eps)
    cos, sin = rope_cos_sin(pos, d, a.get("rope_theta", 1e6))
    cos, sin = cos[:, None, :], sin[:, None, :]
    q = q * cos + _rotate_half(q) * sin
    k = k * cos + _rotate_half(k) * sin
    return [q, k, v]


def _qknr_cost(a, ins, outs):
    (n, w), dt = ins[0]
    return rl.elementwise(n * w, 1, 1, dt, name="qk_norm_rope")


register("qk_norm_rope", infer=_qknr_infer, ref=_qknr_ref, cost=_qknr_cost,
         doc="split packed qkv, per-head RMSNorm on q and k (Qwen3), rotary embedding")


# ------------------------------------------------------------------ kv_write
def _kvw_infer(a, k, v, slots, kc, vc):
    return [(kc[0], kc[1]), (vc[0], vc[1])]


def _kvw_ref(a, ins, outs):
    k, v, slots, kc, vc = ins
    s = slots.astype(np.int64)
    kc[s] = k.reshape(kc[s].shape)
    vc[s] = v.reshape(vc[s].shape)  # v may come straight from a linear: [n, h*d]
    return [kc, vc]


def _kvw_cost(a, ins, outs):
    (n, h, d), dt = ins[0]
    p = rl.DTYPE_BYTES[ins[3][1]]
    return rl.OpCost("kv_write", 0.0, [rl.Transfer("k,v in", 2 * p * n * h * d),
                                        rl.Transfer("k,v store", 2 * p * n * h * d, direction="store", mandatory=True)], dt)


register("kv_write", infer=_kvw_infer, ref=_kvw_ref, cost=_kvw_cost, inplace_writes=True,
         doc="scatter new K/V rows into the paged cache (in place)")


# ------------------------------------------------------------------ attention
def _slots_for(block_table, length, page_size):
    t = np.arange(length)
    return block_table[t // page_size].astype(np.int64) * page_size + (t % page_size)


def _attn_dec_infer(a, q, kc, vc, bt, lens):
    (n, hq, d), dt = q
    return [((n, hq * d), dt)]


def _attn_dec_ref(a, ins, outs):
    q, kc, vc, bt, lens = ins
    n, hq, d = q.shape
    hkv = kc.shape[1]
    g = hq // hkv
    ps = a["page_size"]
    out = np.zeros((n, hq, d), F32)
    for b in range(n):
        L = int(lens[b])
        if L == 0:
            continue
        s = _slots_for(bt[b], L, ps)
        K = kc[s].astype(F32)  # [L, hkv, d]
        V = vc[s].astype(F32)
        for h in range(hq):
            sc = (K[:, h // g, :] @ q[b, h]) / np.sqrt(d)
            sc = np.exp(sc - sc.max())
            out[b, h] = (sc / sc.sum()) @ V[:, h // g, :]
    return [out.reshape(n, hq * d)]


def _attn_dec_cost(a, ins, outs):
    (n, hq, d), dt = ins[0]
    hkv = ins[1][0][1]
    L = a.get("kv_len", 1)
    return rl.attention_decode(n, hq, hkv, d, L, dt, kv_dtype=ins[1][1])


register("attn_decode", infer=_attn_dec_infer, ref=_attn_dec_ref, cost=_attn_dec_cost,
         doc="paged GQA decode attention; lens include the token just written")


def _attn_pre_infer(a, q, kc, vc, bt, pos):
    (n, hq, d), dt = q
    return [((n, hq * d), dt)]


def _attn_pre_ref(a, ins, outs):
    q, kc, vc, bt, pos = ins
    n, hq, d = q.shape
    hkv = kc.shape[1]
    g = hq // hkv
    ps = a["page_size"]
    L = int(pos.max()) + 1
    s = _slots_for(bt, L, ps)
    K = kc[s].astype(F32)
    V = vc[s].astype(F32)
    mask = np.arange(L)[None, :] <= pos[:, None]  # [n, L]
    out = np.zeros((n, hq, d), F32)
    for h in range(hq):
        sc = (q[:, h, :] @ K[:, h // g, :].T) / np.sqrt(d)
        sc = np.where(mask, sc, -np.inf)
        sc = np.exp(sc - sc.max(axis=1, keepdims=True))
        out[:, h] = (sc / sc.sum(axis=1, keepdims=True)) @ V[:, h // g, :]
    return [out.reshape(n, hq * d)]


def _attn_pre_cost(a, ins, outs):
    (n, hq, d), dt = ins[0]
    hkv = ins[1][0][1]
    return rl.attention_prefill(n, a.get("prefix", 0), hq, hkv, d, dt, fused=True)


register("attn_prefill", infer=_attn_pre_infer, ref=_attn_pre_ref, cost=_attn_pre_cost,
         doc="causal paged attention for one request's chunk (after its K/V were written)")


# ------------------------------------------------------------------ silu_mul
def _silu_mul_infer(a, gu):
    (*lead, f2), dt = gu
    return [((*lead, f2 // 2), dt)]


def _silu_mul_ref(a, ins, outs):
    gu = ins[0].astype(F32)
    f = gu.shape[-1] // 2
    g, u = gu[..., :f], gu[..., f:]
    return [g / (1.0 + np.exp(-g)) * u]


def _silu_mul_cost(a, ins, outs):
    shape, dt = ins[0]
    n = int(np.prod(shape))
    p = rl.DTYPE_BYTES[dt]
    return rl.OpCost("silu_mul", 0.0, [rl.Transfer("gate,up", p * n), rl.Transfer("out", p * n // 2, direction="store")],
                     dt, engine="act")


register("silu_mul", infer=_silu_mul_infer, ref=_silu_mul_ref, cost=_silu_mul_cost,
         doc="SwiGLU activation over packed [gate | up]")


# ------------------------------------------------------------------ argmax (greedy sample on device)
def _argmax_infer(a, logits):
    (n, _), _ = logits
    return [((n,), "int32")]


def _argmax_ref(a, ins, outs):
    return [np.argmax(ins[0], axis=-1).astype(np.int32)]


def _argmax_cost(a, ins, outs):
    shape, dt = ins[0]
    return rl.elementwise(int(np.prod(shape)), 1, 0, dt, name="argmax")


register("argmax", infer=_argmax_infer, ref=_argmax_ref, cost=_argmax_cost)


# ------------------------------------------------------------------ select rows (last token of a prefill chunk)
def _take_last_infer(a, x):
    (_, *rest), dt = x
    return [((1, *rest), dt)]


def _take_last_ref(a, ins, outs):
    return [ins[0][-1:].astype(F32)]


register("take_last", infer=_take_last_infer, ref=_take_last_ref,
         cost=lambda a, ins, outs: rl.OpCost("take_last", 0.0, []))


# ------------------------------------------------------------------ collectives
def _coll_cost(kind):
    def cost(a, ins, outs):
        shape, dt = ins[0]
        # wire_dtype: the collective runs in another dtype than its tensor (e.g. an fp32 all-reduce of
        # bf16 partials, so the 2(n-1) additions accumulate in fp32)
        nbytes = rl.DTYPE_BYTES[a.get("wire_dtype", dt)] * int(np.prod(shape))
        tp = a.get("world", 1)
        # ring: all-reduce moves 2(n-1)/n of the buffer per rank, all-gather (n-1)/n of the output
        factor = 2 * (tp - 1) / tp if kind == "all_reduce" else (tp - 1)
        return rl.OpCost(kind, 0.0, [rl.Transfer("link bytes", nbytes * factor)], dt, engine="cc",
                         latency_key=kind, world=tp)
    return cost


def _allreduce_ref(a, ins, outs):
    if a.get("world", 1) != 1:
        raise NotImplementedError("CPU executor simulates world=1 only; multi-rank runs on Neuron")
    return [ins[0].astype(F32)]


def _allgather_infer(a, x):
    (*lead, n), dt = x
    return [((*lead, n * a.get("world", 1)), dt)]


register("all_reduce", infer=_same_as_first, ref=_allreduce_ref, cost=_coll_cost("all_reduce"),
         doc="sum across TP ranks; on Neuron: nki.collectives.all_reduce inside the step kernel")
register("all_gather", infer=_allgather_infer, ref=_allreduce_ref, cost=_coll_cost("all_gather"),
         doc="concatenate the last dim across TP ranks")
