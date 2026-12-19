"""Reference kernels for Qwen3.6-35B-A3B's text model (Qwen3.5-MoE architecture).

These are the semantic definitions the NKI kernels are tested against and the
kernels the CPU ``pyref`` executor runs. NumPy, fp32 math, written for clarity.

The model differs from Qwen3 (dense) in three places:

* 30 of 40 layers are Gated DeltaNet (linear attention): a short causal
  convolution, then the gated delta rule with per-sequence conv and recurrent
  state, then a gated RMSNorm.
* the 10 full-attention layers use 2 KV heads and head_dim 256, a partial
  rotary (0.25) and an output gate (q_proj emits query and gate halves).
* every layer's MLP is a sparse MoE: 256 experts, top-8, renormalized router,
  plus a shared expert scaled by a sigmoid gate.

RMSNorm in this model is ``x * rsqrt(mean(x^2)+eps) * (1 + w)``; the Gated
DeltaNet output norm is the exception and uses ``w`` directly.

Tensor-parallel layout per rank (tp=8): 2 key / 4 value DeltaNet heads, 2 query
heads and 1 replicated KV head for full attention, and either every expert's
intermediate split 8 ways (``moe_layout: tp``) or 32 whole experts on the rank
(``moe_layout: ep``).
"""
from __future__ import annotations

import numpy as np

from usmith import roofline as rl
from usmith.kernels.registry import register

F32 = np.float32


# ------------------------------------------------------------------ helpers
def _silu(x):
    return x / (1.0 + np.exp(-x))


def _softplus(x):
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def _rms(x, w, eps, one_plus_w=True):
    x = x.astype(F32)
    y = x * (1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps))
    return y * (1.0 + w.astype(F32) if one_plus_w else w.astype(F32))


def _rotate_half(x):
    h = x.shape[-1] // 2
    return np.concatenate([-x[..., h:], x[..., :h]], axis=-1)


# ------------------------------------------------------------------ norms
def _rmsnorm_1p_infer(a, x, w):
    return [(x[0], x[1])]


def _rmsnorm_1p_ref(a, ins, outs):
    x, w = ins
    return [_rms(x, w, a.get("eps", 1e-6), one_plus_w=True)]


def _rmsnorm_1p_cost(a, ins, outs):
    shape, dt = ins[0]
    n = int(np.prod(shape))
    p = rl.DTYPE_BYTES[dt]
    return rl.OpCost("rmsnorm_1p", 0.0, [
        rl.Transfer("x", p * n), rl.Transfer("w", p * int(np.prod(ins[1][0])), mandatory=True),
        rl.Transfer("y", p * n, direction="store")], dt, engine="ve")


register("rmsnorm_1p", infer=_rmsnorm_1p_infer, ref=_rmsnorm_1p_ref, cost=_rmsnorm_1p_cost,
         doc="RMSNorm with the Qwen3.5 weight offset: y = x/rms(x) * (1 + w)")


# ------------------------------------------------------------------ gated delta net
def _gdn_conv_cost(a, ins, outs):
    (n, C), dt = ins[0]
    p = rl.DTYPE_BYTES[dt]
    K = ins[1][0][1]
    ps = rl.DTYPE_BYTES[ins[2][1]]
    nstate = int(np.prod(ins[2][0]))
    return rl.OpCost("gdn_conv", 2.0 * n * C * K, [
        rl.Transfer("qkv", p * n * C), rl.Transfer("conv_w", p * C * K, mandatory=True),
        rl.Transfer("state", ps * nstate), rl.Transfer("y", p * n * C, direction="store"),
        rl.Transfer("state store", ps * nstate, direction="store")], dt, engine="ve")


def _gdn_conv_ref(a, ins, outs):
    qkv, conv_w, state = ins
    k = conv_w.shape[1]
    hist = np.concatenate([state.T.astype(F32), qkv.astype(F32)], axis=0)  # [K-1+n, C]
    y = sum(hist[j:j + qkv.shape[0]] * conv_w[:, j] for j in range(k))
    state[...] = hist[-(k - 1):].T
    return [_silu(y), state]


def _gdn_conv_infer(a, qkv, conv_w, state):
    return [(qkv[0], qkv[1]), (state[0], state[1])]


register("gdn_conv", infer=_gdn_conv_infer, ref=_gdn_conv_ref, cost=_gdn_conv_cost, inplace_writes=True,
         doc="causal depthwise conv over one chunk, continuing from and updating [C, K-1] state")


def _gdn_conv_dec_infer(a, qkv, conv_w, state):
    (b, c), dt = qkv
    return [((b, c), dt), (state[0], state[1])]


def _gdn_conv_dec_ref(a, ins, outs):
    qkv, conv_w, state = ins
    b, c = qkv.shape
    k = conv_w.shape[1]
    out = np.zeros((b, c), F32)
    for i in range(b):
        hist = np.concatenate([state[i].T.astype(F32), qkv[i][None, :].astype(F32)], axis=0)
        out[i] = _silu(sum(hist[j:j + 1] * conv_w[:, j] for j in range(k)))[0]
        state[i] = hist[-(k - 1):].T
    return [out, state]


def _gdn_conv_dec_cost(a, ins, outs):
    (b, c), dt = ins[0]
    p = rl.DTYPE_BYTES[dt]
    K = ins[1][0][1]
    ps = rl.DTYPE_BYTES[ins[2][1]]
    nstate = int(np.prod(ins[2][0]))
    return rl.OpCost("gdn_conv_dec", 2.0 * b * c * K, [
        rl.Transfer("qkv", p * b * c), rl.Transfer("conv_w", p * c * K, mandatory=True),
        rl.Transfer("state", ps * nstate), rl.Transfer("y", p * b * c, direction="store"),
        rl.Transfer("state store", ps * nstate, direction="store")], dt, engine="ve")


register("gdn_conv_dec", infer=_gdn_conv_dec_infer, ref=_gdn_conv_dec_ref, cost=_gdn_conv_dec_cost,
         inplace_writes=True, doc="per-row causal conv for B decode rows, each with its own state")


def _gdn_split(a, y):
    """Split a conv output into q/k/v and repeat the key heads over the value heads."""
    hk, hv, dk, dv = a["hk"], a["hv"], a["dk"], a["dv"]
    n = y.shape[0]
    q, k, v = np.split(y, [hk * dk, 2 * hk * dk], axis=-1)
    q = q.reshape(n, hk, dk).repeat(hv // hk, axis=1)
    k = k.reshape(n, hk, dk).repeat(hv // hk, axis=1)
    v = v.reshape(n, hv, dv)
    l2 = lambda t: t * (1.0 / np.sqrt((t * t).sum(-1, keepdims=True) + 1e-6))
    return l2(q) / np.sqrt(dk), l2(k), v


def _gdn_gates(a, b, x_a, dt_bias, a_log):
    beta = 1.0 / (1.0 + np.exp(-b.astype(F32)))
    g = -np.exp(a_log.astype(F32)) * _softplus(x_a.astype(F32) + dt_bias.astype(F32))
    return g, beta


def _gdn_delta_ref(a, ins, outs):
    y, b, x_a, dt_bias, a_log, state = ins
    q, k, v = _gdn_split(a, y.astype(F32))
    g, beta = _gdn_gates(a, b, x_a, dt_bias, a_log)
    n = y.shape[0]
    o = np.zeros((n, a["hv"], a["dv"]), F32)
    for t in range(n):
        state *= np.exp(g[t])[:, None, None]
        kv = np.einsum("hkv,hk->hv", state, k[t])
        state += k[t][:, :, None] * ((v[t] - kv) * beta[t, :, None])[:, None, :]
        o[t] = np.einsum("hkv,hk->hv", state, q[t])
    return [o.reshape(n, a["hv"] * a["dv"]), state]


def _gdn_delta_dec_ref(a, ins, outs):
    y, b, x_a, dt_bias, a_log, state = ins
    batch = y.shape[0]
    o = np.zeros((batch, a["hv"], a["dv"]), F32)
    g, beta = _gdn_gates(a, b, x_a, dt_bias, a_log)
    for i in range(batch):
        q, k, v = _gdn_split(a, y[i][None, :].astype(F32))
        s = state[i]
        s *= np.exp(g[i])[:, None, None]
        kv = np.einsum("hkv,hk->hv", s, k[0])
        s += k[0][:, :, None] * ((v[0] - kv) * beta[i, :, None])[:, None, :]
        o[i] = np.einsum("hkv,hk->hv", s, q[0])
        state[i] = s
    return [o.reshape(batch, a["hv"] * a["dv"]), state]


def _gdn_delta_infer(a, y, b, x_a, dt_bias, a_log, state):
    (n, _), dt = y
    hv, dv = a["hv"], a["dv"]
    return [((n, hv * dv), dt), (state[0], state[1])]


def _gdn_delta_dec_infer(a, y, b, x_a, dt_bias, a_log, state):
    (batch, _), dt = y
    hv, dv = a["hv"], a["dv"]
    return [((batch, hv * dv), dt), (state[0], state[1])]


def _gdn_delta_cost(a, ins, outs, name="gdn_delta"):
    shape, dt = ins[0]
    n = int(np.prod(shape[:-1]))
    hv, dk, dv = a["hv"], a["dk"], a["dv"]
    p = rl.DTYPE_BYTES[dt]
    C = 2 * a["hk"] * dk + hv * dv
    ps = rl.DTYPE_BYTES[ins[5][1]]
    nstate = int(np.prod(ins[5][0]))
    return rl.OpCost(name, 8.0 * n * hv * dk * dv, [
        rl.Transfer("conv qkv", p * n * C), rl.Transfer("b,a", 2 * p * n * hv),
        rl.Transfer("dt_bias,a_log", 2 * p * hv, mandatory=True),
        rl.Transfer("recurrent state", ps * nstate),
        rl.Transfer("o", p * n * hv * dv, direction="store"),
        rl.Transfer("state store", ps * nstate, direction="store")], dt)


register("gdn_delta", infer=_gdn_delta_infer, ref=_gdn_delta_ref,
         cost=lambda a, ins, outs: _gdn_delta_cost(a, ins, outs, "gdn_delta"), inplace_writes=True,
         doc="chunked gated delta rule over one sequence; updates the recurrent state in place")


def _gdn_delta_dec_cost(a, ins, outs):
    return _gdn_delta_cost(a, ins, outs, "gdn_delta_dec")


register("gdn_delta_dec", infer=_gdn_delta_dec_infer, ref=_gdn_delta_dec_ref, cost=_gdn_delta_dec_cost,
         inplace_writes=True, doc="one token of the gated delta rule for B decode rows with carried state")


def _gdn_norm_infer(a, o, z, w):
    return [(o[0], o[1])]


def _gdn_norm_ref(a, ins, outs):
    o, z, w = ins
    n = o.shape[0]
    hv, dv = a["hv"], a["dv"]
    o = o.reshape(n, hv, dv).astype(F32)
    z = z.reshape(n, hv, dv).astype(F32)
    gz = 1.0 / (1.0 + np.exp(-z)) if a.get("gate", "silu") == "sigmoid" else _silu(z)
    return [(o * (1.0 / np.sqrt(np.mean(o * o, axis=-1, keepdims=True) + a.get("eps", 1e-6)))
             * w.astype(F32) * gz).reshape(n, hv * dv)]


def _gdn_norm_cost(a, ins, outs):
    shape, dt = ins[0]
    n = int(np.prod(shape))
    p = rl.DTYPE_BYTES[dt]
    return rl.OpCost("gdn_gated_norm", 0.0, [
        rl.Transfer("o", p * n), rl.Transfer("z", p * n),
        rl.Transfer("w", p * int(np.prod(ins[2][0])), mandatory=True),
        rl.Transfer("y", p * n, direction="store")], dt, engine="ve")


register("gdn_gated_norm", infer=_gdn_norm_infer, ref=_gdn_norm_ref, cost=_gdn_norm_cost,
         doc="per-value-head RMSNorm (no weight offset) times silu(z), or sigmoid(z) with gate=\"sigmoid\" (Qwen4)")


# ------------------------------------------------------------------ full attention
def _qkn_gated_infer(a, qgate, k, qn, kn, pos):
    (n, _), dt = qgate
    hq, hkv, d = a["hq"], a["hkv"], a["d"]
    return [((n, hq, d), dt), ((n, hkv, d), dt), ((n, hq * d), dt)]


def _qkn_gated_ref(a, ins, outs):
    qgate, k_in, qn, kn, pos = ins
    n = qgate.shape[0]
    hq, hkv, d = a["hq"], a["hkv"], a["d"]
    rot = a["rotary_dim"]
    # q_proj in Qwen3.5 emits per head [q (d) | gate (d)] before the two halves are chunked.
    qg = qgate.reshape(n, hq, 2, d)
    q, gate = qg[:, :, 0, :], qg[:, :, 1, :].reshape(n, hq * d)
    k = k_in.reshape(n, hkv, d)
    q = _rms(q, qn, a.get("eps", 1e-6))
    k = _rms(k, kn, a.get("eps", 1e-6))
    inv = 1.0 / (a.get("rope_theta", 1e7) ** (np.arange(0, rot, 2, dtype=np.float64) / rot))
    if pos.ndim == 2:  # M-RoPE [3, n]: frequency j rotates by the position on axis freq_axis[j]
        ax = _mrope_axis(len(inv), a["mrope_section"])
        f = pos.astype(np.float64)[ax].T * inv[None, :]
    else:
        f = pos.astype(np.float64)[:, None] * inv[None, :]
    cos, sin = np.cos(f), np.sin(f)
    cos, sin = np.concatenate([cos, cos], -1), np.concatenate([sin, sin], -1)  # transformers' text rotary
    cos, sin = cos[:, None, :], sin[:, None, :]
    q = np.concatenate([q[..., :rot] * cos + _rotate_half(q[..., :rot]) * sin, q[..., rot:]], axis=-1)
    k = np.concatenate([k[..., :rot] * cos + _rotate_half(k[..., :rot]) * sin, k[..., rot:]], axis=-1)
    return [q, k, gate]


def _mrope_axis(n_freq, section):
    """transformers' interleaved M-RoPE layout: H on j % 3 == 1 (j < 3 * section[1]), W on j % 3 == 2
    (j < 3 * section[2]), T elsewhere."""
    ax = np.zeros(n_freq, np.int64)
    for dim in (1, 2):
        ax[dim:section[dim] * 3:3] = dim
    return ax


def _qkn_gated_cost(a, ins, outs):
    (n, *_), dt = ins[0]
    return rl.elementwise(n * a["hq"] * a["d"] * 2, 1, 1, dt, name="qk_norm_rope_gated")


register("qk_norm_rope_gated", infer=_qkn_gated_infer, ref=_qkn_gated_ref, cost=_qkn_gated_cost,
         doc="split q|gate, per-head RMSNorm with (1+w), partial rotary on q and the single KV head")


def _sig_mul_infer(a, x, gate):
    return [(x[0], x[1])]


def _sig_mul_ref(a, ins, outs):
    x, gate = ins
    return [x.astype(F32) * (1.0 / (1.0 + np.exp(-gate.astype(F32))))]


def _sig_mul_cost(a, ins, outs):
    shape, dt = ins[0]
    n = int(np.prod(shape))
    p = rl.DTYPE_BYTES[dt]
    m = int(np.prod(ins[1][0]))
    return rl.OpCost("sigmoid_mul", 0.0, [
        rl.Transfer("x", p * n), rl.Transfer("gate", p * m),
        rl.Transfer("y", p * n, direction="store")], dt, engine="ve")


register("sigmoid_mul", infer=_sig_mul_infer, ref=_sig_mul_ref, cost=_sig_mul_cost,
         doc="x * sigmoid(gate); gate may broadcast on its last dim (attention and shared-expert gates)")


# ------------------------------------------------------------------ MoE
def _router_infer(a, x, w):
    (n, _), dt = x
    k = a["top_k"]
    return [((n, k), "int32"), ((n, k), dt)]


def _router_ref(a, ins, outs):
    x, w = ins
    logits = x.astype(F32) @ w.astype(F32)
    p = np.exp(logits - logits.max(axis=-1, keepdims=True))
    p /= p.sum(axis=-1, keepdims=True)
    k = a["top_k"]
    idx = np.argsort(-p, axis=-1)[:, :k]
    val = np.take_along_axis(p, idx, axis=-1)
    val = val / val.sum(axis=-1, keepdims=True)
    return [idx.astype(np.int32), val]


def _router_cost(a, ins, outs):
    (n, D), dt = ins[0]
    E = ins[1][0][1]
    p = rl.DTYPE_BYTES[dt]
    return rl.OpCost("moe_router", 2.0 * n * D * E, [
        rl.Transfer("x", p * n * D), rl.Transfer("router", p * D * E, mandatory=True),
        rl.Transfer("weights", p * n * a["top_k"], direction="store")], dt)


register("moe_router", infer=_router_infer, ref=_router_ref, cost=_router_cost,
         doc="full softmax over E experts, top-k, renormalized weights (fp32 scoring)")


def _dispatch_infer(a, x, indices, weights):
    (n, D), dt = x
    k = a["top_k"]
    R = -(-n * k // a["ep_world"])
    return [((R, D), dt), ((R,), "int32"), ((R,), "int32"), ((R,), dt)]


def _dispatch_ref(a, ins, outs):
    x, indices, weights = ins
    n, D = x.shape
    k, world, rank = a["top_k"], a["ep_world"], a["ep_rank"]
    per = a["num_experts"] // world
    rows, expert, token, w = [], [], [], []
    for i in range(n):
        for j in range(k):
            e = int(indices[i, j])
            if e // per != rank:
                continue
            rows.append(x[i])
            expert.append(e - rank * per)
            token.append(i)
            w.append(weights[i, j])
    R = -(-n * k // world)
    pad = R - len(rows)
    out = np.zeros((R, D), F32)
    out[:len(rows)] = np.asarray(rows, dtype=F32) if rows else 0
    return [out, np.pad(np.asarray(expert, np.int32), (0, pad), constant_values=-1),
            np.pad(np.asarray(token, np.int32), (0, pad), constant_values=-1),
            np.pad(np.asarray(w, F32), (0, pad), constant_values=0.0)]


def _dispatch_cost(a, ins, outs):
    (n, D), dt = ins[0]
    p = rl.DTYPE_BYTES[dt]
    R = -(-n * a["top_k"] // a["ep_world"])
    return rl.OpCost("moe_dispatch", 0.0, [
        rl.Transfer("x", p * n * D),
        rl.Transfer("send assignments", p * n * a["top_k"] * D),
        rl.Transfer("receive local rows", p * R * D),
        rl.Transfer("routed", p * R * D, direction="store")], dt, engine="cc", latency_key="all_to_all")


register("moe_dispatch", infer=_dispatch_infer, ref=_dispatch_ref, cost=_dispatch_cost,
         doc="EP all-to-all: send each assignment to its expert's rank, keep this rank's rows")


def _experts_ep_infer(a, routed, expert, w_gu, w_d):
    return [(routed[0], routed[1])]


def _experts_ep_ref(a, ins, outs):
    routed, expert, w_gu, w_d = ins
    routed = routed.astype(F32)
    out = np.zeros_like(routed)
    I = w_d.shape[1]
    for r in range(routed.shape[0]):
        e = int(expert[r])
        if e < 0:
            continue
        gu = routed[r] @ w_gu[e].astype(F32).T
        gate, up = gu[:I], gu[I:]
        out[r] = (_silu(gate) * up) @ w_d[e].astype(F32).T
    return [out]


def _experts_ep_cost(a, ins, outs):
    (R, D), dt = ins[0]
    E_local, I = a["e_local"], a["expert_inter"]
    p = rl.DTYPE_BYTES[dt]
    used = min(E_local, R)
    return rl.OpCost("moe_experts_ep", R * 6.0 * D * I, [
        rl.Transfer("routed", p * R * D),
        rl.Transfer("w_gate_up", p * D * 2 * I, used, mandatory=True),
        rl.Transfer("w_down", p * I * D, used, mandatory=True),
        rl.Transfer("y", p * R * D, direction="store")], dt)


register("moe_experts_ep", infer=_experts_ep_infer, ref=_experts_ep_ref, cost=_experts_ep_cost,
         doc="whole experts on this EP rank, applied to the rows dispatched to it")


def _experts_tp_infer(a, x, indices, weights, w_gu, w_d):
    return [(x[0], x[1])]


def _experts_tp_ref(a, ins, outs):
    x, indices, weights, w_gu, w_d = ins
    n, D = x.shape
    k, I_local = a["top_k"], a["expert_inter"] // a["tp"]
    out = np.zeros((n, D), F32)
    for i in range(n):
        for j in range(k):
            e = int(indices[i, j])
            gu = x[i].astype(F32) @ w_gu[e].astype(F32).T
            gate, up = gu[:I_local], gu[I_local:]
            out[i] += ((_silu(gate) * up) @ w_d[e].astype(F32).T) * weights[i, j]
    return [out]


def _experts_tp_cost(a, ins, outs):
    (n, D), dt = ins[0]
    E, I_local, k = a["num_experts"], a["expert_inter"] // a["tp"], a["top_k"]
    p = rl.DTYPE_BYTES[dt]
    used = min(E, n * k)
    return rl.OpCost("moe_experts_tp", n * k * 6.0 * D * I_local, [
        rl.Transfer("x", p * n * D),
        rl.Transfer("w_gate_up", p * D * 2 * I_local, used, mandatory=True),
        rl.Transfer("w_down", p * I_local * D, used, mandatory=True),
        rl.Transfer("y", p * n * D, direction="store")], dt)


register("moe_experts_tp", infer=_experts_tp_infer, ref=_experts_tp_ref, cost=_experts_tp_cost,
         doc="TP-sharded experts: every expert's intermediate split over ranks, partial output summed by all-reduce")


def _combine_infer(a, routed_y, token, weight):
    (_R, D), dt = routed_y
    return [((a["tokens"], D), dt)]


def _combine_ref(a, ins, outs):
    routed_y, token, weight = ins
    out = np.zeros((a["tokens"], routed_y.shape[1]), F32)
    for r in range(routed_y.shape[0]):
        t = int(token[r])
        if t < 0:
            continue
        out[t] += routed_y[r].astype(F32) * weight[r]
    return [out]


def _combine_cost(a, ins, outs):
    (R, D), dt = ins[0]
    p = rl.DTYPE_BYTES[dt]
    return rl.OpCost("moe_combine", 0.0, [
        rl.Transfer("routed_y", p * R * D),
        rl.Transfer("send results", p * R * D),
        rl.Transfer("y", p * a["tokens"] * D, direction="store")], dt, engine="cc",
        latency_key="all_to_all")


register("moe_combine", infer=_combine_infer, ref=_combine_ref, cost=_combine_cost,
         doc="EP all-to-all back: weighted sum of each token's expert outputs")


# ------------------------------------------------------------------ all-to-all roof key
# The hardware files only price all_reduce/all_gather/reduce_scatter. An EP
# dispatch is modelled here so entitlement still reports a floor; add a measured
# all_to_all latency to roofs.json on the device host.
def install_all_to_all_roof(hw):
    from dataclasses import replace

    from usmith.hw import Roof
    if "all_to_all" in hw.collective_latency:
        return hw
    lat = dict(hw.collective_latency)
    lat["all_to_all"] = Roof(8.0e-6, "spec", "no measurement yet; same order as all_reduce")
    return replace(hw, collective_latency=lat)
