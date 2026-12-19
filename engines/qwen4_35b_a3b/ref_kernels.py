"""Reference kernels for the new nodes of Qwen4-35B-A3B's text model (transformers ``models/qwen4_moe``).

NumPy, fp32 math; the semantic definitions the NKI kernels are tested against and the kernels the CPU
``pyref`` executor runs. Everything else (Gated DeltaNet, gated attention, MoE) is Qwen3.6's
(``engines.qwen3_6_35b_a3b.ref_kernels``); the DeltaNet output norm takes ``gate="sigmoid"`` there.

Hyper-connections (``Qwen4MoeTextGatedResidual``). The residual is S = 4 streams of D = 2048 per token
(``hyper`` [n, S*D], stream-major). Before every mixer and every MoE block:

    hn      = grouped_rms(hyper) * (1 + w)             (RMSNorm over each stream of D)
    low     = silu((hn @ W_down) / S)                  [n, R]  (R = 256)
    mix     = sigmoid(low @ W_up)                      [n, S*D]
    x       = mean_s(mix[s] * hn[s])                   [n, D]   the sublayer input
    inj     = 2 * sigmoid((hn @ W_inject) / S)         [n, S]
    hyper'  = hyper + y[:, None, :] * inj[:, :, None]  (y = the sublayer output)

The final mixer before the LM head has no inject. There is no other norm in the model.

TP layout (``hc_shard``, TACTICS): rank r owns the hidden slice d in [r*Dr, (r+1)*Dr) of every stream
(Dr = D / tp). ``hc_pre`` projects its slice of ``hn`` through its rows of [W_down | W_inject] (a partial
sum, all-reduced: R + S values per token); ``hc_mix`` applies its columns of W_up and gives x on its
slice (all-gathered to [n, D]). ``hyper`` itself stays replicated. ``d_off`` = r*Dr, ``dr`` = Dr;
replicated is dr = D, d_off = 0.

PLE (``Qwen4MoeTextPLELayer``, one layer). ``rows`` [n, E] are the 16 gathered n-gram rows of each token
(the host input ``ple_rows``, E = 2048):

    kn   = grouped_rms(rows @ Wk) * (1 + nk)           [n, S, D]
    v    = rows @ Wv                                    [n, D]
    qn   = grouped_rms(hyper) * (1 + nq)
    g_s  = sum_d(kn[s] * qn[s]) / sqrt(D);  g_s = sign(g_s) * sqrt(max(|g_s|, 1e-6))
    gv   = sigmoid(g_s) * v                             [n, S, D]
    out  = gv + silu(dilated_causal_conv(grouped_rms(gv) * (1 + nc)))   kernel 4, dilation 3
    hyper' = hyper + out

Sharded the same way: ``ple_pre`` gives, per token, the partial sums [sum_d k_s^2 (S) | sum_d k_s (1+nk)
qn_s (S) | sum_d v^2 (1)] over the rank's slice (all-reduced) and v on the slice; ``ple_post`` finishes the
gate, the norm (mean(gv_s^2) = sigmoid(g_s)^2 mean(v^2)) and the conv on the rank's S*Dr channels (conv
state [S*Dr, 9] per sequence, channel order s-major); ``ple_add`` adds the all-gathered slices back in
stream-major order.
"""
from __future__ import annotations

import numpy as np

from usmith import roofline as rl
from usmith.kernels.registry import register

F32 = np.float32


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _silu(x):
    return x * _sigmoid(x)


def grouped_rms(x, groups: int, eps: float):
    """x [n, groups * d] -> x / rms over each group of d (fp32), same shape."""
    n = x.shape[0]
    g = x.astype(F32).reshape(n, groups, -1)
    g = g * (1.0 / np.sqrt(np.mean(g * g, axis=-1, keepdims=True) + eps))
    return g.reshape(n, -1)


def _slice_cols(x, S, D, off, dr):
    """[n, S*D] -> the rank's [n, S*dr] (columns s*D + off + j, s-major)."""
    n = x.shape[0]
    return x.reshape(n, S, D)[:, :, off:off + dr].reshape(n, S * dr)


def _p(dt):
    return rl.DTYPE_BYTES[dt]


# ------------------------------------------------------------------ embedding -> S streams
def _expand_infer(a, x):
    (n, D), dt = x
    return [((n, a["streams"] * D), dt)]


def _expand_ref(a, ins, outs):
    return [np.tile(ins[0].astype(F32), (1, a["streams"]))]


def _expand_cost(a, ins, outs):
    (n, D), dt = ins[0]
    return rl.OpCost("hc_expand", 0.0, [rl.Transfer("x", _p(dt) * n * D),
                                        rl.Transfer("hyper", _p(dt) * n * D * a["streams"], direction="store")],
                     dt, engine="ve")


register("hc_expand", infer=_expand_infer, ref=_expand_ref, cost=_expand_cost,
         doc="embedding [n, D] repeated to the S residual streams [n, S*D]")


# ------------------------------------------------------------------ hyper-connection mixer
def _hc_pre_infer(a, hyper, norm_w, w_dn):
    (n, _), _dt = hyper
    return [((n, w_dn[0][1]), "fp32")]


def _hc_pre_ref(a, ins, outs):
    hyper, norm_w, w_dn = ins
    S, off, dr = a["streams"], a["d_off"], a["dr"]
    D = hyper.shape[1] // S
    hn = grouped_rms(hyper, S, a.get("eps", 1e-6))
    hs = _slice_cols(hn, S, D, off, dr) * (1.0 + norm_w.astype(F32))
    return [hs @ w_dn.astype(F32)]


def _hc_pre_cost(a, ins, outs):
    (n, SD), dt = ins[0]
    K, N = ins[2][0]
    return rl.OpCost("hc_pre", 2.0 * n * K * N, [
        rl.Transfer("hyper", _p(dt) * n * SD), rl.Transfer("norm_w", _p(dt) * K, mandatory=True),
        rl.Transfer("w_down|w_inject", _p(ins[2][1]) * K * N, mandatory=True),
        rl.Transfer("partial", 4 * n * N, direction="store")], dt)


register("hc_pre", infer=_hc_pre_infer, ref=_hc_pre_ref, cost=_hc_pre_cost,
         doc="hyper-connection: grouped RMSNorm (1+w) of the rank's slice @ its rows of [W_down | W_inject] "
             "(partial sums, fp32)")


def _hc_mix_infer(a, low, hyper, norm_w, w_up):
    (n, _), dt = hyper
    S, dr = a["streams"], a["dr"]
    outs = [((n, dr), dt)]
    if a.get("inject", True):
        outs.append(((n, S), "fp32"))
    return outs


def _hc_mix_ref(a, ins, outs):
    low, hyper, norm_w, w_up = ins
    S, off, dr, R = a["streams"], a["d_off"], a["dr"], a["rank_dim"]
    n, D = hyper.shape[0], hyper.shape[1] // S
    low = low.astype(F32)
    act = _silu(low[:, :R] / S)
    mix = _sigmoid(act @ w_up.astype(F32))  # [n, S*dr]
    hs = _slice_cols(grouped_rms(hyper, S, a.get("eps", 1e-6)), S, D, off, dr) * (1.0 + norm_w.astype(F32))
    x = (mix * hs).reshape(n, S, dr).mean(axis=1)
    if not a.get("inject", True):
        return [x]
    return [x, 2.0 * _sigmoid(low[:, R:R + S] / S)]


def _hc_mix_cost(a, ins, outs):
    (n, SD), dt = ins[1]
    R, N = ins[3][0]
    return rl.OpCost("hc_mix", 2.0 * n * R * N, [
        rl.Transfer("low", 4 * n * ins[0][0][1]), rl.Transfer("hyper", _p(dt) * n * SD),
        rl.Transfer("norm_w", _p(dt) * N, mandatory=True),
        rl.Transfer("w_up", _p(ins[3][1]) * R * N, mandatory=True),
        rl.Transfer("x", _p(dt) * n * a["dr"], direction="store")], dt)


register("hc_mix", infer=_hc_mix_infer, ref=_hc_mix_ref, cost=_hc_mix_cost,
         doc="hyper-connection: silu(low/S) @ W_up -> sigmoid -> weighted mean of the normed streams on the "
             "rank's slice; with inject also 2*sigmoid(inject logits / S)")


def _hc_inject_infer(a, hyper, y, inj):
    return [(hyper[0], hyper[1])]


def _hc_inject_ref(a, ins, outs):
    hyper, y, inj = ins
    n, SD = hyper.shape
    add = y.astype(F32)[:, None, :] * inj.astype(F32)[:, :, None]
    return [hyper.astype(F32) + add.reshape(n, SD)]


def _hc_inject_cost(a, ins, outs):
    (n, SD), dt = ins[0]
    return rl.OpCost("hc_inject", 0.0, [
        rl.Transfer("hyper", _p(dt) * n * SD), rl.Transfer("y", _p(dt) * n * ins[1][0][1]),
        rl.Transfer("hyper store", _p(dt) * n * SD, direction="store")], dt, engine="ve")


register("hc_inject", infer=_hc_inject_infer, ref=_hc_inject_ref, cost=_hc_inject_cost,
         doc="hyper' = hyper + y broadcast over the streams times the per-stream inject weights")


# ------------------------------------------------------------------ PLE
def _ple_pre_infer(a, hyper, rows, wk, wv, nk, nq):
    (n, _), _dt = hyper
    S = a["streams"]
    return [((n, 2 * S + 1), "fp32"), ((n, a["dr"]), "fp32")]


def _ple_pre_ref(a, ins, outs):
    hyper, rows, wk, wv, nk, nq = ins
    S, off, dr, eps = a["streams"], a["d_off"], a["dr"], a.get("eps", 1e-6)
    n, D = hyper.shape[0], hyper.shape[1] // S
    r = rows.astype(F32)
    k = (r @ wk.astype(F32)).reshape(n, S, dr)
    v = r @ wv.astype(F32)
    qn = _slice_cols(grouped_rms(hyper, S, eps), S, D, off, dr) * (1.0 + nq.astype(F32))
    kq = k * (1.0 + nk.astype(F32)).reshape(S, dr) * qn.reshape(n, S, dr)
    part = np.concatenate([(k * k).sum(-1), kq.sum(-1), (v * v).sum(-1, keepdims=True)], axis=1)
    return [part, v]


def _ple_pre_cost(a, ins, outs):
    (n, SD), dt = ins[0]
    E = ins[1][0][1]
    Nk, Nv = ins[2][0][1], ins[3][0][1]
    p = _p(dt)
    return rl.OpCost("ple_pre", 2.0 * n * E * (Nk + Nv), [
        rl.Transfer("hyper", p * n * SD), rl.Transfer("ple rows", p * n * E),
        rl.Transfer("w_key", _p(ins[2][1]) * E * Nk, mandatory=True),
        rl.Transfer("w_value", _p(ins[3][1]) * E * Nv, mandatory=True),
        rl.Transfer("norm_key,norm_query", 2 * p * Nk, mandatory=True),
        rl.Transfer("partial,v", 4 * n * (2 * a["streams"] + 1) + 4 * n * Nv, direction="store")], dt)


register("ple_pre", infer=_ple_pre_infer, ref=_ple_pre_ref, cost=_ple_pre_cost,
         doc="PLE: key/value projections of the gathered n-gram rows on the rank's slice and the partial sums "
             "of the key norm, the key.query gate and the value norm")


def _ple_gate(a, part, v, nc):
    """-> (gated value gv [n, S*dr], conv input gvn [n, S*dr]) from the all-reduced partial sums."""
    S, D, dr, eps = a["streams"], a["hidden"], a["dr"], a.get("eps", 1e-6)
    n = v.shape[0]
    part = part.astype(F32)
    rk = 1.0 / np.sqrt(part[:, :S] / D + eps)
    g = rk * part[:, S:2 * S] / np.sqrt(D)
    g = np.sqrt(np.maximum(np.abs(g), 1e-6)) * np.sign(g)
    sg = _sigmoid(g)  # [n, S]
    gv = sg[:, :, None] * v.astype(F32)[:, None, :]  # [n, S, dr]
    rc = 1.0 / np.sqrt(sg * sg * part[:, 2 * S:2 * S + 1] / D + eps)
    gvn = gv * rc[:, :, None] * (1.0 + nc.astype(F32)).reshape(S, dr)
    return gv.reshape(n, S * dr), gvn.reshape(n, S * dr)


def _dil_conv(x, w, hist, dil):
    """x [n, C] continuing hist [C, L] (L = (K-1)*dil, oldest first) -> (silu(conv) [n, C], new hist)."""
    K = w.shape[1]
    seq = np.concatenate([hist.T.astype(F32), x], axis=0)  # [L + n, C]
    L, n = hist.shape[1], x.shape[0]
    y = sum(seq[L - (K - 1 - j) * dil:L - (K - 1 - j) * dil + n] * w[:, j].astype(F32) for j in range(K))
    return _silu(y), seq[-L:].T.copy()


def _ple_post_infer(a, part, v, nc, conv_w, state):
    (n, dr), _ = v
    return [((n, a["streams"] * dr), nc[1]), (state[0], state[1])]  # out in the weights' (activation) dtype


def _ple_post_ref(a, ins, outs):
    part, v, nc, conv_w, state = ins
    gv, gvn = _ple_gate(a, part, v, nc)
    y, new = _dil_conv(gvn, conv_w, state, a["dilation"])
    state[...] = new
    return [gv + y, state]


def _ple_post_dec_ref(a, ins, outs):
    part, v, nc, conv_w, state = ins
    gv, gvn = _ple_gate(a, part, v, nc)
    out = np.zeros_like(gv)
    for b in range(gv.shape[0]):
        y, state[b] = _dil_conv(gvn[b:b + 1], conv_w, state[b], a["dilation"])
        out[b] = gv[b] + y[0]
    return [out, state]


def _ple_post_cost(a, ins, outs, name="ple_post"):
    (n, dr), _ = ins[1]
    dt = ins[2][1]
    C, K = ins[3][0]
    ps = _p(ins[4][1])
    nstate = int(np.prod(ins[4][0]))
    return rl.OpCost(name, 2.0 * n * C * K, [
        rl.Transfer("partial,v", 4 * n * ins[0][0][1] + 4 * n * dr),
        rl.Transfer("norm_conv,conv_w", _p(dt) * C * (K + 1), mandatory=True),
        rl.Transfer("conv state", ps * nstate), rl.Transfer("out", _p(dt) * n * C, direction="store"),
        rl.Transfer("conv state store", ps * nstate, direction="store")], dt, engine="ve")


register("ple_post", infer=_ple_post_infer, ref=_ple_post_ref, cost=_ple_post_cost, inplace_writes=True,
         doc="PLE gate, grouped norm and dilated causal conv for one sequence's chunk (updates [S*dr, 9] state)")
register("ple_post_dec", infer=_ple_post_infer, ref=_ple_post_dec_ref,
         cost=lambda a, ins, outs: _ple_post_cost(a, ins, outs, "ple_post_dec"), inplace_writes=True,
         doc="PLE gate, norm and conv for B decode rows, each with its own [S*dr, 9] state")


def _ple_add_infer(a, hyper, gathered):
    return [(hyper[0], hyper[1])]


def _ple_add_ref(a, ins, outs):
    hyper, g = ins
    n, SD = hyper.shape
    tp, S = a["tp"], a["streams"]
    g = g.astype(F32).reshape(n, tp, S, -1).transpose(0, 2, 1, 3).reshape(n, SD)  # rank-major -> stream-major
    return [hyper.astype(F32) + g]


def _ple_add_cost(a, ins, outs):
    (n, SD), dt = ins[0]
    return rl.OpCost("ple_add", 0.0, [rl.Transfer("hyper,out", 2 * _p(dt) * n * SD),
                                      rl.Transfer("hyper store", _p(dt) * n * SD, direction="store")],
                     dt, engine="ve")


register("ple_add", infer=_ple_add_infer, ref=_ple_add_ref, cost=_ple_add_cost,
         doc="hyper + the all-gathered PLE output (rank-major slices put back in stream-major order)")


# ------------------------------------------------------------------ rows of a packed step input
def _take_rows_infer(a, x):
    (_, *rest), dt = x
    return [((a["count"], *rest), dt)]


def _take_rows_ref(a, ins, outs):
    return [ins[0][a["start"]:a["start"] + a["count"]]]


register("take_rows", infer=_take_rows_infer, ref=_take_rows_ref,
         cost=lambda a, ins, outs: rl.OpCost("take_rows", 0.0, []),
         doc="rows [start, start + count) of a packed step input (a view on device)")


# ------------------------------------------------------------------ image rows spliced into the embedding
def _splice_infer(a, tokens, table, slots, cache):
    return [((tokens[0][0], table[0][1]), a.get("act_dtype", "bf16"))]


def _splice_ref(a, ins, outs):
    tokens, table, slots, cache = ins
    out = table[tokens.astype(np.int64)].astype(F32)
    img = (slots >= 0) & (slots < cache.shape[0])
    out[img] = cache[slots[img].astype(np.int64)]
    return [out]


def _splice_cost(a, ins, outs):
    (n,), _ = ins[0]
    D, dt = ins[1][0][1], ins[1][1]
    return rl.OpCost("embed_splice", 0.0, [rl.Transfer("rows", _p(dt) * D, n, mandatory=True),
                                           rl.Transfer("h", _p(dt) * n * D, direction="store")])


register("embed_splice", infer=_splice_infer, ref=_splice_ref, cost=_splice_cost,
         doc="embedding rows, with rows whose slot is a row of the encoder cache taken from the cache "
             "(image placeholder positions); out-of-range slots keep the embedding row")
