"""Golden reference for one Qwen3.8-27B Gated DeltaNet layer inside a usmith mixed step, per TP rank.

A mixed step runs B decode rows (one token each, each with its own conv and recurrent state) and one prefill
chunk (T tokens of one prompt, continuing from that prompt's state) in one program. This module is the CPU
reference that `nki.simulate` output and device output must match. It is plain PyTorch, fp32, written for
clarity, not speed: the delta rule runs token by token, which is exact, so any chunked kernel form
(delta_rule.py-style WY/UT transforms) is checked against the recurrence itself.

Layer (transformers' Qwen3_5GatedDeltaNet, the Qwen3.5 / Qwen3.8 linear-attention mixer):
    qkv = x W_qkv^T            q, k: key heads (dk 128), v: value heads (dv 128)
    qkv = silu(causal_conv1d(qkv))   depthwise, kernel 4, per channel, history carried in conv_state
    q, k = l2norm(q), l2norm(k);  q = q / sqrt(dk);  value head j reads key head j // (Hv / Hk)
    g = -exp(A_log) * softplus(x W_a^T + dt_bias);  beta = sigmoid(x W_b^T)        one scalar per value head
    S_t = exp(g_t) S_{t-1};  S_t += k_t (beta_t (v_t - S_t^T k_t))^T;  o_t = S_t^T q_t
    o = rmsnorm(o) * w_norm * silu(z),  z = x W_z^T;   y = o W_out^T

Tensor parallelism (row of heads per rank): rank r owns key heads [r*Hk/tp, ...), value heads [r*Hv/tp, ...),
the matching conv channels, z/a/b rows, A_log/dt_bias entries, and the matching columns of W_out. Each rank's
y is a partial sum; the all-reduce of the 8 partials is the layer output. At TP8: Qwen3.8-27B has 2 key and 6 value heads per
rank (the split trnrt's kernels/gdn_decode.py assumes); Qwen3.6-35B-A3B has 2 key and 4 value heads.

State layouts per rank (what a kernel reads and writes in place):
    conv_state  [C_r, K - 1]       the last K-1 pre-conv qkv inputs, oldest first; C_r = 2*Hk_r*dk + Hv_r*dv
    rec_state   [Hv_r, dk, dv]     fp32
Decode rows carry a leading batch dim on both.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class GdnDims:
    hidden: int = 5120
    k_heads: int = 16
    v_heads: int = 48
    dk: int = 128
    dv: int = 128
    conv_k: int = 4
    eps: float = 1e-6
    gate: str = "silu"  # output-norm gate activation: "silu" (Qwen3.5/3.6/3.8) or "sigmoid" (Qwen4)

    def per_rank(self, tp: int) -> tuple[int, int, int]:
        """(key heads, value heads, conv channels) on one rank."""
        assert self.k_heads % tp == 0 and self.v_heads % tp == 0, "heads must split evenly over tp"
        hk, hv = self.k_heads // tp, self.v_heads // tp
        return hk, hv, 2 * hk * self.dk + hv * self.dv


QWEN38_27B = GdnDims()  # from Qwen/Qwen3.8-27B config.json text_config (linear_* fields)
QWEN36_35B_A3B = GdnDims(hidden=2048, k_heads=16, v_heads=32)  # Qwen/Qwen3.6-35B-A3B: TP8 = 2 key, 4 value heads a rank


@dataclass
class GdnRankWeights:
    """One rank's slice of a Gated DeltaNet layer, fp32. Shapes with Hk_r key heads, Hv_r value heads."""
    w_qkv: torch.Tensor  # [C_r, D]: q rows (Hk_r*dk), k rows (Hk_r*dk), v rows (Hv_r*dv)
    w_z: torch.Tensor  # [Hv_r*dv, D]
    w_b: torch.Tensor  # [Hv_r, D]
    w_a: torch.Tensor  # [Hv_r, D]
    conv_w: torch.Tensor  # [C_r, K], same channel order as w_qkv
    dt_bias: torch.Tensor  # [Hv_r]
    a_log: torch.Tensor  # [Hv_r]
    norm_w: torch.Tensor  # [dv], shared by all heads
    w_out: torch.Tensor  # [D, Hv_r*dv]: this rank's columns of out_proj (row-parallel)


def shard_hf_layer(layer, dims: GdnDims, tp: int, rank: int) -> GdnRankWeights:
    """Slice a transformers Qwen3_5GatedDeltaNet module for one rank."""
    hk, hv, _ = dims.per_rank(tp)
    kd, _vd = dims.k_heads * dims.dk, dims.v_heads * dims.dv
    qs = slice(rank * hk * dims.dk, (rank + 1) * hk * dims.dk)
    vs = slice(rank * hv * dims.dv, (rank + 1) * hv * dims.dv)
    hs = slice(rank * hv, (rank + 1) * hv)
    f = lambda t: t.detach().float().clone()
    wq = layer.in_proj_qkv.weight
    cw = layer.conv1d.weight.squeeze(1)  # [C, K]
    rows = lambda w: torch.cat([w[qs], w[kd + qs.start:kd + qs.stop], w[2 * kd + vs.start:2 * kd + vs.stop]])
    return GdnRankWeights(
        w_qkv=f(rows(wq)), w_z=f(layer.in_proj_z.weight[vs]), w_b=f(layer.in_proj_b.weight[hs]),
        w_a=f(layer.in_proj_a.weight[hs]), conv_w=f(rows(cw)), dt_bias=f(layer.dt_bias[hs]),
        a_log=f(layer.A_log[hs]), norm_w=f(layer.norm.weight), w_out=f(layer.out_proj.weight[:, vs]))


def zero_states(dims: GdnDims, tp: int, batch: int | None = None):
    """Fresh (conv_state, rec_state) for one sequence (batch None) or a batch of decode rows."""
    _hk, hv, c = dims.per_rank(tp)
    lead = () if batch is None else (batch,)
    return (torch.zeros(*lead, c, dims.conv_k - 1), torch.zeros(*lead, hv, dims.dk, dims.dv))


def _project(w: GdnRankWeights, x: torch.Tensor):
    """Every input projection for a packed [N, D] block of tokens: one pass over the weights for all rows."""
    return x @ w.w_qkv.T, x @ w.w_z.T, x @ w.w_b.T, x @ w.w_a.T


def _conv_seq(conv_w: torch.Tensor, qkv: torch.Tensor, state: torch.Tensor):
    """Causal depthwise conv over one sequence's [T, C] continuing from state [C, K-1]; returns (y, new_state)."""
    k = conv_w.shape[1]
    hist = torch.cat([state.T, qkv], dim=0)  # [K-1+T, C]
    y = sum(hist[j:j + qkv.shape[0]] * conv_w[:, j] for j in range(k))
    return F.silu(y), hist[-(k - 1):].T.clone()


def _gates(w: GdnRankWeights, b: torch.Tensor, a: torch.Tensor):
    beta = torch.sigmoid(b)
    g = -torch.exp(w.a_log) * F.softplus(a + w.dt_bias)
    return g, beta


def _split_heads(dims: GdnDims, tp: int, qkv: torch.Tensor):
    hk, hv, _ = dims.per_rank(tp)
    n = qkv.shape[0]
    q, k, v = torch.split(qkv, [hk * dims.dk, hk * dims.dk, hv * dims.dv], dim=-1)
    rep = hv // hk
    q = q.reshape(n, hk, dims.dk).repeat_interleave(rep, dim=1)
    k = k.reshape(n, hk, dims.dk).repeat_interleave(rep, dim=1)
    l2 = lambda t: t * torch.rsqrt((t * t).sum(-1, keepdim=True) + 1e-6)
    return l2(q) / dims.dk ** 0.5, l2(k), v.reshape(n, hv, dims.dv)


def _delta_step(s, q, k, v, g, beta):
    """One token of the gated delta rule for every value head: s [H, dk, dv], q/k [H, dk], v [H, dv], g/beta [H]."""
    s = s * torch.exp(g)[:, None, None]
    kv = torch.einsum("hkv,hk->hv", s, k)
    s = s + k[:, :, None] * ((v - kv) * beta[:, None])[:, None, :]
    return s, torch.einsum("hkv,hk->hv", s, q)


def _norm_out(dims: GdnDims, w: GdnRankWeights, o: torch.Tensor, z: torch.Tensor):
    n, hv = o.shape[0], o.shape[1]
    z = z.reshape(n, hv, dims.dv)
    act = torch.sigmoid if dims.gate == "sigmoid" else F.silu
    o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + dims.eps) * w.norm_w * act(z)
    return o.reshape(n, hv * dims.dv) @ w.w_out.T


@dataclass
class MixedOut:
    y_dec: torch.Tensor  # [B, D] partial (pre all-reduce)
    y_chunk: torch.Tensor  # [T, D] partial; rows >= chunk_len are zero
    conv_dec: torch.Tensor  # [B, C_r, K-1]
    rec_dec: torch.Tensor  # [B, Hv_r, dk, dv]
    conv_chunk: torch.Tensor  # [C_r, K-1]
    rec_chunk: torch.Tensor  # [Hv_r, dk, dv]


def mixed_step(dims: GdnDims, tp: int, w: GdnRankWeights,
               x_dec: torch.Tensor, conv_dec: torch.Tensor, rec_dec: torch.Tensor,
               x_chunk: torch.Tensor, conv_chunk: torch.Tensor, rec_chunk: torch.Tensor,
               chunk_len: int | None = None) -> MixedOut:
    """One rank's Gated DeltaNet layer for B decode rows plus one prefill chunk, as one mixed step does it.

    x_dec [B, D] and x_chunk [T, D] are projected together as one packed [B + T, D] block (the weights are read
    once for both, the point of a single-program mixed step). The chunk may be padded to a bucket: only its first
    chunk_len rows count; padded rows produce zero output and leave both of the chunk's states untouched.
    B may be 0 (a prefill step) and T may be 0 (a decode step).
    """
    nb, t = x_dec.shape[0], x_chunk.shape[0]
    n = t if chunk_len is None else chunk_len
    qkv, z, b, a = _project(w, torch.cat([x_dec, x_chunk]).float())
    g, beta = _gates(w, b, a)

    # decode rows: each row's conv window is its own state plus this token
    y_dec = torch.zeros(nb, dims.hidden)
    conv_d, rec_d = conv_dec.clone(), rec_dec.clone()
    for i in range(nb):
        y_i, conv_d[i] = _conv_seq(w.conv_w, qkv[i:i + 1], conv_dec[i])
        q, k, v = _split_heads(dims, tp, y_i)
        rec_d[i], o = _delta_step(rec_dec[i], q[0], k[0], v[0], g[i], beta[i])
        y_dec[i] = _norm_out(dims, w, o[None], z[i:i + 1])[0]

    # chunk: the valid prefix of the padded block, continuing from the prompt's state
    y_chunk = torch.zeros(t, dims.hidden)
    conv_c, rec_c = conv_chunk.clone(), rec_chunk.clone()
    if n > 0:
        sl = slice(nb, nb + n)
        y_c, conv_c = _conv_seq(w.conv_w, qkv[sl], conv_chunk)
        q, k, v = _split_heads(dims, tp, y_c)
        os = []
        for j in range(n):
            rec_c, o = _delta_step(rec_c, q[j], k[j], v[j], g[nb + j], beta[nb + j])
            os.append(o)
        y_chunk[:n] = _norm_out(dims, w, torch.stack(os), z[sl])
    return MixedOut(y_dec, y_chunk, conv_d, rec_d, conv_c, rec_c)


def export_fixture(path: str, dims: GdnDims, tp: int, w: GdnRankWeights, x_dec, conv_dec, rec_dec,
                   x_chunk, conv_chunk, rec_chunk, chunk_len: int | None = None) -> MixedOut:
    """Write one rank's inputs and the reference outputs to an .npz for nki.simulate and device tests."""
    import numpy as np
    out = mixed_step(dims, tp, w, x_dec, conv_dec, rec_dec, x_chunk, conv_chunk, rec_chunk, chunk_len)
    arrays = {f"w_{k}": v.numpy() for k, v in vars(w).items()}
    arrays.update(x_dec=x_dec.numpy(), conv_dec=conv_dec.numpy(), rec_dec=rec_dec.numpy(),
                  x_chunk=x_chunk.numpy(), conv_chunk=conv_chunk.numpy(), rec_chunk=rec_chunk.numpy(),
                  chunk_len=np.int64(x_chunk.shape[0] if chunk_len is None else chunk_len))
    arrays.update({f"ref_{k}": v.numpy() for k, v in vars(out).items()})
    np.savez(path, **arrays)
    return out
