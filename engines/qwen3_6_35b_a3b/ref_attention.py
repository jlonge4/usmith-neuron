"""CPU golden for one Qwen3.6 full-attention layer (Qwen3.5-MoE gated attention).

Same mixed-step form as the Gated DeltaNet golden: B decode rows, each with its
own history, plus one prefill chunk continuing from a paged KV cache. Per TP
rank: ``hq`` query heads, one replicated KV head, head_dim 256, partial rotary
0.25 and the sigmoid output gate.

Ground truth is transformers' ``Qwen3_5MoeAttention`` run causally on the whole
sequence. The tests sum the 8 TP8 rank partials (the all-reduce) and compare.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .ref_common import apply_partial_rope, rmsnorm_1p


@dataclass
class AttentionRankWeights:
    wqgate: torch.Tensor  # [D, hq, 2, hd] per-head [q | gate]
    wk: torch.Tensor      # [D, hd]
    wv: torch.Tensor      # [D, hd]
    wo: torch.Tensor      # [hq*hd, D]
    q_norm: torch.Tensor  # [hd]
    k_norm: torch.Tensor  # [hd]


def shard_hf_attention(layer, *, heads: int, kv_heads: int, head_dim: int, tp: int, rank: int) -> AttentionRankWeights:
    """Slice transformers' attention module for one rank (KV heads replicated)."""
    hq = heads // tp
    kv_per_rank = tp // kv_heads
    kvh = rank // kv_per_rank
    f = lambda t: t.detach().float().clone()
    qw = layer.q_proj.weight.detach().float().reshape(heads, 2 * head_dim, -1)
    qw = qw[rank * hq:(rank + 1) * hq].reshape(hq * 2 * head_dim, -1).T  # [D, hq*2*hd]
    kw = layer.k_proj.weight.detach().float()[kvh * head_dim:(kvh + 1) * head_dim].T
    vw = layer.v_proj.weight.detach().float()[kvh * head_dim:(kvh + 1) * head_dim].T
    ow = layer.o_proj.weight.detach().float()[:, rank * hq * head_dim:(rank + 1) * hq * head_dim].T
    return AttentionRankWeights(f(qw), f(kw), f(vw), f(ow), f(layer.q_norm.weight), f(layer.k_norm.weight))


def _qkv(w: AttentionRankWeights, x: torch.Tensor, hq: int, head_dim: int):
    n = x.shape[0]
    qgate = (x.float() @ w.wqgate).reshape(n, hq, 2, head_dim)
    q, gate = qgate[:, :, 0, :], qgate[:, :, 1, :]
    k = (x.float() @ w.wk).reshape(n, 1, head_dim)
    v = (x.float() @ w.wv).reshape(n, 1, head_dim)
    return q, k, v, gate


def _slots(block_table: torch.Tensor, positions: torch.Tensor, page_size: int) -> torch.Tensor:
    p = positions.long()
    return block_table[p // page_size].long() * page_size + (p % page_size)


def _attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float,
            qpos: torch.Tensor | None = None, kpos: torch.Tensor | None = None) -> torch.Tensor:
    """q [n, hq, d], k/v [m, 1, d]; causal by absolute position when qpos/kpos are given."""
    n, _hq, _d = q.shape
    scores = torch.einsum("qhd,mgd->hqm", q, k) * scale  # m keys, g replicated kv-head axis
    if qpos is None:
        mask = torch.arange(k.shape[0])[None, :] <= torch.arange(n)[:, None]
    else:
        assert kpos is not None, "kpos is required when qpos is given"
        mask = kpos[None, :] <= qpos[:, None]
    scores = scores.masked_fill(~mask[None], float("-inf"))
    probs = torch.softmax(scores.float(), dim=-1)
    return torch.einsum("hqm,mgd->qhd", probs, v)


def _decode_row(w, cfg, x, cache, block_table, pos, length, page_size):
    q, k, v, gate = _qkv(w, x[None], cfg.hq, cfg.head_dim)
    q = rmsnorm_1p(q, w.q_norm, cfg.eps)
    k = rmsnorm_1p(k, w.k_norm, cfg.eps)
    q = apply_partial_rope(q, torch.tensor([pos]), cfg.rotary_dim, cfg.rope_theta)
    k = apply_partial_rope(k, torch.tensor([pos]), cfg.rotary_dim, cfg.rope_theta)
    slot = _slots(block_table, torch.tensor([pos]), page_size)
    cache[slot, 0] = k[0, 0]
    cache[slot, 1] = v[0, 0]
    idx = _slots(block_table, torch.arange(length), page_size)
    K = cache[idx, 0].reshape(length, 1, cfg.head_dim)
    V = cache[idx, 1].reshape(length, 1, cfg.head_dim)
    o = _attend(q, K, V, cfg.head_dim ** -0.5, torch.tensor([pos]),
                torch.arange(length)) * torch.sigmoid(gate)
    return o.reshape(1, cfg.hq * cfg.head_dim) @ w.wo


def mixed_step(w, cfg, x_dec, cache_dec, block_tables_dec, positions_dec, lengths_dec,
               x_chunk, cache_chunk, block_table_chunk, positions_chunk, chunk_len=None):
    """One rank: B decode rows + one prefill chunk. Returns (y_dec, y_chunk, cache_dec, cache_chunk)."""
    b = x_dec.shape[0]
    y_dec = torch.zeros(b, cfg.hidden)
    for i in range(b):
        y_dec[i] = _decode_row(w, cfg, x_dec[i], cache_dec, block_tables_dec[i], int(positions_dec[i]),
                               int(lengths_dec[i]), cfg.page_size)[0]

    t = x_chunk.shape[0]
    n = t if chunk_len is None else chunk_len
    y_chunk = torch.zeros(t, cfg.hidden)
    if n > 0:
        q, k, v, gate = _qkv(w, x_chunk[:n], cfg.hq, cfg.head_dim)
        q = rmsnorm_1p(q, w.q_norm, cfg.eps)
        k = rmsnorm_1p(k, w.k_norm, cfg.eps)
        q = apply_partial_rope(q, positions_chunk[:n], cfg.rotary_dim, cfg.rope_theta)
        k = apply_partial_rope(k, positions_chunk[:n], cfg.rotary_dim, cfg.rope_theta)
        slots = _slots(block_table_chunk, positions_chunk[:n], cfg.page_size)
        cache_chunk[slots, 0] = k[:, 0]
        cache_chunk[slots, 1] = v[:, 0]
        hi = int(positions_chunk[n - 1]) + 1
        idx = _slots(block_table_chunk, torch.arange(hi), cfg.page_size)
        K = cache_chunk[idx, 0].reshape(hi, 1, cfg.head_dim)
        V = cache_chunk[idx, 1].reshape(hi, 1, cfg.head_dim)
        o = _attend(q, K, V, cfg.head_dim ** -0.5, positions_chunk[:n],
                    torch.arange(hi)) * torch.sigmoid(gate)
        y_chunk[:n] = (o.reshape(n, cfg.hq * cfg.head_dim) @ w.wo)
    return y_dec, y_chunk, cache_dec, cache_chunk


def causal_step(w, cfg, x, positions, cache=None, block_table=None):
    """Uncached causal attention over one sequence (whole-model golden)."""
    n = x.shape[0]
    if cache is None:
        cache = torch.zeros(n + int(positions[0]), 2, cfg.head_dim)
        block_table = torch.zeros((n + int(positions[0])) // cfg.page_size + 2, dtype=torch.long)
        block_table[:] = torch.arange(block_table.numel())
    q, k, v, gate = _qkv(w, x, cfg.hq, cfg.head_dim)
    q = rmsnorm_1p(q, w.q_norm, cfg.eps)
    k = rmsnorm_1p(k, w.k_norm, cfg.eps)
    q = apply_partial_rope(q, positions, cfg.rotary_dim, cfg.rope_theta)
    k = apply_partial_rope(k, positions, cfg.rotary_dim, cfg.rope_theta)
    slots = _slots(block_table, positions, cfg.page_size)
    cache[slots, 0] = k[:, 0]
    cache[slots, 1] = v[:, 0]
    idx = _slots(block_table, torch.arange(n), cfg.page_size)
    K = cache[idx, 0].reshape(n, 1, cfg.head_dim)
    V = cache[idx, 1].reshape(n, 1, cfg.head_dim)
    o = _attend(q, K, V, cfg.head_dim ** -0.5) * torch.sigmoid(gate)
    return o.reshape(n, cfg.hq * cfg.head_dim) @ w.wo
