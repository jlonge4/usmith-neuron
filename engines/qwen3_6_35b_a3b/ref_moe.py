"""CPU golden for the Qwen3.6 sparse MoE block (256 experts, top-8, shared expert).

Per-rank layouts:
* ``tp`` -- every expert's intermediate is split over the 8 ranks; the router is
  replicated; each rank returns a partial output.
* ``ep`` -- 32 whole experts per rank, dispatched by the router; the shared
  expert stays TP-sharded. Summing the 8 ranks gives the block output.

Ground truth is transformers' ``Qwen3_5MoeSparseMoeBlock``.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .ref_common import silu


@dataclass
class MoeRankWeights:
    router: torch.Tensor  # [D, E]
    w_gu: torch.Tensor    # [E_local or E, D, 2*I_local]
    w_d: torch.Tensor     # [E_local or E, I_local, D]
    w_sgu: torch.Tensor   # [D, 2*S_local]
    w_sd: torch.Tensor    # [S_local, D]
    w_sgate: torch.Tensor  # [D, 1]
    first_expert: int = 0  # EP only: global id of this rank's first expert


def shard_hf_moe(block, *, hidden: int, experts: int, inter: int, shared_inter: int,
                 tp: int, rank: int, layout: str) -> MoeRankWeights:
    f = lambda t: t.detach().float().clone()
    gu = block.experts.gate_up_proj.detach().float()  # [E, 2I, D]
    dn = block.experts.down_proj.detach().float()     # [E, D, I]
    if layout == "tp":
        ir = inter // tp
        part = slice(rank * ir, (rank + 1) * ir)
        gate, up = gu[:, :inter, :], gu[:, inter:, :]
        w_gu = torch.cat([gate[:, part, :], up[:, part, :]], dim=1).transpose(1, 2).contiguous()
        w_d = dn[:, :, part].transpose(1, 2).contiguous()
        first = 0
    elif layout == "ep":
        el = experts // tp
        first = rank * el
        gate, up = gu[first:first + el, :inter, :], gu[first:first + el, inter:, :]
        w_gu = torch.cat([gate, up], dim=1).transpose(1, 2).contiguous()
        w_d = dn[first:first + el].transpose(1, 2).contiguous()
    else:
        raise ValueError(layout)
    sr = shared_inter // tp
    sp = slice(rank * sr, (rank + 1) * sr)
    sg = block.shared_expert.gate_proj.weight.detach().float()[sp].T
    su = block.shared_expert.up_proj.weight.detach().float()[sp].T
    w_sd = block.shared_expert.down_proj.weight.detach().float()[:, sp].T
    return MoeRankWeights(
        f(block.gate.weight.T), f(w_gu), f(w_d), f(torch.cat([sg, su], dim=-1)), f(w_sd),
        f(block.shared_expert_gate.weight.T), first)


def route(x: torch.Tensor, router: torch.Tensor, top_k: int):
    """fp32 softmax, top-k, renormalized weights (transformers' SoftmaxTopKRouter)."""
    logits = x.float() @ router
    probs = torch.softmax(logits, dim=-1)
    val, idx = torch.topk(probs, top_k, dim=-1)
    val = val / val.sum(-1, keepdim=True)
    return idx, val


def moe_forward(x: torch.Tensor, w: MoeRankWeights, *, top_k: int, tp: int, rank: int,
                layout: str, expert_inter: int) -> torch.Tensor:
    """This rank's partial block output (sum over ranks = the block output)."""
    n, D = x.shape
    idx, val = route(x, w.router, top_k)
    out = torch.zeros(n, D)
    if layout == "tp":
        il = expert_inter // tp
        for i in range(n):
            for j in range(top_k):
                e = int(idx[i, j])
                gu = x[i].float() @ w.w_gu[e]
                gate, up = gu[:il], gu[il:]
                out[i] += (silu(gate) * up) @ w.w_d[e] * val[i, j]
    else:
        el = w.w_gu.shape[0]
        for i in range(n):
            for j in range(top_k):
                e = int(idx[i, j])
                if e // el != rank:
                    continue
                gu = x[i].float() @ w.w_gu[e - w.first_expert]
                gate, up = gu[:expert_inter], gu[expert_inter:]
                out[i] += (silu(gate) * up) @ w.w_d[e - w.first_expert] * val[i, j]
    gu = x.float() @ w.w_sgu
    s = gu.shape[-1] // 2
    shared = (silu(gu[:, :s]) * gu[:, s:]) @ w.w_sd
    shared = shared * torch.sigmoid(x.float() @ w.w_sgate)
    return out + shared
