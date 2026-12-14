"""Fused mixed routed-experts layer (router top-K + selected experts) for Qwen3.6 TP8.

One kernel per MoE layer: it routes and runs the selected experts for the prefill
chunk and the decode rows, and returns this rank's partial output for each.
Under the TP layout every rank holds all 256 experts sliced to ``I/tp = 64``
intermediate columns, so the eight rank partials sum (all-reduce) to the block
output. The shared expert is not here: it is a plain gated MLP, wired as its own
nodes.

The chunk and the decode rows are one token set (routing is per token), so this
assembles ``[chunk + bsz, H]`` once and calls the router and the experts once.
That also matters for compilation: nkilib's router/expert kernels use fixed
internal buffer names, so calling them twice in one program fails on duplicate
op names.
"""
from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl

from usmith.kernels.nki_utils import private_shared_hbm


def _router(x, router_w, w_bias, logits, affinities, index, top_k: int):
    from nkilib.core.router_topk.router_topk import router_topk
    from nkilib.core.utils.common_types import RouterActFnType
    with private_shared_hbm():
        router_topk(x=x, w=router_w, w_bias=w_bias, router_logits=logits,
                    expert_affinities=affinities, expert_index=index,
                    act_fn=RouterActFnType.SOFTMAX, k=top_k,
                    x_hbm_layout=1, x_sb_layout=0, router_pre_norm=True, norm_topk_prob=True)


def _experts(x, w_gu, w_d, affinities, index):
    from nkilib.core.moe.moe_tkg.moe_tkg import moe_tkg
    from nkilib.core.utils.common_types import ActFnType, ExpertAffinityScaleMode
    with private_shared_hbm():
        return moe_tkg(hidden_input=x, expert_gate_up_weights=w_gu, expert_down_weights=w_d,
                       expert_affinities=affinities, expert_index=index, is_all_expert=False,
                       expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
                       activation_fn=ActFnType.SiLU)


@nki.jit
def moe_mixed_mixer(x_c, x_d, router_w, w_bias, w_gu, w_d,
                    chunk: int, bsz: int, hidden: int, experts: int, top_k: int):
    """Returns this rank's partial routed-expert output for the chunk and the decode rows."""
    dt = x_c.dtype
    rows = chunk + bsz
    y_c = nl.ndarray((chunk, hidden), dtype=dt, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    y_d = nl.ndarray((bsz, hidden), dtype=dt, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    x = nl.ndarray((rows, hidden), dtype=dt, buffer=nl.hbm, name="x")
    logits = nl.ndarray((rows, experts), dtype=nl.float32, buffer=nl.hbm, name="rl")
    aff = nl.ndarray((rows, experts), dtype=nl.float32, buffer=nl.hbm, name="ra")
    idx = nl.ndarray((rows, top_k), dtype=nl.int32, buffer=nl.hbm, name="ri")

    nisa.dma_copy(dst=x[0:chunk, 0:hidden], src=x_c[0:chunk, 0:hidden])
    nisa.dma_copy(dst=x[chunk:rows, 0:hidden], src=x_d[0:bsz, 0:hidden])

    _router(x, router_w, w_bias, logits, aff, idx, top_k)
    out = _experts(x, w_gu, w_d, aff, idx)
    nisa.dma_copy(dst=y_c[0:chunk, 0:hidden], src=out[0:chunk, 0:hidden])
    nisa.dma_copy(dst=y_d[0:bsz, 0:hidden], src=out[chunk:rows, 0:hidden])
    return y_c, y_d
