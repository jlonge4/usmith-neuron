"""HF Qwen4-MoE text weights -> one rank's program weights (``engines.qwen4_35b_a3b.model`` names and layouts).

``sd`` is the text model's state dict (a ``Checkpoint``, or a dict whose ``model.`` prefixes are dropped):
``embed_tokens.weight``, ``layers.{i}.*``, ``hyper_connection_mixer.*`` and ``lm_head.weight``. The DeltaNet, attention and shared
expert layouts are Qwen3.6's (``engines.qwen3_6_35b_a3b.export``). Routed experts are given per expert in
the HF orientation the ``moe_experts_tp`` reference reads: ``w_gu[e]`` [2*Ir, D] (gate rows then up rows of
the rank), ``w_d[e]`` [D, Ir].

Hyper-connection and PLE weights follow the hidden-slice layout (``Qwen4Config.hc_shard``): rank r keeps
d in [r*Dr, (r+1)*Dr) of every stream, s-major.
"""
from __future__ import annotations

import numpy as np

from engines.qwen3_6_35b_a3b.export import (
    LINEAR,
    Checkpoint,
    shard_attention,
    shard_gdn,
    shard_moe,
)
from engines.qwen4_35b_a3b.model import Qwen4Config


def _streams(x: np.ndarray, S: int, D: int, sl: slice, axis: int) -> np.ndarray:
    """Keep hidden slice ``sl`` of each stream along ``axis`` (length S*D, stream-major)."""
    x = np.moveaxis(x, axis, 0)
    y = x.reshape(S, D, *x.shape[1:])[:, sl].reshape(S * (sl.stop - sl.start), *x.shape[1:])
    return np.moveaxis(y, 0, axis)


def hc_weights(sd: dict | Checkpoint, prefix: str, cfg: Qwen4Config, sl: slice, inject: bool = True) -> dict:
    S, D = cfg.hc_count, cfg.hidden
    w_dn = _streams(sd[f"{prefix}.input_mix_weight_down.weight"].T, S, D, sl, 0)  # [S*dr, R]
    if inject:
        w_dn = np.concatenate([w_dn, _streams(sd[f"{prefix}.block_inject_weight.weight"].T, S, D, sl, 0)], axis=1)
    return {
        "norm": _streams(sd[f"{prefix}.hc_norm.weight"], S, D, sl, 0),
        "w_dn": w_dn,
        "w_up": _streams(sd[f"{prefix}.input_mix_weight_up.weight"].T, S, D, sl, 1),  # [R, S*dr]
    }


def ple_weights(sd: dict | Checkpoint, i: int, cfg: Qwen4Config, sl: slice) -> dict:
    S, D, p = cfg.hc_count, cfg.hidden, f"layers.{i}.ple."
    return {
        "ple_wk": _streams(sd[p + "key_proj.weight"].T, S, D, sl, 1),
        "ple_wv": sd[p + "value_proj.weight"].T[:, sl],
        "ple_nk": _streams(sd[p + "norm_key.weight"], S, D, sl, 0),
        "ple_nq": _streams(sd[p + "norm_query.weight"], S, D, sl, 0),
        "ple_nc": _streams(sd[p + "norm_conv.weight"], S, D, sl, 0),
        "ple_conv_w": _streams(sd[p + "conv1d.weight"][:, 0, :], S, D, sl, 0),
    }


def program_weights(sd: dict | Checkpoint, cfg: Qwen4Config, tp: int, r: int) -> dict:
    if not isinstance(sd, Checkpoint):
        sd = Checkpoint(sd)
    h = cfg.hc_rank(tp)
    dr = h["dr"]
    sl = slice(r * dr, (r + 1) * dr) if cfg.hc_shard else slice(0, cfg.hidden)
    vr = cfg.vocab // tp
    out = {"embed": sd["embed_tokens.weight"], "lm_head": sd["lm_head.weight"][r * vr:(r + 1) * vr].T}
    for k, v in hc_weights(sd, "hyper_connection_mixer", cfg, sl, inject=False).items():
        out[f"hcf.{k}"] = v
    ir = cfg.moe_intermediate // tp
    part = slice(r * ir, (r + 1) * ir)
    for i in range(cfg.layers):
        L = f"l{i}"
        for tag, mod in (("hca", "attn_hyper_connection"), ("hcm", "mlp_hyper_connection")):
            for k, v in hc_weights(sd, f"layers.{i}.{mod}", cfg, sl).items():
                out[f"{L}.{tag}.{k}"] = v
        if i in cfg.ple_layers:
            out.update({f"{L}.{k}": v for k, v in ple_weights(sd, i, cfg, sl).items()})
        mixer = shard_gdn(sd, cfg, i, tp, r) if cfg.layer_types[i] == LINEAR else shard_attention(sd, cfg, i, tp, r)
        out.update({f"{L}.{k}": v for k, v in mixer.items()})
        gu = sd[f"layers.{i}.mlp.experts.gate_up_proj"]  # [E, 2I, D]
        dn = sd[f"layers.{i}.mlp.experts.down_proj"]  # [E, D, I]
        I = cfg.moe_intermediate
        moe = shard_moe(sd, cfg, i, tp, r, experts=(gu, dn))
        moe["w_gu"] = np.concatenate([gu[:, :I][:, part], gu[:, I:][:, part]], axis=1)
        moe["w_d"] = dn[:, :, part]
        out.update({f"{L}.{k}": v for k, v in moe.items()})
    return out


def vision_full_weights(sd: dict, cfg) -> dict:
    """HF ``Qwen4MoeVisionModel`` state dict (``model.visual.`` / ``visual.`` prefixes dropped) -> the full
    (TP1) weights of ``usmith.models.vision.build_encoder``: linear weights [in, out], biases [out]."""
    sd = {k.split("visual.", 1)[-1]: np.asarray(v) for k, v in sd.items()}
    w = {"patch_w": sd["patch_embed.proj.weight"].reshape(cfg.hidden, -1).T, "patch_b": sd["patch_embed.proj.bias"],
         "pos_table": sd["pos_embed.weight"]}
    for i in range(cfg.depth):
        p, B = f"blocks.{i}.", f"v{i}"
        for nm in ("norm1", "norm2"):
            w[f"{B}.{nm}_w"], w[f"{B}.{nm}_b"] = sd[p + nm + ".weight"], sd[p + nm + ".bias"]
        for dst, src in (("qkv", "attn.qkv"), ("proj", "attn.proj"), ("fc1", "mlp.linear_fc1"), ("fc2", "mlp.linear_fc2")):
            w[f"{B}.{dst}_w"], w[f"{B}.{dst}_b"] = sd[p + src + ".weight"].T, sd[p + src + ".bias"]
    w["merger.norm_w"], w["merger.norm_b"] = sd["merger.norm.weight"], sd["merger.norm.bias"]
    for dst, src in (("fc1", "linear_fc1"), ("fc2", "linear_fc2")):
        w[f"merger.{dst}_w"], w[f"merger.{dst}_b"] = sd[f"merger.{src}.weight"].T, sd[f"merger.{src}.bias"]
    return w


def vision_weights(sd: dict, cfg, tp: int, r: int) -> dict:
    """Rank ``r``'s encoder weights (``usmith.models.vision.shard_weights`` of ``vision_full_weights``)."""
    from usmith.models.vision import shard_weights
    return shard_weights(cfg, vision_full_weights(sd, cfg), tp, r)
