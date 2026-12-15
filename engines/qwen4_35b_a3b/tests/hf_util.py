"""Small random-weight transformers Qwen4-MoE text models for the CPU goldens (needs torch + transformers)."""
from __future__ import annotations

import math

import numpy as np
import torch
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeForCausalLM,
    Qwen4MoeTextRMSNorm,
    Qwen4MoeTextRMSNormGated,
)

EOS = 5


def tiny_config(layer_types, kv_heads=1, heads=4, **over) -> Qwen4MoeTextConfig:
    """Every dimension distinct where it can be, so a swapped axis fails. PLE on one-indexed layer 2."""
    d = {"hidden_size": 64, "num_hidden_layers": len(layer_types), "layer_types": list(layer_types),
         "num_attention_heads": heads, "num_key_value_heads": kv_heads, "head_dim": 32,
         "linear_num_key_heads": 4, "linear_num_value_heads": 8, "linear_key_head_dim": 16,
         "linear_value_head_dim": 16, "linear_conv_kernel_dim": 4,
         "moe_intermediate_size": 16, "shared_expert_intermediate_size": 24, "num_experts": 8,
         "num_experts_per_tok": 2, "vocab_size": 256, "rms_norm_eps": 1e-6, "max_position_embeddings": 512,
         "hc_count": 4, "hc_lowrank": 16, "ple_layer_ids": [2], "ple_embed_dim": 48, "ple_conv_kernel_size": 4,
         "ngram_size": 3, "heads_per_ngram": 8, "ngram_vocab_size_base": 97, "make_ngram_vocab_size_divisible_by": 8,
         "indexer_n_heads": 2, "indexer_kv_heads": 1, "indexer_head_dim": 32, "indexer_budget": 2048,
         "indexer_compress_ratio": 4, "output_gate_type": "sigmoid", "eos_token_id": EOS,
         "rope_parameters": {"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25}}
    d.update(over)
    return Qwen4MoeTextConfig(**d)


def randomize(model, seed=0):
    """Every term live: (1 + w) norms off zero, the PLE conv nonzero, projections at ~unit gain."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for mod in model.modules():
            if isinstance(mod, Qwen4MoeTextRMSNorm):
                mod.weight.copy_(torch.rand(mod.weight.shape, generator=g) - 0.5)
            elif isinstance(mod, Qwen4MoeTextRMSNormGated):
                mod.weight.copy_(torch.rand(mod.weight.shape, generator=g) + 0.5)
        for name, p in model.named_parameters():
            if "norm" in name and name.endswith("weight"):
                continue
            if name.endswith("A_log"):
                p.copy_(torch.log(torch.rand(p.shape, generator=g) * 15.99 + 0.01))
            elif name.endswith("dt_bias"):
                p.copy_(torch.rand(p.shape, generator=g) * 2 - 1)
            elif "embed" in name:
                p.copy_(torch.randn(p.shape, generator=g))
            elif "conv1d" in name:
                p.copy_(torch.randn(p.shape, generator=g) * 0.5)
            else:
                fan_in = p.shape[-1] if p.dim() > 1 else 1
                p.copy_(torch.randn(p.shape, generator=g) / math.sqrt(fan_in))
    return model


def tiny_model(layer_types, seed=0, **over):
    torch.manual_seed(seed)
    model = Qwen4MoeForCausalLM(tiny_config(layer_types, **over)).float().eval()
    return randomize(model, seed)


def state_dict_np(model) -> dict:
    out = {}
    for k, v in model.state_dict().items():
        out[k.removeprefix("model.")] = v.detach().float().numpy()
    return out


def hf_logits(model, ids) -> np.ndarray:
    """Full-sequence logits [T, V] (no cache): the oracle for every step of the sequence."""
    with torch.no_grad():
        return model(torch.as_tensor(ids, dtype=torch.long)[None]).logits[0].float().numpy()
