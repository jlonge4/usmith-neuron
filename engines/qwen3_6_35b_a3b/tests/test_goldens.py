"""Qwen3.6-35B-A3B CPU goldens: full attention, MoE block, whole model.

Small dimensions keep the CPU runs inside this host's memory; the sharding code
under test is exactly the TP8 code (2 query heads / 1 replicated KV head per
rank). Full-size per-rank kernel shapes are exercised by the NKI simulator
tests in step 2, not here. Ground truth is transformers' Qwen3_5Moe modules.
"""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers.models.qwen3_5_moe", reason="needs transformers with Qwen3.5 MoE (>= 5.2)")

from types import SimpleNamespace

from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import (
    Qwen3_5MoeTextConfig,
)
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
    Qwen3_5MoeAttention,
    Qwen3_5MoeForCausalLM,
    Qwen3_5MoeSparseMoeBlock,
    Qwen3_5MoeTextRotaryEmbedding,
)

from engines.qwen3_6_35b_a3b.mixed_gdn_ref import (
    GdnDims,
    mixed_step,
    shard_hf_layer,
    zero_states,
)
from engines.qwen3_6_35b_a3b.ref_attention import (
    causal_step,
    shard_hf_attention,
)
from engines.qwen3_6_35b_a3b.ref_attention import mixed_step as attn_mixed_step
from engines.qwen3_6_35b_a3b.ref_common import rmsnorm_1p
from engines.qwen3_6_35b_a3b.ref_moe import moe_forward, shard_hf_moe

TP = 8
TOL = {"rtol": 3e-4, "atol": 2e-5}


def randomize(model):
    """Exercise every term: norms away from zeros/ones, A_log and dt_bias in their live range."""
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("A_log"):
                p.copy_(torch.log(torch.empty_like(p).uniform_(0.01, 16.0)))
            elif name.endswith("dt_bias"):
                p.uniform_(-1.0, 1.0)
            elif name.endswith("weight") and "norm" in name:
                p.uniform_(0.5, 1.5)
            else:
                p.normal_(0.0, 0.02)
    return model


def attn_config(**over):
    d = {"hidden_size": 64, "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 32,
             "rms_norm_eps": 1e-6, "attention_bias": False, "num_hidden_layers": 4,
             "layer_types": ["linear_attention"] * 3 + ["full_attention"],
             "rope_parameters": {"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25}}
    d.update(over)
    return Qwen3_5MoeTextConfig(**d)


def attn_cfg(cfg, page_size):
    return SimpleNamespace(hidden=cfg.hidden_size, hq=cfg.num_attention_heads // TP,
                           hkv=1, head_dim=cfg.head_dim,
                           rotary_dim=int(cfg.head_dim * cfg.rope_parameters["partial_rotary_factor"]),
                           rope_theta=cfg.rope_parameters["rope_theta"], eps=cfg.rms_norm_eps,
                           page_size=page_size)


def hf_attention(layer, cfg, x, positions):
    """transformers attention, causal, no cache: the oracle."""
    rotary = Qwen3_5MoeTextRotaryEmbedding(cfg)
    pos = positions.view(1, 1, -1).expand(3, 1, -1)
    cos, sin = rotary(x[None], pos)
    n = x.shape[0]
    mask = torch.full((1, 1, n, n), torch.finfo(torch.float32).min).triu(1)
    with torch.no_grad():
        out, _ = layer(x[None], position_embeddings=(cos, sin), attention_mask=mask)
    return out[0]


def test_attention_prefill_two_chunks_with_paged_cache():
    torch.manual_seed(1)
    cfg = attn_config()
    layer = randomize(Qwen3_5MoeAttention(cfg, layer_idx=3).float().eval())
    c = attn_cfg(cfg, page_size=4)
    L = 37
    x = torch.randn(L, cfg.hidden_size)
    ref = hf_attention(layer, cfg, x, torch.arange(L))
    pages = 32
    bt = torch.arange(pages)
    y = torch.zeros(L, cfg.hidden_size)
    for rank in range(TP):
        w = shard_hf_attention(layer, heads=cfg.num_attention_heads, kv_heads=cfg.num_key_value_heads,
                               head_dim=cfg.head_dim, tp=TP, rank=rank)
        cache = torch.zeros(pages * 4, 2, cfg.head_dim)
        _, y1, cache, _ = attn_mixed_step(w, c, torch.zeros(0, cfg.hidden_size), cache,
                                          torch.zeros(0, pages, dtype=torch.long), torch.zeros(0, dtype=torch.long),
                                          torch.zeros(0, dtype=torch.long),
                                          x[:20], cache, bt, torch.arange(20), chunk_len=20)
        _, y2, cache, _ = attn_mixed_step(w, c, torch.zeros(0, cfg.hidden_size), cache,
                                          torch.zeros(0, pages, dtype=torch.long), torch.zeros(0, dtype=torch.long),
                                          torch.zeros(0, dtype=torch.long),
                                          x[20:], cache, bt, torch.arange(20, L), chunk_len=L - 20)
        y[:20] += y1
        y[20:] += y2
    torch.testing.assert_close(y, ref, **TOL)


def test_attention_padded_chunk_rows_are_inert():
    torch.manual_seed(2)
    cfg = attn_config()
    layer = randomize(Qwen3_5MoeAttention(cfg, layer_idx=3).float().eval())
    c = attn_cfg(cfg, page_size=4)
    n, bucket = 13, 32
    x = torch.randn(n, cfg.hidden_size)
    junk = torch.randn(bucket - n, cfg.hidden_size) * 100
    w = shard_hf_attention(layer, heads=cfg.num_attention_heads, kv_heads=cfg.num_key_value_heads,
                           head_dim=cfg.head_dim, tp=TP, rank=0)
    bt = torch.arange(32)
    cache = torch.zeros(128, 2, cfg.head_dim)
    _, a, ca, _ = attn_mixed_step(w, c, torch.zeros(0, cfg.hidden_size), cache,
                                  torch.zeros(0, 32, dtype=torch.long), torch.zeros(0, dtype=torch.long),
                                  torch.zeros(0, dtype=torch.long),
                                  x, cache, bt, torch.arange(n), chunk_len=n)
    cache = torch.zeros(128, 2, cfg.head_dim)
    _, b, cb, _ = attn_mixed_step(w, c, torch.zeros(0, cfg.hidden_size), cache,
                                  torch.zeros(0, 32, dtype=torch.long), torch.zeros(0, dtype=torch.long),
                                  torch.zeros(0, dtype=torch.long),
                                  torch.cat([x, junk]), cache, bt, torch.arange(bucket), chunk_len=n)
    torch.testing.assert_close(b[:n], a)
    assert torch.count_nonzero(b[n:]) == 0
    torch.testing.assert_close(cb, ca)


def test_attention_batched_decode_rows():
    torch.manual_seed(3)
    cfg = attn_config()
    layer = randomize(Qwen3_5MoeAttention(cfg, layer_idx=3).float().eval())
    c = attn_cfg(cfg, page_size=4)
    lens = [1, 5, 20]  # history lengths, including shorter than one page
    seqs = [torch.randn(n + 1, cfg.hidden_size) for n in lens]
    refs = torch.stack([hf_attention(layer, cfg, s, torch.arange(s.shape[0]))[-1] for s in seqs])
    y = torch.zeros(len(seqs), cfg.hidden_size)
    pages_per_seq = 8
    # distinct pages per sequence: sharing a block table would make the histories overwrite each other
    bt = torch.stack([i * pages_per_seq + torch.arange(pages_per_seq) for i in range(len(seqs))])
    for rank in range(TP):
        w = shard_hf_attention(layer, heads=cfg.num_attention_heads, kv_heads=cfg.num_key_value_heads,
                               head_dim=cfg.head_dim, tp=TP, rank=rank)
        cache = torch.zeros(len(seqs) * pages_per_seq * c.page_size, 2, cfg.head_dim)
        # each row's history is prefilled through the chunk path, then the last token decodes
        for i, s in enumerate(seqs):
            _, _, cache, _ = attn_mixed_step(w, c, torch.zeros(0, cfg.hidden_size), cache,
                                             torch.zeros(0, pages_per_seq, dtype=torch.long), torch.zeros(0, dtype=torch.long),
                                             torch.zeros(0, dtype=torch.long),
                                             s[:-1], cache, bt[i], torch.arange(s.shape[0] - 1),
                                             chunk_len=s.shape[0] - 1)
        y += attn_mixed_step(w, c, torch.stack([s[-1] for s in seqs]), cache,
                             bt, torch.tensor([s.shape[0] - 1 for s in seqs]),
                             torch.tensor([s.shape[0] for s in seqs]),
                             torch.zeros(0, cfg.hidden_size), cache, bt[0], torch.zeros(0, dtype=torch.long))[0]
    torch.testing.assert_close(y, refs, **TOL)


# ------------------------------------------------------------------ MoE
def moe_config(**over):
    d = {"hidden_size": 64, "num_hidden_layers": 1, "num_attention_heads": 16, "num_key_value_heads": 2,
             "head_dim": 32, "moe_intermediate_size": 16, "shared_expert_intermediate_size": 16,
             "num_experts": 8, "num_experts_per_tok": 2, "rms_norm_eps": 1e-6,
             "layer_types": ["full_attention"],
             "rope_parameters": {"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25}}
    d.update(over)
    return Qwen3_5MoeTextConfig(**d)


@pytest.mark.parametrize("layout", ["tp", "ep"])
def test_moe_block_matches_transformers(layout):
    torch.manual_seed(4)
    cfg = moe_config()
    block = randomize(Qwen3_5MoeSparseMoeBlock(cfg).float().eval())
    x = torch.randn(9, cfg.hidden_size)
    with torch.no_grad():
        ref = block(x[None])[0]
    y = torch.zeros_like(ref)
    for rank in range(TP):
        w = shard_hf_moe(block, hidden=cfg.hidden_size, experts=cfg.num_experts,
                         inter=cfg.moe_intermediate_size, shared_inter=cfg.shared_expert_intermediate_size,
                         tp=TP, rank=rank, layout=layout)
        y += moe_forward(x, w, top_k=cfg.num_experts_per_tok, tp=TP, rank=rank, layout=layout,
                         expert_inter=cfg.moe_intermediate_size)
    torch.testing.assert_close(y, ref, **TOL)


# ------------------------------------------------------------------ whole model
def model_config(layers=4, **over):
    d = {"hidden_size": 64, "num_hidden_layers": layers, "num_attention_heads": 8, "num_key_value_heads": 2,
             "head_dim": 32, "linear_num_key_heads": 8, "linear_num_value_heads": 16,
             "linear_key_head_dim": 16, "linear_value_head_dim": 16, "linear_conv_kernel_dim": 4,
             "moe_intermediate_size": 16, "shared_expert_intermediate_size": 16,
             "num_experts": 8, "num_experts_per_tok": 2, "vocab_size": 128, "rms_norm_eps": 1e-6,
             "max_position_embeddings": 512,
             "layer_types": ["linear_attention"] * (layers - 1) + ["full_attention"],
             "rope_parameters": {"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25}}
    d.update(over)
    return Qwen3_5MoeTextConfig(**d)


def our_model_logits(model, input_ids, tp=TP):
    """The engine's math at TP8: shard each layer, sum the 8 rank partials per all-reduce."""
    cfg, base = model.config, model.model
    with torch.no_grad():
        x = base.embed_tokens(input_ids)[0].float()
        pos = torch.arange(x.shape[0])
        gdims = GdnDims(hidden=cfg.hidden_size, k_heads=cfg.linear_num_key_heads,
                        v_heads=cfg.linear_num_value_heads, dk=cfg.linear_key_head_dim,
                        dv=cfg.linear_value_head_dim, conv_k=cfg.linear_conv_kernel_dim,
                        eps=cfg.rms_norm_eps)
        c = attn_cfg(cfg, page_size=4)
        for i, layer in enumerate(base.layers):
            h = rmsnorm_1p(x, layer.input_layernorm.weight, cfg.rms_norm_eps)
            y = torch.zeros_like(h)
            for rank in range(tp):
                if cfg.layer_types[i] == "linear_attention":
                    w = shard_hf_layer(layer.linear_attn, gdims, tp, rank)
                    y += mixed_step(gdims, tp, w, torch.zeros(0, cfg.hidden_size),
                                    *zero_states(gdims, tp, 0), h, *zero_states(gdims, tp),
                                    chunk_len=h.shape[0]).y_chunk
                else:
                    w = shard_hf_attention(layer.self_attn, heads=cfg.num_attention_heads,
                                           kv_heads=cfg.num_key_value_heads, head_dim=cfg.head_dim,
                                           tp=tp, rank=rank)
                    y += causal_step(w, c, h, pos)
            x = x + y
            h2 = rmsnorm_1p(x, layer.post_attention_layernorm.weight, cfg.rms_norm_eps)
            m = torch.zeros_like(h2)
            for rank in range(tp):
                w = shard_hf_moe(layer.mlp, hidden=cfg.hidden_size, experts=cfg.num_experts,
                                 inter=cfg.moe_intermediate_size,
                                 shared_inter=cfg.shared_expert_intermediate_size,
                                 tp=tp, rank=rank, layout="tp")
                m += moe_forward(h2, w, top_k=cfg.num_experts_per_tok, tp=tp, rank=rank,
                                 layout="tp", expert_inter=cfg.moe_intermediate_size)
            x = x + m
        x = rmsnorm_1p(x, base.norm.weight, cfg.rms_norm_eps)
        return x @ model.lm_head.weight.T


def test_whole_model_logits_match_transformers():
    torch.manual_seed(5)
    cfg = model_config(layers=4)
    model = randomize(Qwen3_5MoeForCausalLM(cfg).float().eval())
    ids = torch.randint(0, cfg.vocab_size, (1, 24))
    with torch.no_grad():
        ref = model(ids).logits[0]
    out = our_model_logits(model, ids)
    torch.testing.assert_close(out, ref, **TOL)


@pytest.mark.parametrize("layer_types", [
    ["linear_attention"] * 3 + ["full_attention"],
    ["linear_attention", "full_attention"],
])
def test_whole_model_two_and_four_layers(layer_types):
    torch.manual_seed(6)
    cfg = model_config(layers=len(layer_types), layer_types=layer_types)
    model = randomize(Qwen3_5MoeForCausalLM(cfg).float().eval())
    ids = torch.randint(0, cfg.vocab_size, (1, 11))
    with torch.no_grad():
        ref = model(ids).logits[0]
    torch.testing.assert_close(our_model_logits(model, ids), ref, **TOL)
