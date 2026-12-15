"""Host n-gram hashing (``engines/qwen4_35b_a3b/ngram.py``) vs transformers' ``Qwen4MoeTextNGramEmbedding``.

Exact row ids at the real table sizes (primes after 2e7, the real vocab and seed), EOS segments, and
the 2-token history carried across chunks and single decode tokens; then the gathered ``ple_rows`` on
a small table.
"""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers.models.qwen4_moe", reason="needs transformers with Qwen4-MoE")

import numpy as np
from torch import nn
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextNGramEmbedding,
    _build_layer_multipliers,
)

from engines.qwen4_35b_a3b.ngram import NGramHasher, gather_rows
from engines.qwen4_35b_a3b.tests.hf_util import tiny_config

REAL_VOCAB, REAL_EOS = 248320, 248044


class _Ids(nn.Module):
    """Stands in for the 41 GB table: returns the row ids themselves."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1))

    def forward(self, ids):
        return ids.unsqueeze(-1)


def _hf_ids_module(cfg, ple_layer_index=0):
    with torch.device("meta"):
        mod = Qwen4MoeTextNGramEmbedding(cfg, cfg.ple_embed_dim, layer_idx=1, ple_layer_index=ple_layer_index)
    mod.layer_multipliers = _build_layer_multipliers(cfg.vocab_size, cfg.ngram_size, ple_layer_index, cfg.seed)
    mod.ngram_heads_vocab_sizes = torch.tensor(mod.head_vocab_sizes, dtype=torch.long)
    mod.ngram_heads_offsets = torch.tensor(mod.head_offsets, dtype=torch.long)
    mod.ngram_embedding = _Ids()
    return mod


def _hf_ids(mod, ids):
    with torch.no_grad():
        return mod(torch.as_tensor(ids, dtype=torch.long)[None], None)[0].numpy()


def _sequence(rng, n, vocab, eos):
    ids = rng.integers(0, vocab, n)
    ids[[3, 4, 17]] = eos  # two EOS in a row, and one later
    ids[0] = eos if n > 30 else ids[0]
    return ids


@pytest.mark.parametrize("ple_layer_index", [0, 1])
def test_ids_match_transformers_at_real_sizes(ple_layer_index):
    cfg = tiny_config(["linear_attention"] * 2, vocab_size=REAL_VOCAB, eos_token_id=REAL_EOS,
                      ngram_vocab_size_base=20_000_000, ple_embed_dim=2048, seed=1234)
    mod = _hf_ids_module(cfg, ple_layer_index)
    h = NGramHasher.from_hf(cfg, ple_layer_index)
    assert h.sizes == mod.head_vocab_sizes and h.offsets == mod.head_offsets
    rng = np.random.default_rng(ple_layer_index)
    for n in (1, 2, 40):
        ids = _sequence(rng, n, REAL_VOCAB, REAL_EOS) if n > 20 else rng.integers(0, REAL_VOCAB, n)
        ref = _hf_ids(mod, ids)
        got, _ = h.ids(ids)
        np.testing.assert_array_equal(got, ref)
        assert got.shape == (n, 16) and got.max() < sum(h.sizes)


def test_history_carries_across_chunks_and_decode_tokens():
    cfg = tiny_config(["linear_attention"] * 2, vocab_size=REAL_VOCAB, eos_token_id=REAL_EOS,
                      ngram_vocab_size_base=20_000_000, ple_embed_dim=2048)
    mod = _hf_ids_module(cfg)
    h = NGramHasher.from_hf(cfg)
    ids = _sequence(np.random.default_rng(7), 41, REAL_VOCAB, REAL_EOS)
    ref = _hf_ids(mod, ids)
    hist, got = None, []
    for a, b in ((0, 1), (1, 3), (3, 4), (4, 18), (18, 19)) + tuple((t, t + 1) for t in range(19, 41)):
        part, hist = h.ids(ids[a:b], hist)
        got.append(part)
    np.testing.assert_array_equal(np.concatenate(got), ref)
    np.testing.assert_array_equal(hist, ids[-2:])


def test_gathered_rows_match_transformers_embedding():
    cfg = tiny_config(["linear_attention"] * 2)
    torch.manual_seed(0)
    mod = Qwen4MoeTextNGramEmbedding(cfg, cfg.ple_embed_dim, layer_idx=1).float()
    with torch.no_grad():
        mod.ngram_embedding.weight.normal_()
    ids = _sequence(np.random.default_rng(3), 33, cfg.vocab_size, cfg.eos_token_id)
    with torch.no_grad():
        ref = mod(torch.as_tensor(ids)[None], None)[0].numpy()
    got = gather_rows(mod.ngram_embedding.weight.detach().numpy(), NGramHasher.from_hf(cfg).ids(ids)[0])
    np.testing.assert_array_equal(got, ref)
    assert got.shape == (33, cfg.ple_embed_dim)
