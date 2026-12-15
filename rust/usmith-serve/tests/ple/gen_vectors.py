"""Test vectors for the Rust PLE host module (`usmith_serve::ple`), from HF's Qwen4MoeTextNGramEmbedding.

Needs torch and transformers 5.27.1 (CPU). Writes, next to this script:

* `vectors.json`: per case, the config, the HF multipliers / head sizes / offsets / padded vocab, and for
  every sequence the n-gram ids of each token from one forward over the whole sequence. The script also
  runs HF with a cache (prefill then token by token, and in uneven chunks) and asserts those ids equal
  the one-shot ids, so the Rust side only has to match the one-shot ids in every mode.
* `tiny_table/`: a small n-gram table split into `shard_{i}` tensors over two safetensors files with an
  index (the checkpoint layout), and the HF embedding output for one sequence in `vectors.json`.
* the real Qwen4-35B-A3B config's multipliers, head sizes and offsets (no table).

    python rust/usmith-serve/tests/ple/gen_vectors.py
"""

import json
import random
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers.cache_utils import DynamicCache
from transformers.models.qwen4_moe import modeling_qwen4_moe as m
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

HERE = Path(__file__).resolve().parent
PREFIX = "model.language_model.layers.{layer}.ple.ple_embedding"


def text_config(**kw):
    base = {
        "num_hidden_layers": 4,
        "hidden_size": kw.get("ple_embed_dim", 16),
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "ple_layer_ids": [2],
    }
    base.update(kw)
    return Qwen4MoeTextConfig(**base)


class IdProbe(torch.nn.Module):
    """Stands in for (or wraps) ngram_embedding and records the ids it is called with."""

    def __init__(self, inner=None, dim=1, rows=0):
        super().__init__()
        self.inner, self.dim, self.rows, self.calls = inner, dim, rows, []

    @property
    def weight(self):
        # HF reads ngram_embedding.weight.device
        return self.inner.weight if self.inner is not None else torch.zeros(1)

    def forward(self, ids):
        self.calls.append(ids.clone())
        if self.inner is not None:
            return self.inner(ids)
        return torch.zeros(*ids.shape, self.dim)


def build(cfg, ple_layer_index, layer_idx=1, table=True):
    real_embedding = torch.nn.Embedding
    if not table:
        # the real table is ~160M rows: build the module without allocating it
        torch.nn.Embedding = lambda rows, dim: IdProbe(dim=dim, rows=rows)
    try:
        mod = m.Qwen4MoeTextNGramEmbedding(
            cfg, cfg.ple_embed_dim, layer_idx, ple_layer_index
        )
    finally:
        torch.nn.Embedding = real_embedding
    if table:
        mod.ngram_embedding = mod.ngram_embedding.to(torch.bfloat16)
        mod.probe = IdProbe(inner=mod.ngram_embedding)
        mod.ngram_embedding = mod.probe
    else:
        mod.probe = mod.ngram_embedding
    return mod


def ids_of(mod, tokens, cache=None):
    mod.probe.calls.clear()
    out = mod(torch.tensor([tokens], dtype=torch.long), cache)
    (ids,) = mod.probe.calls
    return ids[0].tolist(), out[0]


def cached_ids(mod, cfg, tokens, chunks):
    cache = DynamicCache(config=cfg)
    out, i = [], 0
    for n in chunks:
        ids, _ = ids_of(mod, tokens[i : i + n], cache)
        out.extend(ids)
        i += n
    assert i == len(tokens)
    return out


def chunkings(n, rng):
    yield [n]
    yield [1] * n
    if n > 1:
        yield [1, n - 1]
    cuts, i = [], 0
    while i < n:
        c = min(rng.randint(1, 4), n - i)
        cuts.append(c)
        i += c
    yield cuts


def sequences(vocab, eos, rng):
    def r(k):
        return [rng.randrange(vocab) for _ in range(k)]

    return [
        r(1),
        r(2),
        r(9),
        [eos] + r(4),
        r(3) + [eos] + r(5),
        r(2) + [eos, eos] + r(3) + [eos],
        r(1) + [eos] + r(1) + [eos] + r(4),
        [vocab - 1, vocab - 2, 0, vocab - 1, eos, vocab - 1, vocab - 1],
    ]


def case(name, cfg, ple_layer_index, seed, table=False):
    rng = random.Random(seed)
    eos = (
        cfg.eos_token_id[0] if isinstance(cfg.eos_token_id, list) else cfg.eos_token_id
    )
    mod = build(cfg, ple_layer_index, table=table)
    seqs = []
    for toks in sequences(cfg.vocab_size, eos, rng):
        one, _ = ids_of(mod, toks)
        for ch in chunkings(len(toks), rng):
            got = cached_ids(mod, cfg, toks, ch)
            assert got == one, (name, toks, ch, got, one)
        seqs.append({"tokens": toks, "ids": one})
    out = {
        "name": name,
        "config": {
            "vocab_size": cfg.vocab_size,
            "ngram_size": cfg.ngram_size,
            "heads_per_ngram": cfg.heads_per_ngram,
            "ngram_vocab_size_base": cfg.ngram_vocab_size_base,
            "make_ngram_vocab_size_divisible_by": cfg.make_ngram_vocab_size_divisible_by,
            "split_ngram_parts": cfg.split_ngram_parts,
            "ple_embed_dim": cfg.ple_embed_dim,
            "seed": cfg.seed,
            "eos_token_id": cfg.eos_token_id,
            "ple_layer_ids": cfg.ple_layer_ids,
        },
        "ple_layer_index": ple_layer_index,
        "multipliers": mod.layer_multipliers.tolist(),
        "head_vocab_sizes": mod.ngram_heads_vocab_sizes.tolist(),
        "head_offsets": mod.ngram_heads_offsets.tolist(),
        "sequences": seqs,
    }
    return mod, out


def write_tiny_table(mod, cfg, layer_idx, outdir):
    """Shard the table as the checkpoint does (`shard_{i}` along rows, two files and an index)."""
    outdir.mkdir(exist_ok=True)
    w = mod.probe.inner.weight.detach().contiguous()
    parts = torch.chunk(w, cfg.split_ngram_parts, dim=0)
    assert len(parts) == cfg.split_ngram_parts
    pre = PREFIX.format(layer=layer_idx)
    files = [{}, {}]
    for i, p in enumerate(parts):
        files[i % 2][f"{pre}.ngram_embedding.shard_{i}.weight"] = p.clone()
    files[1][f"{pre}.ngram_heads_offsets"] = mod.ngram_heads_offsets.clone()
    files[1][f"{pre}.ngram_heads_vocab_sizes"] = mod.ngram_heads_vocab_sizes.clone()
    files[0][f"{pre}.layer_multipliers"] = mod.layer_multipliers.clone()
    files[0]["model.language_model.embed_tokens.weight"] = torch.zeros(
        4, 8, dtype=torch.bfloat16
    )
    weight_map = {}
    for k, f in enumerate(files):
        fname = f"model-{k + 1:05d}-of-00002.safetensors"
        save_file(f, str(outdir / fname))
        weight_map.update({n: fname for n in f})
    (outdir / "model.safetensors.index.json").write_text(
        json.dumps(
            {"metadata": {}, "weight_map": dict(sorted(weight_map.items()))}, indent=1
        )
        + "\n"
    )
    cfg_json = {
        "model_type": "qwen4_moe",
        "text_config": {**json.loads(cfg.to_json_string())},
    }
    (outdir / "config.json").write_text(
        json.dumps(cfg_json, indent=1, sort_keys=True) + "\n"
    )
    return w


def main():
    torch.manual_seed(0)
    cases = []

    # Real vocab and eos (so the multipliers are the real ones), small prime base: ids only.
    cfg = text_config(
        vocab_size=248320,
        ngram_vocab_size_base=101,
        make_ngram_vocab_size_divisible_by=512,
        split_ngram_parts=128,
        ple_embed_dim=2048,
        eos_token_id=248044,
    )
    cases.append(case("real_vocab_small_base", cfg, 0, seed=1)[1])

    # Four-gram, eos = 0, another seed and ple_layer_index 1: ids only.
    cfg = text_config(
        vocab_size=1000,
        ngram_size=4,
        heads_per_ngram=3,
        ngram_vocab_size_base=50,
        make_ngram_vocab_size_divisible_by=8,
        split_ngram_parts=4,
        ple_embed_dim=36,
        seed=99,
        eos_token_id=[0, 3],
        ple_layer_ids=[2, 3],
    )
    cases.append(case("ngram4_eos0", cfg, 1, seed=2)[1])

    # Tiny table: ids, the sharded table and HF's embedding output (bf16 bits).
    cfg = text_config(
        vocab_size=300,
        heads_per_ngram=2,
        ngram_vocab_size_base=11,
        make_ngram_vocab_size_divisible_by=8,
        split_ngram_parts=12,
        ple_embed_dim=16,
        seed=7,
        eos_token_id=5,
        ple_layer_ids=[1, 2],
    )
    mod, out = case("tiny_table", cfg, 1, seed=3, table=True)
    w = write_tiny_table(mod, cfg, 1, HERE / "tiny_table")
    toks = out["sequences"][5]["tokens"]
    _, emb = ids_of(mod, toks)
    out["table_rows"] = w.shape[0]
    out["embedding"] = {
        "tokens": toks,
        "bf16_bits": emb.view(torch.int16).to(torch.int32).bitwise_and(0xFFFF).tolist(),
    }
    cases.append(out)

    # The real config (Qwen4-35B-A3B text_config): multipliers, head sizes, offsets, padded rows, and ids.
    cfg = text_config(
        vocab_size=248320,
        ngram_vocab_size_base=10_000_000,
        make_ngram_vocab_size_divisible_by=512,
        split_ngram_parts=128,
        ple_embed_dim=2048,
        eos_token_id=248044,
    )
    mod, out = case("real_config", cfg, 0, seed=4, table=False)
    out["table_rows"] = mod.probe.rows
    cases.append(out)

    (HERE / "vectors.json").write_text(
        json.dumps({"cases": cases}, separators=(",", ":")) + "\n"
    )
    print("wrote", HERE / "vectors.json", [c["name"] for c in cases])


if __name__ == "__main__":
    main()
