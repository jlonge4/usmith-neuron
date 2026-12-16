"""Test vectors for `usmith_serve::engram` from the golden DeepSeek-V4.1 `NgramHashState`.

    PYTHONPATH=<repo> python rust/usmith-serve/tests/engram/gen_vectors.py            # tests/engram/vectors.json
    PYTHONPATH=<repo> python rust/usmith-serve/tests/engram/gen_vectors.py --ckpt CKPT --out real.json

The small case uses a random compressed token map (no tokenizer) and a small prime layout. Every sequence's ids
are the golden's one-shot forward; the script also checks that the golden fed in uneven chunks (prefill then
one token at a time, as the server feeds it) gives the same ids. `--ckpt` writes the real tables (the
checkpoint's tokenizer and inference/config.json) with a few sequences, for the test behind
`DSV41_ENGRAM_REAL`.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from engines.deepseek_v4_1_flash import engram_tables as T
from engines.deepseek_v4_1_flash.golden import engram as E

HERE = Path(__file__).resolve().parent


def small_state(max_seq_len=64):
    rng = np.random.default_rng(7)
    vocab, compressed = 500, 37
    token_map = [int(x) for x in rng.integers(0, compressed, vocab)]
    token_map[:compressed] = list(range(compressed))  # every compressed id is used
    args = SimpleNamespace(engram_layer_ids=[1, 3], engram_max_ngram_size=4, engram_n_heads=3,
                           engram_vocab_size=1000, engram_num_embeddings=[30000, 30000], engram_head_dim=8,
                           engram_compressed_vocab_size=compressed, engram_pad_id=2, max_batch_size=1,
                           max_seq_len=max_seq_len)
    real = E.build_compressed_token_map
    E.build_compressed_token_map = lambda tok: (token_map, compressed)
    try:
        return E.NgramHashState(args, E.EngramLayout.from_args(args), None), vocab
    finally:
        E.build_compressed_token_map = real


def golden_ids(h, tokens, chunks=None):
    """[T, L, cols]: one forward, or forwards over `chunks` (lengths) carrying the cache."""
    x = torch.as_tensor(np.asarray(tokens, np.int64)[None])
    if chunks is None:
        return h(x, 0)[0].numpy()
    out, s = [], 0
    for n in chunks:
        out.append(h(x[:, s:s + n], s)[0].numpy())
        s += n
    return np.concatenate(out)


def sequences(h, seqs):
    out = []
    for toks in seqs:
        one = golden_ids(h, toks)
        n = len(toks)
        cut = max(1, n // 2)
        assert (golden_ids(h, toks, [cut] + [1] * (n - cut)) == one).all()
        assert (T.hash_ids(T.from_state(h), toks) == one).all()
        out.append({"tokens": [int(t) for t in toks], "ids": one.astype(np.int64).tolist()})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--out", default=str(HERE / "vectors.json"))
    a = ap.parse_args()
    rng = np.random.default_rng(11)
    if a.ckpt:
        h = T.golden_state(a.ckpt, max_seq_len=512)
        vocab = len(h.token_map)
        text = "The quick brown fox jumps over the lazy dog. THE QUICK brown fox; the quick, BROWN fox!"
        from transformers import AutoTokenizer
        h_tok = AutoTokenizer.from_pretrained(a.ckpt)
        seqs = [h_tok(text)["input_ids"], [int(x) for x in rng.integers(0, vocab, 300)], [5], [5, 9]]
    else:
        h, vocab = small_state()
        seqs = [[int(x) for x in rng.integers(0, vocab, n)] for n in (1, 2, 3, 4, 9, 40)]
        seqs.append([2, 2, 2, 7, 2, 2])  # pad tokens inside the sequence hash as tokens, not as blocks
    case = {"tables": T.from_state(h), "sequences": sequences(h, seqs)}
    Path(a.out).write_text(json.dumps(case, separators=(",", ":")) + "\n")
    print(a.out, len(case["sequences"]), "sequences")


if __name__ == "__main__":
    main()
