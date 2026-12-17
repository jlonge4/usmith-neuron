"""Host n-gram hash tables of the engram layers, for the Rust server (``rust/usmith-serve/src/engram.rs``).

The golden ``NgramHashState`` (``golden/engram.py``, from inference/model.py) maps a token to its
compressed id, then hashes each position with the 1-3 tokens before it. Everything it needs except the
token stream is a fixed table: the compressed token map (built from the tokenizer), the pad id, one
odd multiplier per (engram layer, lookback), and one prime bucket modulus plus row offset per (engram
layer, hash column). ``tables`` writes those once, so the server does not rebuild the tokenizer
normalization or numpy's PCG64 stream. ``hash_ids`` is the same hash in NumPy (the Rust code's spec).

    python -m engines.deepseek_v4_1_flash.engram_tables --ckpt CKPT --out EXP/engram_hash.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def from_state(h) -> dict:
    """The tables of a golden ``NgramHashState``."""
    lay = h.layout
    n_layers = len(lay.layer_ids)
    return {"layer_ids": list(lay.layer_ids), "max_ngram": int(lay.max_ngram_size), "n_heads": int(lay.n_heads),
            "pad_id": int(h.pad_id), "token_map": [int(x) for x in h.token_map.tolist()],
            "multipliers": [[int(x) for x in row] for row in h.multipliers.tolist()],
            "primes": [[int(p) for g in h.primes[i].tolist() for p in g] for i in range(n_layers)],
            "offsets": [[int(x) for x in row] for row in h.offsets.tolist()]}


def golden_state(ckpt_dir, tokenizer=None, max_seq_len=64):
    """The golden hasher built from the checkpoint's inference/config.json and tokenizer."""
    from transformers import AutoTokenizer

    from engines.deepseek_v4_1_flash.golden import engram as E
    from engines.deepseek_v4_1_flash.golden import model as G
    cfgj = json.loads((Path(ckpt_dir) / "inference" / "config.json").read_text())
    known = set(G.ModelArgs.__dataclass_fields__)
    args = G.ModelArgs(**{k: v for k, v in cfgj.items() if k in known}, max_batch_size=1, max_seq_len=max_seq_len)
    tok = tokenizer if tokenizer is not None else AutoTokenizer.from_pretrained(str(ckpt_dir))
    return E.NgramHashState(args, E.EngramLayout.from_args(args), tok)  # ty: ignore[invalid-argument-type]


def tables(ckpt_dir) -> dict:
    return from_state(golden_state(ckpt_dir))


def hash_ids(t: dict, tokens) -> np.ndarray:
    """[T, n_layers, (max_ngram - 1) * n_heads] int64: the hash ids of one sequence from position 0."""
    tm = np.asarray(t["token_map"], np.int64)
    c = tm[np.asarray(tokens, np.int64)]
    n, N, H = len(c), t["max_ngram"], t["n_heads"]
    mult = np.asarray(t["multipliers"], np.int64)  # [L, N]
    primes = np.asarray(t["primes"], np.int64)  # [L, (N-1) * H]
    offs = np.asarray(t["offsets"], np.int64)
    out = np.zeros((n, len(mult), (N - 1) * H), np.int64)
    for p in range(n):
        toks = [c[p - s] if p >= s else t["pad_id"] for s in range(N)]
        for li in range(len(mult)):
            rolling = toks[0] * mult[li, 0]
            for i in range(1, N):
                rolling ^= toks[i] * mult[li, i]
                cols = slice((i - 1) * H, i * H)
                out[p, li, cols] = rolling % primes[li, cols] + offs[li, cols]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", required=True, help="checkpoint dir with inference/config.json and the tokenizer")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    t = tables(a.ckpt)
    Path(a.out).write_text(json.dumps(t))
    print(json.dumps({"out": a.out, "vocab": len(t["token_map"]), "compressed": max(t["token_map"]) + 1,
                      "layers": t["layer_ids"], "cols": len(t["primes"][0])}))


if __name__ == "__main__":
    main()
