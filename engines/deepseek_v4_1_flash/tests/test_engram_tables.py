"""The engram hash tables and their NumPy hash (the spec of the Rust server's `engram.rs`) against the golden
`NgramHashState`, and the Rust test vectors are current."""
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest

from engines.deepseek_v4_1_flash import engram_tables as T

ROOT = Path(__file__).resolve().parents[3]
VEC = ROOT / "rust/usmith-serve/tests/engram"


def _gen():
    spec = importlib.util.spec_from_file_location("gen_vectors", VEC / "gen_vectors.py")
    m = importlib.util.module_from_spec(spec)  # ty: ignore[invalid-argument-type]
    spec.loader.exec_module(m)  # ty: ignore[missing-union-attribute]
    return m


def test_hash_ids_match_golden_one_shot_and_streamed():
    g = _gen()
    h, vocab = g.small_state()
    rng = np.random.default_rng(3)
    for n in (1, 3, 4, 17):
        toks = rng.integers(0, vocab, n)
        one = g.golden_ids(h, toks)
        assert (T.hash_ids(T.from_state(h), toks) == one).all()
        assert (g.golden_ids(h, toks, [1] * n) == one).all()


def test_rust_vectors_are_current():
    g = _gen()
    h, _vocab = g.small_state()
    committed = json.loads((VEC / "vectors.json").read_text())
    assert committed["tables"] == T.from_state(h)
    for s in committed["sequences"]:
        assert (g.golden_ids(h, s["tokens"]) == np.asarray(s["ids"])).all()


@pytest.mark.skipif(not os.environ.get("DSV41_CKPT"), reason="needs DSV41_CKPT (tokenizer + inference/config.json)")
def test_real_tables():
    ck = os.environ["DSV41_CKPT"]
    h = T.golden_state(ck, max_seq_len=128)
    t = T.from_state(h)
    assert max(t["token_map"]) + 1 == 99092 and t["max_ngram"] == 4 and t["n_heads"] == 8
    assert len(t["primes"][0]) == 24 and t["layer_ids"] == [1, 14]
    g = _gen()
    toks = np.random.default_rng(5).integers(0, len(t["token_map"]), 100)
    assert (T.hash_ids(t, toks) == g.golden_ids(h, toks)).all()
