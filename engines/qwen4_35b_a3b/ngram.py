"""Host-side PLE n-gram hashing and table gather for Qwen4-35B-A3B (reference for the Rust port).

The PLE n-gram table (16 hashed heads x ~1e7 rows x 128, about 41 GB in bf16) does not fit in HBM, so
the host computes each token's 16 hashed row ids, gathers the rows and passes them to the step as the
input ``ple_rows`` [rows, 16 * 128] (2-gram heads 0-7, then 3-gram heads 8-15; HF's concat order).

This is an exact NumPy port of transformers' ``Qwen4MoeTextNGramEmbedding`` (models/qwen4_moe):

* per head h of n-gram order n: ``id = (x_0 * m_0 ^ x_1 * m_1 ^ ... ^ x_{n-1} * m_{n-1}) mod p_h + off_h``
  where ``x_j`` is the token ``j`` places back, ``m_j`` the layer multipliers (splitmix64 of the seed),
  ``p_h`` the h-th prime after ``ngram_vocab_size_base - 1`` and ``off_h`` the running sum of the sizes;
* a token ``j`` places back is replaced by EOS when it lies before the start of the sequence or before
  the token after the latest EOS (a new segment starts after every EOS);
* per-sequence state: the last ``ngram_size - 1`` (= 2) token ids, EOS-filled before the first token.

The shifts are at most 2, so the 2-token history decides every id: a chunk or a decode token hashed
with the history gives the same ids as hashing the whole sequence at once.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

_MASK64 = (1 << 64) - 1
_GAMMA = 0x9E3779B97F4A7C15
_M1 = 0xBF58476D1CE4E5B9
_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(v: int) -> int:
    v = (v + _GAMMA) & _MASK64
    v = ((v ^ (v >> 30)) * _M1) & _MASK64
    v = ((v ^ (v >> 27)) * _M2) & _MASK64
    return (v ^ (v >> 31)) & _MASK64


def layer_multipliers(vocab: int, ngram_size: int, ple_layer_index: int, seed: int) -> list[int]:
    half = max(1, (((1 << 63) - 1) // max(vocab, 1)) // 2)
    base = seed + _PRIME_1 * ple_layer_index
    return [2 * (_splitmix64((base + _GAMMA * (i + 1)) & _MASK64) % half) + 1 for i in range(ngram_size)]


def _is_prime(v: int) -> bool:
    if v < 2:
        return False
    if v % 2 == 0:
        return v == 2
    return all(v % d for d in range(3, math.isqrt(v) + 1, 2))


def _nth_prime_after(start: int, count: int) -> int:
    p = start
    for _ in range(count):
        p += 1
        while not _is_prime(p):
            p += 1
    return p


@dataclass
class NGramHasher:
    """Hashed n-gram row ids for one PLE layer (``ple_layer_index`` = its position in ple_layer_ids)."""

    vocab: int
    eos: int
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ngram_vocab_size_base: int = 20_000_000
    seed: int = 1234
    ple_layer_index: int = 0
    sizes: list[int] = field(init=False)
    offsets: list[int] = field(init=False)
    mult: list[int] = field(init=False)

    def __post_init__(self):
        heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.sizes, self.offsets, total = [], [], 0
        for h in range(heads):
            g = self.ple_layer_index * heads + h
            size = _nth_prime_after(self.ngram_vocab_size_base - 1, g + 1)
            self.sizes.append(size)
            self.offsets.append(total)
            total += size
        self.mult = layer_multipliers(self.vocab, self.ngram_size, self.ple_layer_index, self.seed)

    @classmethod
    def from_hf(cls, cfg, ple_layer_index: int = 0) -> NGramHasher:
        eos = cfg.eos_token_id[0] if isinstance(cfg.eos_token_id, list) else cfg.eos_token_id
        return cls(vocab=cfg.vocab_size, eos=eos, ngram_size=cfg.ngram_size, heads_per_ngram=cfg.heads_per_ngram,
                   ngram_vocab_size_base=cfg.ngram_vocab_size_base, seed=cfg.seed, ple_layer_index=ple_layer_index)

    @property
    def context(self) -> int:
        return self.ngram_size - 1

    def initial_history(self) -> np.ndarray:
        return np.full(self.context, self.eos, np.int64)

    def ids(self, tokens, history=None) -> tuple[np.ndarray, np.ndarray]:
        """tokens [T] of one sequence continuing ``history`` (the previous ``context`` ids, or None at the
        start) -> (row ids [T, heads] int64 into the concatenated table, the new history)."""
        tokens = np.asarray(tokens, np.int64).reshape(-1)
        hist = self.initial_history() if history is None else np.asarray(history, np.int64).reshape(-1)
        seq = np.concatenate([hist, tokens])
        n = seq.shape[0]
        pos = np.arange(n)
        eos_pos = np.where(seq == self.eos, pos, -1)
        prev_eos = np.concatenate([[-1], np.maximum.accumulate(eos_pos)[:-1]])  # latest EOS strictly before
        in_seg = pos - (prev_eos + 1)
        shifted = []
        for s in range(self.ngram_size):
            src = pos - s
            val = seq[np.maximum(src, 0)]
            ok = (in_seg >= s) & (src >= 0) if s else np.ones(n, bool)
            shifted.append(np.where(ok, val, self.eos))
        blocks = []
        for order in range(2, self.ngram_size + 1):
            mixed = shifted[0] * self.mult[0]
            for j in range(1, order):
                mixed = np.bitwise_xor(mixed, shifted[j] * self.mult[j])
            h0 = (order - 2) * self.heads_per_ngram
            sizes = np.asarray(self.sizes[h0:h0 + self.heads_per_ngram], np.int64)
            offs = np.asarray(self.offsets[h0:h0 + self.heads_per_ngram], np.int64)
            blocks.append(np.remainder(mixed[:, None], sizes[None, :]) + offs[None, :])
        out = np.concatenate(blocks, axis=1)[-tokens.shape[0]:] if tokens.shape[0] else np.zeros(
            (0, len(self.sizes)), np.int64)
        return out, seq[-self.context:].copy()


def gather_rows(table: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """table [rows, head_dim], ids [T, heads] -> ``ple_rows`` [T, heads * head_dim] (head-major)."""
    return table[ids].reshape(ids.shape[0], -1)
