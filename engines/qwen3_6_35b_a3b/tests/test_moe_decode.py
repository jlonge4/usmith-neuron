"""Decode MoE (kernels/moe_decode.py) in nki.simulate at real per-rank shapes (256 experts x 64 columns,
H 2048, top-8 + gated shared expert), against the same float golden as the prefill kernel."""
from __future__ import annotations

import numpy as np
import pytest

nki = pytest.importorskip("nki", reason="needs NKI")
pytest.importorskip("nkilib", reason="needs nkilib")

import nki.isa as nisa
import nki.language as nl

from engines.qwen3_6_35b_a3b.kernels.moe_decode import moe_decode, moe_decode_experts
from engines.qwen3_6_35b_a3b.tests.test_moe_prefill import (
    BF,
    H,
    K,
    _golden,
    _idx,
    _rel,
    _weights,
)


@pytest.mark.parametrize("bsz", [1, 8])
def test_moe_decode_experts(bsz):
    E = 256

    @nki.jit
    def k(x, idx, aff, wgu, wd, wsgu, wsd, wsg):
        y = moe_decode_experts(x, idx, aff, wgu, wd, wsgu, wsd, wsg)
        o = nl.ndarray((bsz, H), dtype=nl.bfloat16, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
        nisa.dma_copy(dst=o, src=y)
        return o

    rng = np.random.default_rng(4)
    x = rng.standard_normal((bsz, H)).astype(BF)
    idx = _idx(rng, bsz, E, False)
    aff = rng.random((bsz, K)).astype(np.float32)
    aff /= aff.sum(1, keepdims=True)
    w = _weights(rng, E)
    y = np.asarray(nki.simulate(k)(x, idx, aff, *w)).astype(np.float32).reshape(bsz, H)
    l2, mx = _rel(y, _golden(x, idx, aff, *w))
    assert l2 < 1e-2 and mx < 2e-2, (l2, mx)


@pytest.mark.parametrize("bsz", [1, 8])
def test_moe_decode_with_router(bsz):
    """Router top-k straight into SBUF (no HBM index round trip; B > 1 flattened by selector matmuls)
    and the experts reading their offsets from it. Peaked router so the 8th/9th choice is determined."""
    E = 256

    @nki.jit
    def k(x, rw, rb, wgu, wd, wsgu, wsd, wsg):
        y = moe_decode(x, rw, rb, wgu, wd, wsgu, wsd, wsg, K)
        o = nl.ndarray((bsz, H), dtype=nl.bfloat16, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
        nisa.dma_copy(dst=o, src=y)
        return o

    rng = np.random.default_rng(68)  # min 8th/9th gap 6.8e-3 of the top probability for B = 1 and 8
    x = rng.standard_normal((bsz, H)).astype(BF)
    rw = (rng.standard_normal((H, E)) * 0.05).astype(BF)
    rb = np.zeros((1, E), np.float32)
    w = _weights(rng, E)
    y = np.asarray(nki.simulate(k)(x, rw, rb, *w)).astype(np.float32).reshape(bsz, H)

    logits = x.astype(np.float32) @ rw.astype(np.float32)
    p = np.exp(logits - logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    order = np.argsort(-p, axis=1)
    gap = (np.take_along_axis(p, order[:, 7:8], 1) - np.take_along_axis(p, order[:, 8:9], 1))[:, 0] / p.max(1)
    assert gap.min() > 1e-3, f"router near-tie in the test data ({gap.min():.2e}): pick another seed"
    idx = order[:, :K].astype(np.int32)
    aff = np.take_along_axis(p, idx.astype(np.int64), 1)
    aff = (aff / aff.sum(1, keepdims=True)).astype(np.float32)
    l2, mx = _rel(y, _golden(x, idx, aff, *w))
    assert l2 < 1e-2 and mx < 2e-2, (l2, mx)
