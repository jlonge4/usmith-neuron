"""Decode MoE (kernels/moe_decode.py) in nki.simulate at real per-rank shapes (256 experts x 64 columns,
H 2048, top-8 + gated shared expert), against the same float golden as the prefill kernel."""
from __future__ import annotations

import numpy as np
import pytest

nki = pytest.importorskip("nki", reason="needs NKI")
pytest.importorskip("nkilib", reason="needs nkilib")

import nki.isa as nisa  # noqa: E402
import nki.language as nl  # noqa: E402

from engines.qwen3_6_35b_a3b.kernels.moe_decode import moe_decode_experts  # noqa: E402
from engines.qwen3_6_35b_a3b.tests.test_moe_prefill import BF, H, K, _golden, _idx, _rel, _weights  # noqa: E402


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
