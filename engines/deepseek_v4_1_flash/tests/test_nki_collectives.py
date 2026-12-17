"""Collectives (kernels/collectives.py) in nki.multi_rank_simulate at 64 ranks (LNC2 TP64) on the decode
shapes: expert/attention partial all-reduce [n, 5120] fp32, engram share all-reduce [n, 6144] bf16,
hc-mix partials [n, 24] and index scores [n, 4096] fp32 all-reduce, logit all-gather [n, 2020] -> [n, 129280],
engram wkv all-gather [n, 400] -> [n, 25600], router logits [n, 6] -> [n, 384], and a partition-dim
reduce-scatter of [64 k, 5120] fp32."""
import numpy as np
import pytest

nki = pytest.importorskip("nki", reason="needs NKI (the Neuron SDK, or the NKI CPU simulator)")
if not hasattr(nki, "multi_rank_simulate"):
    pytest.skip("this NKI build has no multi_rank_simulate (run on a Neuron host)", allow_module_level=True)
import ml_dtypes

from engines.deepseek_v4_1_flash.kernels.collectives import (
    ds_all_gather,
    ds_all_gather_sb,
    ds_all_reduce,
    ds_reduce_scatter,
)

BF = ml_dtypes.bfloat16
TP = 64
f = lambda a: np.asarray(a, np.float32)


def _xs(rng, shape, dt):
    return [(rng.standard_normal(shape) * 0.1).astype(dt) for _ in range(TP)]


def _run(k, xs):
    return nki.multi_rank_simulate(k, world_size=TP, per_rank_inputs=[((x,), {"world": TP}) for x in xs])


@pytest.mark.parametrize("n", [1, 8, 32, 256])  # 1: SBUF; > 1: one HBM all-reduce (256: rows past one tile)
@pytest.mark.parametrize("F,dt", [(5120, np.float32), (6144, BF), (24, np.float32), (4096, np.float32)])
def test_all_reduce(n, F, dt):
    xs = _xs(np.random.default_rng(n), (n, F), dt)
    outs = _run(ds_all_reduce, xs)
    exp = np.sum(np.stack([f(x) for x in xs]), 0)
    tol = 1e-5 if dt == np.float32 else 2e-2
    for r in (0, 17, TP - 1):
        y = f(outs[r])
        assert np.linalg.norm(y - exp) / np.linalg.norm(exp) < tol, r


@pytest.mark.parametrize("n", [1, 8, 32])
@pytest.mark.parametrize("F", [2020, 400, 6])
@pytest.mark.parametrize("k", [ds_all_gather, ds_all_gather_sb], ids=["hbm", "sbuf"])
def test_all_gather(n, F, k):
    xs = _xs(np.random.default_rng(n + F), (n, F), BF)
    outs = _run(k, xs)
    exp = np.concatenate([f(x) for x in xs], 1)
    for r in (0, 33, TP - 1):
        assert np.array_equal(f(outs[r]), exp), r


@pytest.mark.parametrize("k", [1, 2])
def test_reduce_scatter(k):
    xs = _xs(np.random.default_rng(k), (TP * k, 5120), np.float32)
    outs = _run(ds_reduce_scatter, xs)
    s = np.sum(np.stack([f(x) for x in xs]), 0)
    for r in (0, 5, TP - 1):
        e = s[r * k:(r + 1) * k]
        assert np.linalg.norm(f(outs[r]) - e) / np.linalg.norm(e) < 1e-5, r
