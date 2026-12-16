"""Sparse attention, decode (kernels/sparse_attn.py), in nki.simulate against ds_sparse_attn's ref:
one head of 512 per rank (TP64), window 128, top-512 compressed latents, ratio 0 and ratio 2 layers."""
import numpy as np
import pytest

nki = pytest.importorskip("nki", reason="needs NKI (the Neuron SDK, or the NKI CPU simulator)")
import ml_dtypes

from engines.deepseek_v4_1_flash import ref_kernels  # noqa: F401  (registers the ds_* refs)
from engines.deepseek_v4_1_flash.config import DSV41_FLASH as C
from engines.deepseek_v4_1_flash.kernels.sparse_attn import ds_sparse_attn_decode
from usmith.kernels.registry import get

BF = ml_dtypes.bfloat16
D, W, K = C.head_dim, C.window, C.index_topk
S, CMAX = 34, 4096  # slots (max decode bucket + 2), compressed positions at 8,192 context / ratio 2


def _case(rng, n, ratio, short=False):
    pos = (rng.integers(0, 120, n) if short else rng.integers(130, 8000, n)).astype(np.int32)
    slots = rng.permutation(S)[:n].astype(np.int32)
    q = (rng.standard_normal((n, 1, D)) * 0.5).astype(BF)
    kv = (rng.standard_normal((n, D)) * 0.5).astype(BF)
    ring = (rng.standard_normal((S, W, D)) * 0.5).astype(BF)
    sink = np.array([0.3], np.float32)
    ins = dict(q=q, kv_new=kv, ring=ring, sink=sink, pos=pos, slots=slots)
    if ratio:
        ckv = (rng.standard_normal((S, CMAX, D)) * 0.5).astype(BF)
        idx = np.full((n, K), -1, np.int32)
        for r in range(n):
            m = min(K, int(pos[r]) // ratio)
            idx[r, :m] = rng.choice(max(m, 1), m, replace=False) if m else []
        ins.update(ckv=ckv, idx=idx)
    return ins


@pytest.mark.parametrize("ratio", [0, 2])
@pytest.mark.parametrize("n", [1, 8, 32])
@pytest.mark.parametrize("short", [False, True])
def test_sparse_attn_decode(ratio, n, short):
    rng = np.random.default_rng(n * 10 + ratio + 100 * short)
    ins = _case(rng, n, ratio, short)
    y = np.asarray(nki.simulate(ds_sparse_attn_decode)(**ins), np.float32)
    f = lambda a: np.asarray(a, np.float32) if a.dtype == BF else a
    reads = [f(ins["q"]), f(ins["kv_new"]), f(ins["ring"])]
    if ratio:
        reads += [f(ins["ckv"]), ins["idx"]]
    reads += [ins["sink"], ins["pos"], ins["slots"], np.array([n], np.int32)]
    ref, = get("ds_sparse_attn").ref({"ratio": ratio, "topk": K, "d": D}, reads, None)
    rel = np.linalg.norm(y - ref) / np.linalg.norm(ref)
    assert rel < 2e-3, rel
