"""Indexer score and top-k select, decode rows (kernels/indexer.py), in nki.simulate against the refs."""
import numpy as np
import pytest

nki = pytest.importorskip("nki", reason="needs NKI (the Neuron SDK, or the NKI CPU simulator)")
import ml_dtypes

from engines.deepseek_v4_1_flash import ref_kernels  # noqa: F401  (registers the ds_* refs)
from engines.deepseek_v4_1_flash import ref_math as M
from engines.deepseek_v4_1_flash.config import DSV41_FLASH as C
from engines.deepseek_v4_1_flash.kernels.indexer import (ds_index_score_chunk, ds_index_score_decode,
                                                        ds_index_select_decode)
from engines.deepseek_v4_1_flash.model import _rope_attrs
from usmith.kernels.registry import get

BF = ml_dtypes.bfloat16
D, QL, DI = C.dim, C.q_lora, C.index_dim
S, LC, LAYER, RATIO = 34, 4096, 2, 2


@pytest.mark.parametrize("n", [1, 8, 32])
def test_index_score(n):
    rng = np.random.default_rng(n)
    x = rng.standard_normal((n, D)).astype(BF)
    qr = rng.standard_normal((n, QL)).astype(BF)
    wq = (rng.standard_normal((QL, DI)) * 0.05).astype(BF)
    wp = (rng.standard_normal((D, 1)) * 0.05).astype(BF)
    idxk = (rng.standard_normal((S, LC, DI))).astype(BF)
    pos = rng.integers(0, 8190, n).astype(np.int32)
    pos[0] = 3
    slots = rng.permutation(S)[:n].astype(np.int32)
    c, s = M.rope_cos_sin(M.layer_rope(C, LAYER), pos)
    y = np.asarray(nki.simulate(ds_index_score_decode)(x, qr, wq, wp, idxk,
                                                       c, s, pos, slots, ratio=RATIO, n_heads=C.index_heads), np.float32)
    f = lambda a: np.asarray(a, np.float32)
    ref, = get("ds_index_score").ref({"ih": 1, "d": DI, "ratio": RATIO, "n_heads": C.index_heads, **_rope_attrs(C, LAYER)},
                                     [f(x), f(qr), f(wq), f(wp), f(idxk), pos, slots], None)
    rel = np.linalg.norm(y - ref) / np.linalg.norm(ref)
    assert rel < 2e-2, rel  # fp4 qdq of q: rare boundary flips under a different summation order


@pytest.mark.parametrize("n", [1, 8, 32])
@pytest.mark.parametrize("mode", ["plain", "source", "uses"])
def test_index_select(n, mode):
    rng = np.random.default_rng(100 + n)
    pos = rng.integers(0, 8190, n).astype(np.int32)
    pos[0] = 200  # fewer than top-k valid
    score = rng.standard_normal((n, LC)).astype(np.float32)
    cand = (rng.random((n, LC)) < 0.7).astype(np.int32) if mode == "uses" else None
    a = {"ratio": RATIO, "topk": C.index_topk}
    kw = {"ratio": RATIO, "topk": C.index_topk}
    reads = [score, pos]
    if mode == "source":
        a.update(cand_source=True, cand_blocks=C.candidate_blocks, cand_bs=C.candidate_block_size)
        kw["cand_source"] = True
    if mode == "uses":
        a["uses_cand"] = True
        reads.append(cand)
    res = nki.simulate(ds_index_select_decode)(score, pos, cand, **kw)
    refs = get("ds_index_select").ref(a, reads, None)
    idx = np.asarray(res[0] if mode == "source" else res)
    for r in range(n):
        assert set(idx[r].tolist()) == set(refs[0][r].tolist())
    if mode == "source":
        np.testing.assert_array_equal(np.asarray(res[1]), refs[1])


@pytest.mark.parametrize("n,mode", [(200, "plain"), (130, "chunk"), (16, "chunk-uses")])
def test_index_select_rows_and_chunk_mask(n, mode):
    """Rows past 128 go in row tiles; a prefill chunk returns the selection mask [n, Lc]."""
    rng = np.random.default_rng(7 + n)
    pos = rng.integers(0, 8190, n).astype(np.int32)
    pos[0] = 200
    score = rng.standard_normal((n, LC)).astype(np.float32)
    cand = (rng.random((n, LC)) < 0.7).astype(np.int32) if "uses" in mode else None
    a = {"ratio": RATIO, "topk": C.index_topk}
    reads = [score, pos] + ([cand] if cand is not None else [])
    if "uses" in mode:
        a["uses_cand"] = True
    chunk = mode.startswith("chunk")
    if chunk:
        a["chunk"] = True
    res = np.asarray(nki.simulate(ds_index_select_decode)(score, pos, cand, ratio=RATIO, topk=C.index_topk,
                                                          mask_out=chunk))
    ref = get("ds_index_select").ref(a, reads, None)[0]
    if chunk:
        np.testing.assert_array_equal(res, ref)
    else:
        for r in range(n):
            assert set(res[r].tolist()) == set(ref[r].tolist())


@pytest.mark.parametrize("n,p0", [(256, 0), (1024, 3000), (200, 7000)])
def test_index_score_chunk(n, p0):
    """A prefill chunk: one slot, consecutive positions p0 .. p0 + n - 1."""
    rng = np.random.default_rng(n + p0)
    x = rng.standard_normal((n, D)).astype(BF)
    qr = rng.standard_normal((n, QL)).astype(BF)
    wq = (rng.standard_normal((QL, DI)) * 0.05).astype(BF)
    wp = (rng.standard_normal((D, 1)) * 0.05).astype(BF)
    idxk = (rng.standard_normal((S, LC, DI))).astype(BF)
    pos = (p0 + np.arange(n)).astype(np.int32)
    slots = np.full(n, 5, np.int32)
    c, s = M.rope_cos_sin(M.layer_rope(C, LAYER), pos)
    y = np.asarray(nki.simulate(ds_index_score_chunk)(x, qr, wq, wp, idxk, c, s, pos, slots, ratio=RATIO,
                                                      n_heads=C.index_heads), np.float32)
    f = lambda a: np.asarray(a, np.float32)
    ref, = get("ds_index_score").ref({"ih": 1, "d": DI, "ratio": RATIO, "n_heads": C.index_heads, "chunk": True,
                                      **_rope_attrs(C, LAYER)}, [f(x), f(qr), f(wq), f(wp), f(idxk), pos, slots], None)
    rel = np.linalg.norm(y - ref) / np.linalg.norm(ref)
    assert rel < 2e-2, rel
    assert (y[ref == 0] == 0).all()


@pytest.mark.parametrize("n", [4, 8, 32])
@pytest.mark.parametrize("Lc,ratio", [(4096, 2), (8192, 1)])
@pytest.mark.parametrize("case", ["randn", "ties", "equal", "negative", "few", "none", "uses"])
def test_index_select_partition_topk(n, Lc, ratio, case):
    """Decode rows take the partition-parallel top-k (n <= SEL_ROWS one row at a time, up to SEL_BATCH all
    rows at once): same set as the reference, boundary ties in index order (the reference's stable order)."""
    rng = np.random.default_rng(Lc + len(case) + n)
    base = np.array([Lc * ratio - 1, 5000 * ratio // 2, 3 * Lc * ratio // 4, Lc * ratio - 2], np.int32)
    pos = np.resize(base, n) - np.repeat(np.arange(-(-n // 4)), 4)[:n].astype(np.int32)
    score = rng.standard_normal((n, Lc)).astype(np.float32)
    if case == "ties":
        score = np.round(score * 4) / 4  # many exact ties at the 512th value
    elif case == "equal":
        score[:] = 0.0
    elif case == "negative":
        score = -np.abs(score) * 1e-3
    elif case == "few":
        pos[:] = np.resize(np.array([0, 1, 700, 1023]), n) * ratio + ratio - 1  # 1, 2, 701, 1024 valid
    elif case == "none":
        pos[:] = 0 if ratio == 2 else -1  # no valid position
    cand = (rng.random((n, Lc)) < 0.7).astype(np.int32) if case == "uses" else None
    a = {"ratio": ratio, "topk": C.index_topk}
    reads = [score, pos] + ([cand] if cand is not None else [])
    if cand is not None:
        a["uses_cand"] = True
    res = np.asarray(nki.simulate(ds_index_select_decode)(score, pos, cand, ratio=ratio, topk=C.index_topk))
    ref = get("ds_index_select").ref(a, reads, None)[0]
    for r in range(n):
        assert sorted(res[r].tolist()) == sorted(ref[r].tolist()), (r, case)
