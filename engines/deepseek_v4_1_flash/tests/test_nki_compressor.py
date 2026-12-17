"""Window ring write and compressor, decode rows (kernels/compressor.py), in nki.simulate against the
ds_ring_write / ds_compress refs: ratio 1 (layer 20 owns index keys, 21 does not) and ratio 2 (layers
2 and 3), complete and incomplete groups, padded rows."""
import numpy as np
import pytest

nki = pytest.importorskip("nki", reason="needs NKI (the Neuron SDK, or the NKI CPU simulator)")
import ml_dtypes

from engines.deepseek_v4_1_flash import ref_kernels  # noqa: F401  (registers the ds_* refs)
from engines.deepseek_v4_1_flash import ref_math as M
from engines.deepseek_v4_1_flash.config import DSV41_FLASH as C
from engines.deepseek_v4_1_flash.kernels.compressor import (
    ds_compress_chunk,
    ds_compress_decode,
    ds_ring_write_decode,
)
from engines.deepseek_v4_1_flash.model import _rope_attrs
from usmith.kernels.registry import get

BF = ml_dtypes.bfloat16
D, HD, DI, W = C.dim, C.head_dim, C.index_dim, C.window
S, CTX = 34, 8192
f = lambda a: np.asarray(a, np.float32)


def _rows(rng, n, nvalid, ratio):
    pos = rng.integers(0, CTX - 2, n).astype(np.int32)
    if ratio > 1:
        pos[0] |= 1  # completes its group
        if n > 1:
            pos[1] &= ~1  # opens a group
    slots = rng.permutation(S)[:n].astype(np.int32)
    return pos, slots, np.array([nvalid], np.int32)


@pytest.mark.parametrize("n,nvalid", [(1, 1), (8, 6), (32, 32)])
def test_ring_write(n, nvalid):
    rng = np.random.default_rng(n)
    pos, slots, nv = _rows(rng, n, nvalid, 1)
    kv = rng.standard_normal((n, HD)).astype(BF)
    ring = rng.standard_normal((S, W, HD)).astype(BF)
    exp = f(ring).copy()
    get("ds_ring_write").ref({}, [f(kv), pos, slots, nv, exp], [exp])
    y = f(nki.simulate(ds_ring_write_decode)(kv, pos, slots, nv, ring.copy()))
    assert np.array_equal(y, exp)


@pytest.mark.parametrize("layer", [2, 3, 20, 21])
@pytest.mark.parametrize("n,nvalid", [(1, 1), (8, 6), (32, 32)])
def test_compress_decode(layer, n, nvalid):
    ratio, owns = C.ratio(layer), C.is_index_source(layer)
    rng = np.random.default_rng(layer * 100 + n)
    pos, slots, nv = _rows(rng, n, nvalid, ratio)
    lc = CTX // ratio
    wdt = np.float32 if ratio > 1 else BF
    x = rng.standard_normal((n, D)).astype(BF)
    wkv = (rng.standard_normal((D, HD)) * 0.02).astype(wdt)
    wg = (rng.standard_normal((D, HD)) * 0.02).astype(np.float32)
    cn = (1 + 0.1 * rng.standard_normal(HD)).astype(np.float32)
    wk = (rng.standard_normal((HD, DI)) * 0.05).astype(BF)
    kn = (1 + 0.1 * rng.standard_normal(DI)).astype(np.float32)
    ckv = rng.standard_normal((S, lc, HD)).astype(BF)
    idxk = rng.standard_normal((S, lc, DI)).astype(BF)
    st_kv = rng.standard_normal((S, ratio, HD)).astype(np.float32)
    st_sc = rng.standard_normal((S, ratio, HD)).astype(np.float32)
    c, s = M.rope_cos_sin(M.layer_rope(C, layer), pos + 1 - ratio)
    kw = {"ratio": ratio}
    if ratio > 1:
        kw.update(wgate=wg, c_kv=st_kv.copy(), c_score=st_sc.copy())
    if owns:
        kw.update(wk=wk, knorm=kn, idxk=idxk.copy())
    outs = nki.simulate(ds_compress_decode)(x, wkv, cn, pos, slots, nv, c, s, ckv.copy(), **kw)
    outs = [f(o) for o in outs]
    # reference: Compressor.forward + index-key append, on fp32 copies of the caches
    exp = [f(ckv).copy()] + ([f(idxk).copy()] if owns else []) + ([st_kv.copy(), st_sc.copy()] if ratio > 1 else [])
    reads = [f(x), f(wkv)] + ([wg] if ratio > 1 else []) + [cn] + ([f(wk), kn] if owns else []) + [pos, slots, nv]
    a = {"ratio": ratio, "owns_k": owns, "eps": C.eps, "rd": C.rope_dim, **_rope_attrs(C, layer)}
    exp = get("ds_compress").ref(a, reads, exp)
    # rows of an open group write their (unused) next entry p // r; the reference leaves it alone
    written, scratch = [], []
    for r in range(nvalid):
        j = int(pos[r]) // ratio
        (written if (pos[r] + 1) % ratio == 0 else scratch).append((int(slots[r]), j))
    for k in range(1 + owns):
        y, e = outs[k], exp[k]
        for sj in scratch:
            y[sj] = e[sj]
        keep = np.ones(y.shape[:2], bool)
        for sj in written:
            keep[sj] = False
        assert np.array_equal(y[keep], e[keep])  # untouched entries (incl. padded rows) unchanged
        if written:
            yw = np.stack([y[sj] for sj in written])
            ew = np.stack([e[sj] for sj in written])
            rel = np.linalg.norm(yw - ew) / np.linalg.norm(ew)
            assert rel < 3e-2, (k, rel)  # fp4 qdq: rare grid flips under a different summation order
    if ratio > 1:
        for y, e in zip(outs[1 + owns:], exp[1 + owns:]):
            rel = np.linalg.norm(y - e) / np.linalg.norm(e)
            assert rel < 1e-5, rel


@pytest.mark.parametrize("n,nvalid", [(256, 256), (1024, 1000), (512, 70)])
def test_ring_write_chunk(n, nvalid):
    """A prefill chunk: one slot, consecutive positions, back-padded; the ring keeps the last W rows."""
    rng = np.random.default_rng(n + nvalid)
    S, W, d = 6, C.window, C.head_dim
    ring = rng.standard_normal((S, W, d)).astype(np.float32)
    p0 = int(rng.integers(0, 4000))
    pos = (p0 + np.arange(n)).astype(np.int32)
    slots = np.full(n, 3, np.int32)
    nv = np.array([nvalid], np.int32)
    kv = rng.standard_normal((n, d)).astype(np.float32)
    exp = f(ring.copy())
    get("ds_ring_write").ref({"chunk": True}, [f(kv), pos, slots, nv, exp], [exp])
    y = f(nki.simulate(ds_ring_write_decode)(kv, pos, slots, nv, ring.copy(), chunk=True))
    np.testing.assert_array_equal(y, exp)


@pytest.mark.parametrize("layer", [2, 3, 20, 21])
@pytest.mark.parametrize("n,nvalid,p0", [(256, 250, 1001), (384, 300, 4000), (128, 3, 6)])
def test_compress_chunk(layer, n, nvalid, p0):
    """A prefill chunk: one slot, positions p0 .. p0 + n - 1, back-padded. Every latent and the final pool
    state must equal the token-by-token reference; nothing else changes."""
    ratio, owns = C.ratio(layer), C.is_index_source(layer)
    rng = np.random.default_rng(layer * 1000 + n)
    pos = (p0 + np.arange(n)).astype(np.int32)
    slots = np.full(n, 7, np.int32)
    nv = np.array([nvalid], np.int32)
    lc = CTX // ratio
    wdt = np.float32 if ratio > 1 else BF
    x = rng.standard_normal((n, D)).astype(BF)
    wkv = (rng.standard_normal((D, HD)) * 0.02).astype(wdt)
    wg = (rng.standard_normal((D, HD)) * 0.02).astype(np.float32)
    cn = (1 + 0.1 * rng.standard_normal(HD)).astype(np.float32)
    wk = (rng.standard_normal((HD, DI)) * 0.05).astype(BF)
    kn = (1 + 0.1 * rng.standard_normal(DI)).astype(np.float32)
    ckv = rng.standard_normal((S, lc, HD)).astype(BF)
    idxk = rng.standard_normal((S, lc, DI)).astype(BF)
    st_kv = rng.standard_normal((S, ratio, HD)).astype(np.float32)
    st_sc = rng.standard_normal((S, ratio, HD)).astype(np.float32)
    c, s = M.rope_cos_sin(M.layer_rope(C, layer), pos + 1 - ratio)
    kw = {"ratio": ratio}
    if ratio > 1:
        kw.update(wgate=wg, c_kv=st_kv.copy(), c_score=st_sc.copy())
    if owns:
        kw.update(wk=wk, knorm=kn, idxk=idxk.copy())
    outs = [f(o) for o in nki.simulate(ds_compress_chunk)(x, wkv, cn, pos, slots, nv, c, s, ckv.copy(), **kw)]
    exp = [f(ckv).copy()] + ([f(idxk).copy()] if owns else []) + ([st_kv.copy(), st_sc.copy()] if ratio > 1 else [])
    reads = [f(x), f(wkv)] + ([wg] if ratio > 1 else []) + [cn] + ([f(wk), kn] if owns else []) + [pos, slots, nv]
    a = {"ratio": ratio, "owns_k": owns, "eps": C.eps, "rd": C.rope_dim, "chunk": True, **_rope_attrs(C, layer)}
    exp = get("ds_compress").ref(a, reads, exp)
    written = [(7, int(p) // ratio) for p in pos[:nvalid] if (p + 1) % ratio == 0]
    for k in range(1 + owns):
        y, e = outs[k], exp[k]
        keep = np.ones(y.shape[:2], bool)
        for sj in written:
            keep[sj] = False
        assert np.array_equal(y[keep], e[keep])
        if written:
            yw = np.stack([y[sj] for sj in written])
            ew = np.stack([e[sj] for sj in written])
            rel = np.linalg.norm(yw - ew) / np.linalg.norm(ew)
            assert rel < 3e-2, (k, rel)
    if ratio > 1:
        for y, e in zip(outs[1 + owns:], exp[1 + owns:]):
            rel = np.linalg.norm(y - e) / np.linalg.norm(e)
            assert rel < 1e-5, rel
