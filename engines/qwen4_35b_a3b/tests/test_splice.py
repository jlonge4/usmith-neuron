"""``kernels/splice.py`` in ``nki.simulate`` vs NumPy: image rows replace the embedding at their positions,
every other row is the embedding row bit for bit (a text-only step equals the plain gather)."""
import numpy as np
import pytest

nki = pytest.importorskip("nki", reason="needs NKI")
import ml_dtypes

from engines.qwen4_35b_a3b.kernels.splice import embed_splice

V, D, R = 512, 2048, 300


def bf(a):
    return np.asarray(a, np.float32).astype(ml_dtypes.bfloat16)


def ref(embed, tokens, cache, slots):
    out = embed[tokens].copy()
    m = slots < cache.shape[0]
    out[m] = cache[slots[m]]
    return out


@pytest.mark.parametrize("k,img", [(256, (40, 196)), (130, (0, 0)), (1, (0, 1))],
                         ids=["chunk_one_image", "text_only_ragged", "one_row_image"])
def test_embed_splice(k, img):
    rng = np.random.default_rng(k)
    embed, cache = bf(rng.standard_normal((V, D))), bf(rng.standard_normal((R, D)))
    tokens = rng.integers(0, V, k).astype(np.int32)
    slots = np.full(k, R, np.int32)
    s, n = img
    slots[s:s + n] = 17 + np.arange(n)
    got = np.asarray(nki.simulate(embed_splice)(embed, tokens, cache, slots))
    want = ref(embed, tokens, cache, slots)
    assert got.dtype == want.dtype and np.array_equal(got.view(np.uint16), want.view(np.uint16))


def test_prep_v_splices_before_hc_expand():
    """The vision prefill's ``prep_v``: spliced embedding repeated to the 4 residual streams, rotary rows passed
    through (one rank; the step's collectives start after it)."""
    import nki.language as nl

    from engines.qwen4_35b_a3b.kernels.step import prep_v

    @nki.jit
    def k(tokens, rope_cos, rope_sin, embed, enc_cache, image_slots):
        h, _, _ = prep_v(tokens, rope_cos, rope_sin, embed, 128, "pc", enc_cache, image_slots)
        out = nl.ndarray(h.shape, dtype=h.dtype, buffer=nl.shared_hbm)
        import nki.isa as nisa
        for t in nl.affine_range(4):
            tile = nl.ndarray((128, 2048), dtype=h.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=tile, src=h[0:128, nl.ds(t * 2048, 2048)])
            nisa.dma_copy(dst=out[0:128, nl.ds(t * 2048, 2048)], src=tile)
        return out

    rng = np.random.default_rng(9)
    embed, cache = bf(rng.standard_normal((V, D))), bf(rng.standard_normal((R, D)))
    tokens = rng.integers(0, V, 128).astype(np.int32)
    slots = np.full(128, R, np.int32)
    slots[3:99] = 100 + np.arange(96)
    cs = rng.standard_normal((128, 32)).astype(np.float32)
    got = np.asarray(nki.simulate(k)(tokens, cs, cs, embed, cache, slots))
    want = np.tile(ref(embed, tokens, cache, slots), (1, 4))
    assert np.array_equal(got.view(np.uint16), want.view(np.uint16))
