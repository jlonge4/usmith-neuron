"""Step-op kernels (kernels/step_ops.py) and the program-layout paths of hc_mix / engram gather, in
nki.simulate against the refs."""
import numpy as np
import pytest

nki = pytest.importorskip("nki", reason="needs NKI (the Neuron SDK, or the NKI CPU simulator)")
import ml_dtypes

from engines.deepseek_v4_1_flash import ref_kernels  # noqa: F401  (registers the ds_* refs)
from engines.deepseek_v4_1_flash import ref_math as M
from engines.deepseek_v4_1_flash.config import DSV41_FLASH as C
from engines.deepseek_v4_1_flash.kernels import step_ops as S
from engines.deepseek_v4_1_flash.kernels.engram import ds_engram_gather
from engines.deepseek_v4_1_flash.kernels.hc_mix import ds_hc_mix
from usmith.kernels.registry import get

BF = ml_dtypes.bfloat16
f = lambda a: np.asarray(a, np.float32)


@pytest.mark.parametrize("layer", [0, 2])
@pytest.mark.parametrize("shift", [0, -1])
def test_rope_cs(layer, shift):
    rng = np.random.default_rng(layer)
    pos = np.concatenate([[0, 1, 2, 8191, 65535], rng.integers(0, 8192, 27)]).astype(np.int32)
    fr = M.layer_rope(C, layer)
    c, s = nki.simulate(S.ds_rope_cs)(pos, freqs=tuple(float(x) for x in fr), shift=shift)
    ec, es = M.rope_cos_sin(fr, pos + shift)
    assert np.abs(f(c) - ec).max() < 2e-6 and np.abs(f(s) - es).max() < 2e-6


@pytest.mark.parametrize("dt", [np.float32, BF])
@pytest.mark.parametrize("n", [1, 8, 32, 160])
def test_hc_mix_program_layout(dt, n):
    rng = np.random.default_rng(n)
    hc, D = C.hc, C.dim
    x = rng.standard_normal((n, hc, D)).astype(BF)
    fn = (rng.standard_normal((24, hc * D)) * 0.01).astype(dt)
    sc = np.array([0.5, 0.7, 0.9], np.float32)
    base = (rng.standard_normal(24) * 0.1).astype(np.float32)
    outs = nki.simulate(ds_hc_mix)(x, fn, sc, base, iters=20, hc_eps=1e-6, norm_eps=C.eps, mix_major=True)
    refs = get("ds_hc_mix").ref({"iters": 20, "hc_eps": 1e-6, "eps": C.eps}, [f(x), f(fn), sc, base], None)
    for y, e in zip(outs, refs):
        assert np.linalg.norm(f(y) - e) / np.linalg.norm(e) < 1e-4


def test_engram_gather_int_row0():
    rng = np.random.default_rng(3)
    R, r0 = 1 << 20, 300_000_001
    table = rng.standard_normal((R, C.engram_dim)).astype(ml_dtypes.float8_e4m3)
    ids = rng.integers(r0 - 1000, r0 + R + 1000, (8, C.n_hash_cols)).astype(np.int32)
    ids[0, :4] = [r0, r0 + R - 1, r0 - 1, r0 + R]
    y = f(nki.simulate(ds_engram_gather)(ids, table, r0))
    ref, = get("ds_engram_gather").ref({"row_first": r0}, [ids, table], None)
    assert np.array_equal(y, ref)


@pytest.mark.parametrize("n", [1, 32])
def test_embed_hc(n):
    rng = np.random.default_rng(n)
    tab = rng.standard_normal((C.vocab, C.dim)).astype(BF)
    tok = rng.integers(0, C.vocab, n).astype(np.int32)
    tok[0] = C.vocab - 1
    y = f(nki.simulate(S.ds_embed_hc)(tok, tab, hc=C.hc))
    ref, = get("ds_embed_hc").ref({"hc": C.hc}, [tok, tab], None)
    assert np.array_equal(y, ref)


@pytest.mark.parametrize("n", [1, 32, 200])
def test_swiglu(n):
    rng = np.random.default_rng(n)
    gu = (rng.standard_normal((n, 72)) * 6).astype(BF)
    y = f(nki.simulate(S.ds_swiglu)(gu, limit=10.0))
    ref, = get("ds_swiglu").ref({"limit": 10.0}, [f(gu)], None)
    assert np.linalg.norm(y - ref) / np.linalg.norm(ref) < 4e-3


@nki.jit
def _argmax_k(x):
    out = S.nl.ndarray((x.shape[0],), dtype=S.nl.int32, buffer=S.nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    S._argmax_into(x, out, "t")
    return out


@nki.jit
def _add_k(a, b):
    out = S.nl.ndarray(a.shape, dtype=S.nl.bfloat16, buffer=S.nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    S._add_into(a, b, out, "t")
    return out


@pytest.mark.parametrize("n", [1, 32])
def test_argmax_add(n):
    rng = np.random.default_rng(n)
    lg = rng.standard_normal((n, C.vocab)).astype(BF)
    lg[0, 129279] = 50.0
    if n > 1:
        lg[1, 7] = lg[1, 9000] = 60.0  # tie: the first index wins
    y = np.asarray(nki.simulate(_argmax_k)(lg))
    assert np.array_equal(y, np.argmax(f(lg), -1))
    a, b = rng.standard_normal((n, 5120)).astype(BF), rng.standard_normal((n, 5120)).astype(BF)
    z = f(nki.simulate(_add_k)(a, b))
    assert np.abs(z - (f(a) + f(b)).astype(BF).astype(np.float32)).max() == 0


@nki.jit
def _argmax_local_k(x):
    out = S.nl.ndarray((x.shape[0], 2), dtype=S.nl.float32, buffer=S.nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    S._argmax_local_into(x, out, "t")
    return out


def _argmax_pairs_k(F):
    @nki.jit
    def k(pairs):
        out = S.nl.ndarray((pairs.shape[0],), dtype=S.nl.int32, buffer=S.nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
        S._argmax_pairs_into(pairs, out, "t", F)
        return out
    return k


@pytest.mark.parametrize("n", [1, 8, 32])
def test_argmax_sharded(n):
    """T013: per-rank argmax on the TP64 vocabulary shard + the pair pick == np.argmax of the full logits."""
    W = 64
    F = C.vocab // W
    rng = np.random.default_rng(100 + n)
    lg = rng.standard_normal((n, C.vocab)).astype(BF)
    lg[0, C.vocab - 1] = 50.0  # the last token of the last rank
    if n > 1:
        lg[1, 7] = lg[1, 9000] = 60.0  # tie across ranks: the first index wins
    if n > 2:
        lg[2, 3 * F + 5] = lg[2, 3 * F + 11] = 70.0  # tie inside one rank
        lg[2, 40 * F] = 70.0
    if n > 3:
        lg[3, :] = 0  # all equal: token 0
    loc = get("ds_argmax_local")
    prs = []
    for r in range(W):
        sh = np.ascontiguousarray(lg[:, r * F:(r + 1) * F])
        y = f(nki.simulate(_argmax_local_k)(sh))
        assert np.array_equal(y, loc.ref({}, [sh], None)[0]), r
        prs.append(y)
    pairs = np.concatenate(prs, -1)  # the all_gather (last dim, rank-major)
    tok = np.asarray(nki.simulate(_argmax_pairs_k(F))(pairs))
    want = np.argmax(f(lg), -1)
    assert np.array_equal(tok, want)
    assert np.array_equal(get("ds_argmax_pairs").ref({"F": F}, [pairs], None)[0], want)


@pytest.mark.parametrize("n", [1, 8, 200])
@pytest.mark.parametrize("dt", ["bf16", "fp32"])
def test_op_copy_into_program_tensor(n, dt):
    """op_* write their kernel's output into the program's tensor: a direct HBM DMA when the dtypes match,
    an SBUF cast otherwise (op_rmsnorm returns x's dtype, bf16)."""
    import nki.language as nl
    odt = nl.bfloat16 if dt == "bf16" else nl.float32

    @nki.jit
    def k(x, w):
        out = nl.ndarray(x.shape, dtype=odt, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
        S.op_rmsnorm(x, w, out, "rn", eps=C.eps)
        return out

    rng = np.random.default_rng(n)
    x = (rng.standard_normal((n, C.dim)) * 2).astype(BF)
    w = (1 + 0.1 * rng.standard_normal(C.dim)).astype(np.float32)
    y = f(nki.simulate(k)(x, w))
    ref = M.rms(f(x), w, C.eps)
    np.testing.assert_allclose(y, ref, rtol=1e-2, atol=1e-2)
