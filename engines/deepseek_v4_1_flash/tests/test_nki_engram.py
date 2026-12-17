"""Engram gather and gate (kernels/engram.py), in nki.simulate against the ds_engram_* refs, at the TP64
row share of the first engram table (6.0M rows of 256, fp8) and D = 5120, hc = 4."""
import numpy as np
import pytest

nki = pytest.importorskip("nki", reason="needs NKI (the Neuron SDK, or the NKI CPU simulator)")
import ml_dtypes

from engines.deepseek_v4_1_flash import ref_kernels  # noqa: F401  (registers the ds_* refs)
from engines.deepseek_v4_1_flash.config import DSV41_FLASH as C
from engines.deepseek_v4_1_flash.kernels.engram import ds_engram_gate, ds_engram_gather
from usmith.kernels.registry import get

BF, F8 = ml_dtypes.bfloat16, ml_dtypes.float8_e4m3
TP, RANK = 64, 37
ROWS = -(-C.engram_rows[0] // TP)
f = lambda a: np.asarray(a, np.float32)


@pytest.fixture(scope="module")
def table():
    rng = np.random.default_rng(0)
    return rng.standard_normal((ROWS, C.engram_dim), np.float32).astype(F8)


@pytest.mark.parametrize("n", [1, 8, 32])
def test_engram_gather(table, n):
    rng = np.random.default_rng(n)
    r0 = RANK * ROWS
    ids = rng.integers(0, C.engram_rows[0], (n, C.n_hash_cols)).astype(np.int32)
    k = min(ids.size, 40)  # owned rows, including both ends of the share and its neighbours
    own = rng.integers(r0, r0 + ROWS, k)
    own[:4] = [r0, r0 + ROWS - 1, r0 - 1, r0 + ROWS]
    ids.reshape(-1)[:k] = own
    y = f(nki.simulate(ds_engram_gather)(ids, table, np.array([r0], np.int32)))
    ref, = get("ds_engram_gather").ref({"row_first": r0}, [ids, table], None)
    assert np.array_equal(y, ref)


@pytest.mark.parametrize("n", [1, 32, 200])
def test_engram_gate(n):
    rng = np.random.default_rng(n)
    hc, D = C.hc, C.dim
    h = rng.standard_normal((n, hc, D)).astype(BF)
    kv = rng.standard_normal((n, (hc + 1) * D)).astype(BF)
    qk = (1 + 0.1 * rng.standard_normal((hc, D))).astype(np.float32)
    y = f(nki.simulate(ds_engram_gate)(h, kv, qk, eps=C.eps))
    ref, = get("ds_engram_gate").ref({"eps": C.eps}, [f(h), f(kv), qk], None)
    rel = np.linalg.norm(y - ref) / np.linalg.norm(ref)
    assert rel < 4e-3, rel  # bf16 output
