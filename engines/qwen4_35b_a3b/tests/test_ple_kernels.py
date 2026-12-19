"""PLE kernels (kernels/ple.py) in ``nki.simulate`` at real TP8 per-rank shapes vs the CPU golden.

Golden: the ``ple_pre`` / ``ple_post`` / ``ple_post_dec`` references (``engines.qwen4_35b_a3b.ref_kernels``), which
engines/qwen4_35b_a3b/tests/test_programs.py matches against transformers. Rank 3 of 8 (dr = 256, conv
channels 1024, E = 2048 n-gram features). The conv state is validated by a 256-step decode rollout
(each side fed its own state), by a padded chunk (pad rows leave the state alone), by a chunk shorter
than the 9-row state, and by a chunk followed by decode steps (chunk state feeds decode).
"""
import numpy as np
import pytest

nki = pytest.importorskip("nki", reason="needs NKI (the Neuron SDK, or the NKI CPU simulator)")

import ml_dtypes
import nki.language as nl

from engines.qwen4_35b_a3b import ref_kernels as ref
from engines.qwen4_35b_a3b.kernels.hc import TP, D, S
from engines.qwen4_35b_a3b.kernels.ple import (
    L,
    ple_post_chunk,
    ple_post_dec_rows,
    ple_pre_rows,
)
from usmith.kernels.rollout import assert_no_drift, rollout

RANK, DR, E = 3, D // TP, 2048
C = S * DR
BF = ml_dtypes.bfloat16
A = {"streams": S, "d_off": RANK * DR, "dr": DR, "hidden": D, "dilation": 3, "eps": 1e-6}


def bf(x):
    return np.asarray(x, np.float32).astype(BF)


def f32(x):
    return np.asarray(x).astype(np.float32)


def rel(got, want):
    return float(np.abs(f32(got) - want).max() / max(np.abs(want).max(), 1e-12))


@nki.jit
def k_pre(hyper, rows, wk, wv, nk1p, nq1p, d_off):
    n = hyper.shape[0]
    part = nl.ndarray((n, 2 * S + 1), dtype=nl.float32, buffer=nl.shared_hbm)
    v = nl.ndarray((n, DR), dtype=nl.float32, buffer=nl.shared_hbm)
    ple_pre_rows(hyper, rows, wk, wv, nk1p, nq1p, d_off, part, v, n, DR, "t")
    return part, v


@nki.jit
def k_dec(part, v, nc1p, conv_w, state):
    B = v.shape[0]
    out = nl.ndarray((B, C), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    new = nl.ndarray((B, C, L), dtype=nl.float32, buffer=nl.shared_hbm)
    ple_post_dec_rows(part, v, nc1p, conv_w, state, out, new, B, DR, "t")
    return out, new


@nki.jit
def k_chunk(part, v, nc1p, conv_w, state, chunk_len):
    T = v.shape[0]
    out = nl.ndarray((T, C), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    new = nl.ndarray((C, L), dtype=nl.float32, buffer=nl.shared_hbm)
    ple_post_chunk(part, v, nc1p, conv_w, state, chunk_len, out, new, T, DR, "t")
    return out, new


class W:
    def __init__(self, rng):
        self.wk = bf(rng.normal(size=(E, C)) / np.sqrt(E))
        self.wv = bf(rng.normal(size=(E, DR)) / np.sqrt(E))
        self.nk, self.nq, self.nc = (bf(rng.uniform(-0.5, 0.5, C)) for _ in range(3))
        self.conv = bf(rng.normal(size=(C, 4)) * 0.5)


def inputs(rng, n):
    return bf(rng.normal(size=(n, S * D)) * 2), bf(rng.normal(size=(n, E)))


def gate_inputs(rng, n):
    """All-reduced partial sums and v at the scale of 8 ranks' sums (k^2 and v^2 sums over D)."""
    k2 = rng.uniform(0.5, 2.0, (n, S)) * D
    kq = rng.normal(size=(n, S)) * np.sqrt(k2 * D) * 0.5  # |gate| spread over (0, ~1)
    v = rng.normal(size=(n, DR)).astype(np.float32)
    v2 = rng.uniform(0.5, 2.0, (n, 1)) * D
    return np.concatenate([k2, kq, v2], axis=1).astype(np.float32), v


def run_dec(w, part, v, state):
    return nki.simulate(k_dec)(part, v, (1 + f32(w.nc))[None], w.conv, state)


def ref_dec(w, part, v, state):
    st = state.copy()
    out, st = ref._ple_post_dec_ref(A, [part, v, f32(w.nc), f32(w.conv), st], [])
    return out, st


def run_chunk(w, part, v, state, n):
    return nki.simulate(k_chunk)(part, v, (1 + f32(w.nc))[None], w.conv, state, np.array([[n]], np.int32))


def ref_chunk(w, part, v, state, n):
    st = state.copy()
    out, st = ref._ple_post_ref(A, [part[:n], v[:n], f32(w.nc), f32(w.conv), st], [])
    return out, st


@pytest.mark.parametrize("n", [1, 8, 130, 1024])
def test_ple_pre_matches_golden(n):
    rng = np.random.default_rng(n)
    w = W(rng)
    hyper, rows = inputs(rng, n)
    p_ref, v_ref = ref._ple_pre_ref(A, [f32(hyper), f32(rows), f32(w.wk), f32(w.wv), f32(w.nk), f32(w.nq)], [])
    part, v = nki.simulate(k_pre)(hyper, rows, w.wk, w.wv, (1 + f32(w.nk))[None], (1 + f32(w.nq))[None],
                                  np.array([[RANK]], np.int32))
    errs = [rel(part[:, i], p_ref[:, i]) for i in range(2 * S + 1)]
    print(f"ple_pre n={n}: partial sums max {max(errs):.2e}, v {rel(v, v_ref):.2e}")
    assert max(errs) < 2e-2 and rel(v, v_ref) < 1e-2


@pytest.mark.parametrize("B", [1, 8])
def test_ple_decode_rows_match_golden(B):
    rng = np.random.default_rng(20 + B)
    w = W(rng)
    part, v = gate_inputs(rng, B)
    state = rng.normal(size=(B, C, L)).astype(np.float32)
    out, new = run_dec(w, part, v, state)
    o_ref, s_ref = ref_dec(w, part, v, state)
    print(f"ple decode B={B}: out {rel(out, o_ref):.2e}, state {rel(new, s_ref):.2e}")
    assert rel(out, o_ref) < 1e-2 and rel(new, s_ref) < 1e-5


def test_ple_decode_rollout_256_steps():
    rng = np.random.default_rng(31)
    w = W(rng)
    B = 8
    steps = [gate_inputs(rng, B) for _ in range(256)]

    def k_step(state, x):
        out, new = run_dec(w, x[0], x[1], state)
        return f32(out), np.asarray(new, np.float32)

    def r_step(state, x):
        return ref_dec(w, x[0], x[1], state)

    errs = rollout(k_step, r_step, np.zeros((B, C, L), np.float32), steps)
    print("ple decode rollout:", errs.summary())
    assert_no_drift(errs, max_rel=1e-2)


@pytest.mark.parametrize("T,n", [(130, 130), (130, 100), (32, 5), (1024, 1000)])
def test_ple_chunk_matches_golden(T, n):
    """Real rows [0, n) of a T-row bucket; the state must equal the reference over the real rows only."""
    rng = np.random.default_rng(T + n)
    w = W(rng)
    part, v = gate_inputs(rng, T)
    state = rng.normal(size=(C, L)).astype(np.float32)
    out, new = run_chunk(w, part, v, state, n)
    o_ref, s_ref = ref_chunk(w, part, v, state, n)
    print(f"ple chunk T={T} real={n}: out {rel(out[:n], o_ref):.2e}, state {rel(new, s_ref):.2e}")
    assert rel(out[:n], o_ref) < 1e-2 and rel(new, s_ref) < 1e-5


def test_chunk_state_feeds_decode():
    rng = np.random.default_rng(41)
    w = W(rng)
    part, v = gate_inputs(rng, 20)
    z = np.zeros((C, L), np.float32)
    _, k_st = run_chunk(w, part, v, z, 20)
    _, r_st = ref_chunk(w, part, v, z, 20)
    k_st, r_st = np.asarray(k_st)[None], r_st[None]
    for t in range(4):
        p1, v1 = gate_inputs(rng, 1)
        ko, k_st = run_dec(w, p1, v1, k_st)
        ro, r_st = ref_dec(w, p1, v1, r_st)
        print(f"decode after chunk, step {t}: out {rel(ko, ro):.2e}")
        assert rel(ko, ro) < 1e-2
