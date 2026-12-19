"""Hyper-connection kernels (kernels/hc.py) in ``nki.simulate`` at real TP8 per-rank shapes vs the CPU golden.

Golden: the ``hc_pre`` / ``hc_mix`` / ``hc_inject`` references (``engines.qwen4_35b_a3b.ref_kernels``), which
engines/qwen4_35b_a3b/tests/test_programs.py matches against transformers. Rank 3 of 8 (dr = 256);
decode rows 1 and 8, 130 chunk rows (two row tiles) and the 1024-row prefill chunk. The two-layer test feeds each kernel's
output to the next (mixer -> stand-in sublayer -> inject, twice), so errors that compound show up.
"""
import numpy as np
import pytest

nki = pytest.importorskip("nki", reason="needs NKI (the Neuron SDK, or the NKI CPU simulator)")

import ml_dtypes
import nki.language as nl

from engines.qwen4_35b_a3b import ref_kernels as ref
from engines.qwen4_35b_a3b.kernels.hc import (
    TP,
    D,
    R,
    S,
    hc_inject_rows,
    hc_mix_rows,
    hc_pre_rows,
)

RANK, DR = 3, D // TP
BF = ml_dtypes.bfloat16


def bf(x):
    return np.asarray(x, np.float32).astype(BF)


def f32(x):
    return np.asarray(x).astype(np.float32)


@nki.jit
def k_pre(hyper, norm1p, w_dn, d_off):
    n = hyper.shape[0]
    part = nl.ndarray((n, w_dn.shape[1]), dtype=nl.float32, buffer=nl.shared_hbm)
    hc_pre_rows(hyper, norm1p, w_dn, d_off, part, n, DR, "t")
    return part


@nki.jit
def k_mix(low, hyper, norm1p, w_up, d_off):
    n = hyper.shape[0]
    x = nl.ndarray((n, DR), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    inj = nl.ndarray((n, S), dtype=nl.float32, buffer=nl.shared_hbm)
    hc_mix_rows(low, hyper, norm1p, w_up, d_off, x, inj, n, DR, "t")
    return x, inj


@nki.jit
def k_mix_final(low, hyper, norm1p, w_up, d_off):
    n = hyper.shape[0]
    x = nl.ndarray((n, DR), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    hc_mix_rows(low, hyper, norm1p, w_up, d_off, x, None, n, DR, "t")
    return x


@nki.jit
def k_inject(hyper, y, inj):
    n = hyper.shape[0]
    out = nl.ndarray((n, S * D), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    hc_inject_rows(hyper, y, inj, out, n, "t")
    return out


def weights(rng, inject=True):
    """One rank's slice weights (bf16 values) at the real shapes, gains near the checkpoint's."""
    return {"norm": bf(rng.uniform(-0.5, 0.5, S * DR)),
            "w_dn": bf(rng.normal(size=(S * DR, R + (S if inject else 0))) / np.sqrt(S * D) * 4),
            "w_up": bf(rng.normal(size=(R, S * DR)) / np.sqrt(R) * 2)}


def attrs(inject=True):
    return {"streams": S, "d_off": RANK * DR, "dr": DR, "rank_dim": R, "inject": inject}


def run_pre(hyper, w):
    return nki.simulate(k_pre)(hyper, (1.0 + f32(w["norm"]))[None], w["w_dn"], np.array([[RANK]], np.int32))


def run_mix(low, hyper, w, inject=True):
    k = k_mix if inject else k_mix_final
    return nki.simulate(k)(np.asarray(low, np.float32), hyper, (1.0 + f32(w["norm"]))[None], w["w_up"],
                           np.array([[RANK]], np.int32))


def rel(got, want):
    return float(np.abs(f32(got) - want).max() / max(np.abs(want).max(), 1e-12))


@pytest.mark.parametrize("n", [1, 8, 130, 1024])
def test_hc_pre_and_mix_match_golden(n):
    rng = np.random.default_rng(n)
    w = weights(rng)
    hyper = bf(rng.normal(size=(n, S * D)) * rng.uniform(0.5, 4, (1, S * D)))
    (low_ref,) = ref._hc_pre_ref(attrs(), [f32(hyper), f32(w["norm"]), f32(w["w_dn"])], [])
    low = run_pre(hyper, w)
    e_pre = rel(low, low_ref)
    # the all-reduce adds the other ranks' partials: model them as more of the same size
    tot = low_ref * 2.5
    x_ref, inj_ref = ref._hc_mix_ref(attrs(), [tot, f32(hyper), f32(w["norm"]), f32(w["w_up"])], [])
    x, inj = run_mix(tot, hyper, w)
    e_x, e_inj = rel(x, x_ref), rel(inj, inj_ref)
    print(f"n={n}: hc_pre {e_pre:.2e}, hc_mix x {e_x:.2e}, inject weights {e_inj:.2e}")
    assert e_pre < 1e-2 and e_x < 1e-2 and e_inj < 1e-3


def test_final_mixer_without_inject():
    rng = np.random.default_rng(7)
    w = weights(rng, inject=False)
    hyper = bf(rng.normal(size=(8, S * D)) * 2)
    (low,) = ref._hc_pre_ref(attrs(False), [f32(hyper), f32(w["norm"]), f32(w["w_dn"])], [])
    e_pre = rel(run_pre(hyper, w), low)
    (x_ref,) = ref._hc_mix_ref(attrs(False), [low, f32(hyper), f32(w["norm"]), f32(w["w_up"])], [])
    e_x = rel(run_mix(low, hyper, w, inject=False), x_ref)
    print(f"final mixer: hc_pre {e_pre:.2e}, x {e_x:.2e}")
    assert e_pre < 1e-2 and e_x < 1e-2


@pytest.mark.parametrize("n", [1, 130, 1024])
def test_inject_matches_golden(n):
    rng = np.random.default_rng(10 + n)
    hyper, y = bf(rng.normal(size=(n, S * D)) * 3), bf(rng.normal(size=(n, D)))
    inj = rng.uniform(0, 2, (n, S)).astype(np.float32)
    (want,) = ref._hc_inject_ref({}, [f32(hyper), f32(y), inj], [])
    e = rel(nki.simulate(k_inject)(hyper, y, inj), want)
    print(f"inject n={n}: {e:.2e}")
    assert e < 1e-2


def test_two_layers_chained():
    """mixer -> sublayer stand-in (y = x tiled to D, as if every rank produced the same slice) -> inject,
    twice, each kernel fed the previous kernel's output; the golden runs the same chain in fp32."""
    rng = np.random.default_rng(21)
    n = 8
    h_k = bf(rng.normal(size=(n, S * D)) * 2)
    h_r = f32(h_k)
    for layer in range(2):
        w = weights(rng)
        low_k = f32(run_pre(h_k, w)) * TP  # all-reduce stand-in: 8 equal partials
        (low_r,) = ref._hc_pre_ref(attrs(), [h_r, f32(w["norm"]), f32(w["w_dn"])], [])
        x_k, inj_k = run_mix(low_k, h_k, w)
        x_r, inj_r = ref._hc_mix_ref(attrs(), [low_r * TP, h_r, f32(w["norm"]), f32(w["w_up"])], [])
        y_k, y_r = bf(np.tile(f32(x_k), (1, TP))), np.tile(x_r, (1, TP))
        h_k = nki.simulate(k_inject)(h_k, y_k, inj_k)
        (h_r,) = ref._hc_inject_ref({}, [h_r, y_r, inj_r], [])
        e = rel(h_k, h_r)
        print(f"layer {layer}: hyper after inject {e:.2e}, mixer x {rel(x_k, x_r):.2e}")
        assert e < 2e-2


def test_slice_offset_is_read_at_run_time():
    """Negative control: the same weights with another rank's d_off give a wrong partial."""
    rng = np.random.default_rng(1)
    w = weights(rng)
    hyper = bf(rng.normal(size=(8, S * D)))
    (want,) = ref._hc_pre_ref(attrs(), [f32(hyper), f32(w["norm"]), f32(w["w_dn"])], [])
    wrong = nki.simulate(k_pre)(hyper, (1.0 + f32(w["norm"]))[None], w["w_dn"], np.array([[RANK + 1]], np.int32))
    assert rel(wrong, want) > 0.5
