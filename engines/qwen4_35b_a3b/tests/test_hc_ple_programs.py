"""Qwen4-35B-A3B programs (engines.qwen4_35b_a3b.model) and the TP sharding of the new reference nodes.

NumPy only: the per-rank hyper-connection and PLE nodes, summed / gathered over 8 ranks the way the
program's all_reduce and all_gather nodes combine them, equal the one-rank (replicated) nodes. The
match against transformers is engines/qwen4_35b_a3b/tests (needs torch).
"""
from dataclasses import replace

import numpy as np
import pytest

from engines.qwen4_35b_a3b.model import (
    QWEN4_35B_A3B,
    build_decode,
    build_mixed,
    build_prefill,
)
from usmith.campaign import load
from usmith.entitle import entitle
from usmith.graph.verify import verify
from usmith.kernels import registry
from usmith.models.qwen3 import Layout

TP, S, D, R, E = 8, 4, 64, 16, 48
LAY = Layout(tp=TP, num_pages=2048, max_pages_per_seq=64)


def _run(kernel, attrs, *ins, outs=None):
    return registry.get(kernel).ref(attrs, list(ins), outs or [])


def _slice(x, r, dr):
    n = x.shape[0]
    return x.reshape(n, S, -1)[:, :, r * dr:(r + 1) * dr].reshape(n, S * dr)


@pytest.mark.parametrize("inject", [True, False])
def test_hc_mixer_sharded_equals_replicated(inject):
    rng = np.random.default_rng(0)
    n, dr = 3, D // TP
    hyper = rng.normal(size=(n, S * D)) * 3
    norm = rng.uniform(-0.5, 0.5, S * D)
    w_dn = rng.normal(size=(S * D, R + (S if inject else 0))) / 8
    w_up = rng.normal(size=(R, S * D)) / 4
    full = {"streams": S, "d_off": 0, "dr": D, "rank_dim": R, "inject": inject}
    (low,) = _run("hc_pre", full, hyper, norm, w_dn)
    ref = _run("hc_mix", full, low, hyper, norm, w_up)
    part = sum(_run("hc_pre", dict(full, d_off=r * dr, dr=dr), hyper, _slice(norm[None], r, dr)[0],
                    _slice(w_dn.T, r, dr).T)[0] for r in range(TP))
    np.testing.assert_allclose(part, low, rtol=1e-5, atol=1e-6)
    outs = [_run("hc_mix", dict(full, d_off=r * dr, dr=dr), part, hyper, _slice(norm[None], r, dr)[0],
                 _slice(w_up, r, dr)) for r in range(TP)]
    np.testing.assert_allclose(np.concatenate([o[0] for o in outs], axis=1), ref[0], rtol=1e-5, atol=1e-6)
    if inject:
        np.testing.assert_allclose(outs[3][1], ref[1], rtol=1e-6)


def test_hc_mixer_matches_formula():
    rng = np.random.default_rng(1)
    hyper = rng.normal(size=(2, S * D))
    norm, w_dn, w_up = rng.normal(size=S * D) * 0.1, rng.normal(size=(S * D, R + S)) * 0.1, rng.normal(size=(R, S * D))
    a = {"streams": S, "d_off": 0, "dr": D, "rank_dim": R}
    x, inj = _run("hc_mix", a, _run("hc_pre", a, hyper, norm, w_dn)[0], hyper, norm, w_up)
    g = hyper.reshape(2, S, D)
    hn = (g / np.sqrt((g * g).mean(-1, keepdims=True) + 1e-6)).reshape(2, S * D) * (1 + norm)
    lowp = hn @ w_dn
    mix = 1 / (1 + np.exp(-(lowp[:, :R] / S / (1 + np.exp(-lowp[:, :R] / S))) @ w_up))
    np.testing.assert_allclose(x, (mix * hn).reshape(2, S, D).mean(1), rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(inj, 2 / (1 + np.exp(-lowp[:, R:] / S)), rtol=1e-6)
    y = rng.normal(size=(2, D))
    (h2,) = _run("hc_inject", {}, hyper, y, inj)
    np.testing.assert_allclose(h2.reshape(2, S, D), g + y[:, None, :] * inj[:, :, None], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("decode", [False, True])
def test_ple_sharded_equals_replicated(decode):
    rng = np.random.default_rng(2)
    n, dr, L = 5, D // TP, 9
    hyper, rows = rng.normal(size=(n, S * D)), rng.normal(size=(n, E))
    wk, wv = rng.normal(size=(E, S * D)) / 7, rng.normal(size=(E, D)) / 7
    nk, nq, nc = (rng.uniform(-0.5, 0.5, S * D) for _ in range(3))
    conv = rng.normal(size=(S * D, 4))
    state = rng.normal(size=((n,) if decode else ()) + (S * D, L))
    kern = "ple_post_dec" if decode else "ple_post"
    full = {"streams": S, "d_off": 0, "dr": D, "hidden": D, "dilation": 3}
    part, v = _run("ple_pre", full, hyper, rows, wk, wv, nk, nq)
    st_ref = state.copy()
    out, _ = _run(kern, full, part, v, nc, conv, st_ref)
    (ref,) = _run("ple_add", {"tp": 1, "streams": S}, hyper, out)
    pre = [_run("ple_pre", dict(full, d_off=r * dr, dr=dr), hyper, rows, _slice(wk, r, dr), wv[:, r * dr:(r + 1) * dr],
                *(_slice(w[None], r, dr)[0] for w in (nk, nq))) for r in range(TP)]
    tot = sum(p[0] for p in pre)
    np.testing.assert_allclose(tot, part, rtol=1e-5, atol=1e-6)
    gathered, states = [], []
    for r in range(TP):
        lead = state.shape[:-2]
        st = state.reshape(*lead, S, D, L)[..., r * dr:(r + 1) * dr, :].reshape(*lead, S * dr, L)
        o, st = _run(kern, dict(full, d_off=r * dr, dr=dr), tot, pre[r][1], _slice(nc[None], r, dr)[0],
                     _slice(conv.T, r, dr).T, st.copy())
        gathered.append(o)
        states.append(st)
    (got,) = _run("ple_add", {"tp": TP, "streams": S}, hyper, np.concatenate(gathered, axis=1))
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-6)
    st_full = st_ref.reshape(-1, S, D, L)
    for r in range(TP):
        np.testing.assert_allclose(states[r].reshape(-1, S, dr, L), st_full[:, :, r * dr:(r + 1) * dr], rtol=1e-5, atol=1e-6)


def test_programs_verify_at_tp8():
    for p in (build_decode(QWEN4_35B_A3B, LAY, 8), build_prefill(QWEN4_35B_A3B, LAY, 1024),
              build_mixed(QWEN4_35B_A3B, LAY, 8, 1024)):
        assert verify(p) == [], p.name
    p = build_decode(QWEN4_35B_A3B, LAY, 1)
    kinds = [n.kernel for n in p.nodes]
    assert kinds.count("hc_pre") == 81 and kinds.count("ple_post_dec") == 1
    assert p.tensors["ple_rows"].shape == (1, 2048)
    assert p.tensors["l1.bs1.ple_state"].shape == (1, 1024, 9)
    assert p.tensors["l0.hca.w_dn"].shape == (1024, 260) and p.tensors["l0.hca.w_up"].shape == (256, 1024)


def test_sharded_hc_entitles_below_replicated():
    c = load("campaigns/qwen4-35b-a3b")
    floors = {}
    for shard in (True, False):
        prog = c.programs(replace(QWEN4_35B_A3B, hc_shard=shard))[("decode", 1)]
        floors[shard] = entitle(prog, c.hw, {"kv_len": 2048}).floor_ideal
    # relative margin: measured collective latency (roofs.json) narrows the absolute gap to ~0.9 ms
    assert floors[True] < 0.9 * floors[False], floors
