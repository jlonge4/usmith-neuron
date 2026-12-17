"""Segmented steps (segments.py): a step program cut into layer segments runs the same as the whole program.

On the small random models of the golden tests (harness.CFG_A / CFG_B, every attention kind, engram, the
candidate blocks of B crossing a cut), every program (prefill, decode 1 and 4, mixed) runs on CpuExecutor
whole and as its chain of segments, over a prefill and decode steps, so the per-sequence state carries
over. Logits, next tokens and every state tensor must be equal. Plus: segments with equal canonical forms
bind one NEFF onto each other exactly, and the full model's cut plans (9 calls / 6 NEFFs, 40 / 9).
"""
import dataclasses

import numpy as np
import pytest

from engines.deepseek_v4_1_flash import segments as S
from engines.deepseek_v4_1_flash.golden import loader as L
from engines.deepseek_v4_1_flash.tests import harness as H
from usmith.graph.lower_nki import ident, neff_output_name
from usmith.graph.verify import verify
from usmith.runtime.executor import CpuExecutor

RULES = ["index", "layer", "index+embed+head"]


def _chain(ex, key, parts, inputs):
    acts, out = {}, {}
    for k, q in enumerate(parts):
        feed = {n: (acts[n] if n in acts else inputs[n]) for n, t in q.tensors.items() if t.kind == "input"}
        res = ex.run((key, k), feed)
        for n in q.meta.get("acts_out", []):
            acts[n] = res[n]
        out.update({n: v for n, v in res.items() if n not in q.meta.get("acts_out", [])})
    return out


def _inputs(cfg, prog, rng, slot):
    d = {}
    for n, t in prog.tensors.items():
        if t.kind != "input":
            continue
        if n.startswith("tokens"):
            d[n] = rng.integers(0, cfg.vocab, t.shape).astype(np.int32)
        elif n.startswith("positions"):
            d[n] = np.arange(t.shape[0], dtype=np.int32) + rng.integers(0, 4)
        elif n.startswith("slots"):  # a mixed step's chunk and decode rows use disjoint slots
            d[n] = np.full(t.shape, slot if not n.endswith("_dec") else 1 + slot % 3, np.int32)
        elif n.startswith("nvalid"):
            d[n] = np.array([prog.tensors[n.replace("nvalid", "tokens")].shape[0]], np.int32)
        elif n.startswith("engram_ids"):
            d[n] = rng.integers(0, min(cfg.engram_rows), t.shape).astype(np.int32)
        elif n.startswith("engram_row0"):
            d[n] = np.zeros(t.shape, np.int32)
        else:
            raise KeyError(n)
    return d


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("cfg_name", ["A", "B"])
def test_chain_matches_whole(cfg_name, rule):
    model, _, cfg = L.build_golden(H.CONFIGS[cfg_name], 0)
    progs = H.programs(cfg, H.env_opts())
    parts = {key: S.split(p, S.cuts(cfg, rule)) for key, p in progs.items()}
    for key, ps in parts.items():
        for q in ps:
            verify(q)
    w = L.program_weights(model, cfg, progs[("decode", 1)])
    whole = CpuExecutor(dict(progs), w)
    seg_progs = {("x", 0): progs[("decode", 1)]}  # first program: every state tensor
    seg_progs.update({(key, k): q for key, ps in parts.items() for k, q in enumerate(ps)})
    chain = CpuExecutor(seg_progs, w)
    rng = np.random.default_rng(3)
    order = [("prefill", H.CHUNK), ("decode", 1), ("decode", H.BATCH), ("mixed", (H.BATCH, H.CHUNK)), ("decode", 1)]
    for step, key in enumerate(order):
        inp = _inputs(cfg, progs[key], rng, 1 + step % 3)
        a = whole.run(key, inp)
        b = _chain(chain, key, parts[key], inp)
        assert sorted(a) == sorted(b), key
        for n in a:
            assert np.array_equal(np.asarray(a[n]), np.asarray(b[n])), (key, n)
        for n in whole.state:
            assert np.array_equal(whole.state[n], chain.state[n]), (key, n)


def _full_plan(rule, phase="decode", bucket="1"):
    return S.plan(phase, bucket, None, "cache_dtype=bf16,hc_dtype=bf16,lin_dtype=bf16,engram_dtype=bf16,"
                  "expert_scale=1,ar_wire=fp32", rule)


@pytest.mark.parametrize("rule,calls,neffs", [("index", 9, 6), ("layer", 40, 9), ("index+head", 10, 6)])
def test_full_model_plan(rule, calls, neffs):
    _, parts, gs, cl = _full_plan(rule)
    assert len(cl) == calls and len(gs) == neffs
    assert sorted(i for q in parts for i in q.meta["layers"]) == list(range(40))


def test_bind_renames_onto_each_segment():
    _, parts, gs, calls = _full_plan("index")
    shared = [ks for ks in gs if len(ks) > 1]
    assert [len(ks) for ks in shared] == [2, 3]  # [2-7] [8-13]; [24-27] [28-31] [32-35] ([36-39] has the head)
    for c, (g, b) in enumerate(calls):
        rep, seg = parts[gs[g][0]], parts[c]
        # the bind map's values are exactly this segment's tensor names
        outs = [t for t in seg.tensors.values() if t.kind == "output"]
        params = ("weight", "state", "input")
        want = {ident(t.name) for t in seg.tensors.values() if t.kind in params}
        want |= {S.RESULT_NAMES.get(t.name, ident(t.name)) for t in outs}
        assert set(b.values()) == want
        assert set(b) == {ident(t.name) for t in rep.tensors.values() if t.kind in params} | \
            {neff_output_name(i) for i in range(len(outs))}
        # a weight of the NEFF's own layer k binds to the weight of this segment's layer k
        for k, li in enumerate(rep.meta["layers"]):
            assert b[ident(f"l{li}.attn_norm")] == ident(f"l{seg.meta['layers'][k]}.attn_norm")


def test_segment_of_unknown_layer_fails():
    _model, _, cfg = L.build_golden(H.CFG_A, 0)
    p = H.programs(cfg, H.env_opts())[("decode", 1)]
    with pytest.raises(ValueError):
        S.split(p, [[0], [1]])
    assert S.cuts(cfg, "index") == [[0], [1, 2], [3]]
    assert S.cuts(dataclasses.replace(cfg, layer_ids=(0, 3)), "layer+head") == [[0], [3], []]
