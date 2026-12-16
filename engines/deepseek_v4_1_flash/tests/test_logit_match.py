"""GOAL item 4: the logits of a 4-layer usmith program (pyref, world=1) against the golden forward
on the same random weights, through prefill, a mixed step and decode steps with per-sequence state.

Two goldens on identical weights: ``bf16`` is the reference forward as released (dtype bf16,
expert_dtype None); ``fp32`` is the same model with fp32 activations. The usmith reference
kernels compute in fp32, so the fp32 golden is the structural check (tight), and the bf16 golden
shows the reference's own rounding. In these small random models the discrete picks (indexer
top-4, routing top-2 of 8, fp4 rounding) amplify rounding noise, so the bf16 comparison is
reported, and asserted to be no worse than the fp32 golden's own distance to it. The ``smooth``
variant (every expert routed, indexer top-k over all positions) removes the discrete picks.

Rounding-boundary flips: an fp8 / fp4 quantize step whose input sits within an fp32 ulp of a
rounding boundary flips under any fp32 reordering. The golden itself moves by the same amount when
its hc weights get 1e-6 relative noise (``sensitivity``), so the fp32 bound is the larger of 1e-4
and 1.5x that sensitivity; where the golden shows no such point every row must match to 1e-5.

Known gaps (by construction): the golden's bf16 GEMMs take no fp8 activation quant, so neither
does this match; the golden's -inf picks when candidate masking leaves fewer than top-k positions
are not replicated (the configs here keep at least top-k reachable candidates).

``USMITH_DSV41_OPTS=hc_dtype=bf16`` runs the whole file with hc_fn rounded to bf16; the explicit
``test_hc_bf16_extra_error`` reports that error against the fp32 hc run either way.
Run with ``-s`` to see the numbers.
"""
import copy

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ml_dtypes")
pytest.importorskip("sympy")

from engines.deepseek_v4_1_flash.golden import loader as L
from engines.deepseek_v4_1_flash.model import opts_from
from engines.deepseek_v4_1_flash.tests import harness as H

SMOOTH = H.CFG_A.small(top_k=H.CFG_A.experts, index_topk=64)
CASES = {"A": H.CFG_A, "B": H.CFG_B, "smooth": SMOOTH}
HC_BF16 = H.env_opts()["hc_dtype"] == "bf16"


class Case:
    def __init__(self, name):
        self.name = name
        self.bf16, _, self.cfg = L.build_golden(CASES[name], 0)
        self.fp32 = L.to_fp32(self.bf16)
        self.g_bf16 = H.run_golden(self.cfg, self.bf16)
        self.g_fp32 = H.run_golden(self.cfg, self.fp32, ties=True)
        self.opts = H.env_opts()
        self.us = H.run_batched(self.cfg, self.bf16, self.opts)
        self.sens = H.compare(H.run_golden(self.cfg, _perturbed(self.fp32)), self.g_fp32)


def _perturbed(model, rel=1e-6, seed=9):
    p = copy.deepcopy(model)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, w in p.named_parameters():
            if "hc_" in n:
                w.mul_(1 + rel * torch.randn(w.shape, generator=g))
    return p


_CACHE: dict = {}


@pytest.fixture(scope="module", params=list(CASES))
def case(request):
    if request.param not in _CACHE:
        _CACHE[request.param] = Case(request.param)
    return _CACHE[request.param]


def _report(case, what, m):
    print(f"\n[dsv41 logits] {case.name} hc={case.opts['hc_dtype']} {what}: {H.fmt(m)}")


def test_configs_cover_every_layer_kind():
    a, b = H.CFG_A, H.CFG_B
    assert {a.ratio(i) for i in range(a.n_layers)} == {0, 1, 2}
    assert a.is_kv_source(1) and a.ratio(2) == 2 and not a.is_kv_source(2) and a.kv_source_of(2) == 1
    assert not a.is_index_source(2)  # layer 2 reuses layer 1's top-k
    assert a.is_index_source(1) and a.is_index_source(3) and a.engram_layers == (0, 2)
    assert b.is_candidate_source(2) and b.uses_candidates(3) and not b.is_kv_source(3) and b.kv_source_of(3) == 2
    assert b.engram_layers == (3,)
    # candidate blocks bind (more blocks than kept) and keep at least top-k positions
    longest = max(H.PROMPTS.values()) + H.STEPS
    assert longest // b.candidate_block_size > b.candidate_blocks
    assert (b.candidate_blocks - 1) * b.candidate_block_size + 1 >= b.index_topk


def _tie_excluded(case, bound) -> set:
    """Rows over ``bound`` that an fp8 midpoint tie (within H.TIE_REL) at or before them can explain;
    a row over the bound with no tie before it in its sequence is never excluded."""
    rel = H.row_rel_l2(case.us, case.g_fp32)
    return {k for k in H.tie_exposed(case.g_fp32) if rel[k] > bound}


def test_logits_match_fp32_golden(case):
    m_all = H.compare(case.us, case.g_fp32)
    bound = max(1e-4, 1.5 * case.sens["rel_l2_max"])
    tight = 1e-5 if case.sens["rel_l2_max"] < 1e-4 else bound  # no flip-prone point: every row tight
    excl = _tie_excluded(case, tight) if not HC_BF16 else set()
    m = H.compare(case.us, case.g_fp32, exclude=excl)
    _report(case, "usmith vs fp32 golden", m_all)
    _report(case, "fp32 golden sensitivity (hc weights x (1 + 1e-6 noise))", case.sens)
    n_ties = sum(case.g_fp32.ties.values())
    print(f"[dsv41 logits] {case.name}: {len(excl)} of {m_all['rows']} rows excluded for an fp8 midpoint tie "
          f"(within {H.TIE_REL:g}; {n_ties} tied blocks in the golden): {sorted(excl)}")
    if excl:
        _report(case, "usmith vs fp32 golden, tie rows excluded", m)
    # the exclusion stays small: at most one sequence's rows, and most rows are still checked
    per_seq = max(sum(1 for k in case.g_fp32.logits if k[0] == q) for q in H.PROMPTS)
    assert len(excl) <= per_seq and m["rows"] >= 0.6 * m_all["rows"]
    if HC_BF16:
        assert m["top1"] >= 0.75
    else:
        assert m["rel_l2_max"] <= bound
        if case.sens["rel_l2_max"] < 1e-4:  # no flip-prone point on this path: every row tight
            assert m["rel_l2_max"] < 1e-5
        assert m["top1"] >= min(1.0, case.sens["top1"])


def test_logits_vs_bf16_golden(case):
    m = H.compare(case.us, case.g_bf16)
    own = H.compare(case.g_fp32, case.g_bf16)
    _report(case, "usmith vs bf16 golden", m)
    _report(case, "fp32 golden vs bf16 golden", own)
    if not HC_BF16:
        assert m["rel_l2_max"] <= own["rel_l2_max"] * 1.01 + 1e-4
        assert m["top1"] >= own["top1"] - 1e-9
    if case.name == "smooth":
        assert m["rel_l2_max"] < 0.1 and m["top1"] >= 0.9


def test_hc_bf16_extra_error(case):
    hc32 = case.us if not HC_BF16 else H.run_batched(case.cfg, case.bf16, opts_from(""))
    hc16 = case.us if HC_BF16 else H.run_batched(case.cfg, case.bf16, opts_from("hc_dtype=bf16"))
    m = H.compare(hc16, case.g_fp32)
    d = H.compare(hc16, hc32)
    _report(case, "hc_fn bf16 vs fp32 golden", m)
    _report(case, "hc_fn bf16 vs hc_fn fp32 (usmith)", d)
    if case.name == "smooth":
        assert d["rel_l2_max"] < 0.05 and d["top1"] >= 0.9
    else:
        assert d["top1"] >= 0.75


@pytest.mark.parametrize("name", ["A", "B"])
def test_batched_equals_each_sequence_alone(name):
    c = _CACHE.get(name) or _CACHE.setdefault(name, Case(name))
    alone = H.run_alone(c.cfg, c.bf16, c.opts)
    m = H.compare(c.us, alone)
    _report(c, "batched + mixed vs each sequence alone", m)
    # the same math up to fp32 summation order (rows batched or not): most rows agree to fp32
    # precision; an fp8 / fp4 rounding flip may move a few by more
    assert m["rel_l2_median"] < 1e-5 and m["max_rel"] < 1e-3
    flips = 0
    for k in H.SLOT:
        for s, v in alone.states[k].items():
            off = ~np.isclose(c.us.states[k][s], v, rtol=1e-5, atol=1e-6)
            flips += int(off.sum())
            assert off.sum() <= 4, (k, s, int(off.sum()))  # isolated fp8 / fp4 rounding flips only
    print(f"\n[dsv41 state] {name}: {flips} state values differ (rounding flips) between batched and alone")


@pytest.mark.parametrize("name", ["A", "B"])
def test_padded_rows_are_inert(name):
    c = _CACHE.get(name) or _CACHE.setdefault(name, Case(name))
    for seed in (1, 2):
        g = H.run_batched(c.cfg, c.bf16, c.opts, pad_rng=np.random.default_rng(seed))
        m = H.compare(g, c.us)
        assert m["max_rel"] < 1e-6, m
        for k in H.SLOT:
            for s, v in c.us.states[k].items():
                assert np.allclose(g.states[k][s], v, rtol=1e-6, atol=1e-7), (k, s)
