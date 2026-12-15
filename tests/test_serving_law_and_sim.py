"""Tests for Level-3 serving entitlement law (dense & MoE) and CPU scheduler simulator."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from usmith import sched_sim, serving_law

ROOT = Path(__file__).resolve().parents[1]
CAMP = ROOT / "campaigns" / "qwen3-8b-latency"


def test_serving_law_matches_measured_usmith_benches():
    # Validated anchors from neuron-sched-lab (usmith/results.md)
    pv = serving_law.PRESETS["qwen3-8b-pv"]
    pred = pv.predict(b=8, isl=1024, osl=512)
    assert pred["tpot_ms"] == pytest.approx(1000 / 77.89, rel=0.03)
    assert pred["output_tok_s"] == pytest.approx(609.6, rel=0.02)
    assert pred["ttft_ms"] == pytest.approx(150.4, rel=0.07)

    dc = serving_law.PRESETS["qwen3-8b-dc"]
    pred_dc = dc.predict(b=8, isl=1024, osl=256)
    assert pred_dc["tpot_ms"] == pytest.approx(12.345, rel=0.03)
    assert pred_dc["output_tok_s"] == pytest.approx(604.6, rel=0.02)
    assert pred_dc["itl_max_ms"] == pytest.approx(30.16, rel=0.03)
    assert dc.b_star(20.0, 1024, 256) > 15.0
    assert dc.c_star(50.0, 8, 1024) > 450.0


def test_moe_fixed_chunk_term_and_split_fit():
    # MoE model (Qwen3.6-like): chunk streams ~28 ms of experts regardless of C, plus small per-token term
    t_decode = 9.4
    fixed_true, gamma_true = 28.0, 0.001
    m512 = t_decode + fixed_true + gamma_true * 512
    m2048 = t_decode + fixed_true + gamma_true * 2048
    fixed, gamma = serving_law.fit_chunk_split(m512, 512, m2048, 2048, t_decode)
    assert fixed == pytest.approx(fixed_true, rel=1e-6)
    assert gamma == pytest.approx(gamma_true, rel=1e-6)

    moe = serving_law.ServingLaw(
        name="qwen3.6-moe-floor", t1=3.25, t_ref=9.4, b_ref=8,
        mixed=m512, chunk=512, chunk_fixed_ms=fixed, delta=0.0,
    )
    # Bigger chunks pay fixed expert stream fewer times -> much lower prefill overhead C(2048)
    assert moe.C(2048, c=2048) < moe.C(2048, c=512) / 3.0


def test_serving_law_from_entitle_and_from_stats_files():
    # qwen3-8b-latency only declares decode=[1], so asking for b_ref=8 raises a clear KeyError
    with pytest.raises(KeyError, match="not declared in campaign.yaml"):
        serving_law.from_entitle(CAMP, hardware="trn2-lnc1", tp=8, b_ref=8, chunk=256)

    # qwen3-8b-frontier declares decode=[1, 2, 4, 8, ...], prefill=[256, 1024, 2048]
    frontier = ROOT / "campaigns" / "qwen3-8b-frontier"
    floor_law = serving_law.from_entitle(frontier, hardware="trn2-lnc1", tp=8, b_ref=8, chunk=256)
    assert floor_law.t1 > 0 and floor_law.t_ref > floor_law.t1

    stats = CAMP / "bench" / "tp8_sbuf_isl1024_stats.json"
    fitted = serving_law.from_stats_files(stats, stats, b_ref=8, chunk=256)
    assert fitted.t1 == pytest.approx(8.04, rel=0.01)
    assert fitted.mixed == pytest.approx(29.95, rel=0.01)


def test_sched_sim_closed_and_open_loop():
    dc = serving_law.PRESETS["qwen3-8b-dc"]
    reqs_256 = sched_sim.closed_loop(32, 1024, 256, range_ratio=0.1, seed=1)
    done_256, steps_256 = sched_sim.simulate(reqs_256, chunk=256, max_running=8,
                                             cost=sched_sim.SimCost(dc, decode_buckets=(1, 8)), concurrency=8)
    s256 = sched_sim.summarize(done_256)
    assert s256["requests"] == 32 and any(k == "mixed" for k, _ in steps_256)

    # 512 chunk reduces TTFT vs 256 chunk on the same closed-loop workload (matches T037)
    reqs_512 = sched_sim.closed_loop(32, 1024, 256, range_ratio=0.1, seed=1)
    done_512, _ = sched_sim.simulate(reqs_512, chunk=512, max_running=8,
                                     cost=sched_sim.SimCost(dc, decode_buckets=(1, 8)), concurrency=8)
    s512 = sched_sim.summarize(done_512)
    assert s512["ttft_p50_ms"] < s256["ttft_p50_ms"]

    # Open-loop Poisson run completes cleanly
    open_reqs = sched_sim.open_loop(2.0, 5.0, 256, 64, seed=2)
    done_open, _ = sched_sim.simulate(open_reqs, chunk=256, max_running=8,
                                      cost=sched_sim.SimCost(dc, decode_buckets=(1, 8)), concurrency=None)
    assert len(done_open) == len(open_reqs)


def test_unified_dense_and_moe_decode_curve_saturation():
    # Synthetic dense model (no MoE terms): exact linear t(B) = alpha + beta*B
    dense = serving_law.ServingLaw(t1=2.0, t_ref=3.4, b_ref=8, mixed=8.0, chunk=64)
    assert dense.expected_active_experts(8) == 0.0
    assert dense.t(16) == pytest.approx(dense.alpha + 16 * dense.beta)

    # Synthetic MoE model: E=32 experts, top-k=2, each distinct active expert costs 0.15 ms,
    # constant dense layers alpha_true=1.0 ms, per-user KV beta_true=0.05 ms/row,
    # per-token chunk compute gamma_true=0.002 ms/tok.
    E, k, w_e, alpha_true, beta_true, gamma_true = 32, 2, 0.15, 1.0, 0.05, 0.002
    def e_act(n: float) -> float:
        return E * (1.0 - (1.0 - k / E) ** n)
    t1 = alpha_true + beta_true * 1 + w_e * e_act(1)
    t8 = alpha_true + beta_true * 8 + w_e * e_act(8)
    # Mixed step charges experts once over all (B + c) tokens — no double-counting and chunk_fixed_ms=0
    mixed_b8_c64 = alpha_true + beta_true * 8 + w_e * e_act(8 + 64) + gamma_true * 64
    moe = serving_law.ServingLaw(
        t1=t1, t_ref=t8, b_ref=8, mixed=mixed_b8_c64, chunk=64,
        moe_experts=E, moe_top_k=k, moe_expert_ms=w_e,
    )
    assert moe.expected_active_experts(1) == pytest.approx(2.0)
    assert moe.expected_active_experts(64) == pytest.approx(e_act(64))
    assert moe.alpha == pytest.approx(alpha_true, rel=1e-6)
    assert moe.beta == pytest.approx(beta_true, rel=1e-6)
    assert moe.gamma == pytest.approx(gamma_true, rel=1e-6)

    # Past B=8, distinct experts saturate -> MoE t(32) is strictly below naive linear extrapolation
    linear_extrap = t1 + (t8 - t1) / 7 * (32 - 1)
    assert moe.t(32) == pytest.approx(alpha_true + beta_true * 32 + w_e * e_act(32))
    assert moe.t(32) < linear_extrap

    # Mixed step at any batch B charges experts once over (B + c) tokens (zero double-counting)
    for b in (1, 8, 32):
        expected = alpha_true + beta_true * b + w_e * e_act(b + 64) + gamma_true * 64
        assert moe.step_mixed_ms(b, 64, prior=0) == pytest.approx(expected, rel=1e-6)

    # SimCost uses the non-double-counted mixed and pure-prefill costs
    cost = sched_sim.SimCost(moe, decode_buckets=(1, 8, 32))
    assert cost.mixed(64, 0) == pytest.approx(moe.step_mixed_ms(32, 64, 0), rel=1e-6)
    assert cost.prefill(64, 0) == pytest.approx(alpha_true + w_e * e_act(64) + gamma_true * 64, rel=1e-6)

    # b_star accurately inverts t(B) + B * C(I, c, b=B) / O = tau
    tau = 8.0
    b_opt = moe.b_star(tau, isl=128, osl=64)
    assert moe.t(b_opt) + b_opt * moe.C(128, b=b_opt) / 64 == pytest.approx(tau, rel=1e-4)
    # cost_per_1k_turns decreases as batch concurrency increases
    assert moe.cost_per_1k_turns(8, isl=128, osl=64)[0] < moe.cost_per_1k_turns(1, isl=128, osl=64)[0]

    # chunk_fixed_ms and moe_expert_ms cannot both be > 0 (would double-charge expert stream)
    with pytest.raises(ValueError, match="chunk_fixed_ms must be 0"):
        serving_law.ServingLaw(
            t1=t1, t_ref=t8, b_ref=8, mixed=mixed_b8_c64, chunk=64,
            chunk_fixed_ms=1.0, moe_experts=E, moe_top_k=k, moe_expert_ms=w_e,
        )


def test_serving_law_cli_campaign_auto_picks_declared_buckets(capsys):
    import json

    frontier = ROOT / "campaigns" / "qwen3-8b-frontier"
    assert serving_law.main(["--campaign", str(frontier), "--hardware", "trn2-lnc1", "--tp", "8"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["chunk"] == 256 and out["tpot_ms"] > 0

    # Default delta is 0.0 (model-agnostic), and --mixed-c2/--chunk2 fits chunk_fixed_ms + gamma
    assert serving_law.ServingLaw(t1=3.25, t_ref=9.4, mixed=37.9, chunk=512).delta == 0.0
    assert serving_law.main([
        "--t1", "3.25", "--t-ref", "9.4", "--mixed", "37.912", "--chunk", "512",
        "--mixed-c2", "39.448", "--chunk2", "2048", "--isl", "2048", "--osl", "512",
    ]) == 0
    fit = json.loads(capsys.readouterr().out)
    assert fit["chunk_fixed_ms"] == pytest.approx(28.0, abs=0.05)
    assert fit["gamma_ms_per_tok"] == pytest.approx(0.001, abs=1e-4)

    # Two-chunk CLI fit combined with --moe-* subtracts MoE term and fits gamma only (chunk_fixed_ms == 0)
    E, k, w_e, a0, b0, g0 = 32, 2, 0.15, 1.0, 0.05, 0.002
    def _e(n: float) -> float:
        return E * (1.0 - (1.0 - k / E) ** n)
    t1 = a0 + b0 * 1 + w_e * _e(1)
    t8 = a0 + b0 * 8 + w_e * _e(8)
    m64 = a0 + b0 * 8 + w_e * _e(8 + 64) + g0 * 64
    m256 = a0 + b0 * 8 + w_e * _e(8 + 256) + g0 * 256
    assert serving_law.main([
        "--t1", f"{t1:.6f}", "--t-ref", f"{t8:.6f}", "--b-ref", "8",
        "--mixed", f"{m64:.6f}", "--chunk", "64",
        "--mixed-c2", f"{m256:.6f}", "--chunk2", "256",
        "--moe-experts", str(E), "--moe-top-k", str(k), "--moe-expert-ms", str(w_e),
    ]) == 0
    moe_fit = json.loads(capsys.readouterr().out)
    assert moe_fit["chunk_fixed_ms"] == 0.0
    assert moe_fit["gamma_ms_per_tok"] == pytest.approx(g0, abs=1e-5)


def test_best_preset_matches_measured_bench_and_sweep_defaults_to_fixed_lengths(capsys):
    # Measured 2026-12-14 (bench/vllm_compare/usmith8bbest_i1024_c*.json): c -> (TTFT p50, TPOT p50, tok/s)
    measured = {1: (81.6, 8.1, 121.0), 4: (153.0, 10.2, 373.0), 8: (204.0, 10.8, 706.0)}
    best = serving_law.PRESETS["qwen3-8b-best"]
    for c, (ttft, tpot, toks) in measured.items():
        reqs = sched_sim.closed_loop(c * 8, 1024, 512, range_ratio=0.0)
        done, _ = sched_sim.simulate(reqs, chunk=512, max_running=8, concurrency=c,
                                     cost=sched_sim.SimCost(best, (1, 8), (1024, 3584)))
        s = sched_sim.summarize(done)
        assert s["tpot_p50_ms"] == pytest.approx(tpot, rel=0.05)
        assert s["output_tok_s"] == pytest.approx(toks, rel=0.05)
        if c == 1:
            assert s["ttft_p50_ms"] == pytest.approx(ttft, rel=0.10)
    # Fixed-length prompts by default, like `vllm bench serve`: a +-20% spread pushed prompts past the
    # 1024 bucket and doubled the simulated c=1 TTFT.
    sched_sim.main(["--preset", "qwen3-8b-best", "--chunks", "512", "--max-running", "8", "--concurrency", "1",
                    "--requests", "8", "--osl", "64", "--prefill-buckets", "1024", "3584"])
    row = json.loads(capsys.readouterr().out)[0]
    assert row["ttft_p50_ms"] == pytest.approx(measured[1][0], rel=0.10)


def test_mixed_buckets_pad_rows_to_the_smallest_mixed_neff_and_itl_p90_is_reported(capsys):
    best = serving_law.PRESETS["qwen3-8b-best"]

    def run(**kw):
        reqs = sched_sim.closed_loop(32, 1024, 512)
        cost = sched_sim.SimCost(best, prefill_buckets=(1024, 3584), **kw)
        done, _ = sched_sim.simulate(reqs, chunk=512, max_running=8, concurrency=4, cost=cost)
        return sched_sim.summarize(done)

    default = run(decode_buckets=(1, 8))
    # One mixed NEFF at the largest decode bucket is the default
    assert run(decode_buckets=(1, 8), mixed_buckets=(8,)) == default
    # 4 running rows no longer pay for 8 when decode:4 and mixed:4 are deployed
    four = run(decode_buckets=(1, 4, 8), mixed_buckets=(4, 8))
    assert four["tpot_p90_ms"] < default["tpot_p90_ms"] - 0.5
    assert four["output_tok_s"] > default["output_tok_s"]
    for s in (default, four):
        assert 0 < s["itl_p90_ms"] <= s["itl_p99_ms"]
    sched_sim.main(["--preset", "qwen3-8b-best", "--chunks", "512", "--max-running", "8", "--concurrency", "4",
                    "--requests", "32", "--osl", "512", "--prefill-buckets", "1024", "3584",
                    "--decode-buckets", "1", "4", "8", "--mixed-buckets", "4", "8"])
    row = json.loads(capsys.readouterr().out)[0]
    assert row["tpot_p90_ms"] == four["tpot_p90_ms"]
