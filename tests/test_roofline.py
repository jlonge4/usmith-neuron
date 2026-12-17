"""Roofline arithmetic checked against the worked numbers in the Hardware
Entitlement curriculum (groundedai.tech/blog/hardware-entitlement-roofline-curriculum)."""

from pathlib import Path

import pytest

from usmith import roofline as rl
from usmith.hw import TRN2_LNC1, TRN3_LNC1, Hardware, Roof

MiB = 1 << 20


def toy_hw(P, BW, lnc=1):
    return Hardware("toy", lnc, {"bf16": Roof(P, "spec")}, Roof(BW, "spec"))


def test_day1_check():
    hw = toy_hw(1e12, 100e9)
    op = rl.OpCost("x", 2e9, [rl.Transfer("q", 400e6)])
    assert op.intensity() == pytest.approx(5)
    assert hw.ridge("bf16") == pytest.approx(10)
    assert op.bound(hw) == "memory"
    assert op.t_best(hw) == pytest.approx(4e-3)
    assert op.t_worst(hw) == pytest.approx(6e-3)
    assert op.entitled_rate(hw) == pytest.approx(0.5e12)


def test_day2_decode_and_prefill_linear():
    hw = TRN2_LNC1
    dec = rl.linear(1, 4096, 4096)
    assert dec.flops == pytest.approx(33.55e6, rel=1e-3)
    assert dec.q_bytes() == pytest.approx(33.57e6, rel=1e-3)
    assert dec.intensity() == pytest.approx(1.0, rel=1e-3)
    assert dec.t_best(hw) * 1e6 == pytest.approx(89.5, rel=2e-3)
    assert dec.t_compute(hw) * 1e6 == pytest.approx(0.43, rel=1e-2)
    pre = rl.linear(2048, 4096, 4096)
    assert pre.flops == pytest.approx(68.72e9, rel=1e-3)
    assert pre.q_bytes() == pytest.approx(67.11e6, rel=1e-3)
    assert pre.intensity() == pytest.approx(1024, rel=1e-3)
    assert pre.t_best(hw) * 1e6 == pytest.approx(874, rel=2e-3)


def test_day2_crossover_batch():
    # I = BD/(2B+D) for D=F in bf16; I = 210 -> B ~ 234 at D=4096
    D = 4096
    B = next(b for b in range(1, 4096) if rl.linear(b, D, D).intensity() >= 210)
    assert abs(B - 234) <= 1
    # 2048x2048 projection crosses at B ~ 264
    B2 = next(b for b in range(1, 4096) if rl.linear(b, 2048, 2048).intensity() >= 210)
    assert abs(B2 - 264) <= 2


def test_day3_trn1_ridge():
    hw = toy_hw(128 * 128 * 2 * 2.8e9, 410e9)
    assert hw.peak("bf16") / 1e12 == pytest.approx(91.75, rel=1e-3)
    assert hw.ridge("bf16") == pytest.approx(224, rel=5e-3)


def test_day5_matmul_and_mlp_fusion():
    mm = rl.matmul(1024, 1024, 1024)
    assert mm.intensity() == pytest.approx(341.3, rel=1e-3)
    hw = TRN2_LNC1
    unfused = rl.mlp(2048, 1024, 4096, k=4)
    fused = rl.mlp(2048, 1024, 4096, k=0)
    assert unfused.flops == pytest.approx(34.36e9, rel=1e-3)
    assert unfused.q_bytes() == pytest.approx(92.27e6, rel=1e-3)
    assert unfused.intensity() == pytest.approx(372, rel=2e-3)
    assert unfused.t_worst(hw) * 1e6 == pytest.approx(683.2, rel=2e-3)
    assert fused.q_bytes() == pytest.approx(25.17e6, rel=1e-3)
    assert fused.intensity() == pytest.approx(1365, rel=2e-3)
    assert fused.t_worst(hw) * 1e6 == pytest.approx(504.2, rel=2e-3)
    assert fused.t_best(hw) * 1e6 == pytest.approx(437.1, rel=2e-3)
    assert unfused.t_best(hw) == pytest.approx(fused.t_best(hw))


def test_day5_attention_check():
    L, d = 4096, 128
    un = rl.attention_prefill(L, 0, 1, 1, d, fused=False)
    fu = rl.attention_prefill(L, 0, 1, 1, d, fused=True)
    # curriculum uses full (non-causal) L^2: W = 4 L^2 d. Our causal count is ~half.
    assert fu.flops == pytest.approx(4 * L * (L + 1) / 2 * d)
    assert fu.intensity() > un.intensity() * 10


def test_day6_lnc2_per_physical_core_loads():
    op = rl.linear(2048, 1024, 4096, weights_per_physical_core=True)
    assert op.q_bytes(2) == pytest.approx(36 * MiB)
    assert op.intensity(2) == pytest.approx(455, rel=5e-3)
    assert op.intensity(1) == pytest.approx(585, rel=5e-3)  # W counted once overstates I by ~29%


def test_gap_report_flags_more_than_2x():
    hw = TRN2_LNC1
    op = rl.linear(1, 4096, 4096)
    r = rl.gap_report(op, hw, 3 * op.t_best(hw))
    assert "2x" in r["diagnosis"]
    r = rl.gap_report(op, hw, 0.5 * op.t_best(hw))
    assert "wrong" in r["diagnosis"]
    r = rl.gap_report(op, hw, 1.2 * op.t_best(hw))
    assert r["bound"] == "memory" and "fix Q" in r["diagnosis"]


def test_measured_override(tmp_path):
    p = tmp_path / "roofs.json"
    p.write_text('{"hbm_bw": 3.355e11, "note": "copy kernel"}')
    hw = TRN2_LNC1.with_overrides(p)
    assert hw.hbm_bw.source == "measured"
    assert hw.hbm_bw.value == pytest.approx(335.5e9)
    assert hw.te_peak["bf16"].source == "spec"


def test_override_collectives_and_hardware_guard(tmp_path):
    p = tmp_path / "roofs.json"
    p.write_text('{"hardware": "trn2-lnc1", "hbm_bw": 6.48e11, "collective_latency": {"all_reduce": 1.24e-5}}')
    hw = TRN2_LNC1.with_overrides(p)
    assert hw.hbm_bw.value == pytest.approx(648e9)
    assert hw.collective_latency["all_reduce"].value == pytest.approx(12.4e-6)
    assert hw.collective_latency["all_reduce"].source == "measured"
    # roofs measured on trn2 never override another target
    other = TRN3_LNC1.with_overrides(p)
    assert other is TRN3_LNC1


def test_attribute_profile_by_source_file():
    from usmith.campaign import load
    from usmith.entitle import attribute, entitle
    from usmith.profile.neuron import by_source_file, group_rows
    camp = load(Path(__file__).resolve().parents[1] / "campaigns" / "qwen3-8b-latency", hardware="trn2-lnc1", tp=1)
    e = entitle(camp.programs()[("decode", 1)], camp.hw, {"kv_len": 2048})
    q_gate_up = next(n for n in e.nodes if n.node == "l0.gate_up").cost.q_bytes()
    nkl = "/site-packages/nkilib/core/mlp/mlp_tkg/"
    rows = [  # two gate_up instructions spanning 0..1900 us, one unmapped rmsnorm row, one NaN-bytes row
        {"start_ts": 0.0, "end_ts": 400e3, "nki_source_location": nkl + "mlp_tkg_gate_up_projection.py:10",
         "hbm_read_bytes": q_gate_up / 2},
        {"start_ts": 1500e3, "end_ts": 1900e3, "nki_source_location": nkl + "mlp_tkg_gate_up_projection.py:20",
         "hbm_read_bytes": q_gate_up / 2},
        {"start_ts": 0.0, "end_ts": 5e3, "nki_source_location": nkl + "mlp_tkg_rmsnorm.py:5", "hbm_read_bytes": 0.0},
        {"start_ts": 1.0, "end_ts": 2.0, "nki_source_location": float("nan"), "hbm_read_bytes": float("nan")},
    ]
    g = group_rows(rows, by_source_file({"mlp_tkg_gate_up_projection.py": "l0.gate_up"}))
    assert set(g) == {"l0.gate_up"} and g["l0.gate_up"]["span_s"] == pytest.approx(1900e-6)
    out = attribute(e, g, camp.hw, 2064e-6, total_hbm_read_bytes=q_gate_up)
    r = out["nodes"][0]
    assert r["node"] == "l0.gate_up" and not r["extra_bytes"] and r["over_2x"]  # 1900 us vs a floor under 700 us at the campaign roof
    assert r["GBps"] == pytest.approx(q_gate_up / 1900e-6 / 1e9)
    assert out["unattributed_hbm_read_MB"] == pytest.approx(0.0)
    with pytest.raises(KeyError):
        attribute(e, {"l0.nope": g["l0.gate_up"]}, camp.hw, 1e-3)


def test_engine_profile_map_names_real_nodes():
    from engines.qwen3_8b.profile_map import LAYER0
    from usmith.campaign import load
    camp = load(Path(__file__).resolve().parents[1] / "campaigns" / "qwen3-8b-latency", hardware="trn2-lnc1", tp=1)
    nodes = {n.name for n in camp.programs()[("decode", 1)].nodes}
    assert set(LAYER0.values()) <= nodes


def test_feasibility_flags_target_below_floor():
    from usmith.entitle import feasibility
    assert feasibility(6.18e-3, 8.0e-3)["reachable_by_tuning"]
    r = feasibility(6.18e-3, 6.01e-3)
    assert not r["reachable_by_tuning"] and "BELOW" in r["verdict"]


def test_roof_above_spec_share_is_flagged(tmp_path):
    import json

    from usmith.hw import get_hardware
    f = tmp_path / "roofs.json"
    f.write_text(json.dumps({"hardware": "trn2-lnc1", "hbm_bw": 6.48e11}))
    assert "WARNING" in get_hardware("trn2-lnc1", f).describe()
    f.write_text(json.dumps({"hardware": "trn2-lnc1", "hbm_bw": 3.11e11}))
    assert "WARNING" not in get_hardware("trn2-lnc1", f).describe()


def test_chunked_prefill_drops_a_context_long_bucket():
    from engines.qwen3_8b import device as dv
    m = dv.add_prefill_tp4({"neffs": {}, "programs": {}}, (256, 1024, dv.CTX_TP4), chunked=True)
    assert dv.CTX_TP4 not in m["prefill_buckets"] and {256, 1024} <= set(m["prefill_buckets"])
    assert all(p["paged_kv"]["prior"] > 0 for k, p in m["programs"].items() if k.startswith("prefill:"))


def test_attribute_prefill_compute_bound_roofline():
    from usmith.campaign import load
    from usmith.entitle import attribute, entitle
    from usmith.profile.neuron import by_source_file, group_rows

    camp = load(Path(__file__).resolve().parents[1] / "campaigns" / "qwen3-8b-latency", hardware="trn2-lnc1", tp=4)
    e = entitle(camp.programs()[("prefill", 1024)], camp.hw, {"prefix": 0})
    node = next(n for n in e.nodes if n.node == "l0.gate_up")
    assert node.bound == "compute"
    span_s = node.t_best * 1.25  # 80% MFU
    rows = [{
        "start_ts": 0.0,
        "end_ts": span_s * 1e9,
        "nki_source_location": "mlp_cte.py:10",
        "hbm_read_bytes": node.cost.q_bytes() * 0.7,
        "hbm_write_bytes": node.cost.q_bytes() * 0.25,
    }]
    g = group_rows(rows, by_source_file({"mlp_cte.py": "l0.gate_up"}))
    out = attribute(e, g, camp.hw, span_s)
    r = out["nodes"][0]
    assert r["bound"] == "compute"
    assert r["I"] > r["ridge"]
    assert r["mfu_pct"] == pytest.approx(80.0, rel=1e-3)
    assert r["pct_of_roof"] == pytest.approx(80.0, rel=1e-3)
    assert r["hbm_write_MB"] > 0
    assert "compute-bound" in r["diagnosis"]


def test_collective_latency_applies_only_at_its_group_size(tmp_path):
    from usmith.hw import TRN2_LNC2, get_hardware
    from usmith.kernels import reference  # noqa: F401
    from usmith.kernels.registry import get
    ar = get("all_reduce").cost
    assert ar is not None
    at4 = ar({"world": 4}, [((1, 1024), "bf16")], [])
    at64 = ar({"world": 64}, [((1, 1024), "bf16")], [])
    at128 = ar({"world": 128}, [((1, 1024), "bf16")], [])
    # the TP4 nccom latency prices a 4-rank all-reduce, not a 64-rank one
    a4, a64 = TRN2_LNC2.collective_alpha("all_reduce", 4), TRN2_LNC2.collective_alpha("all_reduce", 64)
    assert a4 is not None and a4.value == pytest.approx(8e-6)
    assert a64 is not None and a64.value == pytest.approx(10.4e-6)  # nccom-test g=64
    assert TRN2_LNC2.collective_alpha("all_reduce", 128) is None  # no record at 128 ranks
    assert at4.t_memory(TRN2_LNC2) > 8e-6
    assert at128.t_memory(TRN2_LNC2) < 1e-6
    # an "op@world" roof applies to that world only; a roofs file without a group applies to any world
    p = tmp_path / "roofs.json"
    p.write_text('{"hardware": "trn2-lnc2", "collective_latency": {"all_reduce@64": 3.1e-5}}')
    hw = get_hardware("trn2-lnc2", p)
    assert at64.t_memory(hw) == pytest.approx(3.1e-5, rel=0.05)
    p.write_text('{"hardware": "trn2-lnc2", "collective_latency": {"all_reduce": 2e-5}}')
    hw = get_hardware("trn2-lnc2", p)
    a = hw.collective_alpha("all_reduce", 64)
    assert a is not None and a.value == pytest.approx(2e-5)
    p.write_text('{"hardware": "trn2-lnc2", "collective_latency": {"all_reduce": 2e-5}, "collective_group": 8}')
    hw = get_hardware("trn2-lnc2", p)
    a = hw.collective_alpha("all_reduce", 8)
    assert a is not None and a.value == pytest.approx(2e-5)
    assert hw.collective_alpha("all_reduce", 64) is None


def test_collective_wire_dtype_prices_the_wire_bytes():
    from usmith.kernels import reference  # noqa: F401  registers the factory kernels
    from usmith.kernels.registry import get
    ar = get("all_reduce").cost
    assert ar is not None
    bf = ar({"world": 64}, [((32, 5120), "bf16")], None)
    f32 = ar({"world": 64, "wire_dtype": "fp32"}, [((32, 5120), "bf16")], None)
    b = lambda c: sum(t.bytes_each * t.count for t in c.transfers)
    assert b(f32) == pytest.approx(2 * b(bf))
