import json
from pathlib import Path

import pytest
import yaml

from usmith import cli
from usmith.campaign import load
from usmith.entitle import entitle, gap
from usmith.graph.lower_nki import lower
from usmith.loop import gates, tactics

ROOT = Path(__file__).resolve().parents[1]
CAMP = ROOT / "campaigns" / "qwen3-8b-latency"


def test_campaigns_load_and_programs_verify(capsys):
    for c in ("qwen3-8b-latency", "qwen3-8b-frontier"):
        camp = load(ROOT / "campaigns" / c)
        assert camp.layout.tp == 4
        progs = camp.programs()
        assert ("decode", 1) in progs
    cli.main(["programs", str(CAMP)])
    out = capsys.readouterr().out
    assert "qwen3.decode.B1" in out and "arena" in out


def test_entitle_cli_and_gap(capsys, tmp_path):
    cli.main(["entitle", str(CAMP), "--phase", "decode", "--bucket", "1", "--kv-len", "2048",
              "--measured-us", "9000", "--json", str(tmp_path / "e.json"), "--hardware", "trn3-lnc1"])
    out = capsys.readouterr().out
    assert "floor_ideal" in out and "execution_headroom_us" in out
    d = json.loads((tmp_path / "e.json").read_text())
    assert 6000 < d["floor_ideal_us"] < 7000  # trn3 spec roofs, TP4, B=1


def test_gap_warns_when_measured_beats_floor():
    camp = load(CAMP)
    e = entitle(camp.programs()[("decode", 1)], camp.hw, {"kv_len": 2048})
    assert "warning" in gap(e, e.floor_ideal * 0.5)
    g = gap(e, e.floor_ideal * 1.5, {n.node: n.t_best * 1.5 for n in e.nodes})
    assert g["nodes_by_gap"][0]["gap_us"] >= g["nodes_by_gap"][-1]["gap_us"]


def test_tactics_log(tmp_path):
    with pytest.raises(ValueError):
        tactics.add(tmp_path, direction="x", category="kernel", outcome="kept")  # kept needs numbers
    tactics.add(tmp_path, direction="fuse add+rmsnorm", category="between", outcome="kept",
                metric="decode step us", before=7000, after=6900, after_source="measured",
                evidence=["bench/fuse.jsonl"], entitlement="pred -15us, got -100us",
                lesson="boundary cost dominated, not bytes", predicted_ms=6.985, floor_ms=6.18,
                basis="one fewer kernel boundary per layer, same bytes")
    tactics.add(tmp_path, direction="fp32 rope tables", category="kernel", outcome="dropped", lesson="no gain")
    md = (tmp_path / "TACTICS.md").read_text()
    assert "T001 [between] fuse add+rmsnorm -- **kept**" in md and "-1.4%" in md
    assert "- decode step us: 7000 -> 6900 (measured)" in md
    assert [e["id"] for e in tactics.search(tmp_path, "rmsnorm")] == [1]
    assert [e["id"] for e in tactics.search(tmp_path, outcome="dropped")] == [2]
    assert "- predicted: 6.985 ms vs floor 6.18 ms (1.13x the floor); basis: one fewer kernel boundary" in md


def test_kept_change_needs_prediction_or_correctness_reason(tmp_path):
    def add_kept(category: str, *, predicted_ms: float | None = None, floor_ms: float | None = None,
                 basis: str = "", correctness_only: str = ""):
        return tactics.add(
            tmp_path, direction="fused moe", category=category, outcome="kept", before=1.0, after=1.0,
            after_source="measured", evidence=["bench/moe.jsonl"], predicted_ms=predicted_ms, floor_ms=floor_ms, basis=basis, correctness_only=correctness_only,
        )

    with pytest.raises(ValueError, match="--predicted-ms, --floor-ms, --basis"):
        add_kept("kernel")
    with pytest.raises(ValueError, match="--basis"):
        add_kept("deployment", predicted_ms=40.0, floor_ms=38.0)
    with pytest.raises(ValueError, match="exclusive"):
        add_kept("kernel", predicted_ms=40.0, floor_ms=38.0, basis="b", correctness_only="lint")
    with pytest.raises(ValueError, match="positive"):
        add_kept("between", predicted_ms=0.0, floor_ms=38.0, basis="b")
    with pytest.raises(ValueError, match="--predicted-ms, --floor-ms, --basis"):
        add_kept("serving")
    # allowed: a prediction (W/Q or usmith law), a correctness-only reason, and dropped/inconclusive entries
    add_kept("kernel", predicted_ms=40.0, floor_ms=38.0, basis="one moe_cte call")
    add_kept("between", correctness_only="HBM-pair lint, no step-time change")
    add_kept("serving", predicted_ms=11.45, floor_ms=8.67, basis="usmith law C=512 mixed chunk at B=8")
    tactics.add(tmp_path, direction="tiled moe_tkg", category="kernel", outcome="dropped")
    md = (tmp_path / "TACTICS.md").read_text()
    assert "correctness only (no step-time change): HBM-pair lint" in md
    rows = list(tactics.read(tmp_path))
    assert rows[0]["predicted_over_floor"] == pytest.approx(40 / 38)


def test_prediction_gap_warning():
    assert tactics.prediction_warning(40.0, 38.0) is None
    assert tactics.prediction_warning(None, 38.0) is None
    # the T008 case: a 3072-token chunk tiled through moe_tkg re-reads the experts 24 times
    w = tactics.prediction_warning(24 * 27.0, 37.5)
    assert w is not None and w.startswith("PREDICTION GAP") and "17.3x" in w and "re-read weights" in w


def test_tactic_cli_prints_gap_warning(tmp_path, capsys):
    tactics.main(["add", str(tmp_path), "--direction", "tiled moe_tkg prefill", "--category", "kernel",
                  "--outcome", "kept", "--before", "1", "--after", "1", "--measured", "--evidence", "bench/t.jsonl",
                  "--predicted-ms", "648",
                  "--floor-ms", "37.5", "--basis", "24 tiles of 128 tokens, each streams ~all experts"])
    out = capsys.readouterr().out
    assert "PREDICTION GAP" in out and "17.3x" in out


def test_gates_runner(tmp_path):
    (tmp_path / "campaign.yaml").write_text(yaml.safe_dump({"gates": [
        {"name": "ok", "cmd": "true"}, {"name": "slow", "cmd": "false", "milestone": True}]}))
    out = gates.run(tmp_path)
    assert out["passed"] and [r["name"] for r in out["results"]] == ["ok"]
    out = gates.run(tmp_path, milestone=True)
    assert not out["passed"]
    out = gates.run(tmp_path, review_passed=False, review_notes="schedule edge with data flow")
    assert not out["passed"]
    assert len(list((tmp_path / "gates").glob("*.json"))) >= 1


def test_lower_emits_one_step_kernel():
    camp = load(CAMP)
    prog = camp.programs()[("decode", 1)]
    prog.schedule_edge("l1.ln1", "l0.res2", "example")  # not legal (data flows) but lowering is syntactic
    kmap = {k: f"engines.qwen3_8b.kernels.{k}:{k}" for k in {n.kernel for n in prog.nodes}}
    src = lower(prog, kmap, "step_decode_1")
    compile(src, "step.py", "exec")  # valid Python
    assert src.count("@nki.jit") == 1
    assert "tag='l35.down'" in src and "SCHEDULE = [" in src
    ret = next(line for line in src.splitlines() if line.startswith("    return ") and "next_tokens" in line)
    assert "l0_k_cache" in ret and "l35_v_cache" in ret  # written state is returned, so NKI aliases it
    with pytest.raises(KeyError):
        lower(prog, {}, "x")


def test_entitle_hardware_and_tp_override(capsys):
    camp = load(CAMP, hardware="trn2-lnc1", tp=1)
    assert camp.hw.name == "trn2-lnc1" and camp.layout.tp == 1
    e = entitle(camp.programs()[("decode", 1)], camp.hw, {"kv_len": 2048})
    assert e.t_collectives == 0.0  # TP1 has no collectives
    # one-core weight floor: every bf16 weight read once at the campaign's measured roof
    assert e.floor_ideal == pytest.approx(e.q_mandatory / camp.hw.hbm_bw.value, rel=0.01)
    cli.main(["entitle", str(CAMP), "--bucket", "1", "--hardware", "trn2-lnc1", "--tp", "1"])
    assert "trn2-lnc1" in capsys.readouterr().out
