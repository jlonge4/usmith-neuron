"""Tests for Pydantic schemas, gate receipts, usmith orient, and hardened audit."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from usmith.loop import audit, gates, orient, tactics
from usmith.schemas import CampaignConfig, GateReceipt, RoofConfig

ROOT = Path(__file__).resolve().parents[1]
CAMP = ROOT / "campaigns" / "qwen3-8b-latency"


def test_campaign_and_roof_schemas_validate_real_campaigns():
    for d in (CAMP, ROOT / "tests" / "fixtures" / "batched"):
        cfg = CampaignConfig.from_yaml(d / "campaign.yaml")
        assert cfg.name == d.name
        assert "nkilib" in cfg.references
    rc = RoofConfig.from_json(CAMP / "roofs.json")
    assert rc.hardware == "trn2-lnc1" and rc.hbm_bw == pytest.approx(3.11e11)


def test_campaign_schema_rejects_extra_keys_and_bad_values(tmp_path):
    bad = yaml.safe_load((CAMP / "campaign.yaml").read_text())
    bad["unknown_field"] = 123
    p = tmp_path / "campaign.yaml"
    p.write_text(yaml.safe_dump(bad))
    with pytest.raises(ValidationError):
        CampaignConfig.from_yaml(p)

    bad2 = yaml.safe_load((CAMP / "campaign.yaml").read_text())
    bad2["layout"]["tp"] = 0
    p.write_text(yaml.safe_dump(bad2))
    with pytest.raises(ValidationError):
        CampaignConfig.from_yaml(p)


def test_layout_weight_dtype_is_optional_and_checked(tmp_path):
    from usmith.campaign import load
    raw = yaml.safe_load((CAMP / "campaign.yaml").read_text())
    p = tmp_path / "campaign.yaml"
    for fmt in ("fp8", "bf16", "fp4-in-hbm"):
        raw["layout"]["weight_dtype"] = fmt
        p.write_text(yaml.safe_dump(raw))
        assert CampaignConfig.from_yaml(p).layout.weight_dtype == fmt
        assert load(tmp_path).layout.weight_dtype == fmt
    raw["layout"]["weight_dtype"] = "int3"
    p.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValidationError):
        CampaignConfig.from_yaml(p)
    del raw["layout"]["weight_dtype"]
    p.write_text(yaml.safe_dump(raw))
    assert load(tmp_path).layout.weight_dtype is None


def test_moe_layout_accepts_hybrid_ep_groups(tmp_path):
    raw = yaml.safe_load((CAMP / "campaign.yaml").read_text())
    p = tmp_path / "campaign.yaml"
    for v in ("tp", "ep", "ep16"):
        raw["layout"]["moe_layout"] = v
        p.write_text(yaml.safe_dump(raw))
        assert CampaignConfig.from_yaml(p).layout.moe_layout == v
    for bad in ("ep0", "dp", "ep-4"):
        raw["layout"]["moe_layout"] = bad
        p.write_text(yaml.safe_dump(raw))
        with pytest.raises(ValidationError):
            CampaignConfig.from_yaml(p)
    from usmith.cli import _moe_layout
    assert _moe_layout("ep8") == "ep8"
    import argparse
    with pytest.raises(argparse.ArgumentTypeError):
        _moe_layout("ep0")


def test_fp4_tensors_pack_two_values_per_byte():
    from usmith import roofline as rl
    from usmith.graph.ir import Tensor
    assert Tensor("w", (3, 5), "fp4", "weight").nbytes() == 8  # 15 values -> 7.5 bytes, rounded up
    assert Tensor("s", (4, 2), "e8m0", "weight").nbytes() == 8
    op = rl.linear(1, 64, 32, "bf16", weight_dtype="fp4")
    assert op.transfers[1].bytes_each == 64 * 32 / 2


def test_audit_catches_roof_hardware_mismatch_and_status_bloat(tmp_path):
    cfg = yaml.safe_load((CAMP / "campaign.yaml").read_text())
    (tmp_path / "campaign.yaml").write_text(yaml.safe_dump(cfg))
    (tmp_path / "roofs.json").write_text(json.dumps({"hardware": "trn3-lnc1", "hbm_bw": 5e11}))
    errs = audit.check_schemas(tmp_path)
    assert any("hardware" in e for e in errs)

    (tmp_path / "STATUS.md").write_text("\n".join(f"line {i}" for i in range(120)))
    st_errs = audit.check_status_length(tmp_path, max_lines=100)
    assert len(st_errs) == 1 and "120 lines" in st_errs[0]


def test_audit_floor_check_catches_microseconds_too(tmp_path):
    doc = tmp_path / "S.md"
    doc.write_text(
        "decode floor 6180 us ok\n"
        "floor 2981 us stale\n"
        "floor 6.18 ms ok\n"
        "Predicted ~0.97 ms/layer vs 0.63 ms weight floor\n"
    )
    errs = audit.check_floors([doc], {"trn2-lnc1 TP8": 6.18})
    assert len(errs) == 1 and ":2:" in errs[0] and "2981" in errs[0]


def test_tactic_gate_file_validation(tmp_path):
    (tmp_path / "campaign.yaml").write_text(yaml.safe_dump({"gates": [{"name": "ok", "cmd": "true"}]}))
    out = gates.run(tmp_path)
    assert out["passed"]
    receipt_path = next((tmp_path / "gates").glob("*.json"))
    parsed = GateReceipt.from_json(receipt_path)
    assert parsed.passed

    entry = tactics.add(
        tmp_path, direction="test gate receipt", category="serving", outcome="kept",
        before=10.0, after=8.0, gate_file=str(receipt_path), lesson="verified",
        predicted_ms=8.2, floor_ms=6.18, basis="usmith law C=512 mixed chunk",
    )
    assert entry["gate_file"] == str(receipt_path)
    assert f"- gate: `{receipt_path}`" in tactics.render(entry)

    # Failing receipt must be rejected
    bad_rec = tmp_path / "fail.json"
    bad_rec.write_text(json.dumps({"time": "2026-12-13T00:00:00+00:00", "passed": False,
                                   "results": [{"name": "logits", "ok": False, "seconds": 1.0, "tail": "fail"}]}))
    with pytest.raises(ValueError, match="did not pass"):
        tactics.add(tmp_path, direction="bad", category="serving", outcome="kept",
                    before=10.0, after=8.0, gate_file=str(bad_rec),
                    predicted_ms=8.2, floor_ms=6.18, basis="usmith law")


def test_orient_shows_all_tactics_and_live_status():
    n = len(list(tactics.read(CAMP)))
    text = orient.render(CAMP, lease_file=Path("/nonexistent/leases.json"))
    assert "USMITH ORIENT: qwen3-8b-latency" in text
    assert f"TACTICS ({n} total)" in text
    assert "T001" in text and f"T{n:03d}" in text
    assert "OK: all 3 references reviewed" in text
    assert "WARNING: STATUS.md is" not in text


def test_claude_md_commands_match_cli():
    import re

    from usmith import cli

    claude = (ROOT / "CLAUDE.md").read_text()
    block = claude.split("## Commands", 1)[1].split("```", 2)[1]
    documented = set(re.findall(r"^usmith\s+([a-z-]+)\b", block, re.MULTILINE))
    assert documented == set(cli.USER_COMMANDS)


def test_audit_default_docs_scoped_and_orient_sub_ms_floor(tmp_path):
    assert any(d.endswith("README.md") for d in audit.default_docs(CAMP, ROOT))
    other = tmp_path / "campaigns" / "other-model"
    other.mkdir(parents=True)
    (other / "STATUS.md").write_text("# STATUS\n")
    (tmp_path / "README.md").write_text("See campaigns/qwen3-8b-latency/GOAL.md (floor 6.18 ms)\n")
    docs = audit.default_docs(other, tmp_path)
    assert not any(d.endswith("README.md") for d in docs)
    assert orient._fmt_floor(2.2e-6) == "2.20 us"
    assert orient._fmt_floor(6.18e-3) == "6.18 ms"
    # detect_campaign skips "Waiting on ..." and selects the sole active campaign (synthetic repo,
    # so the test does not depend on which campaigns the real repo has open)
    repo = tmp_path / "repo"
    for name, head in (("a-waiting", "# STATUS\n\nWaiting on hardware\n"), ("b-active", "# STATUS\n")):
        c = repo / "campaigns" / name
        c.mkdir(parents=True)
        (c / "campaign.yaml").write_text("name: x\n")
        (c / "STATUS.md").write_text(head)
    picked = orient.detect_campaign(repo)
    assert picked is not None and picked.name == "b-active"
