"""``usmith audit`` image-encoder floors (``--vision-config`` / ``--vision``) on synthetic encoder configs."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from usmith.campaign import load
from usmith.entitle import entitle
from usmith.loop import audit
from usmith.models.vision import VisionConfig, build_layout

ROOT = Path(__file__).resolve().parents[1]
DENSE = ROOT / "campaigns" / "qwen3-8b-latency"  # dense text model, TP4: hardware and cores only
MOE = ROOT / "campaigns" / "qwen3.6-35b-a3b"  # MoE text model, TP8: hardware and cores only


def _vcfg(tmp_path, hidden=64, heads=8, inter=96, depth=2):
    vc = {"depth": depth, "hidden_size": hidden, "num_heads": heads, "intermediate_size": inter, "patch_size": 2,
          "temporal_patch_size": 2, "in_channels": 3, "spatial_merge_size": 2, "out_hidden_size": 48,
          "num_position_embeddings": 16, "hidden_act": "gelu_pytorch_tanh",
          "rope_parameters": {"rope_type": "axial", "rope_theta": 100.0}}
    p = tmp_path / "config.json"
    p.write_text(json.dumps({"vision_config": vc}))
    return p


@pytest.mark.parametrize("camp", [DENSE, MOE], ids=["dense", "moe"])
def test_vision_floors_equal_entitle_phase_vision(tmp_path, camp):
    cfg = _vcfg(tmp_path)
    c = load(camp)
    layouts = [(16, 1, c.layout.tp), (16, 4, 2), (16, 1, 3)]  # TP3 divides neither campaign's cores: skipped
    fl = audit.vision_floors_ms(camp, cfg, layouts)
    assert len(fl) == 2
    vc = VisionConfig.from_hf(cfg)
    for patches, images, vt in layouts[:2]:
        want = entitle(build_layout(vc, patches, images, c.layout.tp, vt, c.layout.dtype), c.hw, {}).floor_ideal
        key = f"{c.hw.name} vision {images}x{patches} TP{vt} on {c.layout.tp} cores"
        assert fl[key] == pytest.approx(want * 1e3)


def test_vision_floors_follow_config_override(tmp_path):
    cfg = _vcfg(tmp_path)
    fl = audit.vision_floors_ms(DENSE, cfg, [(16, 1, 1)], [("trn2-lnc1", 8)])
    assert sorted(k.split(" on ")[1] for k in fl) == ["4 cores", "8 cores"]


def test_vision_floors_check_docs(tmp_path):
    cfg = _vcfg(tmp_path)
    fl = audit.vision_floors_ms(DENSE, cfg, [(16, 1, 4)])
    (v,) = fl.values()
    doc = tmp_path / "S.md"
    doc.write_text(f"encoder floor {v:.4f} ms\nencoder floor {v + 1:.4f} ms\n")
    errs = audit.check_floors([doc], fl)
    assert len(errs) == 1 and ":2:" in errs[0]


def test_parse_vision_layouts():
    assert audit.parse_vision_layouts(["784:1:8", "16:4:2"]) == [(784, 1, 8), (16, 4, 2)]
    for bad in ("784:1", "a:1:8", "784:0:8"):
        with pytest.raises(ValueError):
            audit.parse_vision_layouts([bad])


def _camp_copy(tmp_path, with_vision: bool):
    d = tmp_path / "camp"
    d.mkdir()
    for f in ("campaign.yaml", "roofs.json"):
        shutil.copy(DENSE / f, d / f)
    if with_vision:
        shutil.copy(_vcfg(tmp_path), d / "vision_config.json")
    return d


def test_cli_vision_flags_go_together(tmp_path):
    d = _camp_copy(tmp_path, False)
    with pytest.raises(SystemExit):
        audit.main([str(d), "--docs", "--repo", str(tmp_path), "--vision", "16:1:4"])
    with pytest.raises(SystemExit):
        audit.main([str(d), "--docs", "--repo", str(tmp_path), "--vision-config", str(_vcfg(tmp_path))])


def test_cli_warns_when_vision_config_is_unchecked(tmp_path, capsys):
    d = _camp_copy(tmp_path, True)
    audit.main([str(d), "--docs", "--repo", str(tmp_path), "--max-status-lines", "0"])
    out = capsys.readouterr().out
    assert "WARN image-encoder floors not checked" in out
    audit.main([str(d), "--docs", "--repo", str(tmp_path), "--max-status-lines", "0",
                "--vision-config", str(d / "vision_config.json"), "--vision", "16:1:4"])
    out = capsys.readouterr().out
    assert "image-encoder floors not checked" not in out
    assert "vision 1x16 TP4 on 4 cores" in out
