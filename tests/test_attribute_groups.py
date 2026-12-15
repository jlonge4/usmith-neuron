"""``usmith attribute``: fused groups (``a+b``), callable profile maps and ``--phase vision``."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from usmith.campaign import load
from usmith.entitle import attribute, entitle

ROOT = Path(__file__).resolve().parents[1]
CASES = [("qwen3-8b-latency", "l0.ln2", "l0.gate_up", "l0.ar_mlp"),  # dense
         ("qwen3.6-35b-a3b", "l0.ln1", "l0.qkv", "l0.ar_attn")]  # MoE / hybrid linear attention


@pytest.mark.parametrize(("camp", "a", "b", "cc"), CASES, ids=["dense", "moe"])
def test_fused_group_sums_member_floors(camp, a, b, cc):
    c = load(ROOT / "campaigns" / camp)
    e = entitle(c.programs()[("decode", c.decode_buckets()[0])], c.hw, {"kv_len": 2048})
    by = {n.node: n for n in e.nodes}
    q = by[a].cost.q_bytes(c.hw.lnc) + by[b].cost.q_bytes(c.hw.lnc)
    span = 3 * (by[a].t_best + by[b].t_best)
    g = {f"{a}+{b}": {"span_s": span, "hbm_read_bytes": q, "hbm_write_bytes": 0.0}}
    out = attribute(e, g, c.hw, span, total_hbm_read_bytes=q)
    r = out["nodes"][0]
    assert r["floor_us"] == pytest.approx((by[a].t_best + by[b].t_best) * 1e6)
    assert r["Q_MB"] == pytest.approx(q / 1e6) and not r["extra_bytes"] and r["over_2x"]
    assert out["unattributed_hbm_read_MB"] == pytest.approx(0.0)
    for bad in (f"{a}+nope", f"{a}+{cc}"):
        with pytest.raises(KeyError):
            attribute(e, {bad: g[f"{a}+{b}"]}, c.hw, span)


def _vcfg(tmp_path):
    vc = {"depth": 2, "hidden_size": 64, "num_heads": 8, "intermediate_size": 96, "patch_size": 2,
          "temporal_patch_size": 2, "in_channels": 3, "spatial_merge_size": 2, "out_hidden_size": 48,
          "num_position_embeddings": 16, "hidden_act": "gelu_pytorch_tanh",
          "rope_parameters": {"rope_type": "axial", "rope_theta": 100.0}}
    p = tmp_path / "config.json"
    p.write_text(json.dumps({"vision_config": vc}))
    return p


ROWS = [{"start_ts": 0.0, "end_ts": 2e3, "nki_source_location": "a.py:1", "hbm_read_bytes": 10.0},
        {"start_ts": 2e3, "end_ts": 5e3, "nki_source_location": "util.py:3", "hbm_read_bytes": 5.0},
        {"start_ts": 5e3, "end_ts": 9e3, "nki_source_location": "b.py:1", "hbm_read_bytes": 20.0}]


def time_map(rows):
    """A callable map: rows before 5 us are the patch embed, the rest v0.qkv (whatever the file)."""
    return lambda r: "patch_embed" if r["start_ts"] < 5e3 else "v0.norm1+v0.qkv"


@pytest.mark.parametrize("camp", ["qwen3-8b-latency", "qwen3.6-35b-a3b"])
def test_cli_attribute_vision_with_callable_map(tmp_path, camp, monkeypatch, capsys):
    from usmith import cli
    from usmith.profile import neuron
    monkeypatch.setattr(neuron, "read_instructions", lambda d: [dict(r) for r in ROWS])
    cli.main(["attribute", str(ROOT / "campaigns" / camp), "--phase", "vision", "--bucket", "16",
              "--vision-config", str(_vcfg(tmp_path)), "--profile-dir", str(tmp_path),
              "--map", f"{__name__}:time_map", "--hardware", "trn2-lnc1"])
    text = capsys.readouterr().out
    assert text.startswith("vision layout:")  # the layout line, then the JSON
    out = json.loads(text[text.index("\n{") + 1:])
    got = {r["node"]: r for r in out["nodes"]}
    assert set(got) == {"patch_embed", "v0.norm1+v0.qkv"}
    assert got["patch_embed"]["hbm_read_MB"] == pytest.approx(15e-6)
    assert out["unattributed_hbm_read_MB"] == pytest.approx(0.0)


def test_cli_attribute_dict_map_still_by_source_file(tmp_path, monkeypatch, capsys):
    from usmith import cli
    from usmith.profile import neuron
    monkeypatch.setattr(neuron, "read_instructions", lambda d: [dict(r) for r in ROWS])
    mod = tmp_path / "pm_dict.py"
    mod.write_text('M = {"a.py": "l0.gate_up"}\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    cli.main(["attribute", str(ROOT / "campaigns" / "qwen3-8b-latency"), "--profile-dir", str(tmp_path),
              "--map", "pm_dict:M"])
    out = json.loads(capsys.readouterr().out)
    assert [r["node"] for r in out["nodes"]] == ["l0.gate_up"]
    assert out["unattributed_hbm_read_MB"] == pytest.approx(25e-6)
