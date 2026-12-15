"""Vision profile map (``profile_map.py``) and simulator instruction counts (``vit_counts.py``)."""
import json
from pathlib import Path

import pytest

from engines.qwen4_35b_a3b import profile_map as pm
from usmith.models.vision import VisionConfig, build_encoder

ROOT = Path(__file__).resolve().parents[3]
VC = json.loads((ROOT / "campaigns/qwen4-35b-a3b-vision/vision_config.json").read_text())["vision_config"]
GROUPS = (pm.EMBED, pm.POS, pm.QKV, pm.ATTN, pm.PROJ, pm.PROJ_AR, pm.MLP, pm.FC2_AR, pm.M_NORM, pm.M_MERGE,
          pm.M_FC1, pm.M_FC2, pm.M_AR)


def _line(fname, func):
    return next(a for a, _, f in pm._RANGES[fname] if f == func) + 1


def test_groups_are_program_nodes():
    nodes = {n.name for n in build_encoder(VisionConfig.from_hf({"vision_config": dict(VC, depth=1)}), (784,), 8, 1).nodes}
    for g in GROUPS:
        assert set(g.split("+")) <= nodes, g


def test_classify_sequence_resolves_shared_kernels_by_time():
    nk = "/x/nkilib/core/"
    vit, step = "/e/kernels/vit.py", "/e/kernels/vit_step.py"
    seq = [  # program order of a 1-block encoder, one instruction per step
        (nk + "qkv/qkv_cte.py:10", pm.EMBED),
        (nk + "utils/tiled_range.py:5", pm.EMBED),  # shared helper: the previous kernel's node
        (f"{vit}:{_line('vit.py', 'pos_embed_rows')}", pm.POS),
        (nk + "qkv/qkv_cte.py:10", pm.QKV),
        (f"{vit}:{_line('vit.py', '_rope_rows')}", pm.ATTN),
        (nk + "attention/attention_cte.py:3", pm.ATTN),
        (nk + "output_projection/output_projection_cte/output_projection_cte_float.py:9", pm.PROJ),
        (f"{step}:{_line('vit_step.py', 'ar_residual')}", pm.PROJ_AR),
        (nk + "mlp/mlp_cte/basic/mlp_cte_basic_projection.py:7", pm.MLP),
        (f"{step}:{_line('vit_step.py', 'ar_residual')}", pm.FC2_AR),
        (f"{vit}:{_line('vit.py', 'layernorm_rows')}", pm.M_NORM),
        (nk + "qkv/qkv_cte.py:10", pm.M_FC1),
        (f"{vit}:{_line('vit.py', 'gelu_rows')}", pm.M_FC1),
        (nk + "output_projection/output_projection_cte/output_projection_cte_float.py:9", pm.M_FC2),
        (f"{step}:{_line('vit_step.py', 'ar_residual')}", pm.M_AR),
    ]
    items = [(10.0 * i, 10.0 * i + 5, loc) for i, (loc, _) in enumerate(seq)]
    assert pm.classify_sequence(items) == [g for _, g in seq]
    rev = list(reversed(items))  # input order does not matter, time does
    assert pm.classify_sequence(rev) == [g for _, g in reversed(seq)]
    rows = [{"start_ts": s, "end_ts": e, "nki_source_location": loc} for s, e, loc in items]
    f = pm.vision_block0(rows)
    assert [f(r) for r in rows] == [g for _, g in seq]
    assert pm.source_tag(float("nan")) is None and pm.source_tag("no location") is None


def test_sim_counts_one_block_per_block_matches_two_blocks():
    pytest.importorskip("nki", reason="needs the NKI CPU simulator")
    pytest.importorskip("nkilib.core.attention.attention_cte", reason="needs nkilib")
    from engines.qwen4_35b_a3b.vit_counts import run, summarize
    one, two = summarize(run(1)), summarize(run(2))
    assert "unattributed" not in one and set(GROUPS) - {pm.M_MERGE} <= set(one) <= set(GROUPS)
    block = [pm.QKV, pm.ATTN, pm.PROJ, pm.PROJ_AR, pm.MLP, pm.FC2_AR]
    per_block = sum(one[g]["instructions"] for g in block)
    assert sum(d["instructions"] for d in two.values()) - sum(d["instructions"] for d in one.values()) == per_block
