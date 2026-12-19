"""The manifest ``mm`` section (``export.mm_spec``) from checkpoint-shaped configs."""
import json
from pathlib import Path

from engines.qwen4_35b_a3b.export import mm_spec
from engines.qwen4_35b_a3b.model import QWEN4_35B_A3B

VC = Path(__file__).resolve().parents[3] / "campaigns" / "qwen4-35b-a3b-vision" / "vision_config.json"


def test_mm_spec(tmp_path):
    v = json.loads(VC.read_text())["vision_config"]
    (tmp_path / "config.json").write_text(json.dumps({"image_token_id": 248056, "vision_start_token_id": 248053,
                                                      "vision_end_token_id": 248054, "vision_config": v}))
    (tmp_path / "preprocessor_config.json").write_text(json.dumps({
        "size": {"longest_edge": 16777216, "shortest_edge": 65536}, "patch_size": 16, "temporal_patch_size": 2,
        "merge_size": 2, "image_mean": [0.5] * 3, "image_std": [0.5] * 3}))
    m = mm_spec(tmp_path, QWEN4_35B_A3B)
    assert (m["image_token_id"], m["vision_start_token_id"], m["vision_end_token_id"]) == (248056, 248053, 248054)
    assert m["mrope_section"] == [11, 11, 10] and m["rope_tables"] == ["cos_table", "sin_table"]
    assert (m["patch_size"], m["temporal_patch_size"], m["merge_size"]) == (16, 2, 2)
    assert (m["min_pixels"], m["max_pixels"]) == (65536, 16777216)
    assert m["head_dim"] == 72 and m["num_position_embeddings"] == 2304 and m["rope_theta"] == 10000.0
    assert m["enc_cache_rows"] % 196 != 0 or m["enc_cache_rows"] >= 196
