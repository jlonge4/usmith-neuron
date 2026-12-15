"""Vision export (``vision_export``): per-rank kernel operands, manifest ``vision`` section, checkpoint config.
NumPy only."""
import json

import ml_dtypes
import numpy as np

from engines.qwen4_35b_a3b.kernels.vit_step import weight_names
from engines.qwen4_35b_a3b.vision_export import (
    checkpoint_vision_config,
    export_vision,
    kernel_weights,
)
from usmith.models.vision import VisionConfig, build_encoder

VC = {"depth": 2, "hidden_size": 64, "num_heads": 8, "intermediate_size": 96, "hidden_act": "gelu_pytorch_tanh",
      "in_channels": 3, "patch_size": 2, "temporal_patch_size": 2, "spatial_merge_size": 2, "out_hidden_size": 48,
      "num_position_embeddings": 16, "rope_parameters": {"rope_type": "axial", "rope_theta": 10000.0}}
TP = 8


def _full(cfg, seed=0):
    rng = np.random.default_rng(seed)
    return {t.name: rng.normal(size=t.shape).astype(np.float32)
            for t in build_encoder(cfg, (16,)).tensors.values() if t.kind == "weight"}


def test_kernel_weights_layout():
    cfg = VisionConfig.from_hf({"vision_config": VC})
    W = _full(cfg)
    ks = [kernel_weights(cfg, W, TP, r) for r in range(TP)]
    assert set(ks[0]) == set(weight_names(cfg.depth))
    hd = cfg.shard(TP)["h"] * cfg.head_dim
    f = lambda a: np.asarray(a, np.float32)
    # the rank's q heads then k heads, the checkpoint's values (no scale folded in)
    np.testing.assert_array_equal(ks[0]["v0_qkv_w"][:, :hd], W["v0.qkv_w"][:, :hd].astype(ml_dtypes.bfloat16))
    np.testing.assert_array_equal(ks[0]["v0_qkv_w"][:, hd:2 * hd],
                                  W["v0.qkv_w"][:, cfg.hidden:cfg.hidden + hd].astype(ml_dtypes.bfloat16))
    # row-parallel biases: rank 0 only, so the all-reduce adds them once
    for k, full in (("v1_proj_b", "v1.proj_b"), ("v0_fc2_b", "v0.fc2_b"), ("merger_fc2_b", "merger.fc2_b")):
        tot = sum(f(w[k]) for w in ks)
        np.testing.assert_allclose(tot[0],  # ty: ignore[not-subscriptable]
                                   f(W[full].astype(ml_dtypes.bfloat16)))
    assert all(v.dtype == ml_dtypes.bfloat16 for v in ks[3].values())


def test_export_writes_ranks_and_keeps_manifest(tmp_path):
    cfg = VisionConfig.from_hf({"vision_config": VC})
    (tmp_path / "manifest.json").write_text(json.dumps({"model": "qwen4_moe", "resident": []}))
    sec = export_vision(_full(cfg), cfg, tmp_path, tp=TP, patches=16)
    man = json.loads((tmp_path / "manifest.json").read_text())
    assert man["model"] == "qwen4_moe" and man["vision"] == sec
    assert sec["image_tokens"] == 4 and sec["output"]["shape"] == [4, 48]
    assert [i["name"] for i in sec["inputs"]] == ["pixels", "pos_idx", "pos_w", "cos", "sin"]
    assert {i["name"]: i["dtype"] for i in sec["inputs"]}["cos"] == "fp32"  # the default that passes the gate
    for r in sec["resident"]:
        assert len(r["files"]) == TP
        for f in r["files"]:
            assert (tmp_path / f).stat().st_size == r["bytes"]


def test_checkpoint_config_fills_default_theta(tmp_path):
    v = {k: val for k, val in VC.items() if k != "rope_parameters"}
    (tmp_path / "config.json").write_text(json.dumps({"vision_config": v}))
    cfg = VisionConfig.from_hf(checkpoint_vision_config(tmp_path))
    assert cfg.rope_theta == 10000.0
