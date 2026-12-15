"""The vision encoder on the TP8 per-rank NKI kernels (``vit_sim.encode``) in ``nki.simulate`` at the checkpoint
shapes, 1 block (one 784-patch image) and 2 blocks (784 + 256 packed), vs the usmith TP1 reference program
in fp32 on the same bf16 weights. ``test_vision_golden.py`` matches that reference program to transformers
``Qwen4MoeVisionModel`` at about 2e-6 (it runs in the golden venv).
"""
import json

import numpy as np
import pytest

pytest.importorskip("nki", reason="needs NKI (the Neuron SDK, or the NKI CPU simulator)")
pytest.importorskip("nkilib.core.attention.attention_cte", reason="needs nkilib")

import ml_dtypes

from engines.qwen4_35b_a3b.vit_sim import encode, reference
from usmith.models.vision import VisionConfig, build_encoder, pos_taps, rope_cos_sin

CFG_PATH = "campaigns/qwen4-35b-a3b-vision/vision_config.json"


def _setup(depth, grids, seed):
    from pathlib import Path
    root = Path(__file__).resolve().parents[3]
    vc = dict(json.loads((root / CFG_PATH).read_text())["vision_config"], depth=depth)
    cfg = VisionConfig.from_hf({"vision_config": vc})
    rng = np.random.default_rng(seed)
    lens = [gh * gw for gh, gw in grids]
    W = {}
    for t in build_encoder(cfg, tuple(lens)).tensors.values():
        if t.kind != "weight":
            continue
        if t.name.endswith(("norm1_w", "norm2_w", "norm_w")):
            v = 1 + 0.1 * rng.normal(size=t.shape)
        elif t.name.endswith("_b"):
            v = 0.1 * rng.normal(size=t.shape)
        elif t.name == "pos_table":
            v = 0.5 * rng.normal(size=t.shape)
        else:
            v = rng.normal(size=t.shape) / np.sqrt(t.shape[0])
        W[t.name] = np.asarray(v, np.float32).astype(ml_dtypes.bfloat16).astype(np.float32)
    pix, idx, pw, cos, sin = [], [], [], [], []
    for gh, gw in grids:
        pix.append(rng.normal(size=(gh * gw, cfg.patch_dim)).astype(ml_dtypes.bfloat16).astype(np.float32))
        i, w = pos_taps(cfg, gh, gw)
        c, s = rope_cos_sin(cfg, gh, gw)
        idx.append(i), pw.append(w), cos.append(c), sin.append(s)
    cat = np.concatenate
    ins = {"pixels": cat(pix), "pos_idx": cat(idx), "pos_w": cat(pw), "cos": cat(cos), "sin": cat(sin)}
    return cfg, W, ins, lens


@pytest.mark.parametrize("depth,grids", [(1, [(28, 28)]), (2, [(28, 28), (16, 16)])])
def test_vit_encoder_sim_matches_reference(depth, grids):
    cfg, W, ins, lens = _setup(depth, grids, seed=depth)
    got = encode(cfg, W, ins, lens, tp=8)
    want = reference(cfg, W, ins, lens, depth)
    assert got.shape == want.shape == (sum(lens) // 4, cfg.out_hidden)
    assert not np.isnan(got).any()
    rel = np.linalg.norm(got - want) / np.linalg.norm(want)
    assert rel <= 2e-2, rel  # vit_sim on transformers goldens: 5.0e-3 (1 block), 5.8e-3 (2 blocks)
