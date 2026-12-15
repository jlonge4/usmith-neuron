"""The ``vision_encode`` NEFF entry (``kernels/vit_step.py``) traced whole in ``nki.simulate`` at the TP8
per-rank shapes of the checkpoint config, 2 blocks, one 784-patch image.

The simulator has no collectives, so the entry is generated with ``sim=True`` (each all-reduce returns the
rank's own partial) and run as rank 0 on weights where every other rank's shard is zero. Then the TP8 sum
equals rank 0's partial, and the output must match the usmith TP1 reference program on those weights
(the reference matches transformers, ``test_vision_golden.py``). This also checks that 2 blocks of nkilib
calls trace into one program (buffer and op names) and the export layout (``vision_export.kernel_weights``).
"""
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("nki", reason="needs NKI (the Neuron SDK, or the NKI CPU simulator)")
pytest.importorskip("nkilib.core.attention.attention_cte", reason="needs nkilib")

import ml_dtypes
import nki

from engines.qwen4_35b_a3b.kernels.vit_step import (
    INPUTS,
    encoder_source,
    load,
    weight_names,
)
from engines.qwen4_35b_a3b.vision_export import io_specs, kernel_weights
from usmith.models.vision import VisionConfig, build_encoder, pos_taps, rope_cos_sin
from usmith.runtime.executor import CpuExecutor

ROOT = Path(__file__).resolve().parents[3]
BF = ml_dtypes.bfloat16
TP = 8


def _rank0_only(cfg, W):
    """Zero every shard but rank 0's: q/k/v heads, proj rows, fc1 columns, fc2 rows, merger fc1/fc2."""
    W = {k: v.copy() for k, v in W.items()}
    D, s = cfg.hidden, cfg.shard(TP)
    hd = s["h"] * cfg.head_dim
    for i in range(cfg.depth):
        B = f"v{i}"
        W[f"{B}.qkv_w"].reshape(D, 3, D)[:, :, hd:] = 0
        W[f"{B}.qkv_b"].reshape(3, D)[:, hd:] = 0
        W[f"{B}.proj_w"][hd:] = 0
        W[f"{B}.fc1_w"][:, s["i"]:] = 0
        W[f"{B}.fc1_b"][s["i"]:] = 0
        W[f"{B}.fc2_w"][s["i"]:] = 0
    W["merger.fc1_w"][:, s["m"]:] = 0
    W["merger.fc1_b"][s["m"]:] = 0
    W["merger.fc2_w"][s["m"]:] = 0
    return W


@pytest.mark.parametrize(("fp32_ar", "rope_dtype"), [(True, "fp32"), (True, "bf16"), (False, "bf16")])
def test_vision_encode_entry_two_blocks(tmp_path, fp32_ar, rope_dtype):
    vc = dict(json.loads((ROOT / "campaigns/qwen4-35b-a3b-vision/vision_config.json").read_text())["vision_config"],
              depth=2)
    cfg = VisionConfig.from_hf({"vision_config": vc})
    gh = gw = 28
    n = gh * gw
    rng = np.random.default_rng(0)
    prog = build_encoder(cfg, (n,))
    W = {}
    for t in prog.tensors.values():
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
        W[t.name] = np.asarray(v, np.float32).astype(BF).astype(np.float32)
    W = _rank0_only(cfg, W)
    idx, pw = pos_taps(cfg, gh, gw)
    cos, sin = rope_cos_sin(cfg, gh, gw)
    pix = rng.normal(size=(n, cfg.patch_dim)).astype(BF).astype(np.float32)
    ins = {"pixels": pix, "pos_idx": idx, "pos_w": pw, "cos": cos, "sin": sin}
    want = CpuExecutor({"v": prog}, W).run("v", ins)["image_embeds"]

    specs, out_spec = io_specs(cfg, n, rope_dtype)
    dt = {"bf16": BF, "fp32": np.float32, "int32": np.int32}
    args = [np.ascontiguousarray(np.asarray(ins[s["name"]]).astype(dt[s["dtype"]])) for s in specs]
    kw = kernel_weights(cfg, W, TP, 0)
    assert set(kw) == set(weight_names(cfg.depth))
    args += [kw[k] for k in weight_names(cfg.depth)]
    assert [s["name"] for s in specs] == list(INPUTS)
    k = load(encoder_source(cfg.depth, n, cfg.out_hidden, sim=True, fp32_ar=fp32_ar), tmp_path / "q4_vision_sim.py")
    got = np.asarray(nki.simulate(k)(*args)).astype(np.float32)
    assert got.shape == tuple(out_spec["shape"]) == want.shape
    assert not np.isnan(got).any()
    rel = np.linalg.norm(got - want) / np.linalg.norm(want)
    assert rel <= 2e-2, rel
