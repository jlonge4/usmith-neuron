"""Transformers golden for the Qwen4 vision encoder: ``Qwen4MoeVisionModel`` (random weights, fp32) vs the
usmith encoder program (``usmith.models.vision.build_encoder``) run by the CPU executor on the weights that
``hf_map.vision_full_weights`` maps from the HF state dict, at TP1 and at TP4 (ranks combined by their
all-reduces).

Needs torch and transformers with ``qwen4_moe`` (the golden venv); skips without them. The full-size test
uses the checkpoint's ``vision_config.json`` with 2 blocks; the small one uses all of a small config.
"""
import json

import numpy as np
import pytest

pytest.importorskip("torch", reason="needs torch (golden venv)")
pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe",
                    reason="needs transformers with qwen4_moe (golden venv)")

from engines.qwen4_35b_a3b.hf_map import vision_full_weights
from engines.qwen4_35b_a3b.vit_golden import (
    CAMPAIGN_CFG,
    hf_model,
    program_inputs,
    run_hf,
)
from usmith.kernels import registry
from usmith.kernels import vision as _vk  # noqa: F401
from usmith.models.vision import VisionConfig, build_encoder, shard_weights
from usmith.runtime.executor import CpuExecutor


def _run_tp(cfg, W, lens, ins, tp):
    """TP1 through the CPU executor; TP>1 runs the ranks in lockstep, an all_reduce summing their inputs."""
    if tp == 1:
        return CpuExecutor({"v": build_encoder(cfg, lens)}, W).run("v", ins)["image_embeds"]
    progs = [build_encoder(cfg, lens, vision_tp=tp) for _ in range(tp)]
    envs = [{**shard_weights(cfg, W, tp, r), **ins} for r in range(tp)]
    for nodes in zip(*(p.nodes for p in progs)):
        if nodes[0].kernel == "all_reduce":
            tot = sum(env[n.reads[0]] for env, n in zip(envs, nodes))
            for env, n in zip(envs, nodes):
                env[n.writes[0]] = tot
            continue
        for env, n in zip(envs, nodes):
            env.update(zip(n.writes, registry.get(n.kernel).ref(n.attrs, [env[r] for r in n.reads], [])))
    return envs[0]["image_embeds"]


def _check(vc, grids, depth, tps, seed=0):
    vc = dict(vc, depth=depth)
    m = hf_model(vc, seed)
    cfg = VisionConfig.from_hf({"vision_config": vc})
    W = vision_full_weights(m.state_dict(), cfg)
    W = {k: np.asarray(v, np.float32) for k, v in W.items()}
    ins = program_inputs(cfg, grids, np.random.default_rng(seed + 1))
    want = run_hf(m, ins["pixels"], grids)
    lens = [gh * gw for gh, gw in grids]
    for tp in tps:
        got = _run_tp(cfg, W, lens, ins, tp)
        assert got.shape == want.shape
        rel = np.linalg.norm(got - want) / np.linalg.norm(want)
        assert rel < 2e-5, (tp, rel)  # measured 6e-7 to 2.5e-6; erf -> tanh in the merger gives 2e-4


def test_small_config_matches_transformers():
    vc = {"model_type": "qwen4_moe_vision", "hidden_size": 64, "num_heads": 4, "intermediate_size": 96,
              "hidden_act": "gelu_pytorch_tanh", "in_channels": 3, "patch_size": 4, "temporal_patch_size": 2,
              "spatial_merge_size": 2, "out_hidden_size": 80, "num_position_embeddings": 64,
              "rope_parameters": {"rope_type": "axial", "rope_theta": 10000.0}}
    _check(vc, [(8, 8), (4, 6), (10, 12)], depth=3, tps=(1, 2, 4))


def test_checkpoint_config_two_blocks_matches_transformers():
    vc = json.loads(CAMPAIGN_CFG.read_text())["vision_config"]
    _check(vc, [(28, 28), (16, 20)], depth=2, tps=(1, 8))
