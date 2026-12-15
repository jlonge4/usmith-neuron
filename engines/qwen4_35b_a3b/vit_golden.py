r"""Transformers golden for the Qwen4 vision encoder: random weights, ``Qwen4MoeVisionModel`` fp32 output.

    python -m engines.qwen4_35b_a3b.vit_golden <out.npz> [--depth N] [--grids 28x28,16x20] [--seed S]

Builds ``Qwen4MoeVisionModel`` from the campaign's ``vision_config.json`` (``--depth`` overrides the block
count) with random weights rounded to bf16, so the bf16 kernels and the fp32 golden share the same
weights. Writes the program weights (``hf_map.vision_full_weights``, bf16 as uint16), the program inputs
for the given image grids (patches in merge-block order, as the processor emits them), and the
transformers output in fp32 (and in bf16, for context). ``vit_sim`` reads the file in the NKI venv.
Needs torch and transformers with ``qwen4_moe``; no checkpoint weights are read.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import ml_dtypes
import numpy as np
import torch
from transformers.models.qwen4_moe import modeling_qwen4_moe as qm
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeVisionConfig

from engines.qwen4_35b_a3b.hf_map import vision_full_weights
from usmith.models.vision import VisionConfig, pos_taps, rope_cos_sin

CAMPAIGN_CFG = Path(__file__).resolve().parents[2] / "campaigns" / "qwen4-35b-a3b-vision" / "vision_config.json"


def hf_model(vc: dict, seed: int, bf16_weights: bool = False):
    """Random-weight ``Qwen4MoeVisionModel`` (fp32, eager attention). Biases, norms and the position table
    get non-trivial values so every term shows."""
    torch.manual_seed(seed)
    cfg = Qwen4MoeVisionConfig(**{k: v for k, v in vc.items() if k != "model_type"})
    cfg._attn_implementation = "eager"
    m = qm.Qwen4MoeVisionModel(cfg).eval().float()
    with torch.no_grad():
        for name, p in m.named_parameters():
            if name.endswith("bias"):
                p.normal_(0, 0.1)
            elif "norm" in name:
                p.copy_(1 + 0.1 * torch.randn_like(p))
            elif name == "pos_embed.weight":
                p.normal_(0, 0.5)
            else:
                p.normal_(0, p[0].numel() ** -0.5)
            if bf16_weights:
                p.copy_(p.to(torch.bfloat16).float())
    return m


def program_inputs(cfg: VisionConfig, grids, rng):
    """Random patches plus the host-built position taps and RoPE tables, images concatenated."""
    pix, idx, pw, cos, sin = [], [], [], [], []
    for gh, gw in grids:
        pix.append(rng.normal(size=(gh * gw, cfg.patch_dim)).astype(np.float32))
        i, w = pos_taps(cfg, gh, gw)
        c, s = rope_cos_sin(cfg, gh, gw)
        idx.append(i), pw.append(w), cos.append(c), sin.append(s)
    cat = np.concatenate
    return {"pixels": cat(pix), "pos_idx": cat(idx), "pos_w": cat(pw), "cos": cat(cos), "sin": cat(sin)}


def run_hf(m, pixels: np.ndarray, grids, dtype=torch.float32) -> np.ndarray:
    grid_thw = torch.tensor([[1, gh, gw] for gh, gw in grids])
    with torch.no_grad():
        return m(torch.from_numpy(pixels).to(dtype), grid_thw).pooler_output.float().numpy()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out")
    ap.add_argument("--depth", type=int, default=None)
    ap.add_argument("--grids", default="28x28", help="comma-separated HxW patch grids, e.g. 28x28,16x20")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    vc = json.loads(CAMPAIGN_CFG.read_text())["vision_config"]
    if a.depth is not None:
        vc = dict(vc, depth=a.depth)
    grids = [tuple(int(v) for v in g.split("x")) for g in a.grids.split(",")]
    cfg = VisionConfig.from_hf({"vision_config": vc})
    m = hf_model(vc, a.seed, bf16_weights=True)
    ins = program_inputs(cfg, grids, np.random.default_rng(a.seed + 1))
    ins["pixels"] = ins["pixels"].astype(ml_dtypes.bfloat16).astype(np.float32)
    hf = run_hf(m, ins["pixels"], grids)
    W = vision_full_weights(m.state_dict(), cfg)
    hf_bf16 = run_hf(m.to(torch.bfloat16), ins["pixels"], grids, torch.bfloat16)  # context: bf16 HF vs fp32
    z = {f"cfg.{k}": np.asarray(v) for k, v in cfg.__dict__.items()}
    z |= {f"w.{k}": np.asarray(v, np.float32).astype(ml_dtypes.bfloat16).view(np.uint16) for k, v in W.items()}
    z |= {f"in.{k}": v for k, v in ins.items()}
    z["lens"] = np.array([gh * gw for gh, gw in grids])
    z["hf_out"] = hf
    z["hf_bf16_out"] = hf_bf16
    np.savez(a.out, **z)  # ty: ignore[invalid-argument-type]
    print(f"wrote {a.out}: depth {cfg.depth}, grids {grids}, output {hf.shape}")


if __name__ == "__main__":
    main()
