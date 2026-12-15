r"""Run the Qwen4 vision encoder on the TP8 per-rank NKI kernels (``kernels/vit.py``) in ``nki.simulate``.

    python -m engines.qwen4_35b_a3b.vit_sim <golden.npz> [--blocks N] [--tp 8]

``golden.npz`` comes from ``engines.qwen4_35b_a3b.vit_golden`` (run in the golden venv). It holds the full
(TP1) program weights mapped from the HF state dict, the program inputs, the image lengths, and the
transformers ``Qwen4MoeVisionModel`` output. This prints the relative error of the simulated encoder vs
the transformers output and vs the usmith reference program (fp32) on the same weights.

Same structure as the step: every rank returns a partial, the partials are summed (the all-reduce), and
the residual is added and rounded to bf16 on the host. Patch embed and the position embedding
(``k_embed``) are replicated, so they run once. Several images are packed and padded to a multiple of 128.
Needs NKI (or its CPU simulator) and nkilib.
"""
from __future__ import annotations

import argparse
import os
import time

import ml_dtypes
import numpy as np

os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "1")

import nki
from nkilib.core.utils.common_types import ActFnType, NormType

from engines.qwen4_35b_a3b.kernels.vit import (
    fold_q_scale,
    k_attn,
    k_embed,
    k_merger,
    pad_len,
)
from engines.qwen4_35b_a3b.kernels.vit_mlp import mlp
from usmith.kernels import vision as _vk  # noqa: F401
from usmith.models.vision import VisionConfig, build_encoder, shard_weights
from usmith.runtime.executor import CpuExecutor

BF = ml_dtypes.bfloat16


def bf(x):
    return np.ascontiguousarray(np.asarray(x, np.float32).astype(BF))


def f32(x):
    return np.asarray(x).astype(np.float32)


def rank_weights(cfg: VisionConfig, W: dict, tp: int, blocks: int) -> list[dict]:
    """Per-rank kernel operands: bf16, q columns pre-scaled, row-parallel biases on rank 0 only."""
    hr, d, D = cfg.shard(tp)["h"], cfg.head_dim, cfg.hidden
    out = []
    for r in range(tp):
        s = shard_weights(cfg, W, tp, r)
        k = {}
        for i in range(blocks):
            B = f"v{i}"
            wq, bq = fold_q_scale(s[f"{B}.qkv_w"], s[f"{B}.qkv_b"], hr, d)
            k[f"{B}.qkv_w"], k[f"{B}.qkv_b"] = bf(wq), bf(bq)[None]
            for nm in ("norm1_w", "norm1_b", "norm2_w", "norm2_b", "fc1_b"):
                k[f"{B}.{nm}"] = bf(s[f"{B}.{nm}"])[None]
            for nm in ("proj_w", "fc1_w", "fc2_w"):
                k[f"{B}.{nm}"] = bf(s[f"{B}.{nm}"])
            for nm in ("proj_b", "fc2_b"):
                k[f"{B}.{nm}"] = bf(s[f"{B}.{nm}"] if r == 0 else np.zeros(D))[None]
        for nm in ("norm_w", "norm_b", "fc1_b"):
            k[f"merger.{nm}"] = bf(s[f"merger.{nm}"])[None]
        for nm in ("fc1_w", "fc2_w"):
            k[f"merger.{nm}"] = bf(s[f"merger.{nm}"])
        k["merger.fc2_b"] = bf(s["merger.fc2_b"] if r == 0 else np.zeros(cfg.out_hidden))[None]
        out.append(k)
    return out


def encode(cfg: VisionConfig, W: dict, ins: dict, lens: list[int], tp: int = 8, blocks: int | None = None,
           log=None) -> np.ndarray:
    """image_embeds [n / merge^2, out_hidden] fp32 from the simulated per-rank kernels."""
    blocks = cfg.depth if blocks is None else blocks
    hr, d, D = cfg.shard(tp)["h"], cfg.head_dim, cfg.hidden
    n = sum(lens)
    packed = len(lens) > 1
    S = pad_len(n) if packed else n
    ks = rank_weights(cfg, W, tp, blocks)

    x0 = nki.simulate(k_embed)(bf(ins["pixels"]), bf(W["patch_w"]), bf(W["patch_b"])[None], bf(W["pos_table"]),
                               np.ascontiguousarray(ins["pos_idx"], np.int32),
                               np.ascontiguousarray(ins["pos_w"], np.float32))
    x = np.zeros((S, D), np.float32)
    x[:n] = f32(bf(x0))
    cos, sin = np.ones((S, d), np.float32), np.zeros((S, d), np.float32)
    cos[:n], sin[:n] = ins["cos"], ins["sin"]
    cos, sin = bf(cos)[None], bf(sin)[None]
    lo, hi = np.zeros(S, np.int32), np.zeros(S, np.int32)
    lo[:n] = np.concatenate([np.full(L, s0) for L, s0 in zip(lens, np.cumsum([0] + lens[:-1]))])
    hi[:n] = lo[:n] + np.concatenate([np.full(L, L) for L in lens])
    bmin = np.ascontiguousarray(np.broadcast_to(lo[None, :, None], (hr, S, 1)))
    bmax = np.ascontiguousarray(np.broadcast_to(hi[None, :, None], (hr, S, 1)))

    for i in range(blocks):
        t0 = time.time()
        B = f"v{i}"
        xb = bf(x)[None]
        part = sum(f32(nki.simulate(k_attn)(xb, k[f"{B}.qkv_w"], k[f"{B}.qkv_b"], k[f"{B}.norm1_w"],
                                            k[f"{B}.norm1_b"], cos, sin, bmin, bmax, k[f"{B}.proj_w"],
                                            k[f"{B}.proj_b"], heads=hr, d=d, packed=packed))[0] for k in ks)
        x = f32(bf(x + part))
        xb = bf(x)[None]
        part = sum(f32(nki.simulate(mlp)(
            xb, k[f"{B}.fc1_w"], k[f"{B}.fc1_w"], k[f"{B}.fc2_w"], normalization_weights_tensor=k[f"{B}.norm2_w"],
            normalization_bias_tensor=k[f"{B}.norm2_b"], up_proj_bias_tensor=k[f"{B}.fc1_b"],
            down_proj_bias_tensor=k[f"{B}.fc2_b"], activation_fn=ActFnType.GELU_Tanh_Approx,
            normalization_type=NormType.LAYER_NORM, skip_gate_proj=True, force_cte_mode=True,
            eps=cfg.eps)[0])[0] for k in ks)
        x = f32(bf(x + part))
        if log:
            log(f"block {i}: {time.time() - t0:.1f}s")
    xm = bf(x[:n])
    rows = n // cfg.spatial_merge_size ** 2
    return sum(f32(nki.simulate(k_merger)(xm, k["merger.norm_w"], k["merger.norm_b"], k["merger.fc1_w"],
                                          k["merger.fc1_b"], k["merger.fc2_w"], k["merger.fc2_b"])
                   ).reshape(rows, cfg.out_hidden) for k in ks)


def reference(cfg: VisionConfig, W: dict, ins: dict, lens: list[int], blocks: int) -> np.ndarray:
    """The usmith TP1 reference program with the first ``blocks`` blocks, fp32."""
    c = VisionConfig(**{**cfg.__dict__, "depth": blocks})
    return CpuExecutor({"v": build_encoder(c, lens)}, W).run("v", ins)["image_embeds"]


def load(path: str):
    z = np.load(path, allow_pickle=False)
    cfg = VisionConfig(**{k: (v.item() if v.ndim == 0 else v) for k, v in
                          ((k[4:], z[k]) for k in z.files if k.startswith("cfg."))})
    W = {k[2:]: f32(z[k].view(BF)) if z[k].dtype == np.uint16 else z[k] for k in z.files if k.startswith("w.")}
    ins = {k[3:]: z[k] for k in z.files if k.startswith("in.")}
    return cfg, W, ins, [int(v) for v in z["lens"]], z["hf_out"], z["hf_bf16_out"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("golden")
    ap.add_argument("--blocks", type=int, default=None, help="default: all blocks in the golden")
    ap.add_argument("--tp", type=int, default=8)
    a = ap.parse_args(argv)
    cfg, W, ins, lens, hf, hf_bf16 = load(a.golden)
    blocks = cfg.depth if a.blocks is None else a.blocks
    if blocks != cfg.depth:
        raise SystemExit(f"the golden's transformers output is for {cfg.depth} blocks; pass --blocks {cfg.depth}")
    t0 = time.time()
    got = encode(cfg, W, ins, lens, a.tp, blocks, log=print)
    ref = reference(cfg, W, ins, lens, blocks)

    def rel(u, v):
        return float(np.linalg.norm(u - v) / np.linalg.norm(v))

    print(f"lens {lens} blocks {blocks} tp {a.tp}: {time.time() - t0:.0f}s")
    print(f"rel vs transformers {rel(got, hf):.3e}; vs usmith reference {rel(got, ref):.3e}; "
          f"reference vs transformers {rel(ref, hf):.3e}; max abs {np.abs(got - hf).max():.3e}")
    print(f"context: transformers bf16 vs fp32 {rel(hf_bf16, hf):.3e}")


if __name__ == "__main__":
    main()
