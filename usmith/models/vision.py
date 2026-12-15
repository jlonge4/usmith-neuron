"""ViT image-encoder programs (the Qwen-VL family: Conv3d patch embed, learned position grid with bilinear
interpolation, 2D RoPE, pre-norm blocks with LayerNorm + GELU MLP, 2x2 patch merger to the text width).

One rank of one encoder layout, in the graph IR. All dimensions come from the checkpoint's
``vision_config`` (``VisionConfig.from_hf``); nothing here is one model's number.

Layout (``vision_tp``): ``cores`` NeuronCores run ``cores // vision_tp`` replicas of the encoder, each
sharded ``vision_tp`` ways. A replica owns whole images (``images_per_replica``). Inside a replica, heads
and the MLP and merger intermediates are split (column-parallel qkv / fc1, row-parallel proj / fc2, one
all-reduce after each row-parallel linear, bias added after it); patch embed, position grid and
LayerNorms are replicated. With more than one replica, the merged rows of every replica are all-gathered
so each text rank can splice every image (``gather``). ``vision_tp == cores`` is plain TP; ``vision_tp ==
1`` is one image per core, replicated weights.

Inputs (host-built, per replica, patches in spatial-merge-block order as the HF processor emits them):
``pixels`` [n, C*T*P*P], ``pos_idx`` / ``pos_w`` [n, 4] (bilinear taps into the position grid,
``pos_taps``), ``cos`` / ``sin`` [n, head_dim] fp32 (``rope_cos_sin``). Output ``image_embeds``
[n / merge**2, out_hidden].
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..graph.ir import Program
from ..kernels import vision as _vk  # noqa: F401  (registers the vision kernels)


@dataclass(frozen=True)
class VisionConfig:
    depth: int
    hidden: int
    heads: int
    intermediate: int
    patch_size: int
    temporal_patch_size: int
    in_channels: int
    spatial_merge_size: int
    out_hidden: int
    num_position_embeddings: int
    hidden_act: str
    rope_theta: float
    merger_act: str = "gelu"   # HF Qwen-VL mergers use nn.GELU() (erf), whatever hidden_act is
    eps: float = 1e-6

    @property
    def head_dim(self) -> int:
        return self.hidden // self.heads

    @property
    def patch_dim(self) -> int:
        return self.in_channels * self.temporal_patch_size * self.patch_size ** 2

    @property
    def merge_dim(self) -> int:
        return self.hidden * self.spatial_merge_size ** 2

    @property
    def grid_side(self) -> int:
        side = math.isqrt(self.num_position_embeddings)
        if side * side != self.num_position_embeddings:
            raise ValueError(f"num_position_embeddings={self.num_position_embeddings} is not a square grid")
        return side

    @classmethod
    def from_hf(cls, cfg) -> VisionConfig:
        """``cfg``: a config.json path or dir, a dict, or a transformers config; reads ``vision_config``."""
        if isinstance(cfg, (str, Path)):
            p = Path(cfg)
            data = json.loads((p / "config.json" if p.is_dir() else p).read_text())
        elif hasattr(cfg, "to_dict"):
            data = cfg.to_dict()
        else:
            data = dict(cfg)
        v = data.get("vision_config", data)
        if v.get("deepstack_visual_indexes"):
            raise NotImplementedError("deepstack mergers are not modelled; add them before entitling this encoder")
        rope = v.get("rope_parameters") or {}
        missing = [k for k in ("depth", "hidden_size", "num_heads", "intermediate_size", "patch_size",
                               "spatial_merge_size", "out_hidden_size", "num_position_embeddings", "hidden_act")
                   if k not in v]
        if missing:
            raise KeyError(f"vision_config lacks {missing}")
        theta = rope.get("rope_theta", v.get("rope_theta"))
        if theta is None:
            raise KeyError("vision_config has no rope_theta (rope_parameters.rope_theta)")
        return cls(depth=v["depth"], hidden=v["hidden_size"], heads=v["num_heads"],
                   intermediate=v["intermediate_size"], patch_size=v["patch_size"],
                   temporal_patch_size=v.get("temporal_patch_size", 1), in_channels=v.get("in_channels", 3),
                   spatial_merge_size=v["spatial_merge_size"], out_hidden=v["out_hidden_size"],
                   num_position_embeddings=v["num_position_embeddings"], hidden_act=v["hidden_act"],
                   rope_theta=float(theta))

    def shard(self, tp: int) -> dict:
        for what, n in (("heads", self.heads), ("intermediate", self.intermediate), ("merger", self.merge_dim)):
            if n % tp:
                raise ValueError(f"vision tp={tp} does not divide {what}={n}")
        return {"h": self.heads // tp, "i": self.intermediate // tp, "m": self.merge_dim // tp}


def images_per_replica(images: int, cores: int, vision_tp: int) -> int:
    if cores % vision_tp:
        raise ValueError(f"vision tp={vision_tp} does not divide cores={cores}")
    return -(-images // (cores // vision_tp))


def _declare(p: Program, cfg: VisionConfig, tp: int, dt: str) -> dict:
    s = cfg.shard(tp)
    D, hd = cfg.hidden, s["h"] * cfg.head_dim
    p.weight("patch_w", (cfg.patch_dim, D), dt)
    p.weight("patch_b", (D,), dt)
    p.weight("pos_table", (cfg.num_position_embeddings, D), dt)
    for i in range(cfg.depth):
        B = f"v{i}"
        for nm in ("norm1", "norm2"):
            p.weight(f"{B}.{nm}_w", (D,), dt)
            p.weight(f"{B}.{nm}_b", (D,), dt)
        p.weight(f"{B}.qkv_w", (D, 3 * hd), dt)
        p.weight(f"{B}.qkv_b", (3 * hd,), dt)
        p.weight(f"{B}.proj_w", (hd, D), dt)
        p.weight(f"{B}.proj_b", (D,), dt)
        p.weight(f"{B}.fc1_w", (D, s["i"]), dt)
        p.weight(f"{B}.fc1_b", (s["i"],), dt)
        p.weight(f"{B}.fc2_w", (s["i"], D), dt)
        p.weight(f"{B}.fc2_b", (D,), dt)
    p.weight("merger.norm_w", (D,), dt)
    p.weight("merger.norm_b", (D,), dt)
    p.weight("merger.fc1_w", (cfg.merge_dim, s["m"]), dt)
    p.weight("merger.fc1_b", (s["m"],), dt)
    p.weight("merger.fc2_w", (s["m"], cfg.out_hidden), dt)
    p.weight("merger.fc2_b", (cfg.out_hidden,), dt)
    return s


def _row_parallel(p: Program, x: str, w: str, b: str, res: str | None, tp: int, name: str,
                  output: str | None = None) -> str:
    (y,) = p.call("linear", [x, w], name=f"{name}", label=name.rsplit(".", 1)[-1])
    if tp > 1:
        (y,) = p.call("all_reduce", [y], name=f"{name}_ar", world=tp)
    named = {"outs": [output], "out_kinds": ["output"]} if output else {}
    (out,) = p.call("bias_residual", [y, b] + ([res] if res else []), name=f"{name}_bias", **named)
    return out


def build_encoder(cfg: VisionConfig, seq_lens: tuple[int, ...], vision_tp: int = 1, replicas: int = 1,
                  dtype: str = "bf16") -> Program:
    """One rank of one replica encoding ``seq_lens`` (patches per image, each a multiple of merge**2)."""
    n = int(sum(seq_lens))
    m2 = cfg.spatial_merge_size ** 2
    if any(L % m2 for L in seq_lens):
        raise ValueError(f"every image's patch count must be a multiple of {m2}: {seq_lens}")
    tp = vision_tp
    p = Program(f"vision.N{n}.tp{tp}x{replicas}", "vision",
                {"patches": n, "images": len(seq_lens), "tp": tp, "replicas": replicas})
    s = _declare(p, cfg, tp, dtype)
    p.input("pixels", (n, cfg.patch_dim), dtype)
    p.input("pos_idx", (n, 4), "int32")
    p.input("pos_w", (n, 4), "fp32")
    p.input("cos", (n, cfg.head_dim), "fp32")
    p.input("sin", (n, cfg.head_dim), "fp32")
    (x,) = p.call("linear_bias", ["pixels", "patch_w", "patch_b"], name="patch_embed", label="patch_embed")
    (x,) = p.call("pos_embed_add", [x, "pos_table", "pos_idx", "pos_w"], name="pos_embed")
    for i in range(cfg.depth):
        B = f"v{i}"
        (h,) = p.call("layernorm", [x, f"{B}.norm1_w", f"{B}.norm1_b"], name=f"{B}.norm1", eps=cfg.eps)
        (qkv,) = p.call("linear_bias", [h, f"{B}.qkv_w", f"{B}.qkv_b"], name=f"{B}.qkv", label="qkv")
        (a,) = p.call("vit_attention", [qkv, "cos", "sin"], name=f"{B}.attn", heads=s["h"],
                      head_dim=cfg.head_dim, seq_lens=tuple(int(L) for L in seq_lens))
        x = _row_parallel(p, a, f"{B}.proj_w", f"{B}.proj_b", x, tp, f"{B}.proj")
        (h,) = p.call("layernorm", [x, f"{B}.norm2_w", f"{B}.norm2_b"], name=f"{B}.norm2", eps=cfg.eps)
        (u,) = p.call("linear_bias", [h, f"{B}.fc1_w", f"{B}.fc1_b"], name=f"{B}.fc1", label="fc1",
                      act=cfg.hidden_act)
        x = _row_parallel(p, u, f"{B}.fc2_w", f"{B}.fc2_b", x, tp, f"{B}.fc2")
    (h,) = p.call("layernorm", [x, "merger.norm_w", "merger.norm_b"], name="merger.norm", eps=cfg.eps)
    (h,) = p.call("merge_rows", [h], name="merger.merge", merge=cfg.spatial_merge_size)
    (u,) = p.call("linear_bias", [h, "merger.fc1_w", "merger.fc1_b"], name="merger.fc1", label="merger_fc1",
                  act=cfg.merger_act)
    if replicas > 1:
        # Each replica's merged rows go to every text rank (the all-gather concatenates the last dim: the
        # bytes are those of [replicas * rows, out_hidden]).
        out = _row_parallel(p, u, "merger.fc2_w", "merger.fc2_b", None, tp, "merger.fc2")
        p.call("all_gather", [out], name="gather", world=replicas, outs=["image_embeds"], out_kinds=["output"])
    else:
        _row_parallel(p, u, "merger.fc2_w", "merger.fc2_b", None, tp, "merger.fc2", output="image_embeds")
    return p


def build_layout(cfg: VisionConfig, patches_per_image: int, images: int, cores: int, vision_tp: int,
                 dtype: str = "bf16") -> Program:
    """The busiest rank's program when ``cores`` NeuronCores encode ``images`` equal images."""
    k = images_per_replica(images, cores, vision_tp)
    return build_encoder(cfg, (patches_per_image,) * k, vision_tp, cores // vision_tp, dtype)


# ------------------------------------------------------------------ host-side inputs and weight sharding
def merge_order(grid_h: int, grid_w: int, merge: int) -> tuple[np.ndarray, np.ndarray]:
    """(row, col) of each patch in spatial-merge-block order (the HF processor's patch order)."""
    r, c = np.meshgrid(np.arange(grid_h), np.arange(grid_w), indexing="ij")
    shape = (grid_h // merge, merge, grid_w // merge, merge)
    return (r.reshape(shape).transpose(0, 2, 1, 3).ravel(), c.reshape(shape).transpose(0, 2, 1, 3).ravel())


def rope_cos_sin(cfg: VisionConfig, grid_h: int, grid_w: int) -> tuple[np.ndarray, np.ndarray]:
    """Axial 2D RoPE: head_dim/4 frequencies on the row, the same on the column, the pair repeated once."""
    r, c = merge_order(grid_h, grid_w, cfg.spatial_merge_size)
    half = cfg.head_dim // 2
    inv = 1.0 / (cfg.rope_theta ** (np.arange(0, half, 2, dtype=np.float64) / half))
    f = np.concatenate([r[:, None] * inv, c[:, None] * inv], axis=1)
    f = np.concatenate([f, f], axis=1)
    return np.cos(f).astype(np.float32), np.sin(f).astype(np.float32)


def pos_taps(cfg: VisionConfig, grid_h: int, grid_w: int) -> tuple[np.ndarray, np.ndarray]:
    """Bilinear (align_corners) taps of each patch into the square learned grid: idx [n, 4], w [n, 4]."""
    side = cfg.grid_side
    r, c = merge_order(grid_h, grid_w, cfg.spatial_merge_size)

    def axis(i, size):
        src = i * (side - 1) / max(size - 1, 1)
        lo = np.floor(src).astype(np.int64)
        t = src - lo
        return np.stack([lo, np.minimum(lo + 1, side - 1)], 1), np.stack([1 - t, t], 1)

    (hi, hw), (wi, ww) = axis(r, grid_h), axis(c, grid_w)
    idx = (hi[:, :, None] * side + wi[:, None, :]).reshape(-1, 4)
    w = (hw[:, :, None] * ww[:, None, :]).reshape(-1, 4)
    return idx.astype(np.int32), w.astype(np.float32)


def shard_weights(cfg: VisionConfig, full: dict, tp: int, rank: int) -> dict:
    """Rank ``rank``'s weights from full (tp=1) weights. qkv columns: the rank's q heads, k heads, v heads."""
    s = cfg.shard(tp)
    hd = s["h"] * cfg.head_dim
    D = cfg.hidden
    out = dict(full)

    def cols(a, k):
        return a[..., rank * k:(rank + 1) * k]

    for i in range(cfg.depth):
        B = f"v{i}"
        w = full[f"{B}.qkv_w"].reshape(D, 3, D)
        out[f"{B}.qkv_w"] = cols(w, hd).reshape(D, 3 * hd)
        out[f"{B}.qkv_b"] = cols(full[f"{B}.qkv_b"].reshape(3, D), hd).reshape(3 * hd)
        out[f"{B}.proj_w"] = full[f"{B}.proj_w"][rank * hd:(rank + 1) * hd]
        out[f"{B}.fc1_w"], out[f"{B}.fc1_b"] = cols(full[f"{B}.fc1_w"], s["i"]), cols(full[f"{B}.fc1_b"], s["i"])
        out[f"{B}.fc2_w"] = full[f"{B}.fc2_w"][rank * s["i"]:(rank + 1) * s["i"]]
    out["merger.fc1_w"], out["merger.fc1_b"] = cols(full["merger.fc1_w"], s["m"]), cols(full["merger.fc1_b"], s["m"])
    out["merger.fc2_w"] = full["merger.fc2_w"][rank * s["m"]:(rank + 1) * s["m"]]
    return out
