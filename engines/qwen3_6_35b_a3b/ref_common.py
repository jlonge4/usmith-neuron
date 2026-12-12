"""Shared torch helpers for the Qwen3.6-35B-A3B CPU goldens."""
from __future__ import annotations

import torch


def rmsnorm_1p(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """Qwen3.5 RMSNorm: x * rsqrt(mean(x^2)+eps) * (1 + w)."""
    x = x.float()
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return y * (1.0 + w.float())


def rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """The Gated DeltaNet output norm (no weight offset)."""
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w.float()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat([-x[..., h:], x[..., :h]], dim=-1)


def rope_cos_sin(positions: torch.Tensor, rot: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / (theta ** (torch.arange(0, rot, 2, dtype=torch.float64) / rot))
    f = positions.double()[:, None] * inv[None, :]
    # transformers' text rotary duplicates the half-width frequencies (recomposition_frequencies
    # cats freqs to itself), so cos/sin span the full rotary width and rotate_half pairs the halves.
    c, s = f.cos().float(), f.sin().float()
    return torch.cat([c, c], dim=-1), torch.cat([s, s], dim=-1)


def apply_partial_rope(x: torch.Tensor, positions: torch.Tensor, rot: int, theta: float) -> torch.Tensor:
    """Rotate the first ``rot`` dims of the last axis (x is [n, heads, d])."""
    cos, sin = rope_cos_sin(positions, rot, theta)
    cos, sin = cos[:, None, :], sin[:, None, :]
    rot_part = x[..., :rot]
    rot_part = rot_part * cos + rotate_half(rot_part) * sin
    return torch.cat([rot_part, x[..., rot:]], dim=-1)


def silu(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)
