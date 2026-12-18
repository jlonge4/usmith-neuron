"""MXFP4 weight layout for the trn3 expert kernels (kernels/experts_mx.py), from the checkpoint format.

The checkpoint's routed experts are OCP MXFP4 already: e2m1 values packed two per byte along the input
dimension K (low nibble first), one e8m0 scale per 32 inputs. ``nc_matmul_mx`` takes the same format:
``float4_e2m1fn_x4`` packs four inputs per 16-bit word as ``c0 | c1 << 4 | c2 << 8 | c3 << 12``, so the
checkpoint bytes read as little-endian uint16 ARE the x4 words, and the e8m0 scales are used unchanged.
Nothing is requantized (the trn2 path requantizes to e4m3 per output channel, export.requant_rows).

Device layout of one [N, K] weight (output rows N, inputs K), K cut into contraction tiles
(``k_tiles``): tile t covers inputs ``base_t .. base_t + 4 * P_t`` on partitions ``0 .. P_t``, partition p
holding inputs ``base_t + 4p .. + 4``; a 32-input scale group is 8 partitions.

* data  ``[128, T, N]`` uint16 (x4 words), partitions >= P_t of tile t zero;
* scale ``[16, T, N]`` uint8 (e8m0 bits), row g of tile t = group of partitions 8g .. 8g + 8, i.e. inputs
  ``base_t + 32g .. + 32``; rows >= P_t / 8 zero. The kernel places rows 4q .. 4q + 4 at SBUF partitions
  32q .. 32q + 4 (the quadrant layout nc_matmul_mx reads).
"""
from __future__ import annotations

import numpy as np

MX_GROUP = 32  # inputs per e8m0 scale
TILE_P = (128, 64, 32)  # contraction partitions nc_matmul_mx accepts


def k_tiles(k: int):
    """Contraction tiles ``(base, partitions)`` covering K inputs: 512-input tiles, then 64 / 32
    partition tails (K a multiple of 128)."""
    assert k > 0 and k % 128 == 0, f"K = {k}: a multiple of 128 (32 partitions x 4 inputs)"
    out, base = [], 0
    for p in TILE_P:
        while k - base >= 4 * p:
            out.append((base, p))
            base += 4 * p
    assert base == k
    return out


def mx_pack(w_bytes: np.ndarray, scale_bits: np.ndarray):
    """One checkpoint weight -> device layout. w_bytes [N, K / 2] uint8 (two e2m1 codes per byte, low
    nibble first), scale_bits [N, K / 32] uint8 (e8m0). Returns (data [128, T, N] uint16,
    scale [16, T, N] uint8)."""
    w_bytes = np.ascontiguousarray(w_bytes).view(np.uint8)
    scale_bits = np.ascontiguousarray(scale_bits).view(np.uint8)
    n, kh = w_bytes.shape
    k = 2 * kh
    assert scale_bits.shape == (n, k // MX_GROUP), (scale_bits.shape, n, k)
    words = w_bytes.view("<u2")  # [N, K / 4]
    tiles = k_tiles(k)
    data = np.zeros((128, len(tiles), n), np.uint16)
    scale = np.zeros((16, len(tiles), n), np.uint8)
    for t, (base, p) in enumerate(tiles):
        data[:p, t] = words[:, base // 4:base // 4 + p].T
        scale[:p // 8, t] = scale_bits[:, base // MX_GROUP:base // MX_GROUP + p // 8].T
    return data, scale


def mx_pack_experts(w1, s1, w3, s3, w2, s2):
    """One expert's checkpoint tensors (w1 / w3 [I, H / 2], w2 [H, I / 2] bytes; scales [., . / 32]) ->
    (w13 [128, T_H, 2I], w13_s [16, T_H, 2I], w2 [128, T_I, H], w2_s [16, T_I, H]): gate columns 0 .. I,
    up columns I .. 2I."""
    w13, w13_s = mx_pack(np.concatenate([w1, w3], 0), np.concatenate([s1, s3], 0))
    w2d, w2_s = mx_pack(w2, s2)
    return w13, w13_s, w2d, w2_s
