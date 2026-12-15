"""Host side of image prompts for the Qwen4 text programs: M-RoPE positions and the encoder-cache splice map.

* ``rope_index`` is transformers' ``Qwen4MoeModel.get_rope_index`` for images: text tokens get the same
  position on the three axes (T, H, W) and count up; the tokens of one image (a run of ``IMAGE_TOKEN``) get
  (start, start + row, start + col) on the merged grid, and the text after it continues from the run's
  max + 1. ``delta`` = max + 1 - len: a decode token at cache position p has rope position p + delta on
  all three axes.
* ``freq_axis`` is the text rotary's interleaved layout (``Qwen4MoeTextRotaryEmbedding.
  recomposition_frequencies``, ``mrope_interleaved``): frequency j takes its angle from axis H when
  j % 3 == 1 and j < 3 * section[1], from W when j % 3 == 2 and j < 3 * section[2], else from T.
* ``rope_rows`` builds a step's cos or sin rows [rows, n_freq] from the engine's 1-D table
  (``cos_table`` [max_pos, n_freq], the same table the text programs gather from): row r, column j is
  ``table[pos3[freq_axis[j], r], j]``. Text rows (three equal positions) give exactly the table row.
* ``image_slots`` maps each prompt position to its row in the encoder cache (``enc_cache`` [rows, D]),
  and every other position to ``oob`` (the cache's row count: the splice skips out-of-range rows).

NumPy only; the Rust engine has the same functions (``rust/usmith-serve/src/mrope.rs``).
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

IMAGE_TOKEN, VISION_START, VISION_END = 248056, 248053, 248054
MROPE_SECTION = (11, 11, 10)


def image_runs(ids, image_token: int = IMAGE_TOKEN) -> list[tuple[int, int]]:
    """(start, end) of every maximal run of ``image_token`` in ``ids``."""
    ids = np.asarray(ids)
    runs, i, n = [], 0, len(ids)
    while i < n:
        if ids[i] == image_token:
            j = i
            while j < n and ids[j] == image_token:
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1
    return runs


def rope_index(ids, grids: Sequence[Sequence[int]], image_token: int = IMAGE_TOKEN,
               merge: int = 2) -> tuple[np.ndarray, int]:
    """(positions [3, T] int64, delta) for one prompt. ``grids``: (t, h, w) patch grid of each image in order."""
    ids = np.asarray(ids)
    runs = image_runs(ids, image_token)
    if len(runs) != len(grids):
        raise ValueError(f"{len(runs)} image placeholder runs but {len(grids)} image grids")
    out = np.zeros((3, len(ids)), np.int64)
    cur, prev = 0, 0
    for (s, e), (t, h, w) in zip(runs, grids):
        gh, gw = h // merge, w // merge
        if e - s != t * gh * gw:
            raise ValueError(f"image run of {e - s} tokens at {s}, grid {(t, h, w)} needs {t * gh * gw}")
        out[:, prev:s] = cur + np.arange(s - prev)
        cur += s - prev
        tt, hh, ww = np.meshgrid(np.arange(t), np.arange(gh), np.arange(gw), indexing="ij")
        out[0, s:e] = tt.ravel() + cur
        out[1, s:e] = hh.ravel() + cur
        out[2, s:e] = ww.ravel() + cur
        cur = int(out[:, s:e].max()) + 1  # ty: ignore[invalid-argument-type]
        prev = e
    out[:, prev:] = cur + np.arange(len(ids) - prev)
    delta = int(out.max()) + 1 - len(ids) if len(ids) else 0  # ty: ignore[invalid-argument-type]
    return out, delta


def freq_axis(n_freq: int, section: Sequence[int] = MROPE_SECTION) -> np.ndarray:
    """Axis (0 T, 1 H, 2 W) each of the ``n_freq`` rotary frequencies takes its angle from."""
    if sum(section) != n_freq:
        raise ValueError(f"mrope_section {tuple(section)} does not sum to {n_freq} frequencies")
    ax = np.zeros(n_freq, np.int64)
    for dim in (1, 2):
        ax[dim:section[dim] * 3:3] = dim
    return ax


def rope_rows(table: np.ndarray, pos3: np.ndarray, section: Sequence[int] = MROPE_SECTION) -> np.ndarray:
    """Rows [rows, n_freq] of ``table`` [max_pos, n_freq] at M-RoPE positions ``pos3`` [3, rows]."""
    table = np.asarray(table)
    n_freq = table.shape[1]
    ax = freq_axis(n_freq, section)
    pos3 = np.asarray(pos3, np.int64)
    return table[pos3[ax].T, np.arange(n_freq)[None, :]]


def image_slots(ids, offsets: Sequence[int], oob: int, image_token: int = IMAGE_TOKEN) -> np.ndarray:
    """Encoder-cache row of every prompt position: image i's k-th token -> offsets[i] + k, others -> ``oob``."""
    runs = image_runs(ids, image_token)
    if len(runs) != len(offsets):
        raise ValueError(f"{len(runs)} image runs but {len(offsets)} cache offsets")
    out = np.full(len(ids), oob, np.int32)
    for (s, e), off in zip(runs, offsets):
        out[s:e] = off + np.arange(e - s)
    return out
