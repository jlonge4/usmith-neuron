"""Profile attribution for the vision encoder NEFF (``kernels/vit_step.py``, ``vision_encode``).

Use it on a profile of a **1-block** build (``vision_export neff <ex> --blocks 1``): rows carry no block
index, so with more blocks every block lands in ``v0.*``.

``usmith attribute <campaign> --phase vision --bucket 784 --vision-config <campaign>/vision_config.json
--profile-dir <parquet> --map engines.qwen4_35b_a3b.profile_map:vision_block0``

The instructions carry the NKI source location of the line that issued them. That names a node directly
for most kernels, but three things need more than the file:

* nkilib ``qkv`` runs the patch-embed GEMM, the block's LN1 + qkv, and merger fc1;
  ``output_projection_cte`` runs the block's o-proj and merger fc2; ``ar_residual`` runs all three
  all-reduces. These are split by time: the patch embed ends when ``pos_embed_rows`` ends, the merger
  starts when ``layernorm_rows`` (merger LN) starts, and the MLP's first instruction separates the two
  block all-reduces.
* Shared nkilib helpers (``core/utils``) belong to whichever kernel called them: they take the node of
  the closest earlier attributed instruction.
* Fused kernels cover several program nodes; their group is the nodes joined by ``+``
  (``usmith attribute`` sums the members' floors and Q).

Not yet checked against a device profile (written 2026-12-15 on CPU; ``vit_counts.py`` checks the logic on
simulator call sequences). Check ``unattributed_hbm_read_MB`` and per-node bytes vs Q on the first profile.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

KERNELS = Path(__file__).resolve().parent / "kernels"

EMBED, POS = "patch_embed", "pos_embed"
QKV, ATTN, PROJ, PROJ_AR = "v0.norm1+v0.qkv", "v0.attn", "v0.proj", "v0.proj_ar"
MLP, FC2_AR = "v0.norm2+v0.fc1+v0.fc2", "v0.fc2_ar"
M_NORM, M_MERGE, M_FC1, M_FC2, M_AR = "merger.norm", "merger.merge", "merger.fc1", "merger.fc2", "merger.fc2_ar"

# family of an nkilib or vendored source file, by file-name prefix
_FAMILIES = (("qkv", "qkv"), ("output_projection", "oproj"), ("attention", "attn"), ("mlp", "mlp"),
             ("vit_mlp", "mlp"))
# functions of the engine's own kernel files -> node or family
_OWN = {"vit.py": {"layernorm_rows": M_NORM, "gelu_rows": M_FC1, "_rope_rows": ATTN, "attn_partial": ATTN,
                   "mlp_partial": MLP, "merger_partial": M_MERGE, "pos_embed_rows": POS, "embed": EMBED},
        "vit_step.py": {"ar_residual": "ar", "encode": M_AR, "block": None}}

_LOC = re.compile(r"([^/\\\s:]+\.py):(\d+)")


def _functions(path: Path) -> list[tuple[int, int, str]]:
    tree = ast.parse(path.read_text())
    return [(f.lineno, f.end_lineno or f.lineno, f.name) for f in ast.walk(tree) if isinstance(f, ast.FunctionDef)]


_RANGES = {name: _functions(KERNELS / name) for name in _OWN}


def source_tag(loc) -> str | None:
    """A source location (``.../file.py:line[:col]``) -> a node, a family (qkv, oproj, attn, mlp, ar), or None."""
    if not isinstance(loc, str):
        return None
    m = _LOC.search(loc)
    if not m:
        return None
    fname, line = m.group(1), int(m.group(2))
    if fname in _OWN:
        best = None
        for a, b, fn in _RANGES[fname]:
            if a <= line <= b and fn in _OWN[fname] and (best is None or a > best[0]):
                best = (a, fn)  # innermost enclosing function
        return _OWN[fname][best[1]] if best else None
    for prefix, fam in _FAMILIES:
        if fname.startswith(prefix):
            return fam
    return None


def classify_sequence(items) -> list:
    """``items``: (start, end, source location) in any order -> group per item (same order).

    Families are resolved with time anchors; untagged items (shared helpers) take the group of the closest
    earlier tagged item, or None before the first."""
    tags = [source_tag(loc) for _, _, loc in items]
    t = [float(s) for s, _, _ in items]
    e = [float(x) for _, x, _ in items]

    def first(tag):
        v = [t[i] for i, g in enumerate(tags) if g == tag]
        return min(v) if v else None

    def last_end(tag):
        v = [e[i] for i, g in enumerate(tags) if g == tag]
        return max(v) if v else None

    inf = float("inf")
    pos_end = last_end(POS) or -inf
    merger0 = first(M_NORM)
    merger0 = inf if merger0 is None else merger0
    mlp0 = first("mlp")
    mlp0 = merger0 if mlp0 is None else mlp0

    def resolve(i):
        g, s = tags[i], t[i]
        if g == "qkv":
            return EMBED if s < pos_end else (M_FC1 if s >= merger0 else QKV)
        if g == "oproj":
            return M_FC2 if s >= merger0 else PROJ
        if g == "attn":
            return ATTN
        if g == "mlp":
            return MLP
        if g == "ar":
            return PROJ_AR if s < mlp0 else (FC2_AR if s < merger0 else M_AR)
        return g

    out = [resolve(i) for i in range(len(items))]
    order = sorted(range(len(items)), key=lambda i: t[i])
    prev = None
    for i in order:
        if out[i] is None:
            out[i] = prev
        else:
            prev = out[i]
    return out


def vision_block0(rows, start_key="start_ts", end_key="end_ts", loc_key="nki_source_location"):
    """``usmith attribute --map`` classifier factory: profile rows -> ``classify(row) -> group``."""
    groups = classify_sequence([(r[start_key], r[end_key], r.get(loc_key)) for r in rows])
    table = {id(r): g for r, g in zip(rows, groups, strict=True)}
    return lambda r: table.get(id(r))
