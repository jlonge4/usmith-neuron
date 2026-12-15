"""Qwen4 vision encoder as one NEFF entry per TP rank (LNC1): ``vision_encode``, generated for a block count
and a patch count (one image, no per-image bounds).

    pixels [n, 1536] bf16, pos_idx [n, 4] int32, pos_w [n, 4] fp32, cos / sin [n, 72] fp32 (bf16 accepted; host-built, the
    program inputs of ``usmith.models.vision.build_encoder``), then the rank's weights (``WEIGHT_NAMES``)
    -> image_embeds [n / 4, 2048] bf16 (the same on every rank)

Per block: ``attn_partial`` -> all-reduce + residual -> ``mlp_partial`` -> all-reduce + residual; then
``merger_partial`` -> all-reduce. By default (``fp32_ar``) the row-parallel partials, the all-reduces and
the residual stream are fp32, and the kernels read a bf16 copy of the residual: on real weights the bf16
version was worse than bf16 transformers on the gate (tiled bf16: 3 of 3 images; whole-message fp32
partials with a bf16 residual: 1 of 3). The all-reduces run on 128-row SBUF tiles (an LNC1 collective source must
not be shared HBM). Weight names are the program's with "." replaced by "_" and are written by
``engines.qwen4_35b_a3b.vision_export`` in the kernel layout (row-parallel biases on rank 0 only, vectors
as [1, X]).

``sim=True`` replaces each all-reduce by the rank's own partial (the CPU simulator has no collectives). With
weights where only rank 0's shard is non-zero, that single-rank program equals the TP8 sum, which is how
``tests/test_vit_step.py`` checks the whole entry in ``nki.simulate``.
Neuron host only: imports nki.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

TP = 8
INPUTS = ("pixels", "pos_idx", "pos_w", "cos", "sin")
BLOCK = ("norm1_w", "norm1_b", "qkv_w", "qkv_b", "proj_w", "proj_b", "norm2_w", "norm2_b", "fc1_w", "fc1_b",
         "fc2_w", "fc2_b")
MERGER = ("merger_norm_w", "merger_norm_b", "merger_fc1_w", "merger_fc1_b", "merger_fc2_w", "merger_fc2_b")


def weight_names(depth: int) -> list[str]:
    return ["patch_w", "patch_b", "pos_table", *(f"v{i}_{k}" for i in range(depth) for k in BLOCK), *MERGER]


def ar_residual(part, x, n, D, group, name, pdt=None, keep32: bool = False):
    """x + sum over ranks of part ([n, D] HBM each; part in ``pdt``; x bf16 or fp32, or None for no residual).
    ``group`` None (simulation): the rank's own partial. Returns (bf16 [n, D], residual [n, D]): the residual
    is a separate fp32 copy when ``keep32`` (the stream then never rounds to bf16; the kernels read the bf16
    copy), else the bf16 tensor itself. Private HBM.

    The add is elementwise, so when n * D is a multiple of 128 the whole [n, D] goes as one [128, n*D/128]
    message (one all-reduce: 1.8 MB bf16 measured 50 us on TP8 LNC1 vs 7 x 18.5 us for 128-row tiles)."""
    import nki.collectives as ncc
    import nki.isa as nisa
    import nki.language as nl
    pdt = pdt or nl.bfloat16
    outb = nl.ndarray((n, D), dtype=nl.bfloat16, buffer=nl.hbm, name=f"{name}_x")
    out32 = nl.ndarray((n, D), dtype=nl.float32, buffer=nl.hbm, name=f"{name}_x32") if keep32 else None
    whole = (n * D) % 128 == 0
    view = (lambda t: None if t is None else t.reshape((128, n * D // 128))) if whole else (lambda t: t)
    tiles = [(0, 128, n * D // 128)] if whole else [(r0, min(128, n - r0), D) for r0 in range(0, n, 128)]
    pv, xv, bv, fv = view(part), view(x), view(outb), view(out32)
    for q, (r0, tl, w) in enumerate(tiles):
        a = nl.ndarray((tl, w), dtype=pdt, buffer=nl.sbuf, name=f"{name}_a{q}")
        nisa.dma_copy(dst=a, src=pv[r0:r0 + tl, 0:w])
        if group is not None:
            s = nl.ndarray((tl, w), dtype=pdt, buffer=nl.sbuf, name=f"{name}_s{q}")
            ncc.all_reduce(srcs=[a], dsts=[s], replica_group=group, op=nl.add)
        else:
            s = a
        hdt = nl.float32 if keep32 else nl.bfloat16
        h = nl.ndarray((tl, w), dtype=hdt, buffer=nl.sbuf, name=f"{name}_h{q}")
        if xv is not None:
            xt = nl.ndarray((tl, w), dtype=x.dtype, buffer=nl.sbuf, name=f"{name}_r{q}")
            nisa.dma_copy(dst=xt, src=xv[r0:r0 + tl, 0:w])
            nisa.tensor_tensor(h, xt, s, nl.add)
        else:
            nisa.tensor_copy(dst=h, src=s)
        if keep32:
            nisa.dma_copy(dst=fv[r0:r0 + tl, 0:w], src=h)
            hb = nl.ndarray((tl, w), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"{name}_b{q}")
            nisa.tensor_copy(dst=hb, src=h)
            h = hb
        nisa.dma_copy(dst=bv[r0:r0 + tl, 0:w], src=h)
    return outb, (out32 if keep32 else outb)


def block(i, xb, xr, cos, sin, w, group, n, D, heads, d, pdt=None, keep32=False):
    """Block i on one rank: (bf16 input, residual) in and out, [n, D] private HBM. ``pdt``: partial dtype."""
    from engines.qwen4_35b_a3b.kernels.vit import attn_partial, mlp_partial
    g = lambda k: w[f"v{i}_{k}"]
    a = attn_partial(xb.reshape((1, n, D)), g("qkv_w"), g("qkv_b"), g("norm1_w"), g("norm1_b"), cos, sin, None,
                     None, g("proj_w"), g("proj_b"), heads, d, packed=False, name=f"v{i}_at", out_dtype=pdt)
    xb, xr = ar_residual(a.reshape((n, D)), xr, n, D, group, f"v{i}_ar1", pdt, keep32)
    m = mlp_partial(xb.reshape((1, n, D)), g("norm2_w"), g("norm2_b"), g("fc1_w"), g("fc1_b"), g("fc2_w"),
                    g("fc2_b"), name=f"v{i}_mlp", out_dtype=pdt)
    return ar_residual(m.reshape((n, D)), xr, n, D, group, f"v{i}_ar2", pdt, keep32)


def encode(pixels, pos_idx, pos_w, cos, sin, w, group, depth, n, out, fp32_ar: bool = True):
    """The whole encoder on one rank; writes image_embeds into ``out`` [n / 4, O]. ``fp32_ar``: the
    row-parallel partials, their all-reduces and the residual stream in fp32 (else all bf16)."""
    import nki.isa as nisa
    import nki.language as nl

    from engines.qwen4_35b_a3b.kernels.vit import embed, merger_partial
    D = w["patch_w"].shape[1]
    d = cos.shape[1]
    heads = w["v0_proj_w"].shape[0] // d
    pdt = nl.float32 if fp32_ar else nl.bfloat16
    xb = embed(pixels, w["patch_w"], w["patch_b"], w["pos_table"], pos_idx, pos_w, name="emb")
    xr = xb
    cos3, sin3 = cos.reshape((1, n, d)), sin.reshape((1, n, d))
    for i in range(depth):
        xb, xr = block(i, xb, xr, cos3, sin3, w, group, n, D, heads, d, pdt, keep32=fp32_ar)
    rows, O = out.shape
    m = merger_partial(xb, w["merger_norm_w"], w["merger_norm_b"], w["merger_fc1_w"], w["merger_fc1_b"],
                       w["merger_fc2_w"], w["merger_fc2_b"], name="mg", out_dtype=pdt)
    y, _ = ar_residual(m.reshape((rows, O)), None, rows, O, group, "mg_ar", pdt)
    for q, r0 in enumerate(range(0, rows, 128)):
        tl = min(128, rows - r0)
        t = nl.ndarray((tl, O), dtype=nl.bfloat16, buffer=nl.sbuf, name=f"ret_{q}")
        nisa.dma_copy(dst=t, src=y[r0:r0 + tl, 0:O])
        nisa.dma_copy(dst=out[r0:r0 + tl, 0:O], src=t)
    return out


def encoder_source(depth: int, n: int, out_hidden: int = 2048, merge: int = 2, sim: bool = False,
                   fp32_ar: bool = True) -> str:
    names = weight_names(depth)
    sig = ", ".join((*INPUTS, *names))
    wd = ", ".join(f"{k!r}: {k}" for k in names)
    group = "None" if sim else f"ncc.ReplicaGroup([list(range({TP}))])"
    return "\n".join([
        "# AUTO-GENERATED by engines.qwen4_35b_a3b.kernels.vit_step; do not edit.",
        "import nki",
        "import nki.collectives as ncc",
        "import nki.language as nl",
        "from engines.qwen4_35b_a3b.kernels.vit_step import encode",
        "", "",
        "@nki.jit",
        f"def vision_encode({sig}):",
        f"    group = {group}",
        f"    w = {{{wd}}}",
        (f"    out = nl.ndarray(({n // merge ** 2}, {out_hidden}), dtype=nl.bfloat16, buffer=nl.shared_hbm, "
         "name='image_embeds')  # hbm-lint: allowed (NEFF entry argument)"),
        f"    return encode(pixels, pos_idx, pos_w, cos, sin, w, group, {depth}, {n}, out, fp32_ar={fp32_ar})",
        "",
    ])


def load(src: str, path):
    """Write ``src`` to ``path`` and return its ``vision_encode`` kernel."""
    path = Path(path)
    path.write_text(src)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.vision_encode
