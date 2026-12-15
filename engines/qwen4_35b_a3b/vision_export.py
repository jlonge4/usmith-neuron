r"""Qwen4 vision encoder export and NEFF build (TP8, LNC1, one image of ``patches`` patches).

    python -m engines.qwen4_35b_a3b.vision_export export <model_dir> <export_dir> [--patches 784]
    python -m engines.qwen4_35b_a3b.vision_export neff <export_dir> [--blocks N]

``export`` reads the checkpoint's ``model.visual.*`` tensors (``hf_map.vision_full_weights``) and writes
every rank's kernel operands to ``<export_dir>/rank{r}/vision/<name>.bin`` in the layout of
``kernels/vit_step.py``, plus a ``vision`` section in ``manifest.json`` (the text export's manifest is kept;
only that key is replaced):

    "vision": {"patches", "image_tokens", "tp", "neff", "inputs": [{name, shape, dtype}],
               "output": {name, shape, dtype}, "resident": [{name, kind, shape, dtype, bytes, files}]}

``neff`` compiles ``vision_encode`` (``--ar bf16``: partials and all-reduces in bf16; default fp32) with ``nki.multi_rank_execute`` on zero inputs (Neuron host; lease the
8 cores first) and copies it to ``<export_dir>/neff/vision_<patches>[_L<N>].neff``.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

from engines.qwen4_35b_a3b.kernels.vit_step import INPUTS, TP, weight_names
from usmith.models.vision import VisionConfig, shard_weights

DTYPE_BYTES = {"bf16": 2, "fp32": 4, "int32": 4}


def _bf16(a):
    import ml_dtypes
    return np.ascontiguousarray(np.asarray(a, np.float32).astype(ml_dtypes.bfloat16))


def kernel_weights(cfg: VisionConfig, full: dict, tp: int, r: int, depth: int | None = None) -> dict:
    """Rank r's ``vision_encode`` weights (bf16 numpy) from the full program weights (fp32, TP1 layout)."""
    depth = cfg.depth if depth is None else depth
    s = shard_weights(cfg, full, tp, r)
    out = {"patch_w": _bf16(s["patch_w"]), "patch_b": _bf16(s["patch_b"])[None], "pos_table": _bf16(s["pos_table"])}
    for i in range(depth):
        src = f"v{i}."
        dst = f"v{i}_"
        out[dst + "qkv_w"], out[dst + "qkv_b"] = _bf16(s[src + "qkv_w"]), _bf16(s[src + "qkv_b"])[None]
        for k in ("norm1_w", "norm1_b", "norm2_w", "norm2_b", "fc1_b"):
            out[dst + k] = _bf16(s[src + k])[None]
        for k in ("proj_w", "fc1_w", "fc2_w"):
            out[dst + k] = _bf16(s[src + k])
        for k in ("proj_b", "fc2_b"):
            v = np.asarray(s[src + k], np.float32)
            out[dst + k] = _bf16(v if r == 0 else np.zeros_like(v))[None]
    for k in ("norm_w", "norm_b", "fc1_b"):
        out[f"merger_{k}"] = _bf16(s[f"merger.{k}"])[None]
    for k in ("fc1_w", "fc2_w"):
        out[f"merger_{k}"] = _bf16(s[f"merger.{k}"])
    v = np.asarray(s["merger.fc2_b"], np.float32)
    out["merger_fc2_b"] = _bf16(v if r == 0 else np.zeros_like(v))[None]
    return out


def io_specs(cfg: VisionConfig, n: int, rope_dtype: str = "bf16"):
    """NEFF inputs and output. ``rope_dtype`` fp32 is what passes the image-embedding gate on device (image 2
    p90 4.28e-2 vs bf16 transformers' 4.73e-2; bf16 cos/sin give 5.12e-2). bf16 stays the default until the
    serving side takes fp32 cos/sin."""
    d, m2 = cfg.head_dim, cfg.spatial_merge_size ** 2
    inputs = [{"name": "pixels", "shape": [n, cfg.patch_dim], "dtype": "bf16"},
              {"name": "pos_idx", "shape": [n, 4], "dtype": "int32"},
              {"name": "pos_w", "shape": [n, 4], "dtype": "fp32"},
              {"name": "cos", "shape": [n, d], "dtype": rope_dtype},
              {"name": "sin", "shape": [n, d], "dtype": rope_dtype}]
    assert tuple(i["name"] for i in inputs) == INPUTS
    return inputs, {"name": "image_embeds", "shape": [n // m2, cfg.out_hidden], "dtype": "bf16"}


def checkpoint_vision_config(model_dir) -> dict:
    """The checkpoint's vision_config. It sets no rope_theta; transformers then uses the axial rope default
    10000 (``modeling_rope_utils``; REFERENCES.md section 0), so that value is filled in explicitly."""
    v = dict(json.loads((Path(model_dir) / "config.json").read_text())["vision_config"])
    rope = dict(v.get("rope_parameters") or {})
    if rope.get("rope_theta", v.get("rope_theta")) is None:
        rope.setdefault("rope_type", "axial")
        rope["rope_theta"] = 10000.0
        v["rope_parameters"] = rope
    return {"vision_config": v}


def read_visual(model_dir) -> dict:
    from usmith.models.qwen3 import read_safetensors
    sd = {}
    for f in sorted(Path(model_dir).glob("*.safetensors")):
        sd.update({k: v for k, v in read_safetensors(f).items() if "visual." in k})
    if not sd:
        raise KeyError(f"no visual.* tensors in {model_dir}")
    return sd


def export_vision(full: dict, cfg: VisionConfig, out_dir, *, tp: int = TP, patches: int = 784,
                  rope_dtype: str = "bf16") -> dict:
    """Write every rank's weights and the manifest's ``vision`` section; returns that section."""
    out = Path(out_dir)
    ranks = [kernel_weights(cfg, full, tp, r) for r in range(tp)]
    resident = []
    for name in weight_names(cfg.depth):
        files = []
        for r in range(tp):
            rel = f"rank{r}/vision/{name}.bin"
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            ranks[r][name].tofile(out / rel)
            files.append(rel)
        shape = list(ranks[0][name].shape)
        resident.append({"name": name, "kind": "weight", "shape": shape, "dtype": "bf16",
                         "bytes": int(np.prod(shape)) * 2, "files": files})
    inputs, output = io_specs(cfg, patches, rope_dtype)
    sec = {"patches": patches, "image_tokens": patches // cfg.spatial_merge_size ** 2, "tp": tp,
           "neff": f"neff/vision_{patches}.neff", "inputs": inputs, "output": output, "resident": resident}
    mp = out / "manifest.json"
    man = json.loads(mp.read_text()) if mp.exists() else {}
    man["vision"] = sec
    mp.write_text(json.dumps(man, indent=1))
    return sec


def build_neff(export_dir, blocks: int | None = None, ar: str = "fp32") -> Path:
    import ml_dtypes
    import nki

    from engines.qwen4_35b_a3b.kernels.vit_step import encoder_source, load
    ex = Path(export_dir).resolve()
    sec = json.loads((ex / "manifest.json").read_text())["vision"]
    n = sec["patches"]
    depth = sum(1 for r in sec["resident"] if r["name"].endswith("_qkv_w"))
    depth = blocks or depth
    tag = (f"_L{blocks}" if blocks else "") + ("" if ar == "fp32" else f"_ar{ar}")
    gen = ex / "gen"
    gen.mkdir(exist_ok=True)
    k = load(encoder_source(depth, n, sec["output"]["shape"][1], fp32_ar=ar == "fp32"), gen / f"q4_vision{n}{tag}.py")
    DT = {"bf16": ml_dtypes.bfloat16, "fp32": np.float32, "int32": np.int32}
    shapes = {i["name"]: i for i in sec["inputs"]} | {r["name"]: r for r in sec["resident"]}
    args = tuple(np.zeros(shapes[nm]["shape"], DT[shapes[nm]["dtype"]]) for nm in (*INPUTS, *weight_names(depth)))
    key = f"vision_{n}{tag}"
    out = ex / "cmp" / key
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    os.environ["NKI_ARTIFACTS_DIR"] = str(out)
    t = time.time()
    try:
        nki.multi_rank_execute(k, world_size=TP, per_rank_inputs=[(args, {}) for _ in range(TP)])
    except Exception:
        if not (out / "kernel.neff").exists():
            raise
    dst = ex / "neff"
    dst.mkdir(exist_ok=True)
    shutil.copy(out / "kernel.neff", dst / f"{key}.neff")
    print("NEFF", key, (out / "kernel.neff").stat().st_size, "bytes", round(time.time() - t), "s")
    return dst / f"{key}.neff"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("model_dir")
    e.add_argument("export_dir")
    e.add_argument("--patches", type=int, default=784)
    e.add_argument("--rope-dtype", choices=("bf16", "fp32"), default="bf16",
                   help="dtype of the cos / sin NEFF inputs (fp32 passes the device gate; default bf16)")
    b = sub.add_parser("neff")
    b.add_argument("export_dir")
    b.add_argument("--blocks", type=int)
    b.add_argument("--ar", choices=("fp32", "bf16"), default="fp32",
                   help="dtype of the row-parallel partials and their all-reduces (default fp32)")
    a = ap.parse_args(argv)
    if a.cmd == "export":
        from engines.qwen4_35b_a3b.hf_map import vision_full_weights
        cfg = VisionConfig.from_hf(checkpoint_vision_config(a.model_dir))
        full = vision_full_weights(read_visual(a.model_dir), cfg)
        sec = export_vision(full, cfg, a.export_dir, patches=a.patches, rope_dtype=a.rope_dtype)
        print("vision export:", len(sec["resident"]), "tensors per rank,",
              sum(r["bytes"] for r in sec["resident"]) / 1e6, "MB per rank")
    else:
        build_neff(a.export_dir, a.blocks, a.ar)


if __name__ == "__main__":
    main()
