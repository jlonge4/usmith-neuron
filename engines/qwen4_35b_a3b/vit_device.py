r"""Real-weight image-embedding check: the exported vision NEFF on the NeuronCores vs transformers (CPU).

Two phases, run in different environments:

    python -m engines.qwen4_35b_a3b.vit_device golden <model_dir> <out.npz> <image> [<image> ...]
        (torch venv) The checkpoint's ``model.visual.*`` weights in ``Qwen4MoeVisionModel``, fp32 and bf16.
        Pixels come from transformers' ``Qwen2VLImageProcessor`` (torchvision) with the checkpoint's
        preprocessor_config.json; this only feeds the encoder check, the engine's own preprocessing is
        checked elsewhere. Every image must give the NEFF's patch count (448 x 448 gives 784).
        Saves per image: pixels, grid, the program inputs, and the fp32 and bf16 image embeddings.
    python -m engines.qwen4_35b_a3b.vit_device device <export_dir> <golden.npz> <work_dir> --run <nrt_run_tp>
        Stages each image's inputs plus links to the exported weights, runs the NEFF with rust/usmith-serve's
        ``nrt_run_tp`` on 8 ranks, and reports per image: rel L2 vs fp32, the bf16-vs-fp32 rel L2 for scale,
        and whether the 8 ranks returned identical rows.

The gate (goal 2, first half; the text gate's rule, ``usmith.logits_gate.fp32_rule``): per image, over the
196 embedding rows, the device's median and p90 rel L2 vs fp32 transformers are no worse than bf16
transformers', and all 8 ranks return identical rows. (``fp32_rule``'s top-1 term is for logits and is not
used here.)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np

TP = 8


def golden(model_dir, out, images):
    import ml_dtypes
    import torch
    from PIL import Image
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import (
        Qwen2VLImageProcessor,
    )
    from transformers.models.qwen4_moe import modeling_qwen4_moe as qm
    from transformers.models.qwen4_moe.configuration_qwen4_moe import (
        Qwen4MoeVisionConfig,
    )

    from engines.qwen4_35b_a3b.vision_export import (
        checkpoint_vision_config,
        read_visual,
    )
    from usmith.models.vision import VisionConfig, pos_taps, rope_cos_sin

    vc = checkpoint_vision_config(model_dir)["vision_config"]
    cfg = VisionConfig.from_hf({"vision_config": vc})
    hcfg = Qwen4MoeVisionConfig(**{k: v for k, v in vc.items() if k != "model_type"})
    hcfg._attn_implementation = "eager"
    m = qm.Qwen4MoeVisionModel(hcfg).eval()
    sd = {k.split("visual.", 1)[1]: torch.from_numpy(np.array(v, np.float32))
          for k, v in read_visual(model_dir).items()}
    missing, unexpected = m.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise SystemExit(f"state dict mismatch: missing {missing[:5]}, unexpected {unexpected[:5]}")
    pp = json.loads((Path(model_dir) / "preprocessor_config.json").read_text())
    proc = Qwen2VLImageProcessor(**{k: pp[k] for k in ("size", "patch_size", "temporal_patch_size", "merge_size",
                                                        "image_mean", "image_std")})
    z = {}
    for j, path in enumerate(images):
        o = proc(images=[Image.open(path).convert("RGB")], return_tensors="pt")
        pix, grid = o["pixel_values"].float(), o["image_grid_thw"]
        _, gh, gw = (int(v) for v in grid[0])
        with torch.no_grad():
            f32 = m.float()(pix, grid).pooler_output.numpy()
            b16 = m.to(torch.bfloat16)(pix.to(torch.bfloat16), grid).pooler_output.float().numpy()
        idx, w = pos_taps(cfg, gh, gw)
        cos, sin = rope_cos_sin(cfg, gh, gw)
        z |= {f"{j}.pixels": pix.numpy().astype(ml_dtypes.bfloat16).view(np.uint16), f"{j}.grid": np.array([gh, gw]),
              f"{j}.pos_idx": idx.astype(np.int32), f"{j}.pos_w": w.astype(np.float32),
              f"{j}.cos": cos.astype(np.float32), f"{j}.sin": sin.astype(np.float32), f"{j}.fp32": f32, f"{j}.bf16": b16}
        print(f"image {j} {path}: grid {gh}x{gw}, {gh * gw} patches, {f32.shape[0]} tokens")
    z["images"] = np.array(len(images))
    np.savez(out, **z)  # ty: ignore[invalid-argument-type]


def embedding_gate(dev, bf16, fp32, ranks_same: bool):
    """(passed, stats) for one image's embeddings [rows, 2048]."""
    from usmith.logits_gate import fp32_rule
    _, st = fp32_rule(dev, bf16, fp32)
    st["ranks_same"] = bool(ranks_same)
    st["nan"] = bool(np.isnan(dev).any())
    passed = (st["dev_median"] <= st["bf16_median"] and st["dev_p90"] <= st["bf16_p90"] and ranks_same
              and not st["nan"])
    return passed, st


def _from_bf16(path) -> np.ndarray:
    return (np.fromfile(path, np.uint16).astype(np.uint32) << 16).view(np.float32)


def _as_spec(a: np.ndarray, dtype: str) -> np.ndarray:
    """A golden input in the NEFF's dtype. The golden stores bf16 as uint16 bits."""
    import ml_dtypes
    if a.dtype == np.uint16:
        a = (a.astype(np.uint32) << 16).view(np.float32)
    t = {"bf16": ml_dtypes.bfloat16, "fp32": np.float32, "int32": np.int32}[dtype]
    return a.astype(t)


def device(export_dir, gold, work, run_bin, neff=None):
    ex, work = Path(export_dir).resolve(), Path(work)
    sec = json.loads((ex / "manifest.json").read_text())["vision"]
    neff = Path(neff) if neff else ex / sec["neff"]
    g = np.load(gold)
    ok = True
    for j in range(int(g["images"])):
        d = work / f"img{j}"
        for r in range(TP):
            rd = d / f"rank{r}"
            rd.mkdir(parents=True, exist_ok=True)
            for t in sec["resident"]:
                dst = rd / f"{t['name']}.bin"
                if dst.exists() or dst.is_symlink():
                    dst.unlink()
                dst.symlink_to(ex / t["files"][r])
        for spec in sec["inputs"]:
            a = g[f"{j}.{spec['name']}"]
            if list(a.shape) != spec["shape"]:
                raise SystemExit(f"image {j}: {spec['name']} {list(a.shape)}, the NEFF takes {spec['shape']}")
            (d / f"{spec['name']}.bin").write_bytes(np.ascontiguousarray(_as_spec(a, spec['dtype'])).tobytes())
        out = work / f"img{j}_out"
        out.mkdir(parents=True, exist_ok=True)
        t = time.time()
        p = subprocess.run([str(run_bin), str(neff), str(d), str(out), str(TP), "0"], capture_output=True, text=True,
                           check=False)
        if p.returncode:
            raise SystemExit(f"nrt_run_tp failed:\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}")
        dt = time.time() - t
        names = {f"{s['name']}.bin" for s in sec["inputs"]} | {f"{t['name']}.bin" for t in sec["resident"]}
        outs = [sorted(f for f in (out / f"rank{r}").glob("*.bin") if f.name not in names) for r in range(TP)]
        if len(outs[0]) != 1:
            raise SystemExit(f"expected one output, got {[f.name for f in outs[0]]}")
        rows = [np.fromfile(o[0], np.uint16) for o in outs]
        same = all(np.array_equal(rows[0], x) for x in rows[1:])
        dev = _from_bf16(outs[0][0]).reshape(sec["output"]["shape"])
        good, st = embedding_gate(dev, g[f"{j}.bf16"], g[f"{j}.fp32"], same)
        ok &= good
        print(f"image {j}: rel L2 vs fp32 over {st['n']} rows: device median {st['dev_median']:.3e} p90 "
              f"{st['dev_p90']:.3e} max {st['dev_max']:.3e} | bf16 HF median {st['bf16_median']:.3e} p90 "
              f"{st['bf16_p90']:.3e} max {st['bf16_max']:.3e}; rows worse than bf16 {st['worse']}; ranks identical "
              f"{same}; nrt_run_tp {dt:.1f} s: {'PASS' if good else 'FAIL'}")
    print(f"GATE (image embeddings): {'PASS' if ok else 'FAIL'}")
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("golden")
    a.add_argument("model_dir")
    a.add_argument("out")
    a.add_argument("images", nargs="+")
    b = sub.add_parser("device")
    b.add_argument("export_dir")
    b.add_argument("golden")
    b.add_argument("work_dir")
    b.add_argument("--run", required=True)
    b.add_argument("--neff", help="NEFF to run (default: the manifest's vision neff)")
    o = ap.parse_args(argv)
    if o.cmd == "golden":
        golden(o.model_dir, o.out, o.images)
    else:
        raise SystemExit(0 if device(o.export_dir, o.golden, o.work_dir, o.run, o.neff) else 1)


if __name__ == "__main__":
    main()
