"""Rust host image preprocessing (rust/usmith-serve/src/vision.rs) against the HF Qwen2-VL processor.

Bit-exact checks: decode (PNG, and JPEG through libjpeg-turbo as PIL does), smart_resize, torch's uint8
antialiased bicubic resize, normalize, patchify, and pos_taps / rope_cos_sin against ``usmith.models.vision``.

Needs torch, torchvision, transformers and cargo; skips otherwise. Run with:
``PYTHONPATH=. <golden venv>/bin/python -m pytest -q tests/test_vision_preprocess.py -s``
"""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("transformers")
Image = pytest.importorskip("PIL.Image")

ROOT = Path(__file__).resolve().parents[1]
CRATE = ROOT / "rust" / "usmith-serve"

MIN_PIXELS, MAX_PIXELS = 65536, 16777216


@pytest.fixture(scope="module")
def binary():
    if shutil.which("cargo") is None:
        pytest.skip("cargo not found")
    r = subprocess.run(["cargo", "build", "--example", "vision_preprocess", "--message-format=json"],
                       check=False, cwd=CRATE, capture_output=True, text=True)
    if r.returncode != 0:
        pytest.fail(f"cargo build failed:\n{r.stderr[-4000:]}")
    for line in r.stdout.splitlines():
        msg = json.loads(line)
        is_ours = msg.get("reason") == "compiler-artifact" and msg["target"]["name"] == "vision_preprocess"
        if is_ours and msg.get("executable"):
            return msg["executable"]
    pytest.fail("vision_preprocess executable not found in cargo output")


@pytest.fixture(scope="module")
def processor():
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import (
        Qwen2VLImageProcessor,
    )

    return Qwen2VLImageProcessor(
        size={"shortest_edge": MIN_PIXELS, "longest_edge": MAX_PIXELS}, patch_size=16, temporal_patch_size=2,
        merge_size=2, image_mean=[0.5, 0.5, 0.5], image_std=[0.5, 0.5, 0.5], resample=3, do_rescale=True,
        rescale_factor=1 / 255, do_normalize=True, do_convert_rgb=True)


@pytest.fixture(scope="module")
def vcfg():
    vision = pytest.importorskip("usmith.models.vision")
    return vision, vision.VisionConfig(
        depth=1, hidden=1152, heads=16, intermediate=4304, patch_size=16, temporal_patch_size=2, in_channels=3,
        spatial_merge_size=2, out_hidden=2048, num_position_embeddings=2304, hidden_act="gelu_pytorch_tanh",
        rope_theta=10000.0)


def synth(w, h, seed, kind="mix"):
    """RGB uint8 [h, w, 3]: smooth gradients, sharp edges and a noise block (or pure noise)."""
    rng = np.random.default_rng(seed)
    if kind == "noise":
        return rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    img = np.stack([255 * x / max(w - 1, 1), 255 * y / max(h - 1, 1),
                    127.5 + 127.5 * np.sin(x / 7.0 + y / 11.0)], -1)
    img[(x // 13 + y // 9) % 2 == 0] = [250, 5, 128]            # checker of sharp edges
    img[(x - w / 2) ** 2 + (y - h / 2) ** 2 < (min(w, h) / 4) ** 2] = [0, 0, 0]
    out = img.round().clip(0, 255).astype(np.uint8)
    nh, nw = max(h // 3, 1), max(w // 3, 1)
    out[:nh, :nw] = rng.integers(0, 256, (nh, nw, 3), dtype=np.uint8)
    return out


def run_rust(binary, path, out):
    subprocess.run([binary, "image", str(path), str(out)], check=True)
    meta = json.loads((out / "meta.json").read_text())
    n, d, hd = meta["n"], meta["patch_dim"], meta["head_dim"]

    def rd(name, dt, cols):
        return np.fromfile(out / name, dtype=dt).reshape(-1, cols)

    return {"meta": meta, "decoded": np.fromfile(out / "decoded.u8", np.uint8).reshape(meta["height"], meta["width"], 3),
            "pixels": rd("pixels.f32", "<f4", d), "pos_idx": rd("pos_idx.i32", "<i4", 4),
            "pos_w": rd("pos_w.f32", "<f4", 4), "cos": rd("cos.f32", "<f4", hd), "sin": rd("sin.f32", "<f4", hd), "n": n}


def run_hf(processor, path):
    with Image.open(path) as im:
        out = processor(images=[im], return_tensors="pt")
    return out["pixel_values"].numpy(), out["image_grid_thw"].numpy()


def max_diff(a, b):
    if a.shape != b.shape:
        return float("inf")
    return float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max()) if a.size else 0.0


def png_cases(tmp):
    """(name, path) of the PNG test images, saved with PIL."""
    cases = []

    def save(name, arr, mode=None):
        p = tmp / f"{name}.png"
        Image.fromarray(arr, mode).save(p) if mode else Image.fromarray(arr).save(p)
        cases.append((name, p))

    sizes = [(448, 448), (640, 480), (1024, 768), (300, 200), (2000, 37), (37, 900), (333, 517), (1001, 999),
             (517, 333), (512, 384), (255, 257)]
    for i, (w, h) in enumerate(sizes):
        save(f"mix_{w}x{h}", synth(w, h, i))
    for i, (w, h) in enumerate([(448, 448), (640, 480), (300, 200), (2000, 37)]):
        save(f"noise_{w}x{h}", synth(w, h, 100 + i, "noise"))
    save("gray_500x375", synth(500, 375, 7)[..., 1].copy())                       # mode L
    rgba = np.concatenate([synth(400, 300, 8), np.zeros((300, 400, 1), np.uint8)], -1)
    rgba[..., 3] = np.random.default_rng(9).integers(0, 256, (300, 400), dtype=np.uint8)
    rgba[:50, :, 3] = 0
    rgba[50:100, :, 3] = 255
    save("rgba_400x300", rgba)
    la = np.stack([synth(350, 260, 10)[..., 0], np.random.default_rng(11).integers(0, 256, (260, 350), dtype=np.uint8)], -1)
    save("la_350x260", la, "LA")
    pal = Image.fromarray(synth(320, 240, 12)).quantize(64)                         # mode P
    pal.save(tmp / "palette_320x240.png")
    cases.append(("palette_320x240", tmp / "palette_320x240.png"))
    g16 = (np.random.default_rng(13).integers(0, 1024, (230, 310))).astype(np.uint16)
    Image.fromarray(g16).save(tmp / "gray16_310x230.png")                           # mode I;16
    cases.append(("gray16_310x230", tmp / "gray16_310x230.png"))
    return cases


def test_png_bit_exact(binary, processor, vcfg, tmp_path):
    vision, cfg = vcfg
    rows, bad = [], []
    for name, path in png_cases(tmp_path):
        r = run_rust(binary, path, tmp_path / name)
        hf_pix, hf_grid = run_hf(processor, path)
        t, gh, gw = r["meta"]["grid_thw"]
        idx, w = vision.pos_taps(cfg, gh, gw)
        cos, sin = vision.rope_cos_sin(cfg, gh, gw)
        d = {"pixel": max_diff(r["pixels"], hf_pix),
             "grid": 0.0 if np.array_equal(np.array([[t, gh, gw]]), hf_grid) else float("inf"),
             "pos_idx": max_diff(r["pos_idx"], idx), "pos_w": max_diff(r["pos_w"], w),
             "cos": max_diff(r["cos"], cos), "sin": max_diff(r["sin"], sin)}
        exact = (r["pixels"].shape == hf_pix.shape and np.array_equal(r["pixels"].view(np.uint32), hf_pix.view(np.uint32))
                 and np.array_equal(r["pos_w"].view(np.uint32), w.view(np.uint32))
                 and np.array_equal(r["cos"].view(np.uint32), cos.view(np.uint32))
                 and np.array_equal(r["sin"].view(np.uint32), sin.view(np.uint32))
                 and np.array_equal(r["pos_idx"], idx) and d["grid"] == 0.0)
        assert r["meta"]["tokens"] == hf_pix.shape[0] // 4
        rows.append(f"  {name:18s} grid {t}x{gh}x{gw} tokens {r['meta']['tokens']:5d} "
                    + " ".join(f"{k} {v:g}" for k, v in d.items()) + ("" if exact else "  MISMATCH"))
        if not exact:
            bad.append(name)
    print(f"\nPNG parity ({len(rows)} images, max abs diff):\n" + "\n".join(rows))
    assert not bad, f"not bit exact: {bad}"


def test_resize_bit_exact(binary, tmp_path):
    """Resize alone on raw RGB arrays, against torchvision resize of a uint8 CHW tensor."""
    from torchvision.transforms.v2 import functional as tvF

    pairs = [((37, 900), (64, 960)), ((900, 37), (960, 64)), ((768, 1024), (480, 640)), ((200, 300), (224, 320)),
             ((1, 5), (32, 32)), ((5, 1), (3, 7)), ((517, 333), (512, 320)), ((999, 1001), (64, 64)),
             ((64, 64), (999, 1001)), ((480, 640), (480, 320)), ((480, 640), (240, 640)), ((3, 3), (2, 2)),
             ((1000, 7), (13, 5)), ((256, 256), (255, 257)), ((123, 457), (321, 98))]
    rng = np.random.default_rng(0)
    for k in range(10):
        pairs.append((tuple(rng.integers(1, 700, 2)), tuple(rng.integers(1, 700, 2))))
    bad = []
    for k, ((h, w), (oh, ow)) in enumerate(pairs):
        arr = synth(int(w), int(h), k, "noise" if k % 2 else "mix")
        src, dst = tmp_path / f"r{k}.rgb", tmp_path / f"r{k}.out"
        arr.tofile(src)
        subprocess.run([binary, "resize", str(src), str(h), str(w), str(oh), str(ow), str(dst)], check=True)
        got = np.fromfile(dst, np.uint8).reshape(int(oh), int(ow), 3)
        want = tvF.resize(torch.from_numpy(arr).permute(2, 0, 1).contiguous(), [int(oh), int(ow)],
                          interpolation=tvF.InterpolationMode.BICUBIC, antialias=True).permute(1, 2, 0).numpy()
        if not np.array_equal(got, want):
            bad.append(((h, w), (oh, ow), int(np.abs(got.astype(int) - want).max())))
    print(f"\nresize parity: {len(pairs) - len(bad)}/{len(pairs)} size pairs bit exact")
    assert not bad, bad


def test_smart_resize_sweep(binary, tmp_path):
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

    rng = np.random.default_rng(1)
    sizes: list[tuple[int, ...]] = [(h, w) for h in (1, 2, 15, 16, 17, 31, 32, 33, 48, 80, 112, 1040, 1072) for w in (16, 48, 80, 255, 3000)]
    sizes += [tuple(int(v) for v in rng.integers(1, 9000, 2)) for _ in range(400)]
    sizes += [(10, 2000), (10, 2001), (4100, 4200), (8000, 6000), (16384, 1024)]
    f = tmp_path / "sizes.txt"
    f.write_text("".join(f"{h} {w}\n" for h, w in sizes))
    got = subprocess.run([binary, "smart", str(f)], check=True, capture_output=True, text=True).stdout.split("\n")
    for (h, w), line in zip(sizes, got):
        try:
            want = "{} {}".format(*smart_resize(h, w, 32, MIN_PIXELS, MAX_PIXELS))
        except ValueError:
            want = "error"
        assert line == want, (h, w, line, want)
    print(f"\nsmart_resize: {len(sizes)} sizes identical")


def jpeg_cases(tmp):
    """The PNG test images re-encoded as JPEG with PIL (modes without a JPEG form converted to RGB first),
    cycling through quality, chroma subsampling (4:4:4, 4:2:2, 4:2:0) and baseline / progressive."""
    cases = []
    opts = [{"quality": 75}, {"quality": 90, "subsampling": 0}, {"quality": 95, "subsampling": 1},
            {"quality": 50, "subsampling": 2, "progressive": True}, {"quality": 85, "optimize": True}]
    for k, (name, png) in enumerate(png_cases(tmp)):
        with Image.open(png) as im:
            im = im if im.mode in ("RGB", "L") else im.convert("RGB")
            p = tmp / f"{name}.jpg"
            im.save(p, "JPEG", **opts[k % len(opts)])
        cases.append((name, p))
    return cases


def test_jpeg_bit_exact(binary, processor, tmp_path):
    """JPEG decode (libjpeg-turbo, PIL's settings) and the resulting pixel_values equal PIL + HF exactly."""
    rows, bad = [], []
    for name, path in jpeg_cases(tmp_path):
        r = run_rust(binary, path, tmp_path / f"{name}_jpg")
        with Image.open(path) as im:
            pil = np.array(im.convert("RGB"))
        hf_pix, _ = run_hf(processor, path)
        dec, pix = max_diff(r["decoded"], pil), max_diff(r["pixels"], hf_pix)
        rows.append(f"  {name:18s} decode max abs {dec:g}, pixel_values max abs {pix:g}")
        exact = (np.array_equal(r["decoded"], pil) and r["pixels"].shape == hf_pix.shape
                 and np.array_equal(r["pixels"].view(np.uint32), hf_pix.view(np.uint32)))
        if not exact:
            bad.append(name)
    print(f"\nJPEG parity ({len(rows)} images, max abs diff vs PIL / HF):\n" + "\n".join(rows))
    assert not bad, f"not bit exact: {bad}"
