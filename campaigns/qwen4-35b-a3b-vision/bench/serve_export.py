"""Assemble an image-serving export from the text export and the encoder export (symlinks, no copies)."""
import json
import sys
from pathlib import Path

from engines.qwen4_35b_a3b.export import ENC_CACHE_ROWS, mm_spec
from engines.qwen4_35b_a3b.model import Qwen4Config

src, vis, dst = (Path(a) for a in sys.argv[1:4])
m = json.loads((src / "manifest.json").read_text())
model = (src / m["ple"]["model_path"]).resolve()
cfg = Qwen4Config.from_hf(model)
m["ple"]["model_path"] = str(model)
m["mm"] = mm_spec(model, cfg, ENC_CACHE_ROWS)
m["resident"] = [r for r in m["resident"] if r["name"] != "enc_cache"]
m["resident"].append({"name": "enc_cache", "kind": "enc_cache", "shape": [ENC_CACHE_ROWS, cfg.hidden],
                      "dtype": "bf16", "bytes": ENC_CACHE_ROWS * cfg.hidden * 2, "files": []})
keep = sys.argv[4].split(",")  # program keys, e.g. decode:1,prefill:1024
m["programs"] = {k: m["programs"][k] for k in keep}
neffs = {c["neff"] for p in m["programs"].values() for c in p["calls"]}
m["neffs"] = {k: v for k, v in m["neffs"].items() if k in neffs}
m["decode_buckets"] = sorted(int(k.split(":")[1]) for k in keep if k.startswith("decode:"))
m["prefill_buckets"] = sorted(int(k.split(":")[1]) for k in keep if k.startswith("prefill:"))
if not any(k.startswith("mixed:") for k in keep):
    m["mixed_chunk"] = None
v = json.loads((vis / "manifest.json").read_text())["vision"]
m["vision"] = v
dst.mkdir(parents=True, exist_ok=True)
(dst / "neff").mkdir(exist_ok=True)
nv = dst / v["neff"]
if not nv.exists():
    nv.symlink_to((vis / v["neff"]).resolve())
for r in range(m["tp"]):
    d = dst / f"rank{r}"
    d.mkdir(exist_ok=True)
    for f in (src / f"rank{r}").iterdir():
        if not (d / f.name).exists():
            (d / f.name).symlink_to(f.resolve())
    if not (d / "vision").exists():
        (d / "vision").symlink_to((vis / f"rank{r}" / "vision").resolve())
(dst / "manifest.json").write_text(json.dumps(m, indent=1))
print("mm", {k: m["mm"][k] for k in ("image_token_id", "enc_cache_rows", "mrope_section")})
print("programs", list(m["programs"]), "neffs", m["neffs"], "vision", v["neff"], v["patches"])
