"""Model-independent parts of the real-weight logits gate: the pass rule, the per-path report, and the
``nrt_run_tp`` staging helpers an engine's ``logits_gate.py`` drives.

Pass rule (``fp32_rule``): against an fp32 golden, the device's median and p90 logits rel L2 are no worse
than bf16 transformers', and the device's top-1 agreement with fp32 is no lower. bf16 transformers is the
accepted precision of the reference implementation, so the device passes when it is at least as close to
fp32 as that reference is.

Engine side (e.g. ``engines/qwen3_6_35b_a3b/logits_gate.py``): build the goldens (bf16 and a layer-wise
fp32 forward, ``fp32_layerwise``), stage and run the step NEFFs (``stage``, ``run_tp``), turn the dumped
hidden rows into logits, then call ``judge_path`` once per path.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np


# ------------------------------------------------------------------ the rule
def rel_l2(a, b):
    """Per row: ||a - b|| / ||b|| over the last axis."""
    return np.linalg.norm(a - b, axis=-1) / np.linalg.norm(b, axis=-1)


def fp32_rule(dev, bf16, fp32):
    """The gate's pass rule (logits rows [n, V] at the same positions): against the fp32 golden, the device's
    median and p90 rel L2 are no worse than bf16 transformers', and its top-1 agreement is no lower.
    Returns (passed, stats)."""
    ed, eb = rel_l2(dev, fp32), rel_l2(bf16, fp32)
    top = fp32.argmax(-1)
    td, tb = dev.argmax(-1) == top, bf16.argmax(-1) == top
    st = {"n": len(fp32), "worse": int((ed > eb).sum()), "rel_dev": ed, "rel_bf16": eb, "top1_dev": float(td.mean()),
          "top1_bf16": float(tb.mean())}
    for k, e in (("dev", ed), ("bf16", eb)):
        st.update({f"{k}_median": float(np.median(e)), f"{k}_p90": float(np.quantile(e, 0.9)),
                   f"{k}_p99": float(np.quantile(e, 0.99)), f"{k}_max": float(e.max())})
    passed = (st["dev_median"] <= st["bf16_median"] and st["dev_p90"] <= st["bf16_p90"]
              and st["top1_dev"] >= st["top1_bf16"])
    return passed, st


def judge_path(what, pos, dev, bf16, fp32, worst=10):
    """Prints the rule's numbers for one path, the device-vs-bf16 numbers and the ``worst`` positions by the
    device's rel L2 vs fp32; returns (passed, stats)."""
    pos = np.asarray(pos)
    passed, st = fp32_rule(dev, bf16, fp32)
    for k, name in (("dev", "device"), ("bf16", "bf16-HF")):
        print(f"{what}: {name} vs fp32 rel L2 median {st[k + '_median']:.3e} p90 {st[k + '_p90']:.3e} p99 "
              f"{st[k + '_p99']:.3e} max {st[k + '_max']:.3e}; top-1 agreement {st['top1_' + k]:.4f}")
    e_db = rel_l2(dev, bf16)
    dt, bt, ft = dev.argmax(-1), bf16.argmax(-1), fp32.argmax(-1)
    diff = dt != bt
    print(f"{what}: device vs bf16-HF rel L2 median {np.median(e_db):.3e} p90 {np.quantile(e_db, 0.9):.3e} max "
          f"{e_db.max():.3e}, top-1 agreement {1 - diff.mean():.4f}; of {int(diff.sum())} top-1 differences fp32 "
          f"sides with the device at {int((diff & (dt == ft)).sum())}, bf16-HF at {int((diff & (bt == ft)).sum())}, "
          f"neither at {int((diff & (dt != ft) & (bt != ft)).sum())}; device worse than bf16-HF at "
          f"{st['worse']}/{st['n']} positions")
    srt = np.sort(fp32, axis=-1)
    gap = srt[:, -1] - srt[:, -2]
    w = np.argsort(-st["rel_dev"])[:worst]
    print(f"{what}: {len(w)} worst (position: device/bf16-HF rel L2 vs fp32, top-1 device/bf16-HF ok, fp32 top-1 "
          "gap): " + ", ".join(f"{pos[i]}: {st['rel_dev'][i]:.3f}/{st['rel_bf16'][i]:.3f} "
                               f"{'y' if dt[i] == ft[i] else 'n'}/{'y' if bt[i] == ft[i] else 'n'} {gap[i]:.2f}"
                               for i in w))
    print(f"{what}: {'PASS' if passed else 'FAIL'} (fp32 rule)")
    return passed, st


# ------------------------------------------------------------------ raw tensors
def bf16_bytes(a) -> bytes:
    import ml_dtypes
    return np.ascontiguousarray(np.asarray(a, np.float32).astype(ml_dtypes.bfloat16)).tobytes()


def from_bf16(path) -> np.ndarray:
    """A raw bf16 file as fp32."""
    return (np.fromfile(path, np.uint16).astype(np.uint32) << 16).view(np.float32)


def round_bf16(a) -> np.ndarray:
    """fp32 values rounded to bf16 (nearest even), returned as fp32."""
    import ml_dtypes
    return np.asarray(a, np.float32).astype(ml_dtypes.bfloat16).astype(np.float32)


def i32_bytes(a) -> bytes:
    return np.ascontiguousarray(np.asarray(a, np.int32)).tobytes()


def ranks_equal(paths) -> bool:
    a = [np.fromfile(p, np.uint8) for p in paths]
    return all(np.array_equal(a[0], b) for b in a[1:])


# ------------------------------------------------------------------ nrt_run_tp
def stage(work: Path, name: str, export_dir: Path, man: dict, inputs: dict, states: Path | None, tp: int) -> Path:
    """A run dir for ``nrt_run_tp``: weights linked from the export, state tensors linked from ``states`` (a
    previous run's dump) or zero files when None, and ``inputs`` (name -> bytes, shared by the ranks)."""
    d = work / name
    for r in range(tp):
        rd = d / f"rank{r}"
        rd.mkdir(parents=True, exist_ok=True)
        for t in man["resident"]:
            dst = rd / f"{t['name']}.bin"
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            if t["kind"] == "weight":
                dst.symlink_to(export_dir / t["files"][r])
            elif states is None:
                with open(dst, "wb") as f:
                    f.truncate(t["bytes"])
            else:
                dst.symlink_to((states / f"rank{r}" / f"{t['name']}.bin").resolve())
    for k, v in inputs.items():
        (d / f"{k}.bin").write_bytes(v)
    return d


def run_tp(run_bin, neff, d: Path, out: Path, tp: int, start_core: int = 0):
    """One ``nrt_run_tp`` run: inputs from ``d``, outputs and updated states dumped to ``out/rank<r>``."""
    out.mkdir(parents=True, exist_ok=True)
    p = subprocess.run([str(run_bin), str(neff), str(d), str(out), str(tp), str(start_core)], capture_output=True,
                       text=True, check=False)
    if p.returncode:
        raise SystemExit(f"nrt_run_tp failed:\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}")
    return p.stdout


def drop_states(out: Path, man: dict, tp: int):
    """Delete the state tensors from a dump once no later run links to them (they are GBs per run)."""
    for r in range(tp):
        for t in man["resident"]:
            if t["kind"] != "weight":
                (out / f"rank{r}" / f"{t['name']}.bin").unlink(missing_ok=True)


# ------------------------------------------------------------------ fp32 golden
def fp32_layerwise(model):
    """fp32 compute with bf16 weights in memory: parameters outside the decoder layers become fp32; each
    decoder layer's parameters are fp32 copies only while it runs (one layer's fp32 copy at a time)."""
    for n, p in model.named_parameters():
        if ".layers." not in n:
            p.data = p.data.float()

    def up(mod, args):
        mod._bf16 = {n: p.data for n, p in mod.named_parameters()}
        for p in mod.parameters():
            p.data = p.data.float()

    def down(mod, args, out):
        for n, p in mod.named_parameters():
            p.data = mod._bf16[n]
        del mod._bf16

    for layer in model.model.layers:
        layer.register_forward_pre_hook(up)
        layer.register_forward_hook(down)
