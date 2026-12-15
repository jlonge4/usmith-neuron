"""Real-weight logits gate: the exported 40-layer NEFFs on the NeuronCores vs transformers on the CPU.

Two phases, run separately so only one large job holds host memory at a time:

    python -m engines.qwen4_35b_a3b.logits_gate golden <model_dir> <out.npz> [--steps N]
        transformers (bf16, CPU, layers past --cpu-gb offloaded to disk): greedy continuation of a fixed prompt; saves the prompt, the greedy tokens
        and the logits of the last prompt row and of every greedy row.
    python -m engines.qwen4_35b_a3b.logits_gate device <export_dir> <golden.npz> <work_dir> --run <nrt_run_tp>
        prefill:1024 on the prompt, then decode:1 steps fed the golden tokens (teacher forcing), each from the
        state the previous run dumped. The programs return the LM-head input x; logits = x @ lm_head on the
        host. Reports rel L2, top-1 and top-5 overlap per row.

The device phase uses rust/usmith-serve's ``nrt_run_tp`` (inputs ``<dir>/rank<r>/<name>.bin``; outputs and
updated states dumped per rank). Weights are symlinks into the export; ``ple_rows`` come from the host n-gram
hasher and the checkpoint's table (``ngram.py``), as the server computes them.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

PROMPT = ("The history of the printing press begins in the fifteenth century, when Johannes Gutenberg "
          "combined movable metal type, oil-based ink and a wooden screw press. Within fifty years")
D, TP = 2048, 8


def golden(model_dir, out, steps, cpu_gb=20):
    import torch
    from transformers import AutoTokenizer
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM
    tok = AutoTokenizer.from_pretrained(model_dir)
    ids = tok(PROMPT)["input_ids"]
    # weights beyond ``cpu_gb`` stay on disk and load per module on use (accelerate offload): the host keeps
    # its memory headroom; each forward re-reads the offloaded layers from the NVMe
    model = Qwen4MoeForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, device_map="auto",
                                                max_memory={"cpu": f"{cpu_gb}GiB"},
                                                offload_folder=str(Path(out).parent / "offload")).eval()
    seq, rows = list(ids), []
    with torch.no_grad():
        for _ in range(steps + 1):  # no cache: every row from a full forward
            lg = model(torch.tensor([seq])).logits[0, -1].float().numpy()
            rows.append(lg)
            seq.append(int(lg.argmax()))
    np.savez(out, prompt=np.array(ids, np.int32), tokens=np.array(seq[len(ids):], np.int32),
             logits=np.stack(rows))
    print("golden:", len(ids), "prompt tokens; greedy:", repr(tok.decode(seq[len(ids):])))


def _bf16(a) -> bytes:
    import ml_dtypes
    return np.ascontiguousarray(np.asarray(a, np.float32).astype(ml_dtypes.bfloat16)).tobytes()


def _from_bf16(path) -> np.ndarray:
    return (np.fromfile(path, np.uint16).astype(np.uint32) << 16).view(np.float32)


def _i32(a) -> bytes:
    return np.ascontiguousarray(np.asarray(a, np.int32)).tobytes()


class Host:
    """The host's per-sequence n-gram history and the checkpoint's (memory-mapped) n-gram table."""

    def __init__(self, model_dir):
        from transformers import AutoConfig

        from engines.qwen4_35b_a3b.ngram import NGramHasher
        from usmith.models.qwen3 import read_safetensors
        cfg = AutoConfig.from_pretrained(model_dir)
        self.hasher = NGramHasher.from_hf(getattr(cfg, "text_config", cfg))
        self.table = None
        for f in sorted(Path(model_dir).glob("*.safetensors")):
            for k, v in read_safetensors(f).items():
                if k.endswith("ngram_embedding.weight"):
                    self.table = v
        assert self.table is not None, "no ngram_embedding.weight in the checkpoint"
        self.hist = None

    def rows(self, tokens):
        from engines.qwen4_35b_a3b.ngram import gather_rows
        ids, self.hist = self.hasher.ids(tokens, self.hist)
        return np.asarray(gather_rows(self.table, ids), np.float32)


def _stage(work: Path, name: str, export_dir: Path, man: dict, inputs: dict, states: Path | None) -> Path:
    """A run dir: weights linked from the export, states from ``states`` (a previous dump; zeros if None)."""
    d = work / name
    for r in range(TP):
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


def _run(run_bin, neff, d: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    p = subprocess.run([str(run_bin), str(neff), str(d), str(out), str(TP), "0"], capture_output=True, text=True, check=False)
    if p.returncode:
        raise SystemExit(f"nrt_run_tp failed:\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}")


def _compare(what, x_rows, lm, ref):
    """Per-rank logits of row 0 of the x dumps vs the golden row."""
    out = []
    for r, x in enumerate(x_rows):
        lg = x.reshape(-1, D)[0] @ lm
        e = float(np.linalg.norm(lg - ref) / np.linalg.norm(ref))
        top5 = len(set(np.argsort(-lg)[:5]) & set(np.argsort(-ref)[:5]))
        out.append((e, int(lg.argmax()) == int(ref.argmax()), top5))
    e = max(o[0] for o in out)
    print(f"{what}: logits rel L2 max over ranks {e:.3e}; top-1 {'match' if out[0][1] else 'MISMATCH'} "
          f"(device {int((x_rows[0].reshape(-1, D)[0] @ lm).argmax())}, golden {int(ref.argmax())}); "
          f"top-5 overlap {out[0][2]}/5")
    return out


def device(export_dir, gold, work, run_bin, steps=None):
    export_dir, work = Path(export_dir).resolve(), Path(work)
    man = json.loads((export_dir / "manifest.json").read_text())
    host = Host((export_dir / man["ple"]["model_path"]).resolve())
    g = np.load(gold)
    prompt, toks, ref = g["prompt"], g["tokens"], g["logits"]
    n0, steps = len(prompt), min(steps or len(toks) - 1, len(toks) - 1)
    ps = man["layout"]["page_size"]
    P = ps * man["layout"]["max_pages_per_seq"]
    C = max(man["prefill_buckets"][:1] or [1024])
    lm = np.concatenate([_from_bf16(export_dir / f"rank{r}/lm_head.bin").reshape(D, -1) for r in range(TP)], axis=1)
    neff = lambda k: export_dir / man["neffs"][k]

    def kv(p):
        return ps + np.asarray(p)  # the sequence's pages are 1.. (page 0 is scratch)

    pos = np.arange(C)
    tok = np.zeros(C, np.int32)
    tok[:n0] = prompt
    rows = np.zeros((C, 2048), np.float32)
    rows[:n0] = host.rows(prompt)
    inputs = {"tokens": _i32(tok), "positions": _i32(pos), "chunk_len": _i32([[n0]]),
              "slots": _i32(np.where(pos < n0, kv(pos), pos % ps)), "prior_rows": _i32(np.zeros(P)),
              "prior_used": _i32([0]), "state_slot": _i32([1]), "ple_rows": _bf16(rows)}
    d = _stage(work, "prefill", export_dir, man, inputs, None)
    _run(run_bin, neff(f"prefill_{C}"), d, work / "prefill_out")
    res = [_compare("prefill", [_from_bf16(work / f"prefill_out/rank{r}/output_1.bin") for r in range(TP)], lm,
                    ref[0])]
    prev = work / "prefill_out"
    for k in range(steps):
        p = n0 + k
        prior = np.where(np.arange(P) < p, kv(np.arange(P)), 0)
        inputs = {"tokens": _i32([toks[k]]), "positions": _i32([p]), "slots": _i32([kv(p)]),
                  "prior_rows": _i32(prior[None]), "prior_used": _i32([p]), "state_slots": _i32([1]),
                  "ple_rows": _bf16(host.rows([toks[k]]))}
        d = _stage(work, f"dec{k}", export_dir, man, inputs, prev)
        _run(run_bin, neff("decode_1"), d, work / f"dec{k}_out")
        res.append(_compare(f"decode {k}", [_from_bf16(work / f"dec{k}_out/rank{r}/output_1.bin")
                                            for r in range(TP)], lm, ref[k + 1]))
        prev = work / f"dec{k}_out"
    e = max(o[0] for row in res for o in row)
    top1 = sum(row[0][1] for row in res)
    print(f"GATE: {len(res)} rows, logits rel L2 max {e:.3e}, top-1 {top1}/{len(res)}")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("golden")
    a.add_argument("model_dir")
    a.add_argument("out")
    a.add_argument("--steps", type=int, default=8)
    a.add_argument("--cpu-gb", type=int, default=20, help="weights kept in host memory; the rest is read from disk")
    b = sub.add_parser("device")
    b.add_argument("export_dir")
    b.add_argument("golden")
    b.add_argument("work")
    b.add_argument("--run", required=True)
    b.add_argument("--steps", type=int)
    o = ap.parse_args(argv)
    if o.cmd == "golden":
        golden(o.model_dir, o.out, o.steps, o.cpu_gb)
    else:
        device(o.export_dir, o.golden, o.work, o.run, o.steps)


if __name__ == "__main__":
    main()
