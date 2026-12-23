"""First device check of DeepSeek-V4.1-Flash on a trn2.48xlarge (LNC2, 64 ranks), from the export.py output.

    # 1. stage a step NEFF's inputs (weights as links into the export, zero states, per-step inputs, and
    #    outputs.json naming the NEFF's output_<i>); engram layers (1, 14) need transformers for the golden
    #    hasher, or --engram-tables EXP/engram_hash.json (engram_tables.py) without it
    python -m engines.deepseek_v4_1_flash.device_check stage --export EXP --layers 0 --steps 256 \\
        --tokenizer CKPT --out STAGE
    # 2. run it on the device: weights and states loaded once, 256 decode steps of one sequence; with LNC2
    #    the 64 ranks are the logical cores 0-63
    NEURON_RT_ROOT_COMM_ID=127.0.0.1:62182 NEURON_RT_VISIBLE_CORES=0-63 NEURON_LOGICAL_NC_CONFIG=2 \\
    cargo run --release --features neuron --example nrt_rollout_tp -- NEFFS/decode_1_L0/kernel.neff STAGE OUT 64
    # 3. the same steps through the lockstep NumPy executor (the program's reference semantics, matched to
    #    the model repo's inference/model.py by tests/test_logit_match.py) on the same exported weights
    python -m engines.deepseek_v4_1_flash.device_check compare --export EXP --stage STAGE --device-out OUT
    # 4. timing of the 40-layer NEFFs against the entitlement floors (same environment as 2)
    python -m engines.deepseek_v4_1_flash.device_check time --neffs NEFFS --nrt-time BIN

With ``--bucket B`` (a decode_B NEFF) B sequences run side by side in slots 1 .. B, row r reading the token
stream from offset 17 * r; compare reports every (step, row). The decode check feeds one sequence (slot 1) a
fixed token stream, one token per step, so both sides see the
same tokens (teacher forcing) and the states (window ring, compressed KV, index keys, pooling state) carry
over 256 steps. ``compare`` reports per step the logits' relative L2 distance, whether the argmax agrees,
and the gap (reference logit at its argmax minus at the device's argmax, over the reference logit norm; near 0 = a tie).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np

F32 = np.float32
# entitlement floors (ms): fp8 weights floor_ideal / with collectives at measured nccom latency (T001, STATUS.md),
# and floor_ideal of the first-device format (T008: bf16 dense linears, e4m3 experts), which these NEFFs use
FLOORS = {"decode:1": {"fp8_ideal": 2.571, "fp8_nccom": 3.41, "t008_ideal": 3.463},
          "decode:32": {"fp8_ideal": 8.77, "fp8_nccom": 10.85, "t008_ideal": 9.98},
          "prefill:128": {"fp8_ideal": 14.9, "t008_ideal": 15.6},
          "prefill:1024": {"fp8_ideal": 16.0, "fp8_nccom": 21.18, "t008_ideal": 17.0}}
SLOT = 1


def _progs(layers, opts, tp, phase="decode", bucket=1):
    from engines.deepseek_v4_1_flash.build_step import build_program
    return [build_program(phase, bucket, layers, opts, rank=r) for r in range(tp)]


def _ident(name):
    from usmith.graph.lower_nki import ident
    return ident(name)


def _np_dtype(dt):
    from engines.deepseek_v4_1_flash.step_sim import _np_dtype as f
    return f(dt)


def _token_stream(tokenizer_dir, n):
    text = ("The Trainium2 chip has eight NeuronCores. Each core has a tensor engine, a vector engine, a scalar "
            "engine and a general purpose SIMD engine, and they share the on-chip SRAM. ") * 64
    try:
        from tokenizers import Tokenizer
        ids = Tokenizer.from_file(str(Path(tokenizer_dir) / "tokenizer.json")).encode(text).ids
    except Exception as e:  # noqa: BLE001  no tokenizer: a deterministic id stream still checks the numerics
        print(f"tokenizer unavailable ({e}); using a fixed id stream")
        ids = list((np.arange(4 * n) * 7919 + 17) % 120000)
    return np.asarray(ids[:n], np.int32)


def _engram_ids(ckpt_dir, tokens):
    """[T, n_engram_layers, n_hash_cols]: the golden's n-gram hash (inference/model.py NgramHashState) with the
    checkpoint's tokenizer and its inference/config.json."""
    import torch
    from transformers import AutoTokenizer

    from engines.deepseek_v4_1_flash.golden import engram as E
    from engines.deepseek_v4_1_flash.golden import model as G
    cfgj = json.loads((Path(ckpt_dir) / "inference" / "config.json").read_text())
    known = set(G.ModelArgs.__dataclass_fields__)
    args = G.ModelArgs(**{k: v for k, v in cfgj.items() if k in known}, max_batch_size=1,
                       max_seq_len=len(tokens) + 8)
    h = E.NgramHashState(args, E.EngramLayout.from_args(args), AutoTokenizer.from_pretrained(str(ckpt_dir)))  # ty: ignore[invalid-argument-type]
    with torch.inference_mode():
        return h(torch.as_tensor(tokens[None].astype(np.int64)), 0)[0].numpy().astype(np.int32)


def stage(a):
    from usmith.graph.lower_nki import ident
    exp = Path(a.export)
    man = json.loads((exp / "manifest.json").read_text())
    tp = man["tp"]
    layers = [int(x) for x in a.layers.split(",")]
    opts = a.opts or man["opts"]
    phase = getattr(a, "phase", "decode")
    B = a.bucket
    nv = getattr(a, "nvalid", 0) or B
    if not 1 <= nv <= B:
        raise ValueError(f"--nvalid {nv} must be in 1..{B}")
    progs = _progs(layers, opts, tp, phase=phase, bucket=B)
    p0 = progs[0]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {r["program_name"]: r for r in man["resident"]}
    for name, t in p0.tensors.items():
        if t.kind == "weight":
            e = res[name]
            for r in range(tp):
                d = out / f"rank{r}"
                d.mkdir(exist_ok=True)
                link = d / f"{ident(name)}.bin"
                if not link.exists():
                    link.symlink_to((exp / e["files"][r]).resolve())
        elif t.kind == "state":  # zeroed once (all ranks read the same file)
            np.zeros(t.shape, _np_dtype(t.dtype)).tofile(out / f"{ident(name)}.bin")
    if "engram_row0" in p0.tensors:  # rank r's first table row per engram layer
        from engines.deepseek_v4_1_flash.config import DSV41_FLASH as cfg
        for r in range(tp):
            v = np.array([r * -(-R // tp) for R in cfg.engram_rows], np.int32)
            v.tofile(out / f"rank{r}" / "engram_row0.bin")
    if phase == "prefill":
        toks = _token_stream(a.tokenizer, a.steps * nv)
        rows_toks = [toks]
    else:
        # row r (slot SLOT + r) reads the token stream from offset 17 * r: B different sequences, same positions
        base = _token_stream(a.tokenizer, a.steps + 17 * (B - 1))
        rows_toks = [base[17 * r:17 * r + a.steps] for r in range(B)]
        toks = rows_toks[0]
    eids = None  # [B][T, L, c] (or [1][steps * nv, L, c] for prefill)
    if "engram_ids" in p0.tensors:
        if a.engram_tables:  # the exported tables (serve_manifest / engram_tables.py): no transformers needed
            from engines.deepseek_v4_1_flash.engram_tables import hash_ids
            tab = json.loads(Path(a.engram_tables).read_text())
            eids = [hash_ids(tab, t).astype(np.int32) for t in rows_toks]
        else:
            eids = [_engram_ids(a.tokenizer, t) for t in rows_toks]
    from usmith.runtime.export import _io
    (out / "outputs.json").write_text(json.dumps({o["neff_name"]: o["name"] for o in _io(p0, "output")}))
    for k in range(a.steps):
        sd = out / "steps" / str(k)
        sd.mkdir(parents=True, exist_ok=True)
        if phase == "prefill":
            s0 = k * nv
            tk = np.empty(B, np.int32)
            tk[:nv] = toks[s0:s0 + nv]
            if nv < B:  # non-zero sentinels in back-padded rows to verify inertness on device
                tk[nv:] = (np.arange(B - nv, dtype=np.int32) * 13 + 7) % 120000
            pos = np.zeros(B, np.int32)
            pos[:nv] = np.arange(s0, s0 + nv, dtype=np.int32)
            tk.tofile(sd / "tokens.bin")
            pos.tofile(sd / "positions.bin")
            np.full(B, SLOT, np.int32).tofile(sd / "slots.bin")
            np.array([nv], np.int32).tofile(sd / "nvalid.bin")
            if eids is not None:
                ek = np.zeros((B, *eids[0].shape[1:]), np.int32)
                ek[:nv] = eids[0][s0:s0 + nv]
                ek.tofile(sd / "engram_ids.bin")
        else:
            np.array([t[k] for t in rows_toks], np.int32).tofile(sd / "tokens.bin")
            np.full(B, k, np.int32).tofile(sd / "positions.bin")
            np.arange(SLOT, SLOT + B, dtype=np.int32).tofile(sd / "slots.bin")
            np.array([B], np.int32).tofile(sd / "nvalid.bin")
            if eids is not None:
                np.concatenate([e[k:k + 1] for e in eids], 0).tofile(sd / "engram_ids.bin")
    (out / "stage.json").write_text(json.dumps({"phase": phase, "layers": layers, "opts": opts, "tp": tp,
                                                "steps": a.steps, "bucket": B, "nvalid": nv, "slot": SLOT,
                                                "tokens": toks.tolist(),
                                                "row_tokens": [t.tolist() for t in rows_toks]}))
    print(f"staged {a.steps} {phase} steps (bucket={B}, nvalid={nv}) in {out}")


def _load_rank_data(exp: Path, man, progs, stage_dir: Path):
    """Per-rank {name: fp32 array} for the lockstep executor; a replicated tensor is one shared array."""
    res = {r["program_name"]: r for r in man["resident"]}
    shared = {}
    data = []
    for r, p in enumerate(progs):
        d = {}
        for name, t in p.tensors.items():
            if t.kind == "weight":
                rel = res[name]["files"][r]
                if rel in shared:
                    d[name] = shared[rel]
                    continue
                v = np.fromfile(exp / rel, _np_dtype(t.dtype)).reshape(t.shape)
                v = v.astype(F32) if t.dtype != "int32" else v
                if rel.startswith("shared/"):
                    shared[rel] = v
                d[name] = v
            elif t.kind == "state":
                d[name] = np.zeros(t.shape, F32)
            elif name == "engram_row0":
                d[name] = np.fromfile(stage_dir / f"rank{r}" / "engram_row0.bin", np.int32)
        data.append(d)
    return data


def compare(a):
    from engines.deepseek_v4_1_flash import step_sim
    st = json.loads((Path(a.stage) / "stage.json").read_text())
    exp = Path(a.export)
    man = json.loads((exp / "manifest.json").read_text())
    phase = st.get("phase", "decode")
    B = st.get("bucket", 1)
    progs = _progs(st["layers"], st["opts"], st["tp"], phase=phase, bucket=B)
    envs = _load_rank_data(exp, man, progs, Path(a.stage))
    lt = progs[0].tensors["logits"]
    n_out = int(lt.shape[0])  # B rows for decode, 1 row (last real token via take_row) for prefill
    rows = []
    steps = a.steps or st["steps"]
    for k in range(steps):
        sd = Path(a.stage) / "steps" / str(k)
        for e in envs:
            for n in ("tokens", "positions", "slots", "nvalid", "engram_ids"):
                if (sd / f"{n}.bin").exists():
                    e[n] = np.fromfile(sd / f"{n}.bin", np.int32).reshape(progs[0].tensors[n].shape)
        step_sim.lockstep(progs, envs, inplace=True)
        refs = envs[0]["logits"].reshape(n_out, -1)
        devs = np.fromfile(Path(a.device_out) / f"step{k}" / "logits.bin", _np_dtype(lt.dtype)).astype(F32).reshape(n_out, -1)
        tp = Path(a.device_out) / f"step{k}" / "next_tokens.bin"
        tdev = np.fromfile(tp, np.int32).reshape(-1) if tp.exists() else None
        tref = np.asarray(envs[0]["next_tokens"]).reshape(-1) if "next_tokens" in envs[0] else None
        for b in range(n_out):  # one entry per (step, output row)
            ref, dev = refs[b], devs[b]
            rel = float(np.linalg.norm(dev - ref) / max(np.linalg.norm(ref), 1e-30))
            ia, ib = int(ref.argmax()), int(dev.argmax())
            # how close the reference's top choice is to the device's: a flip with a gap near 0 is a tie
            gap = float((ref[ia] - ref[ib]) / max(np.linalg.norm(ref), 1e-30))
            row = {"step": k, "row": b, "rel_l2": rel, "argmax_ref": ia, "argmax_dev": ib, "gap": gap,
                   "dev_logits_l2": float(np.linalg.norm(dev)), "dev_logits_nonzero": int(np.count_nonzero(dev))}
            # next_tokens comes from the per-rank head shards (argmax_local -> argmax_ag -> argmax_pairs), not
            # from the gathered logits: it can be right while the logits output is wrong, and the reverse
            if tref is not None:
                row["tok_ref"] = int(tref[b])
            if tdev is not None:
                row["tok_dev"] = int(tdev[b])
            if b < n_out - 1:
                rows.append(row)
                print(json.dumps(row), flush=True)
        for name, t in progs[0].tensors.items():  # USMITH_EXPOSE debug outputs (build_step.expose)
            if t.kind != "output" or name in ("logits", "next_tokens"):
                continue
            fp = Path(a.device_out) / f"step{k}" / f"{name.replace('.', '_')}.bin"
            fp = fp if fp.exists() else Path(a.device_out) / f"step{k}" / f"{_ident(name)}.bin"
            if not fp.exists():
                continue
            d = np.fromfile(fp, _np_dtype(t.dtype)).astype(F32).reshape(-1)
            e = np.asarray(envs[0][name], F32).reshape(-1)
            row.setdefault("exposed", {})[name] = {  # ty: ignore[no-matching-overload]
                "rel_l2": float(np.linalg.norm(d - e) / max(np.linalg.norm(e), 1e-30)),
                "dev_nonzero": int(np.count_nonzero(d)), "dev_l2": float(np.linalg.norm(d))}
        rows.append(row)
        print(json.dumps(rows[-1]), flush=True)
    agree = np.mean([r["argmax_ref"] == r["argmax_dev"] for r in rows])
    summ = {"phase": phase, "bucket": B, "steps": steps, "rows": n_out,
            "rel_l2_median": float(np.median([r["rel_l2"] for r in rows])),
            "rel_l2_max": float(max(r["rel_l2"] for r in rows)), "argmax_agree": float(agree),
            "flip_gap_max": max([r["gap"] for r in rows if r["argmax_ref"] != r["argmax_dev"]], default=0.0),
            "dev_logits_zero_steps": int(sum(r["dev_logits_nonzero"] == 0 for r in rows))}
    ex = {}
    for r in rows:  # per exposed tensor: first step and count of steps with rel_l2 > 0.05
        for n, v in r.get("exposed", {}).items():  # ty: ignore[missing-union-attribute]
            q = ex.setdefault(n, {"bad_steps": 0, "first_bad": None, "zero_steps": 0})
            if v["rel_l2"] > 0.05:
                q["bad_steps"] += 1
                q["first_bad"] = r["step"] if q["first_bad"] is None else q["first_bad"]
            q["zero_steps"] += v["dev_nonzero"] == 0
    if ex:
        summ["exposed"] = ex
        print(json.dumps({"exposed_in_program_order": list(ex)}))
    tok = [r for r in rows if "tok_dev" in r and "tok_ref" in r]
    if tok:
        summ["next_tokens_agree"] = float(np.mean([r["tok_dev"] == r["tok_ref"] for r in tok]))
        summ["next_tokens_vs_ref_argmax"] = float(np.mean([r["tok_dev"] == r["argmax_ref"] for r in tok]))
    print(json.dumps(summ))
    Path(a.device_out, "compare.json").write_text(json.dumps({"summary": summ, "steps": rows}, indent=1))


def time_neffs(a):
    res = {}
    for prog, sub in (("decode:1", "decode_1_Lall"), ("decode:8", "decode_8_Lall"), ("decode:32", "decode_32_Lall"),
                      ("prefill:128", "prefill_128_Lall"), ("prefill:256", "prefill_256_Lall"),
                      ("prefill:1024", "prefill_1024_Lall"), ("prefill:2048", "prefill_2048_Lall"),
                      ("mixed:8x1024", "mixed_8x1024_Lall"), ("mixed:32x1024", "mixed_32x1024_Lall")):
        neff = Path(a.neffs) / sub / "kernel.neff"
        if not neff.exists():
            continue
        env = dict(os.environ)
        b = prog.split(":")[1]
        if prog.startswith("prefill"):  # every chunk row real (a zero nvalid reads row -1)
            env["NRT_TIME_FILL"] = f"nvalid={b}"
        elif prog.startswith("mixed"):
            B, C = b.split("x")
            env["NRT_TIME_FILL"] = f"nvalid_dec={B},nvalid_chunk={C}"
        else:
            env["NRT_TIME_FILL"] = f"nvalid={b}"
        cp = subprocess.run([a.nrt_time, str(neff), "64", str(a.k), "1", "0"], capture_output=True, text=True, env=env,
                            check=False)
        m = re.search(r"median ([0-9.]+) us", cp.stdout)
        res[prog] = {"median_ms": float(m.group(1)) / 1e3 if m else None, "floors_ms": FLOORS.get(prog),
                     "rc": cp.returncode, "tail": cp.stdout[-400:] + cp.stderr[-400:]}
        print(prog, json.dumps(res[prog]), flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("stage")
    s.add_argument("--export", required=True)
    s.add_argument("--layers", default="0")
    s.add_argument("--opts", default=None, help="default: the export's")
    s.add_argument("--phase", choices=("decode", "prefill"), default="decode")
    s.add_argument("--steps", type=int, default=256)
    s.add_argument("--bucket", type=int, default=1, help="decode rows B or prefill chunk C")
    s.add_argument("--nvalid", type=int, default=0, help="prefill: real tokens per chunk (default: bucket; < bucket tests back-padding)")
    s.add_argument("--tokenizer", default=".", help="the checkpoint directory (tokenizer.json, inference/config.json)")
    s.add_argument("--engram-tables", default=None,
                   help="engram_hash.json (engram_tables.py): engram ids without transformers")
    s.add_argument("--out", required=True)
    c = sp.add_parser("compare")
    c.add_argument("--export", required=True)
    c.add_argument("--stage", required=True)
    c.add_argument("--device-out", required=True)
    c.add_argument("--steps", type=int, default=0)
    t = sp.add_parser("time")
    t.add_argument("--neffs", required=True)
    t.add_argument("--nrt-time", required=True, help="the built nrt_time_tp example")
    t.add_argument("--k", type=int, default=50)
    t.add_argument("--out", default="device_times.json")
    a = ap.parse_args(argv)
    {"stage": stage, "compare": compare, "time": time_neffs}[a.cmd](a)


if __name__ == "__main__":
    main()
