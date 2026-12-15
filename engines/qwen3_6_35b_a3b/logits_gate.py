"""Real-weight logits gate, teacher-forced: the exported 40-layer NEFFs on the NeuronCores vs transformers (CPU).

Three phases, run one at a time so only one large job holds host memory:

    python -m engines.qwen3_6_35b_a3b.logits_gate golden <model_dir> <text_file> <out.npz> [--tokens 512] [--fp32]
        transformers' Qwen3_5MoeForCausalLM with the checkpoint's bf16 weights memory-mapped: one forward over
        the first N tokens of the text, logits at every position. ``--fp32`` computes in fp32 (each decoder
        layer's weights are fp32 copies only while it runs): the reference the rule measures against.
    python -m engines.qwen3_6_35b_a3b.logits_gate device <export_dir> <golden.npz> <work_dir> --run <nrt_run_tp>
            [--decode 64]
        (A) the serving prefill:1024 NEFF on all N tokens; it returns h (before the final norm) of every row.
        (B) the serving programs as the server runs them: prefill:1024 on the first N - decode tokens, then
        decode:1 on each remaining token from the state the previous run dumped. Saves h per position.
    python -m engines.qwen3_6_35b_a3b.logits_gate judge <export_dir> <golden.npz> <golden_fp32.npz> <work_dir>
        logits = final norm (1 + w, fp32, rounded to bf16 as the device head does) @ lm_head on the host, then
        ``usmith.logits_gate.fp32_rule`` per path. Exit 1 when a path fails.

The device phase uses rust/usmith-serve's ``nrt_run_tp`` (inputs ``<dir>/rank<r>/<name>.bin``; outputs and
updated states dumped per rank). Weights are symlinks into the export. Inputs follow STEP_INTERFACE.md and
``staged.rs``: the sequence owns KV pages 1.. (page 0 is scratch) and DeltaNet state slot 1.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from usmith.logits_gate import (
    drop_states,
    fp32_layerwise,
    from_bf16,
    i32_bytes,
    judge_path,
    ranks_equal,
    rel_l2,
    round_bf16,
    run_tp,
    stage,
)

D, TP, EPS = 2048, 8, 1e-6
SLOT = 1  # the sequence's DeltaNet state slot (0 is scratch)


# ------------------------------------------------------------------ transformers golden
def mmap_model(model_dir):
    """transformers' Qwen3_5MoeForCausalLM (text model) whose parameters are views of the memory-mapped
    safetensors, bf16 as stored: no copy of the 67 GB of weights in anonymous memory. Vision and MTP tensors
    are skipped."""
    import torch
    from transformers import AutoConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        Qwen3_5MoeForCausalLM,
    )

    from usmith.models.qwen3 import read_safetensors
    text = AutoConfig.from_pretrained(model_dir).text_config
    with torch.device("meta"):
        model = Qwen3_5MoeForCausalLM(text)
    want = model.state_dict()
    sd = {}
    for f in sorted(Path(model_dir).glob("*.safetensors")):
        for k, v in read_safetensors(f).items():
            name = k.replace("model.language_model.", "model.", 1)
            if name in want:
                sd[name] = (torch.from_numpy(v.view(np.int16)).view(torch.bfloat16) if v.dtype.name == "bfloat16"
                            else torch.from_numpy(v))
    missing = sorted(set(want) - set(sd))
    if missing:
        raise SystemExit(f"checkpoint lacks {len(missing)} tensors, e.g. {missing[:5]}")
    bad = [k for k in want if tuple(want[k].shape) != tuple(sd[k].shape)]
    if bad:
        raise SystemExit(f"shape mismatch: {[(k, tuple(want[k].shape), tuple(sd[k].shape)) for k in bad[:5]]}")
    model.load_state_dict(sd, assign=True, strict=True)
    # non-persistent buffers (rotary inv_freq) are still meta: rebuild those parameter-free modules on the CPU
    for mname, mod in list(model.named_modules()):
        if any(b.is_meta for b in mod.buffers(recurse=False)):
            if any(True for _ in mod.parameters(recurse=False)):
                raise SystemExit(f"{mname}: meta buffers in a module with parameters")
            fresh = type(mod)(text)
            for bname, b in fresh.named_buffers(recurse=False):
                mod._buffers[bname] = b
    left = [n for n, b in model.named_buffers() if b.is_meta]
    if left:
        raise SystemExit(f"buffers without values: {left[:5]}")
    return model.eval()


def golden(model_dir, text_file, out, n, fp32=False):
    """transformers' logits at every position of the first ``n`` tokens of ``text_file`` (one forward)."""
    import warnings

    import torch
    from transformers import AutoTokenizer
    warnings.filterwarnings("ignore")
    ids = AutoTokenizer.from_pretrained(model_dir)(Path(text_file).read_text())["input_ids"][:n]
    if len(ids) < n:
        raise SystemExit(f"{text_file}: {len(ids)} tokens < {n}")
    model = mmap_model(model_dir)
    if fp32:
        fp32_layerwise(model)
    t = time.time()
    with torch.no_grad():
        lg = model(torch.tensor([ids]), use_cache=False).logits[0].float().numpy()
    np.savez(out, prompt=np.array(ids, np.int32), logits=lg)
    agree = float((lg.argmax(-1)[:-1] == np.array(ids[1:])).mean())
    print(f"golden ({'fp32' if fp32 else 'bf16'}): {n} tokens, logits {lg.shape}, forward {time.time() - t:.0f} s; "
          f"next-token top-1 = text token at {agree:.3f} of positions")


# ------------------------------------------------------------------ host head
def head_logits(h, w1p, lm_head, eps=EPS):
    """The device head on the host: h [n, D] (before the final norm) -> fp32 logits [n, V]. RMSNorm in fp32
    times ``w1p`` (= 1 + gamma, fp32), rounded to bf16 (the device norm writes bf16), then @ lm_head [D, V]."""
    h = np.asarray(h, np.float32)
    xn = h / np.sqrt(np.mean(h * h, axis=-1, keepdims=True) + eps) * np.asarray(w1p, np.float32).reshape(1, -1)
    return round_bf16(xn) @ lm_head


def _head_weights(export_dir: Path):
    lm = np.concatenate([from_bf16(export_dir / f"rank{r}/lm_head.bin").reshape(D, -1) for r in range(TP)], axis=1)
    w1p = np.fromfile(export_dir / "rank0/final_norm.bin", np.float32)
    return w1p, lm


# ------------------------------------------------------------------ device runs
def device(export_dir, gold, work, run_bin, n_dec=64):
    """Teacher-forced: (A) prefill:C on all N tokens gives h at every position; (B) prefill:C on the first
    N - n_dec tokens then decode:1 on each remaining token from the dumped state gives positions
    N - n_dec - 1 .. N - 1. Saves ``work/device_h.npz``."""
    export_dir, work = Path(export_dir).resolve(), Path(work)
    work.mkdir(parents=True, exist_ok=True)
    man = json.loads((export_dir / "manifest.json").read_text())
    prompt = np.load(gold)["prompt"]
    N = len(prompt)
    ps = man["layout"]["page_size"]
    P = ps * man["layout"]["max_pages_per_seq"]
    C = man["prefill_buckets"][0]
    if not 0 < n_dec < N <= C:
        raise SystemExit(f"need 0 < decode {n_dec} < tokens {N} <= chunk {C}")
    neff = lambda k: export_dir / man["neffs"][k]

    def kv(p):
        return ps + np.asarray(p)  # the sequence's pages are 1.. (page 0 is scratch)

    def prefill(name, n):
        pos = np.arange(C)
        tok = np.zeros(C, np.int32)
        tok[:n] = prompt[:n]
        inputs = {"tokens": i32_bytes(tok), "positions": i32_bytes(pos), "chunk_len": i32_bytes([[n]]),
                  "slots": i32_bytes(np.where(pos < n, kv(pos), 0)), "prior_rows": i32_bytes(np.zeros(P)),
                  "prior_used": i32_bytes([0]), "state_slot": i32_bytes([SLOT])}
        d = stage(work, name, export_dir, man, inputs, None, TP)
        t = time.time()
        log = run_tp(run_bin, neff(f"prefill_{C}"), d, work / f"{name}_out", TP)
        if name == "rows":  # the NEFF's outputs (output_0 next token, output_1 h)
            print("\n".join(ln for ln in log.splitlines() if ln.startswith("output")))
        out = work / f"{name}_out"
        hs = [out / f"rank{r}/output_1.bin" for r in range(TP)]
        print(f"{name}: {n} real rows, nrt_run_tp {time.time() - t:.1f} s; h identical on all ranks: "
              f"{ranks_equal(hs)}", flush=True)
        return out, from_bf16(hs[0]).reshape(C, D), int(np.fromfile(out / "rank0/output_0.bin", np.uint32)[0])

    # (A) every position from one chunk
    out, ha, nt_a = prefill("rows", N)
    ha = ha[:N]
    drop_states(out, man, TP)

    # (B) the serving programs: prefill then teacher-forced decode steps
    p0 = N - n_dec
    prev, hp, nt0 = prefill("prefill", p0)
    hb, nts = [hp[p0 - 1]], [nt0]
    for k in range(n_dec):
        p = p0 + k
        prior = np.where(np.arange(P) < p, kv(np.arange(P)), 0)
        inputs = {"tokens": i32_bytes([prompt[p]]), "positions": i32_bytes([p]), "slots": i32_bytes([kv(p)]),
                  "prior_rows": i32_bytes(prior[None]), "prior_used": i32_bytes([p]),
                  "state_slots": i32_bytes([SLOT])}
        d = stage(work, f"dec{k}", export_dir, man, inputs, prev, TP)
        t = time.time()
        cur = work / f"dec{k}_out"
        run_tp(run_bin, neff("decode_1"), d, cur, TP)
        if k in (0, n_dec - 1):
            print(f"decode {k} (position {p}): nrt_run_tp {time.time() - t:.1f} s", flush=True)
        drop_states(prev, man, TP)  # the next run links to cur's states only
        prev = cur
        hb.append(from_bf16(cur / "rank0/output_1.bin").reshape(-1, D)[0])
        nts.append(int(np.fromfile(cur / "rank0/output_0.bin", np.uint32)[0]))
    drop_states(prev, man, TP)
    pb, hb = np.arange(p0 - 1, N), np.stack(hb)  # prefill gives position p0 - 1, decode step k position p0 + k
    print(f"A vs B h rel L2 at the {len(pb)} shared positions: median {np.median(rel_l2(hb, ha[pb])):.3e} max "
          f"{rel_l2(hb, ha[pb]).max():.3e}; B prefill rows vs A rows 0..{p0 - 1}: max "
          f"{rel_l2(hp[:p0], ha[:p0]).max():.3e}")
    np.savez(work / "device_h.npz", pos_a=np.arange(N), h_a=ha, next_a=nt_a, pos_b=pb, h_b=hb, next_b=np.array(nts))


def judge(export_dir, gold, fp32_gold, work):
    """The gate verdict from a ``device`` run's ``device_h.npz``: paths A and B against the fp32 golden."""
    export_dir, work = Path(export_dir).resolve(), Path(work)
    gb, gf = np.load(gold), np.load(fp32_gold)
    if gb["prompt"].tolist() != gf["prompt"].tolist():
        raise SystemExit("the bf16 and fp32 goldens are on different tokens")
    dv = np.load(work / "device_h.npz")
    if dv["pos_a"].size != len(gf["prompt"]):
        raise SystemExit("the device run and the goldens have different lengths")
    w1p, lm = _head_weights(export_dir)
    b, f = gb["logits"], gf["logits"]
    la = head_logits(dv["h_a"], w1p, lm)
    lb = head_logits(dv["h_b"], w1p, lm)
    pa, pb = dv["pos_a"], dv["pos_b"]
    # the host head must reproduce the device's own argmax (its next token)
    print(f"host head vs device next token: A last row {int(la[-1].argmax())} vs {int(dv['next_a'])}; B "
          f"{int((lb.argmax(-1) == dv['next_b']).sum())}/{len(pb)} rows equal")
    ok_a, sa = judge_path("A prefill:1024 all rows", pa, la, b, f)
    ok_b, sb = judge_path("B prefill + decode:1", pb, lb, b[pb], f[pb])
    np.savez(work / "gate_stats.npz", pos_a=pa, rel_dev_a=sa["rel_dev"], rel_bf16_a=sa["rel_bf16"], pos_b=pb,
             rel_dev_b=sb["rel_dev"], rel_bf16_b=sb["rel_bf16"])
    print(f"GATE (fp32 rule): A {'PASS' if ok_a else 'FAIL'}, B {'PASS' if ok_b else 'FAIL'}")
    return ok_a and ok_b


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("golden")
    a.add_argument("model_dir")
    a.add_argument("text")
    a.add_argument("out")
    a.add_argument("--tokens", type=int, default=512)
    a.add_argument("--fp32", action="store_true")
    b = sub.add_parser("device")
    b.add_argument("export_dir")
    b.add_argument("golden")
    b.add_argument("work")
    b.add_argument("--run", required=True)
    b.add_argument("--decode", type=int, default=64)
    j = sub.add_parser("judge")
    j.add_argument("export_dir")
    j.add_argument("golden")
    j.add_argument("fp32_golden")
    j.add_argument("work")
    o = ap.parse_args(argv)
    if o.cmd == "golden":
        golden(o.model_dir, o.text, o.out, o.tokens, o.fp32)
    elif o.cmd == "device":
        device(o.export_dir, o.golden, o.work, o.run, o.decode)
    else:
        raise SystemExit(0 if judge(o.export_dir, o.golden, o.fp32_golden, o.work) else 1)


if __name__ == "__main__":
    main()
