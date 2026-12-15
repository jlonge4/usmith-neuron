"""Real-weight logits gate, teacher-forced: the exported 40-layer NEFFs on the NeuronCores vs transformers (CPU).

Two phases, run separately so only one large job holds host memory at a time:

    python -m engines.qwen4_35b_a3b.logits_gate golden <model_dir> <text_file> <out.npz> [--tokens 512]
        transformers, bf16 weights memory-mapped from the checkpoint: one forward over the first N tokens of
        the text; saves the tokens and the logits at every position.
    python -m engines.qwen4_35b_a3b.logits_gate device <export_dir> <golden.npz> <work_dir> --run <nrt_run_tp>
            [--decode 64]
        (A) the all-rows variant of prefill:1024 (``build_neffs prefill1024rows``) on all N tokens: x of every
        position. (B) the serving programs: prefill:1024 on the first N - decode tokens, then decode:1 on each
        remaining token, each from the state the previous run dumped. logits = x @ lm_head on the host.
        Reports per position rel L2, top-1 agreement and max abs diff against the golden.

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

D, TP = 2048, 8


class ShardedTable:
    """The checkpoint's n-gram table: ``ngram_embedding.shard_{i}.weight`` [rows_i, 128] bf16 memory-mapped,
    concatenated along rows in shard order (as transformers and the server read it), or one unsharded weight.
    ``table[ids]`` gathers rows (fp32) without reading the rest (the table is 41 GB)."""

    def __init__(self, tensors: dict):
        import re
        parts = {}
        for k, v in tensors.items():
            m = re.search(r"ngram_embedding\.(?:shard_(\d+)\.)?weight$", k)
            if m:
                parts[int(m.group(1) or 0)] = v
        assert parts and sorted(parts) == list(range(len(parts))), f"n-gram table shards: {sorted(parts)[:5]}"
        self.parts = [parts[i] for i in range(len(parts))]
        self.starts = np.cumsum([0] + [p.shape[0] for p in self.parts])
        self.shape = (int(self.starts[-1]), self.parts[0].shape[1])

    def __getitem__(self, ids):
        ids = np.asarray(ids, np.int64)
        flat = ids.reshape(-1)
        out = np.empty((flat.size, self.shape[1]), np.float32)
        shard = np.searchsorted(self.starts, flat, side="right") - 1
        for j, (s, i) in enumerate(zip(shard, flat)):
            out[j] = np.asarray(self.parts[s][i - self.starts[s]], np.float32)
        return out.reshape(*ids.shape, self.shape[1])


def _checkpoint_tensors(model_dir) -> dict:
    from usmith.models.qwen3 import read_safetensors
    out = {}
    for f in sorted(Path(model_dir).glob("*.safetensors")):
        out.update(read_safetensors(f))  # memory-mapped
    return out


def mmap_model(model_dir, layers=None):
    """transformers' Qwen4MoeForCausalLM whose parameters are views of the memory-mapped safetensors (bf16 as
    stored): no copy of the 70 GB of weights in anonymous memory, the pages are file cache the kernel can drop."""
    import torch
    from transformers import AutoConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeForCausalLM,
        Qwen4MoeTextNGramEmbedding,
    )

    from engines.qwen4_35b_a3b.ngram import NGramHasher
    cfg = AutoConfig.from_pretrained(model_dir)
    text = getattr(cfg, "text_config", cfg)
    if layers:  # the first ``layers`` decoder layers, then the final mixer, norm and LM head
        text.num_hidden_layers = layers
        text.layer_types = list(text.layer_types)[:layers]
    with torch.device("meta"):
        model = Qwen4MoeForCausalLM(text)
    want = model.state_dict()
    tensors = _checkpoint_tensors(model_dir)
    sd = {}
    for k, v in tensors.items():
        name = k.replace("model.language_model.", "model.", 1)
        if name not in want:
            continue
        t = torch.from_numpy(v.view(np.int16)).view(torch.bfloat16) if v.dtype.name == "bfloat16" else torch.from_numpy(v)
        sd[name] = t
    # the n-gram table (sharded in the checkpoint, 41 GB) is read row by row; its index buffers (not in the
    # checkpoint) are the module's own sizes/offsets, checked against the host NGramHasher
    table = ShardedTable(tensors)
    hasher = NGramHasher.from_hf(text)
    for mname, mod in model.named_modules():
        if isinstance(mod, Qwen4MoeTextNGramEmbedding):
            mod.ngram_embedding = _TableRows(table)
            if (list(mod.head_vocab_sizes), list(mod.head_offsets)) != (hasher.sizes, hasher.offsets):
                raise SystemExit(f"{mname}: head sizes/offsets differ from the host NGramHasher")
            for b, vals in (("ngram_heads_vocab_sizes", mod.head_vocab_sizes), ("ngram_heads_offsets", mod.head_offsets)):
                mod._buffers[b] = torch.tensor(vals, dtype=torch.long)
                sd.pop(f"{mname}.{b}", None)
    want = model.state_dict()
    missing = sorted(set(want) - set(sd) - {k for k in want if ".ple_embedding.ngram_heads_" in k})
    if missing:
        raise SystemExit(f"checkpoint lacks {len(missing)} tensors, e.g. {missing[:5]}")
    model.load_state_dict(sd, assign=True, strict=False)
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


def _TableRows(table):
    """An ``nn.Embedding`` stand-in over the sharded table: ids -> bf16 rows, read on demand."""
    import torch

    class TableRows(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.table = table
            self.weight = torch.empty(0)  # transformers reads .weight.device (plain attribute, not a parameter)
            self.out_dtype = torch.bfloat16  # the table's dtype; fp32 goldens set float32

        def forward(self, ids):
            return torch.from_numpy(self.table[ids.numpy()]).to(torch.bfloat16).to(self.out_dtype)

    return TableRows()


def golden(model_dir, text_file, out, n, fp32=False):
    """transformers' bf16 logits at every position of the first ``n`` tokens of ``text_file`` (one forward)."""
    import warnings

    import torch
    from transformers import AutoTokenizer
    warnings.filterwarnings("ignore")
    tok = AutoTokenizer.from_pretrained(model_dir)
    ids = tok(Path(text_file).read_text())["input_ids"][:n]
    if len(ids) < n:
        raise SystemExit(f"{text_file}: {len(ids)} tokens < {n}")
    model = mmap_model(model_dir)
    if fp32:
        _fp32_layerwise(model)
    with torch.no_grad():
        lg = model(torch.tensor([ids]), use_cache=False).logits[0].float().numpy()
    np.savez(out, prompt=np.array(ids, np.int32), logits=lg)
    top = lg.argmax(-1)
    agree = float((top[:-1] == np.array(ids[1:])).mean())
    print(f"golden: {n} tokens, logits {lg.shape}; next-token top-1 = text token at {agree:.3f} of positions")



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
        cfg = AutoConfig.from_pretrained(model_dir)
        self.hasher = NGramHasher.from_hf(getattr(cfg, "text_config", cfg))
        self.table = ShardedTable(_checkpoint_tensors(model_dir))
        self.hist = None

    def rows(self, tokens):
        from engines.qwen4_35b_a3b.ngram import gather_rows
        ids, self.hist = self.hasher.ids(tokens, self.hist)
        # ShardedTable indexes like an ndarray
        return np.asarray(gather_rows(self.table, ids), np.float32)  # ty: ignore[invalid-argument-type]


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


def cgroup_memory() -> str:
    """The container's memory counters (cgroup v2): charged minus inactive file cache, and the cap, in GiB.
    The pod is killed at the cap; ``free`` does not show it."""
    try:
        cg = Path("/sys/fs/cgroup")
        cur = int((cg / "memory.current").read_text())
        mx = (cg / "memory.max").read_text().strip()
        st = dict(ln.split() for ln in (cg / "memory.stat").read_text().splitlines())
        g = 2 ** 30
        return (f"cgroup current {cur / g:.1f} GiB, minus inactive_file {(cur - int(st['inactive_file'])) / g:.1f} "
                f"GiB, active_file {int(st['active_file']) / g:.1f} GiB, max {mx if mx == 'max' else f'{int(mx) / g:.1f}'}")
    except (OSError, KeyError, ValueError) as e:
        return f"cgroup memory unavailable ({e})"


def drop_cache(*roots):
    """Drop the page cache of every file under ``roots`` (posix_fadvise DONTNEED): the export's weights
    that each nrt_run_tp run reads, and the checkpoint once the PLE rows are gathered."""
    import os
    for root in roots:
        root = Path(root)
        for f in ([root] if root.is_file() else root.rglob("*")):
            if f.is_file() and not f.is_symlink():
                fd = os.open(f, os.O_RDONLY)
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                finally:
                    os.close(fd)


def _run(run_bin, neff, d: Path, out: Path, drop=None):
    out.mkdir(parents=True, exist_ok=True)
    p = subprocess.run([str(run_bin), str(neff), str(d), str(out), str(TP), "0"], capture_output=True, text=True, check=False)
    if p.returncode:
        raise SystemExit(f"nrt_run_tp failed:\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}")
    if drop is not None:
        drop_cache(drop)
        print(f"  after run, cache dropped: {cgroup_memory()}", flush=True)


def _stats(dev, ref):
    """Per position: logits rel L2, top-1 agreement, max abs diff."""
    e = np.linalg.norm(dev - ref, axis=-1) / np.linalg.norm(ref, axis=-1)
    return e, dev.argmax(-1) == ref.argmax(-1), np.abs(dev - ref).max(-1)


def _report(what, pos, dev, ref):
    e, t1, mx = _stats(dev, ref)
    srt = np.sort(ref, axis=-1)
    gap = srt[:, -1] - srt[:, -2]
    for i in range(len(pos)):
        print(f"{what} pos {pos[i]:4d}: rel L2 {e[i]:.3e} top-1 {'ok' if t1[i] else 'DIFF'} max abs {mx[i]:.3e} "
              f"(golden top-1 gap {gap[i]:.3e})")
    bad = ~t1
    print(f"{what}: {len(pos)} positions; rel L2 median {np.median(e):.3e} p99 {np.quantile(e, 0.99):.3e} max "
          f"{e.max():.3e} (pos {pos[int(e.argmax())]}); top-1 agreement {t1.mean():.4f} ({int(bad.sum())} differ, "
          f"golden gaps there {np.round(gap[bad], 3).tolist()[:20]}); max abs diff {mx.max():.3e}")
    return e, t1, mx


def fp32_rule(dev, bf16, fp32):
    """The gate's pass rule (logits rows [n, V] at the same positions): against the fp32 golden, the device's
    median and p90 rel L2 are no worse than bf16 transformers', and its top-1 agreement is no lower.
    Returns (passed, stats)."""
    def rel(a, b):
        return np.linalg.norm(a - b, axis=-1) / np.linalg.norm(b, axis=-1)
    ed, eb = rel(dev, fp32), rel(bf16, fp32)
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


def _judge_path(what, pos, dev, bf16, fp32):
    """Prints the rule's numbers for one path (and the device-vs-bf16 numbers); returns whether it passed."""
    passed, st = fp32_rule(dev, bf16, fp32)
    for k, name in (("dev", "device"), ("bf16", "bf16-HF")):
        print(f"{what}: {name} vs fp32 rel L2 median {st[k + '_median']:.3e} p90 {st[k + '_p90']:.3e} p99 "
              f"{st[k + '_p99']:.3e} max {st[k + '_max']:.3e}; top-1 agreement {st['top1_' + k]:.4f}")
    e_db = np.linalg.norm(dev - bf16, axis=-1) / np.linalg.norm(bf16, axis=-1)
    dt, bt, ft = dev.argmax(-1), bf16.argmax(-1), fp32.argmax(-1)
    diff = dt != bt
    print(f"{what}: device vs bf16-HF rel L2 median {np.median(e_db):.3e} p90 {np.quantile(e_db, 0.9):.3e} max "
          f"{e_db.max():.3e}, top-1 agreement {1 - diff.mean():.4f}; of {int(diff.sum())} top-1 differences fp32 "
          f"sides with the device at {int((diff & (dt == ft)).sum())}, bf16-HF at {int((diff & (bt == ft)).sum())}, "
          f"neither at {int((diff & (dt != ft) & (bt != ft)).sum())}; device worse than bf16-HF at "
          f"{st['worse']}/{st['n']} positions")
    w = np.argsort(-st["rel_dev"])[:10]
    print(f"{what}: 10 worst (position device/bf16-HF vs fp32): "
          + ", ".join(f"{pos[i]} {st['rel_dev'][i]:.3f}/{st['rel_bf16'][i]:.3f}" for i in w))
    print(f"{what}: {'PASS' if passed else 'FAIL'} (fp32 rule)")
    return passed


def judge(export_dir, gold, fp32_gold, work):
    """The gate verdict from a ``device`` run's dumps in ``work``: paths A and B against the fp32 golden."""
    export_dir, work = Path(export_dir).resolve(), Path(work)
    lm = np.concatenate([_from_bf16(export_dir / f"rank{r}/lm_head.bin").reshape(D, -1) for r in range(TP)], axis=1)
    b, f = np.load(gold)["logits"], np.load(fp32_gold)["logits"]
    if np.load(gold)["prompt"].tolist() != np.load(fp32_gold)["prompt"].tolist():
        raise SystemExit("the bf16 and fp32 goldens are on different tokens")
    N = len(f)
    xa = _from_bf16(work / "rows_out/rank0/output_2.bin").reshape(-1, D)[:N]
    ok = _judge_path("A all-rows prefill", np.arange(N), xa @ lm, b, f)
    nd = len(list(work.glob("dec*_out")))
    xb = np.stack([_from_bf16(work / "prefill_out/rank0/output_1.bin").reshape(-1, D)[0]]
                  + [_from_bf16(work / f"dec{k}_out/rank0/output_1.bin").reshape(-1, D)[0] for k in range(nd)])
    pb = np.arange(N - nd - 1, N)
    ok &= _judge_path("B prefill+decode", pb, xb @ lm, b[pb], f[pb])
    print(f"GATE (fp32 rule): {'PASS' if ok else 'FAIL'}")
    return ok


def _ranks_equal(paths):
    a = [np.fromfile(p, np.uint16) for p in paths]
    return all(np.array_equal(a[0], b) for b in a[1:])


def device(export_dir, gold, work, run_bin, n_dec=64, fp32_gold=None):
    """Teacher-forced: (A) the all-rows prefill variant on all N tokens gives every position; (B) the serving
    programs, prefill:C on the first N - n_dec tokens then decode:1 on each remaining token from the dumped
    state, give positions N - n_dec - 1 .. N - 1."""
    import time
    export_dir, work = Path(export_dir).resolve(), Path(work)
    man = json.loads((export_dir / "manifest.json").read_text())
    ckpt = (export_dir / man["ple"]["model_path"]).resolve()
    g = np.load(gold)
    prompt, ref = g["prompt"], g["logits"]
    N = len(prompt)
    # PLE rows of every position (a token's row depends only on it and its previous tokens, so the rows of one
    # pass over the prompt serve the prefill chunks and the decode steps), then the checkpoint is unmapped and
    # its page cache dropped: nothing of it is held while nrt_run_tp runs
    host = Host(ckpt)
    ple_all = host.rows(prompt)
    del host
    import gc
    gc.collect()
    drop_cache(ckpt)
    print(f"PLE rows gathered, checkpoint released: {cgroup_memory()}", flush=True)
    ps = man["layout"]["page_size"]
    P = ps * man["layout"]["max_pages_per_seq"]
    C = max(man["prefill_buckets"][:1] or [1024])
    lm = np.concatenate([_from_bf16(export_dir / f"rank{r}/lm_head.bin").reshape(D, -1) for r in range(TP)], axis=1)
    neff = lambda k: export_dir / man["neffs"].get(k, f"neff/step_{k}.neff")

    def kv(p):
        return ps + np.asarray(p)  # the sequence's pages are 1.. (page 0 is scratch)

    def prefill(name, n, key):
        pos = np.arange(C)
        tok = np.zeros(C, np.int32)
        tok[:n] = prompt[:n]
        rows = np.zeros((C, 2048), np.float32)
        rows[:n] = ple_all[:n]
        inputs = {"tokens": _i32(tok), "positions": _i32(pos), "chunk_len": _i32([[n]]),
                  "slots": _i32(np.where(pos < n, kv(pos), pos % ps)), "prior_rows": _i32(np.zeros(P)),
                  "prior_used": _i32([0]), "state_slot": _i32([1]), "ple_rows": _bf16(rows)}
        d = _stage(work, name, export_dir, man, inputs, None)
        t = time.time()
        _run(run_bin, neff(key), d, work / f"{name}_out", drop=export_dir)
        print(f"{name}: nrt_run_tp {time.time() - t:.1f} s", flush=True)
        return work / f"{name}_out"

    # (A) every position from one chunk
    out = prefill("rows", N, f"prefill_{C}_rows")
    xs = [out / f"rank{r}/output_2.bin" for r in range(TP)]
    print("rows: x identical on all ranks:", _ranks_equal(xs))
    xa = _from_bf16(xs[0]).reshape(C, D)[:N]
    ea, ta, ma = _report("A all-rows prefill", np.arange(N), xa @ lm, ref)

    # (B) the serving programs: prefill then teacher-forced decode steps
    p0 = N - n_dec
    prev = prefill("prefill", p0, f"prefill_{C}")
    xb = [_from_bf16(prev / "rank0/output_1.bin")]
    for k in range(n_dec):
        p = p0 + k
        prior = np.where(np.arange(P) < p, kv(np.arange(P)), 0)
        inputs = {"tokens": _i32([prompt[p]]), "positions": _i32([p]), "slots": _i32([kv(p)]),
                  "prior_rows": _i32(prior[None]), "prior_used": _i32([p]), "state_slots": _i32([1]),
                  "ple_rows": _bf16(ple_all[p:p + 1])}
        d = _stage(work, f"dec{k}", export_dir, man, inputs, prev)
        t = time.time()
        _run(run_bin, neff("decode_1"), d, work / f"dec{k}_out", drop=export_dir)
        if k == 0:
            print(f"decode: nrt_run_tp {time.time() - t:.1f} s per step", flush=True)
        prev = work / f"dec{k}_out"
        xb.append(_from_bf16(prev / "rank0/output_1.bin"))
    pb, xb = np.arange(p0 - 1, N), np.stack(xb)  # prefill gives position p0 - 1, decode step k position p0 + k
    eb, tb, mb = _report("B prefill+decode", pb, xb @ lm, ref[pb])
    ab = np.linalg.norm(xa[pb] - xb, axis=-1) / np.linalg.norm(xa[pb], axis=-1)
    print(f"A vs B x rel L2 at the shared positions: max {ab.max():.3e}")
    np.savez(work / "gate_stats.npz", pos_a=np.arange(N), rel_a=ea, top1_a=ta, maxabs_a=ma, pos_b=pb, rel_b=eb,
             top1_b=tb, maxabs_b=mb)
    print(f"vs bf16 golden: A {N} positions rel L2 max {ea.max():.3e}, top-1 {ta.mean():.4f}; B {len(pb)} positions rel L2 "
          f"max {eb.max():.3e}, top-1 {tb.mean():.4f}")
    if fp32_gold is not None:
        return judge(export_dir, gold, fp32_gold, work)
    return None



def handoff(export_dir, gold, work, run_bin, steps=1, neff_tag=""):
    """The serving programs on a greedy golden (``golden.npz`` with ``prompt``, ``tokens`` and ``logits`` rows
    [last prompt row, then one per teacher-forced token]): prefill:C on the prompt, then ``steps`` decode:1
    steps. Prints each row's logits rel L2, top-1 and top-5 against the golden; the staged inputs and dumped
    states stay in ``work`` for inspection."""
    export_dir, work = Path(export_dir).resolve(), Path(work)
    man = json.loads((export_dir / "manifest.json").read_text())
    host = Host((export_dir / man["ple"]["model_path"]).resolve())
    g = np.load(gold)
    prompt, toks, ref = g["prompt"], g["tokens"], g["logits"]
    n0 = len(prompt)
    ps = man["layout"]["page_size"]
    P = ps * man["layout"]["max_pages_per_seq"]
    C = man["prefill_buckets"][0]
    lm = np.concatenate([_from_bf16(export_dir / f"rank{r}/lm_head.bin").reshape(D, -1) for r in range(TP)], axis=1)

    def kv(p):
        return ps + np.asarray(p)

    def show(what, out, row):
        xs = [_from_bf16(out / f"rank{r}/output_1.bin").reshape(-1, D)[0] for r in range(TP)]
        lg = xs[0] @ lm
        e = float(np.linalg.norm(lg - row) / np.linalg.norm(row))
        top = np.argsort(-lg)[:5].tolist()
        print(f"{what}: logits rel L2 {e:.3e}; device top-5 {top} {np.round(lg[top], 3).tolist()}; golden top-5 "
              f"{np.argsort(-row)[:5].tolist()} {np.round(np.sort(row)[::-1][:5], 3).tolist()}; ranks equal "
              f"{all(np.array_equal(xs[0], x) for x in xs[1:])}; next token "
              f"{int(np.fromfile(out / 'rank0/output_0.bin', np.uint32)[0])}", flush=True)

    pos = np.arange(C)
    tok = np.zeros(C, np.int32)
    tok[:n0] = prompt
    rows = np.zeros((C, 2048), np.float32)
    rows[:n0] = host.rows(prompt)
    inputs = {"tokens": _i32(tok), "positions": _i32(pos), "chunk_len": _i32([[n0]]),
              "slots": _i32(np.where(pos < n0, kv(pos), 0)), "prior_rows": _i32(np.zeros(P)),
              "prior_used": _i32([0]), "state_slot": _i32([1]), "ple_rows": _bf16(rows)}
    d = _stage(work, "prefill", export_dir, man, inputs, None)
    _run(run_bin, export_dir / f"neff/step_prefill_{C}{neff_tag}.neff", d, work / "prefill_out")
    show(f"prefill (position {n0 - 1})", work / "prefill_out", ref[0])
    prev = work / "prefill_out"
    for k in range(steps):
        p = n0 + k
        prior = np.where(np.arange(P) < p, kv(np.arange(P)), 0)
        inputs = {"tokens": _i32([toks[k]]), "positions": _i32([p]), "slots": _i32([kv(p)]),
                  "prior_rows": _i32(prior[None]), "prior_used": _i32([p]), "state_slots": _i32([1]),
                  "ple_rows": _bf16(host.rows([toks[k]])), "chunk_len": _i32([[1]])}
        d = _stage(work, f"dec{k}", export_dir, man, inputs, prev)
        _run(run_bin, export_dir / f"neff/step_decode_1{neff_tag}.neff", d, work / f"dec{k}_out")
        show(f"decode {k} (position {p}, token {toks[k]})", work / f"dec{k}_out", ref[k + 1])
        prev = work / f"dec{k}_out"


def _fp32_layerwise(model):
    """fp32 compute with bf16 weights in memory: parameters outside the decoder layers become fp32; each
    decoder layer's parameters are fp32 copies only while it runs (one layer's fp32 copy at a time)."""
    import torch
    for n, p in model.named_parameters():
        if ".layers." not in n:
            p.data = p.data.float()
    for m in model.modules():
        if hasattr(m, "out_dtype"):
            m.out_dtype = torch.float32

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


def golden_short(model_dir, gold, out, layers=None, fp32=False):
    """transformers on ``gold``'s prompt plus its greedy tokens (teacher forced), one forward without cache:
    logits rows in ``handoff``'s format (the last prompt row, then one per token). ``layers``: the first N
    decoder layers only; ``fp32``: weights and compute in fp32 (the bf16 golden's own error)."""
    import warnings

    import torch
    warnings.filterwarnings("ignore")
    g = np.load(gold)
    prompt, toks = g["prompt"], g["tokens"]
    model = mmap_model(model_dir, layers)
    if fp32:
        _fp32_layerwise(model)
    seq = np.concatenate([prompt, toks]).astype(np.int64)
    with torch.no_grad():
        lg = model(torch.from_numpy(seq)[None], use_cache=False).logits[0].float().numpy()
    rows = lg[len(prompt) - 1:]
    np.savez(out, prompt=prompt, tokens=toks, logits=rows)
    print(f"golden_short: layers {layers or 'all'}, fp32 {fp32}: {rows.shape[0]} rows; top-1 {rows.argmax(-1).tolist()}")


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
    b.add_argument("--fp32-golden", help="the fp32 golden: apply the gate's pass rule (fp32_rule)")
    j = sub.add_parser("judge")
    j.add_argument("export_dir")
    j.add_argument("golden")
    j.add_argument("fp32_golden")
    j.add_argument("work")
    h = sub.add_parser("handoff")
    h.add_argument("export_dir")
    h.add_argument("golden")
    h.add_argument("work")
    h.add_argument("--run", required=True)
    h.add_argument("--steps", type=int, default=1)
    h.add_argument("--neff-tag", default="")
    q = sub.add_parser("golden_short")
    q.add_argument("model_dir")
    q.add_argument("golden")
    q.add_argument("out")
    q.add_argument("--layers", type=int)
    q.add_argument("--fp32", action="store_true")
    o = ap.parse_args(argv)
    if o.cmd == "judge":
        raise SystemExit(0 if judge(o.export_dir, o.golden, o.fp32_golden, o.work) else 1)
    if o.cmd == "golden_short":
        golden_short(o.model_dir, o.golden, o.out, o.layers, o.fp32)
    elif o.cmd == "handoff":
        handoff(o.export_dir, o.golden, o.work, o.run, o.steps, o.neff_tag)
    elif o.cmd == "golden":
        golden(o.model_dir, o.text, o.out, o.tokens, o.fp32)
    else:
        ok = device(o.export_dir, o.golden, o.work, o.run, o.decode, o.fp32_golden)
        if ok is False:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
