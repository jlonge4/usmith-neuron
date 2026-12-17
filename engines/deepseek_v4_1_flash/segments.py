"""A step program split into layer segments, so compile time does not grow with the layer count.

One 40-layer step NEFF takes 55 to 78 min to compile (prefill, mixed). Here the full step program is cut
into segments of consecutive layers (embed in the first, head in the last). A tensor that one segment
writes and a later one reads becomes an output of the first and an input of the second: the hidden state,
the next layer's hc pre-mix, the index-source top-k a later layer reuses, the candidate blocks. Weights and
per-sequence state stay resident; a segment may read another segment's state (a KV or index source's
cache).

Segments with the same structure share one NEFF. ``canon`` writes a segment with its own layers renamed by
position (``l24.`` -> ``s0.``); segments with equal canonical forms differ only in names, so one NEFF runs
all of them, and each call's ``bind`` map renames the NEFF's tensors to that segment's resident and step
tensors (``rust/usmith-serve/src/executor/staged.rs``).

Cut rules: ``index`` (default) starts a segment at every index-source layer, so the full model is
[0, 1] [2-7] [8-13] [14-19] [20-23] [24-27] [28-31] [32-35] [36-39]: 9 calls, 6 NEFFs per step. ``layer``
makes every layer its own segment (40 calls, 9 NEFFs, the shortest compiles). ``+embed`` / ``+head`` (e.g.
``index+head``) put the embedding / the head in a segment of their own.

    python -m engines.deepseek_v4_1_flash.segments plan --phase decode --bucket 1 --opts ...
    python -m engines.deepseek_v4_1_flash.segments build --phase prefill --bucket 1024 --opts ... --out NEFFS -j 6
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from usmith.graph.ir import Edge, Program

_LAYER = re.compile(r"^l(\d+)\.")


def node_layer(name: str):
    m = _LAYER.match(name)
    return int(m.group(1)) if m else None


def cuts(cfg, rule: str = "index") -> list[list[int]]:
    """The model's layers in segments: ``index`` starts one at every index-source layer, ``layer`` one per
    layer. A ``+embed`` / ``+head`` suffix gives the embedding / the head a segment of its own (an empty
    layer list), e.g. to time one small call."""
    base, *alone = rule.split("+")
    if any(x not in ("embed", "head") for x in alone):
        raise ValueError(f"unknown cut rule {rule!r}")
    layers = list(cfg.layers())
    if base == "layer":
        segs = [[i] for i in layers]
    elif base == "index":
        segs: list[list[int]] = []
        for i in layers:
            if not segs or cfg.is_index_source(i):
                segs.append([])
            segs[-1].append(i)
    else:
        raise ValueError(f"unknown cut rule {rule!r}")
    return ([[]] if "embed" in alone else []) + segs + ([[]] if "head" in alone else [])


def split(p: Program, segs: list[list[int]]) -> list[Program]:
    """``p`` as one program per segment. Nodes without a layer go to the first segment if they come before
    every layer node (embed), else to the last (head). Cross-segment tensors become outputs / inputs."""
    seg_of_layer = {i: k for k, s in enumerate(segs) for i in s}
    first_layer_node = next(j for j, n in enumerate(p.nodes) if node_layer(n.name) is not None)
    where = []
    for j, n in enumerate(p.nodes):
        li = node_layer(n.name)
        if li is None:
            where.append(0 if j < first_layer_node else len(segs) - 1)
        elif li not in seg_of_layer:
            raise ValueError(f"node {n.name}: layer {li} is in no segment")
        else:
            where.append(seg_of_layer[li])
    if any(b < a for a, b in itertools.pairwise(where)):
        raise ValueError("segments are not in program order")
    writer: dict[str, int] = {}
    readers: dict[str, set] = {}
    for n, k in zip(p.nodes, where):
        for r in n.reads:
            readers.setdefault(r, set()).add(k)
        for w in n.writes:
            writer.setdefault(w, k)
    out = []
    for k, s in enumerate(segs):
        q = Program(f"{p.name}.seg{k}", p.phase, {**p.meta, "segment": k, "layers": list(s)})
        nodes = [n for n, kk in zip(p.nodes, where) if kk == k]
        used = {t for n in nodes for t in n.reads + n.writes}
        for name, t in p.tensors.items():
            if name not in used:
                continue
            kind = t.kind
            if kind in ("temp", "output"):
                wk = writer.get(name)
                if wk is not None and wk < k:
                    kind = "input"  # written by an earlier segment
                elif wk == k and kind == "temp" and any(r > k for r in readers.get(name, ())):
                    kind = "output"  # read by a later segment
            q.add_tensor(name, t.shape, t.dtype, kind)
            if kind != t.kind:
                q.meta.setdefault("acts_in" if kind == "input" else "acts_out", []).append(name)
        q.nodes = [type(n)(n.name, n.kernel, list(n.reads), list(n.writes), dict(n.attrs)) for n in nodes]
        names = {n.name for n in nodes}
        q.extra_edges = [Edge(e.src, e.dst, e.kind, e.why) for e in p.extra_edges if e.src in names and e.dst in names]
        out.append(q)
    return out


def canon(q: Program) -> str:
    """Structure of a segment with its own layers renamed by position (``s0.``, ``s1.``...) and its
    activation inputs / outputs by order: equal for segments one NEFF can run."""
    layers = q.meta["layers"]
    m = {li: k for k, li in enumerate(layers)}
    acts = {n: f"a_in{i}" for i, n in enumerate(q.meta.get("acts_in", []))}
    acts.update({n: f"a_out{i}" for i, n in enumerate(q.meta.get("acts_out", []))})

    def rn(name):
        if name in acts:  # activations from / to other segments: by position (their names carry other layers)
            return acts[name]
        li = node_layer(name)
        if li is None:
            return name
        if li not in m:  # another segment's layer (a KV / index source's state): by order of first use
            m[li] = f"x{len([k for k in m.values() if isinstance(k, str)])}"  # ty: ignore[invalid-assignment]
        k = m[li]
        return (f"s{k}." if isinstance(k, int) else f"{k}.") + name[_LAYER.match(name).end():]  # ty: ignore[missing-union-attribute]
    d = {"tensors": [[rn(t.name), list(t.shape), t.dtype, t.kind] for t in q.tensors.values()],
         "nodes": [[rn(n.name), n.kernel, [rn(r) for r in n.reads], [rn(w) for w in n.writes],
                    sorted((k, repr(v)) for k, v in n.attrs.items())] for n in q.nodes],
         "edges": [[rn(e.src), rn(e.dst), e.kind] for e in q.extra_edges]}
    return json.dumps(d, sort_keys=True)


def groups(parts: list[Program]) -> list[list[int]]:
    """Segment indices by canonical form, in order of first use; the first of each group is its NEFF."""
    by: dict[str, list[int]] = {}
    for k, q in enumerate(parts):
        by.setdefault(canon(q), []).append(k)
    return list(by.values())


def canon_hash(q: Program) -> str:
    return hashlib.sha256(canon(q).encode()).hexdigest()[:16]


# program output names the server reads under another name (serve_manifest.py)
RESULT_NAMES = {"next_tokens_chunk": "next_tokens"}


def bind(rep: Program, seg: Program) -> dict:
    """The ``bind`` map of a call that runs ``rep``'s NEFF for segment ``seg`` (same canonical form): NEFF
    tensor name -> step tensor name. Parameters keep ``ident(name)`` as NEFF names (a written state's input
    is ``<ident>.must_alias_input``, bound by its base name), fresh outputs are ``output_<i>``."""
    from usmith.graph.lower_nki import ident, neff_output_name
    if canon(rep) != canon(seg):
        raise ValueError(f"{seg.name} does not have the structure of {rep.name}")
    b, i = {}, 0
    # equal canonical forms list the tensors in the same order, so they correspond one to one
    for tr, ts in zip(rep.tensors.values(), seg.tensors.values()):
        if tr.kind == "output":
            b[neff_output_name(i)] = RESULT_NAMES.get(ts.name, ident(ts.name))
            i += 1
        elif tr.kind in ("weight", "state", "input"):  # NEFF parameters (temps are not NEFF tensors)
            b[ident(tr.name)] = ident(ts.name)
    return b


def plan(phase: str, bucket, layers, opts: str, rule: str = "index", rank: int = 0):
    """(full program, segment programs, groups, calls) of one step. ``calls[c]`` = (group index, bind)."""
    import dataclasses

    from engines.deepseek_v4_1_flash.build_step import build_program
    from engines.deepseek_v4_1_flash.config import DSV41_FLASH
    p = build_program(phase, bucket, layers, opts, rank)
    cfg = DSV41_FLASH if layers is None else dataclasses.replace(DSV41_FLASH, layer_ids=tuple(layers))
    parts = split(p, cuts(cfg, rule))
    gs = groups(parts)
    g_of = {k: g for g, ks in enumerate(gs) for k in ks}
    calls = [(g_of[k], bind(parts[gs[g_of[k]][0]], parts[k])) for k in range(len(parts))]
    return p, parts, gs, calls


def neff_dir(neffs: Path, phase: str, bucket, g: int) -> Path:
    return Path(neffs) / f"{phase}_{bucket}_G{g}"


def _summary(phase, bucket, parts, gs, calls, rule="index", opts=""):
    return {"phase": phase, "bucket": str(bucket), "rule": rule, "opts": opts, "segments": [q.meta["layers"] for q in parts],
            "groups": [{"segments": ks, "layers": parts[ks[0]].meta["layers"], "nodes": len(parts[ks[0]].nodes),
                        "canon": canon_hash(parts[ks[0]])} for ks in gs],
            "calls": [g for g, _ in calls]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["plan", "build"])
    ap.add_argument("--phase", default="decode", choices=["decode", "prefill", "mixed"])
    ap.add_argument("--bucket", default="1")
    ap.add_argument("--layers", default="all")
    ap.add_argument("--opts", default="cache_dtype=bf16,hc_dtype=bf16")
    ap.add_argument("--rule", default="index", help="index | layer, optionally +embed / +head")
    ap.add_argument("--out", help="build: NEFFS root (writes <phase>_<bucket>_G<g>/)")
    ap.add_argument("--groups", help="build: comma list of group indices (default all)")
    ap.add_argument("-j", type=int, default=0, help="build: parallel compiles (default: one per group)")
    a = ap.parse_args(argv)
    layers = None if a.layers == "all" else [int(x) for x in a.layers.split(",")]
    _, parts, gs, calls = plan(a.phase, a.bucket, layers, a.opts, a.rule)
    summ = _summary(a.phase, a.bucket, parts, gs, calls, a.rule, a.opts)
    if a.cmd == "plan":
        print(json.dumps(summ, indent=1))
        return 0
    if not a.out:
        ap.error("build needs --out")
    want = range(len(gs)) if not a.groups else [int(x) for x in a.groups.split(",")]
    procs, todo, recs = [], list(want), []
    jobs = a.j or len(todo)
    env = dict(os.environ)
    while todo or procs:
        while todo and len(procs) < jobs:
            g = todo.pop(0)
            d = neff_dir(a.out, a.phase, a.bucket, g)
            cmd = [sys.executable, "-m", "engines.deepseek_v4_1_flash.build_step", "--phase", a.phase,
                   "--bucket", str(a.bucket), "--layers", a.layers, "--opts", a.opts, "--rule", a.rule,
                   "--segment", str(gs[g][0]), "--out", str(d)]
            d.mkdir(parents=True, exist_ok=True)
            log = open(d / "build.log", "w")  # noqa: SIM115 (the child process writes it until it exits)
            procs.append((g, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env), time.time()))
        for item in list(procs):
            g, pr, t0 = item
            if pr.poll() is not None:
                procs.remove(item)
                bj = neff_dir(a.out, a.phase, a.bucket, g) / "build.json"
                rec = json.loads(bj.read_text()) if bj.exists() else {}
                rec.update(group=g, rc=pr.returncode, wall_s=round(time.time() - t0, 1))
                recs.append(rec)
                print(json.dumps({k: rec.get(k) for k in ("group", "layers", "segment", "rc", "result", "compile_s",
                                                           "neff_bytes", "wall_s")}), flush=True)
        time.sleep(0.5)
    (Path(a.out) / f"{a.phase}_{a.bucket}_plan.json").write_text(json.dumps(summ, indent=1))
    return 0 if all(r["rc"] == 0 for r in recs) else 1


if __name__ == "__main__":
    sys.exit(main())
