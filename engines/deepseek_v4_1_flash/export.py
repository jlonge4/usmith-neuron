"""DeepSeek-V4.1-Flash export: the HF checkpoint's safetensors -> per-rank resident weights in the layout the
step programs declare (``model.declare``), for the LNC2 TP64 experts-TP layout (T001) and the device options
of T008 (``lin_dtype=bf16,engram_dtype=bf16,expert_scale=1``).

Run it where the checkpoint is (it reads every shard once and never copies the checkpoint):

    python -m engines.deepseek_v4_1_flash.export --ckpt <hf dir> --out <dir> [--layers all] [--workers 8]

Output (``usmith.runtime.export`` form)::

    manifest.json                {"model", "tp", "opts", "layers", "resident": [{name, kind, shape, dtype,
                                  bytes, files}], "sha256": {file: hex}}
    rank{r}/<ident>.bin          per-rank tensors (raw little-endian, row-major, device dtype)
    shared/<ident>.bin           tensors every rank holds the same copy of (``files`` lists it 64 times)

Checkpoint formats (``inference/convert.py`` of the model repo):
* dense linears are e4m3fn with e8m0 scales on 32 x 32 blocks; ``dense`` dequantizes them (exact in bf16);
* routed experts are FP4 e2m1 (two per int8, low nibble first) with e8m0 scales on 1 x 32 blocks;
  ``fp4`` dequantizes them, ``requant_rows`` requantizes each output channel to trn2 e4m3 (IEEE style,
  max 240) with a power-of-two fp32 scale (``w13_s`` / ``w2_s``);
* the engram table is e4m3fn with e8m0 scales on 32-wide row blocks, rows sharded as convert.py does
  (``ceil(R / tp)`` per rank, the last rank zero-padded).

Per-rank slices (``config.shard``): query head r (wq_b columns, attn_sink, its 512 columns of output group
r // 8 in wo_a, that group's rows of wo_b); index head r % 32 (32 index heads over 64 ranks: every head is
held by two ranks, so the all-reduced score is twice the reference's, which leaves the top-k unchanged);
routed and shared expert intermediate columns [36 r, 36 r + 36); lm_head vocab columns; engram table rows and
e_wkv output columns. Everything else is replicated.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

F32 = np.float32
FP4_TABLE = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], F32)
DEV_OPTS = "cache_dtype=bf16,hc_dtype=bf16,lin_dtype=bf16,engram_dtype=bf16,expert_scale=1"
E4M3_MAX = 240.0  # trn2 fp8 (IEEE-style e4m3)


def _np_dtype(dt: str):
    import ml_dtypes
    return {"bf16": ml_dtypes.bfloat16, "fp32": np.float32, "fp8": ml_dtypes.float8_e4m3, "int32": np.int32}[dt]


# ------------------------------------------------------------------ checkpoint access
class Checkpoint:
    """Lazy tensor access by name over the shards of ``model.safetensors.index.json`` (torch tensors)."""

    def __init__(self, root):
        self.root = Path(root)
        self.map = json.loads((self.root / "model.safetensors.index.json").read_text())["weight_map"]
        self._open = {}

    def __contains__(self, name):
        return name in self.map

    def handle(self, name):
        from safetensors import safe_open
        fn = self.map[name]
        if fn not in self._open:
            self._open[fn] = safe_open(str(self.root / fn), framework="pt", device="cpu")
        return self._open[fn]

    def get(self, name):
        return self.handle(name).get_tensor(name)

    def slice(self, name):
        return self.handle(name).get_slice(name)


def _f32(t) -> np.ndarray:
    return t.float().numpy().astype(F32, copy=False)


def dense(ck: Checkpoint, base: str) -> np.ndarray:
    """``base.weight`` [out, in] as fp32: e4m3fn times its e8m0 block scale, or a plain bf16 / fp32 tensor."""
    w = ck.get(f"{base}.weight")
    if f"{base}.scale" not in ck:
        return _f32(w)
    s = _f32(ck.get(f"{base}.scale"))
    bo, bi = w.shape[0] // s.shape[0], w.shape[1] // s.shape[1]
    v = _f32(w).reshape(s.shape[0], bo, s.shape[1], bi) * s[:, None, :, None]
    return v.reshape(w.shape)


def fp4(w_i8, scale) -> np.ndarray:
    """FP4 e2m1 packed two per int8 (low nibble first) [out, in / 2] with 1 x 32 e8m0 scales -> fp32 [out, in]."""
    import torch
    u = w_i8.view(torch.uint8).numpy()
    v = np.stack([FP4_TABLE[u & 15], FP4_TABLE[u >> 4]], -1).reshape(u.shape[0], -1)
    s = _f32(scale)
    return (v.reshape(v.shape[0], s.shape[1], -1) * s[:, :, None]).reshape(v.shape)


def requant_rows(w: np.ndarray):
    """Per-row (output channel, last axis reduced) power-of-two scale s with |w / s| <= 240, and w / s rounded
    to trn2 e4m3. Returns (q fp8 e4m3, s fp32). FP4 values times e8m0 block scales are exact unless a block's
    scale is 2^12 or more below its row's largest."""
    import ml_dtypes
    amax = np.abs(w).max(-1, keepdims=True)
    s = np.exp2(np.ceil(np.log2(np.maximum(amax, 1e-30) / E4M3_MAX))).astype(F32)
    q = (w / s).astype(ml_dtypes.float8_e4m3)
    return q, s[..., 0]


def put_fp8dr(out, name: str, arrays):
    """lin_dtype=fp8dr: each rank's [K, N] weight as trn2 e4m3 with a power-of-two scale per column
    (``<name>.qs`` [N] fp32), the format ds_linear_fp8dr reads."""
    qs = [requant_rows(np.asarray(a, F32).T) for a in arrays]
    out.put(name, "fp8", [np.ascontiguousarray(q.T) for q, _ in qs])
    out.put(f"{name}.qs", "fp32", [sc for _, sc in qs])


# ------------------------------------------------------------------ program weights per rank
def _programs(layers, opts, tp):
    from engines.deepseek_v4_1_flash.build_step import build_program
    return [build_program("decode", 1, layers, opts, rank=r) for r in range(tp)]


class Out:
    """Collects tensors: shared (one file) or per rank (a list of tp arrays)."""

    def __init__(self, root: Path, tp: int):
        self.root, self.tp, self.rows = root, tp, []

    def put(self, name, dtype, arrays, shared=False):
        from usmith.graph.lower_nki import ident
        nd = _np_dtype(dtype)
        files = []
        if shared:
            a = np.ascontiguousarray(np.asarray(arrays).astype(nd))
            f = f"shared/{ident(name)}.bin"
            self._write(f, a)
            files = [f] * self.tp
            shape = a.shape
        else:
            assert len(arrays) == self.tp, name
            for r, a in enumerate(arrays):
                a = np.ascontiguousarray(np.asarray(a).astype(nd))
                f = f"rank{r}/{ident(name)}.bin"
                self._write(f, a)
                files.append(f)
                shape = a.shape
        self.rows.append({"name": ident(name), "program_name": name, "kind": "weight", "shape": list(shape),
                          "dtype": dtype, "bytes": int(np.prod(shape)) * np.dtype(nd).itemsize, "files": files})

    def _write(self, rel, a):
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        a.tofile(p)


def export_globals(ck, cfg, sh, tp, out: Out, decl):
    out.put("embed", decl["embed"].dtype, _f32(ck.get("embed.weight")), shared=True)
    head = _f32(ck.get("head.weight"))  # [V, D]
    V = sh.vocab_local
    out.put("head", decl["head"].dtype, [head[r * V:(r + 1) * V].T for r in range(tp)])
    out.put("norm", "fp32", _f32(ck.get("norm.weight")), shared=True)


def export_layer(ck, cfg, sh, tp, i: int, out: Out, decl):
    L, P = f"layers.{i}", f"l{i}"
    d = cfg.head_dim

    def dt(f):
        return decl[f"{P}.{f}"].dtype

    def rep(f, a):
        if f"{P}.{f}.qs" in decl:  # lin_dtype=fp8dr: one copy per rank keeps the per-rank scale layout simple
            return per(f, [a] * tp)
        out.put(f"{P}.{f}", dt(f), a, shared=True)

    def per(f, arrays):
        if f"{P}.{f}.qs" in decl:
            put_fp8dr(out, f"{P}.{f}", arrays)
            return
        out.put(f"{P}.{f}", dt(f), arrays)

    for s in ("attn", "ffn"):
        rep(f"hc_{s}_fn", _f32(ck.get(f"{L}.hc_{s}_fn")))
        rep(f"hc_{s}_scale", _f32(ck.get(f"{L}.hc_{s}_scale")))
        rep(f"hc_{s}_base", _f32(ck.get(f"{L}.hc_{s}_base")))
    rep("attn_norm", _f32(ck.get(f"{L}.attn_norm.weight")))
    rep("ffn_norm", _f32(ck.get(f"{L}.ffn_norm.weight")))
    A = f"{L}.attn"
    rep("wq_a", dense(ck, f"{A}.wq_a").T)
    rep("q_norm", _f32(ck.get(f"{A}.q_norm.weight")))
    wq_b = dense(ck, f"{A}.wq_b")  # [H * d, q_lora]
    per("wq_b", [wq_b[r * d:(r + 1) * d].T for r in range(tp)])
    rep("wkv", dense(ck, f"{A}.wkv").T)
    rep("kv_norm", _f32(ck.get(f"{A}.kv_norm.weight")))
    sink = _f32(ck.get(f"{A}.attn_sink"))
    per("attn_sink", [sink[r:r + 1] for r in range(tp)])
    hpg = cfg.n_heads // cfg.o_groups
    wo_a = dense(ck, f"{A}.wo_a").reshape(cfg.o_groups, cfg.o_lora, -1)  # [G, R, Din]
    per("wo_a", [wo_a[r // hpg, :, (r % hpg) * d:(r % hpg + 1) * d].T[None] for r in range(tp)])
    wo_b = dense(ck, f"{A}.wo_b").T  # [G * R, D]
    per("wo_b", [wo_b[(r // hpg) * cfg.o_lora:(r // hpg + 1) * cfg.o_lora] for r in range(tp)])
    if cfg.is_kv_source(i):
        C = f"{A}.compressor"
        rep("c_wkv", dense(ck, f"{C}.wkv").T)
        if cfg.ratio(i) > 1:
            rep("c_wgate", dense(ck, f"{C}.wgate").T)
        rep("c_norm", _f32(ck.get(f"{C}.norm.weight")))
        if cfg.is_index_source(i):
            rep("i_wk", dense(ck, f"{A}.indexer.wk").T)
            rep("i_knorm", _f32(ck.get(f"{A}.indexer.k_norm.weight")))
    if cfg.is_index_source(i):
        di, ni = cfg.index_dim, cfg.index_heads
        iwq = dense(ck, f"{A}.indexer.wq_b")  # [ni * di, q_lora]
        per("i_wq", [iwq[(r % ni) * di:(r % ni + 1) * di].T for r in range(tp)])
        wp = dense(ck, f"{A}.indexer.weights_proj")  # [ni, D]
        per("i_wproj", [wp[r % ni][:, None] for r in range(tp)])
    F = f"{L}.ffn"
    rep("gate", dense(ck, f"{F}.gate").T)
    rep("gate_bias", _f32(ck.get(f"{F}.gate.bias")))
    It = sh.shared_inter
    w1, w3, w2 = (dense(ck, f"{F}.shared_experts.{w}") for w in ("w1", "w3", "w2"))
    per("s_w13", [np.concatenate([w1[r * It:(r + 1) * It].T, w3[r * It:(r + 1) * It].T], 1) for r in range(tp)])
    per("s_w2", [w2[:, r * It:(r + 1) * It].T for r in range(tp)])
    _export_experts(ck, cfg, sh, tp, i, out, decl)
    if i in cfg.engram_layers:
        _export_engram(ck, cfg, tp, i, out, decl)


def _export_experts(ck, cfg, sh, tp, i, out: Out, decl):
    import ml_dtypes
    P, F = f"l{i}", f"layers.{i}.ffn.experts"
    E, D, Il = cfg.experts, cfg.dim, sh.inter_local
    assert sh.e_local == E and Il * tp == cfg.moe_inter, "experts TP layout only (T001)"
    expert_scale = f"{P}.w13_s" in decl
    w13 = np.empty((tp, E, D, 2 * Il), ml_dtypes.float8_e4m3)
    w2 = np.empty((tp, E, Il, D), ml_dtypes.float8_e4m3)
    s13 = np.empty((tp, E, 2 * Il), F32)
    s2 = np.empty((tp, E, D), F32)
    for e in range(E):
        for k, w in enumerate(("w1", "w3")):
            v = fp4(ck.get(f"{F}.{e}.{w}.weight"), ck.get(f"{F}.{e}.{w}.scale")).reshape(tp, Il, D)
            q, s = requant_rows(v)  # per (rank, column)
            w13[:, e, :, k * Il:(k + 1) * Il] = q.transpose(0, 2, 1)
            s13[:, e, k * Il:(k + 1) * Il] = s
        v = fp4(ck.get(f"{F}.{e}.w2.weight"), ck.get(f"{F}.{e}.w2.scale"))  # [D, inter]
        v = v.reshape(D, tp, Il).transpose(1, 0, 2)  # [tp, D, Il]
        q, s = requant_rows(v)  # per (rank, output channel D)
        w2[:, e] = q.transpose(0, 2, 1)
        s2[:, e] = s
    if not expert_scale:  # the scales must be applied somewhere: refuse a program without them
        raise ValueError(f"{P}: export needs expert_scale=1 programs (fp8 experts with per-channel scales)")
    out.put(f"{P}.w13", "fp8", list(w13))
    out.put(f"{P}.w2", "fp8", list(w2))
    out.put(f"{P}.w13_s", "fp32", list(s13))
    out.put(f"{P}.w2_s", "fp32", list(s2))


def _export_engram(ck, cfg, tp, i, out: Out, decl, chunk_rows=1 << 20):
    from usmith.graph.lower_nki import ident
    P, G = f"l{i}", f"layers.{i}.engram"
    sl_w, sl_s = ck.slice(f"{G}.embed.weight"), ck.slice(f"{G}.embed.scale")
    R, dim = sl_w.get_shape()
    rows = -(-R // tp)
    t = decl[f"{P}.e_table"]
    assert tuple(t.shape) == (rows, dim), (t.shape, rows, dim)
    nd = _np_dtype(t.dtype)
    files = []
    for r in range(tp):  # streamed: a rank's table is 6M rows
        f = f"rank{r}/{ident(P + '.e_table')}.bin"
        p = out.root / f
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "wb") as fh:
            for a in range(r * rows, (r + 1) * rows, chunk_rows):
                b = min(a + chunk_rows, (r + 1) * rows)
                hi = min(b, R)
                if hi > a:
                    w = _f32(sl_w[a:hi])
                    s = _f32(sl_s[a:hi])
                    v = (w.reshape(hi - a, s.shape[1], -1) * s[:, :, None]).reshape(hi - a, dim)
                    np.ascontiguousarray(v.astype(nd)).tofile(fh)
                if b > max(a, R):
                    np.zeros((b - max(a, R), dim), nd).tofile(fh)
        files.append(f)
    out.rows.append({"name": ident(P + ".e_table"), "program_name": P + ".e_table", "kind": "weight",
                     "shape": [rows, dim], "dtype": t.dtype, "bytes": rows * dim * np.dtype(nd).itemsize,
                     "files": files})
    wkv = dense(ck, f"{G}.wkv")  # [(hc + 1) * D, cols * dim]
    n = wkv.shape[0] // tp
    arrays = [wkv[r * n:(r + 1) * n].T for r in range(tp)]
    if f"{P}.e_wkv.qs" in decl:
        put_fp8dr(out, f"{P}.e_wkv", arrays)
    else:
        out.put(f"{P}.e_wkv", decl[f"{P}.e_wkv"].dtype, arrays)
    out.put(f"{P}.e_qk", "fp32", _f32(ck.get(f"{G}.q_weight")) * _f32(ck.get(f"{G}.k_weight")), shared=True)


# ------------------------------------------------------------------ driver
def _job(args):
    ckpt, out_dir, layers, opts, tp, what = args
    from engines.deepseek_v4_1_flash.build_step import CAMPAIGN
    from engines.deepseek_v4_1_flash.config import DSV41_FLASH, shard
    from usmith.campaign import load
    lay = load(CAMPAIGN).layout
    cfg = DSV41_FLASH
    sh = shard(cfg, tp, lay.moe_layout)
    ck = Checkpoint(ckpt)
    decl = {n: t for n, t in _programs(layers, opts, 1)[0].tensors.items() if t.kind == "weight"}
    out = Out(Path(out_dir), tp)
    t0 = time.time()
    if what == "globals":
        export_globals(ck, cfg, sh, tp, out, decl)
    else:
        export_layer(ck, cfg, sh, tp, int(what), out, decl)
    return what, out.rows, round(time.time() - t0, 1)


def check_against_programs(rows, progs):
    """Every program weight of every rank is exported with the program's shape and dtype, and nothing else."""
    by = {r["program_name"]: r for r in rows}
    for r, p in enumerate(progs):
        for name, t in p.tensors.items():
            if t.kind != "weight":
                continue
            e = by.get(name)
            if e is None:
                raise KeyError(f"rank {r}: {name} not exported")
            if tuple(e["shape"]) != tuple(t.shape) or e["dtype"] != t.dtype:
                raise ValueError(f"rank {r}: {name} exported {e['shape']} {e['dtype']} vs program {t.shape} {t.dtype}")
    extra = set(by) - {n for n, t in progs[0].tensors.items() if t.kind == "weight"}
    if extra:
        raise ValueError(f"exported tensors not in the program: {sorted(extra)}")


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", required=True, help="HF checkpoint directory (model.safetensors.index.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="all", help="comma list of layer ids, or 'all'")
    ap.add_argument("--opts", default=DEV_OPTS, help="program options the NEFFs were built with")
    ap.add_argument("--tp", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8, help="layers exported in parallel (about 25 GB RAM each)")
    ap.add_argument("--no-sha", action="store_true")
    a = ap.parse_args(argv)
    from engines.deepseek_v4_1_flash.config import DSV41_FLASH
    layers = None if a.layers == "all" else [int(x) for x in a.layers.split(",")]
    ids = list(DSV41_FLASH.layers()) if layers is None else layers
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(a.ckpt, str(out_dir), layers, a.opts, a.tp, w) for w in ["globals"] + [str(i) for i in ids]]
    rows = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for what, r, s in ex.map(_job, jobs):
            rows += r
            print(json.dumps({"done": what, "tensors": len(r), "s": s, "elapsed_s": round(time.time() - t0, 1)}),
                  flush=True)
    progs = _programs(layers, a.opts, a.tp)
    check_against_programs(rows, progs)
    man = {"model": "deepseek-ai/DeepSeek-V4.1-Flash", "tp": a.tp, "opts": a.opts, "layers": a.layers,
           "resident": sorted(rows, key=lambda r: r["name"])}
    if not a.no_sha:
        files = sorted({f for r in rows for f in r["files"]})
        with ProcessPoolExecutor(max_workers=max(a.workers, 16)) as ex:
            man["sha256"] = dict(zip(files, ex.map(_sha, [out_dir / f for f in files])))
    (out_dir / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps({"manifest": str(out_dir / "manifest.json"), "tensors": len(rows),
                      "bytes_per_rank": sum(r["bytes"] for r in rows), "s": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
