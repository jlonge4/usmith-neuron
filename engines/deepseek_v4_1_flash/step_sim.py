"""Run a lowered DeepSeek-V4.1 step kernel in nki.multi_rank_simulate at the campaign's TP (64 ranks) and
the same per-rank programs in a lockstep NumPy executor (the registry refs; collectives combine the ranks),
on the same random per-rank weights, states and inputs.

The lockstep executor is CpuExecutor with real collectives: per node it runs every rank's ref, and an
all_reduce / all_gather combines the ranks' inputs. It checks the step kernel (lowering, step ops,
kernels, collectives) against the program's semantics; the program's semantics against the model repo's
inference/model.py are the golden tests (world = 1).

Weights: small tensors (< 64 MiB) are drawn per rank; larger ones (the embedding, the expert banks, the
engram table) are one array shared by all ranks, which keeps 64 ranks in memory.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np

from engines.deepseek_v4_1_flash import ref_kernels  # noqa: F401  (registers the ds_* refs)
from engines.deepseek_v4_1_flash.build_step import NP, build_program
from engines.deepseek_v4_1_flash.engine import NKI_KERNELS
from usmith.graph.lower_nki import ident, lower
from usmith.kernels import registry

os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

SHARED_BYTES = 64 << 20
COLLECTIVES = ("all_reduce", "all_gather")
F32 = np.float32


def _np_dtype(dt):
    import ml_dtypes
    d = NP[dt]
    return getattr(ml_dtypes, d) if isinstance(d, str) else d


def _init(t, rng):
    """A random value of tensor t of a sensible scale for its role."""
    name, sh = t.name, t.shape
    if t.dtype == "int32":
        return np.zeros(sh, np.int32)
    if len(sh) == 1:
        if "sink" in name:
            v = np.full(sh, 0.3)
        elif "scale" in name:
            v = 0.5 + 0.2 * np.arange(sh[0])
        elif "bias" in name or "base" in name:
            v = 0.1 * rng.standard_normal(sh)
        else:  # norm weights
            v = 1 + 0.1 * rng.standard_normal(sh)
    elif name == "embed" or name.endswith("e_table"):
        v = rng.standard_normal(sh)
    else:
        fan_in = sh[-2] if len(sh) >= 2 else 1
        if name.endswith(("hc_attn_fn", "hc_ffn_fn")):
            fan_in = sh[-1]
        v = rng.standard_normal(sh) * fan_in ** -0.5
        if t.dtype == "fp8":  # the fp8 grid: keep the values in its normal range
            v = np.clip(v * 16, -200, 200)
    return np.asarray(v, F32).astype(_np_dtype(t.dtype))


def rank_data(progs, seed: int, inputs: dict, state_scale: float = 0.5):
    """Per-rank {ident: array} for weights / states / inputs (inputs shared)."""
    rng = np.random.default_rng(seed)
    shared, per = {}, []
    p0 = progs[0]
    for t in p0.tensors.values():
        if t.kind in ("weight", "state") and int(np.prod(t.shape)) * 2 >= SHARED_BYTES:
            shared[t.name] = _init(t, rng)
    for r, p in enumerate(progs):
        d = {}
        for t in p.tensors.values():
            if t.kind == "input" and t.name.startswith("engram_row0"):
                gn = [m for m in p.nodes if m.kernel == "ds_engram_gather"]
                v = np.zeros(t.shape, np.int32)
                for m in gn:
                    v[m.attrs["k"]] = m.attrs["row_first"]
                d[t.name] = v
            elif t.kind == "input":
                d[t.name] = np.asarray(inputs[t.name], _np_dtype(t.dtype))
            elif t.kind in ("weight", "state"):
                if t.name in shared:
                    d[t.name] = shared[t.name]
                elif t.kind == "state":
                    v = rng.standard_normal(t.shape) * state_scale
                    d[t.name] = np.asarray(v, F32).astype(_np_dtype(t.dtype))
                else:
                    d[t.name] = _init(t, rng)
        per.append(d)
    return per


QUANTIZERS = ("ds_kv_new", "ds_o_post", "ds_compress", "ds_router", "ds_index_select")


def lockstep(progs, data, forced=None, inplace=False):
    """The programs of all ranks, node by node, on fp32 copies; returns per-rank env.

    forced = (kernel names, kernel envs from ``exposed_envs``): the outputs of those nodes are taken from
    the kernel (teacher forcing), so a quantizer step flip or a near-tie routing / top-k pick in the
    kernel does not propagate; everything else is the reference on the reference's own values.
    inplace: run on ``data`` itself (no fp32 copies), for multi-step rollouts with large weights."""
    if inplace:  # data are fp32 / int32 envs already; run on them (states carry over between calls)
        envs = data
    else:
        envs = [{k: (np.asarray(v, F32) if v.dtype != np.int32 else v).copy() for k, v in d.items()} for d in data]
    fk, kenv = forced if forced else ((), None)
    for j, n0 in enumerate(progs[0].nodes):
        nodes = [p.nodes[j] for p in progs]
        if n0.kernel in fk:
            for e, ke, n in zip(envs, kenv, nodes):  # ty: ignore[invalid-argument-type]
                for w in n.writes:
                    e[w] = np.array(ke["out:" + w])
            continue
        if n0.kernel in COLLECTIVES:
            xs = [e[n.reads[0]] for e, n in zip(envs, nodes)]
            y = np.sum(xs, 0) if n0.kernel == "all_reduce" else np.concatenate(xs, -1)
            for e, n in zip(envs, nodes):
                e[n.writes[0]] = y.astype(F32)
            continue
        spec = registry.get(n0.kernel)
        for e, n in zip(envs, nodes):
            res = spec.ref(n.attrs, [e[r] for r in n.reads], [e.get(w) for w in n.writes])
            for w, v in zip(n.writes, res):
                e[w] = v
    return envs


def intermediates(prog):
    """Node outputs that are neither program outputs nor states, in node order."""
    names = []
    for n in prog.nodes:
        names += [w for w in n.writes if prog.tensors[w].kind not in ("output", "state") and w not in names]
    return names


def load_kernel(prog, out_dir: Path, fn: str, expose: bool = False):
    """expose: the step also returns every intermediate (after the outputs and states), for bisecting."""
    out_dir.mkdir(parents=True, exist_ok=True)
    src = out_dir / "step.py"
    code = lower(prog, NKI_KERNELS, func_name=fn)
    if expose:
        mids = intermediates(prog)
        code = code.replace("buffer=nl.hbm)", "buffer=nl.shared_hbm)  # hbm-lint: allowed (exposed)")
        lines = code.split("\n")
        k = min(i for i, l in enumerate(lines) if l.startswith("    return "))  # the step function
        lines[k] = lines[k] + ", " + ", ".join(ident(m) for m in mids)
        code = "\n".join(lines)
    src.write_text(code)
    spec = importlib.util.spec_from_file_location(f"dsv41_sim_{fn}_{abs(hash(str(out_dir)))}", src)
    mod = importlib.util.module_from_spec(spec)  # ty: ignore[invalid-argument-type]
    sys.modules[spec.name] = mod  # ty: ignore[missing-union-attribute]
    spec.loader.exec_module(mod)  # ty: ignore[missing-union-attribute]
    return getattr(mod, fn)


def run(phase: str, bucket, layers, opts: str, inputs: dict, out_dir: Path, seed: int = 0, world: int = 64,
        expose: bool = False, data_hook=None):
    """-> (kernel outputs per rank, lockstep envs, programs, data). Kernel outputs: the program outputs then
    the written states, in the lowering's order."""
    import nki
    progs = [build_program(phase, bucket, layers, opts, rank=r) for r in range(world)]
    data = rank_data(progs, seed, inputs)
    if data_hook:
        data_hook(progs, data)
    kern = load_kernel(progs[0], Path(out_dir), f"step_{phase}", expose)
    params = [t for t in progs[0].tensors.values() if t.kind in ("input", "weight", "state")]
    per_rank = [((), {ident(t.name): d[t.name] for t in params}) for d in data]
    outs = nki.multi_rank_simulate(kern, world_size=world, per_rank_inputs=per_rank)
    envs = lockstep(progs, data)
    return outs, envs, progs, data


def exposed_envs(progs, data, outs):
    """Per-rank env of the kernel's values: inputs / weights / states as given, then every exposed tensor
    (outputs, written states, intermediates) as the kernel returned it (fp32)."""
    p = progs[0]
    names = [t.name for t in p.tensors.values() if t.kind == "output"]
    names += [t.name for t in p.tensors.values() if t.kind == "state" and any(t.name in n.writes for n in p.nodes)]
    names += intermediates(p)
    envs = []
    for d, o in zip(data, outs):
        e = {k: (np.asarray(v, F32) if v.dtype != np.int32 else v) for k, v in d.items()}
        for k, v in zip(names, o):
            v = np.asarray(v)
            e["out:" + k] = v.astype(F32) if v.dtype != np.int32 else v
        envs.append(e)
    return envs


def local_ref(progs, envs, j, r):
    """The reference outputs of node j on rank r, run on the kernel's own inputs (kernel envs)."""
    p0, n = progs[0], progs[r].nodes[j]
    val = lambda e, name: e.get("out:" + name, e.get(name))
    if n.kernel in COLLECTIVES:
        xs = [val(envs[q], progs[q].nodes[j].reads[0]) for q in range(len(progs))]
        return [np.sum(xs, 0) if n.kernel == "all_reduce" else np.concatenate(xs, -1)]
    ins = [val(envs[r], x) if p0.tensors[x].kind != "state" else envs[r][x] for x in n.reads]
    return registry.get(n.kernel).ref(n.attrs, ins, [None] * len(n.writes))


def topk_as_set(a):
    """Top-k positions per row, ascending with -1 pads last: the decode index select kernel emits them in
    descending score order, the reference ascending (the same set)."""
    a = np.asarray(a)
    big = np.iinfo(np.int32).max
    s = np.sort(np.where(a < 0, big, a), axis=-1)
    return np.where(s == big, -1, s)


def local_errors(progs, envs, ranks=(0,)):
    """Per node: the ref run on the kernel's own inputs vs the kernel's output (relative L2, worst over the
    given ranks and outputs). Isolates each node's error from the error it inherits."""
    p0 = progs[0]

    def val(e, name):
        return e.get("out:" + name, e.get(name))

    def before(e, name, j):
        # a state's value before node j: the input value unless an earlier node wrote it (kernel value only
        # known after the last writer, so states are checked once, at the end)
        return e[name]

    res = []
    for j, n0 in enumerate(p0.nodes):
        if any(p0.tensors[w].kind == "state" for w in n0.writes):
            continue  # cache writes: checked on the final states
        worst = 0.0
        for r in ranks:
            n = progs[r].nodes[j]
            ys = local_ref(progs, envs, j, r)
            for k, (w, y) in enumerate(zip(n.writes, ys)):
                got = val(envs[r], w)
                if n0.kernel == "ds_index_select" and k == 0 and not n0.attrs.get("chunk"):
                    got, y = topk_as_set(got), topk_as_set(y)
                y = np.asarray(y, F32)
                den = max(float(np.linalg.norm(y)), 1e-30)
                worst = max(worst, float(np.linalg.norm(np.asarray(got, F32) - y)) / den)
        res.append((n0.name, n0.kernel, worst))
    return res


def fp8_step_flips(kernel_vals, ref_vals):
    """(fraction of elements that differ, fraction of those within one fp8 e4m3 step of the larger value)."""
    a, b = np.asarray(kernel_vals, F32).ravel(), np.asarray(ref_vals, F32).ravel()
    d = a != b
    if not d.any():
        return 0.0, 1.0
    m = np.maximum(np.abs(a[d]), np.abs(b[d]))
    step = 2.0 ** (np.floor(np.log2(np.maximum(m, 1e-30))) - 3)  # e4m3: 3 mantissa bits
    one = np.abs(a[d] - b[d]) <= step * 1.0001
    return float(d.mean()), float(one.mean())
