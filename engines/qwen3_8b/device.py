"""Qwen3-8B on device: the whole decode step as a chain of NEFFs built from nkilib kernels.

TP1, B=1, one NeuronCore at LNC1 (serve with NEURON_LOGICAL_NC_CONFIG=1). Two build modes, run by the
Rust `nrt` executor with activations passed between NEFFs in shared device buffers:

* ``mega`` (default), 3 NEFFs per step:
    prep   : embedding gather (tokens), RoPE cos/sin gather (positions)                 -> x0, cos, sin
    layers : all 36 decoder layers in one NEFF (stacked weights): rmsnorm, qkv, qk-norm, rope,
             paged GQA attention with the KV slot written in-kernel, o_proj, residual, rmsnorm,
             SwiGLU, residual. Uses the DMA-named attention_block_tkg fork from nkilib's gpt_oss
             giga kernel and per-layer name scopes (kernels/step.py:layers).            -> x1
    head   : final rmsnorm + lm_head (qkv kernel as norm + linear), argmax              -> next_tokens
* ``split``, 74 NEFFs per step: prep, 36 x {attention, MLP (+ KV write by indirect DMA)}, head.

  python -m engines.qwen3_8b.device build --model-path DIR -o build/qwen3_device [--mode split]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

H, HQ, HKV, D, F, V, LAYERS = 4096, 32, 8, 128, 12288, 151936, 36
EPS, THETA = 1e-6, 1e6
B = int(os.environ.get("USMITH_DECODE_B", "1"))  # decode batch rows (one NEFF set per B; read at import)
PAGE, MAX_PAGES, NUM_PAGES = 32, 64, 257  # 2048-token context; page 0 is the engine's scratch page
MAX_POS = PAGE * MAX_PAGES
SBUF_KIB = 200  # explicit SBUF manager size for attention and MLP inside the all-layers kernel
PARTS = {"split": ("prep", "attn", "mlp", "head"), "mega": ("prep", "layers", "head"),
         "tp4": ("prep", "layers_tp4", "head"),
         "tp4_split": ("prep", "layers_tp4_1L", "head")}  # head becomes HEAD_PART in the TP builds
LAYER_WEIGHTS = ("ln1", "wqkv", "q_norm", "k_norm", "wo", "ln2", "w_gate", "w_up", "w_down")

# Tensor-parallel degree of the multi-core build: USMITH_TP (default 4; 8 at LNC1 uses every core of a
# trn2.3xlarge). Read at import like USMITH_TP4_CONTEXT, so compile subprocesses inherit it; the "tp4"
# names below predate TP8. At TP4 a rank holds 8 Q heads and 2 KV heads, at TP8 4 and 1.
TP4 = int(os.environ.get("USMITH_TP", "4"))
HQ_PER_RANK = HQ // TP4
HKV_PER_RANK = HKV // TP4
# Multi-core builds use head_tp: each rank reads V/TP lm_head columns, then the ranks all-gather per-rank
# (max, index). USMITH_HEAD_TP=0 restores head (every rank reads the full lm_head). Read at import like USMITH_TP.
HEAD_TP = TP4 > 1 and os.environ.get("USMITH_HEAD_TP", "1") == "1"
HEAD_PART = "head_tp" if HEAD_TP else "head"
# With head_tp, build-tp4 compiles prep + 36 layers + head_tp as one NEFF (step_tp); USMITH_FUSED_STEP=0 keeps
# the three-NEFF step.
FUSED_STEP = HEAD_TP and os.environ.get("USMITH_FUSED_STEP", "1") == "1"

# TP4 KV-cache layout: attention_block_tkg auto-halves block_length from 32 to 16 at this
# context budget, so we use PAGE=16 from the start to keep the host and NEFF in sync.
# Context length: USMITH_TP4_CONTEXT tokens (default 2048, i.e. 128 pages of 16). Read at import, so the
# compile subprocesses inherit it; NEFFs and manifest must be built with the same value. Two full-length
# sequences fit the cache; page 0 is the engine scratch page.
CTX_TP4 = int(os.environ.get("USMITH_TP4_CONTEXT", "2048"))
PAGE_TP4 = 16
MAX_PAGES_TP4 = CTX_TP4 // PAGE_TP4
# Full-length sequences the KV cache holds (USMITH_KV_SEQS, default max(2, B)). Decode NEFFs of different B share
# one cache when they are compiled with the same value (see add_decode_step_tp).
KV_SEQS_TP4 = int(os.environ.get("USMITH_KV_SEQS", str(max(2, B))))
NUM_PAGES_TP4 = KV_SEQS_TP4 * MAX_PAGES_TP4 + 1
MAX_POS_TP4 = CTX_TP4
# Decode NEFFs walk DECODE_PAGES_TP4 pages of each row's block table: a shorter-context variant
# (USMITH_DECODE_CTX < context) reads less KV per step and shares the same caches (see add_decode_ctx_variants).
DECODE_CTX_TP4 = int(os.environ.get("USMITH_DECODE_CTX", str(CTX_TP4)))
assert DECODE_CTX_TP4 % PAGE_TP4 == 0 and DECODE_CTX_TP4 <= CTX_TP4, "USMITH_DECODE_CTX: page multiple <= context"
DECODE_PAGES_TP4 = DECODE_CTX_TP4 // PAGE_TP4
# USMITH_STEP_LAYERS < 36 compiles a short step_tp (same per-rank shapes) for isolated kernel timing; not servable.
STEP_LAYERS = int(os.environ.get("USMITH_STEP_LAYERS", str(LAYERS)))
assert 1 <= STEP_LAYERS <= LAYERS, "USMITH_STEP_LAYERS: 1..36"


def bf16():
    import ml_dtypes
    return ml_dtypes.bfloat16


def example_args(part, max_pos=MAX_POS):
    """Zero arrays with each kernel's argument shapes, in argument order (for compiling)."""
    bt, z = bf16(), np.zeros
    cache = z((NUM_PAGES, HKV, PAGE, D), bt)
    return {
        "prep": [z(B, np.int32), z(B, np.int32), z((V, H), bt), z((max_pos, D // 2), bt), z((max_pos, D // 2), bt)],
        "attn": [z((B, H), bt), z((B, 1), np.float32), z((D // 2, B), bt), z((D // 2, B), bt),
                 z((B, HKV, MAX_PAGES), np.int32), z((1, B, HQ, 1), np.uint8), z((1, H), bt),
                 z((H, (HQ + 2 * HKV) * D), bt), z((1, D), bt), z((1, D), bt), z((HQ * D, H), bt), cache, cache.copy()],
        "mlp": [z((B, 1, H), bt), z((B, H), bt), z((1, H), bt), z((H, F), bt), z((H, F), bt), z((F, H), bt),
                z((D, B, HKV, 1), bt), z((B, HKV, 1, D), bt), z(B * HKV, np.int32), cache, cache.copy()],
        "head": [z((B, H), bt), z((1, H), bt), z((H, V), bt)],
        "head_tp": [z((B, H), bt), z((1, H), bt), z((H, V // TP4), bt), z((B, 1), np.float32)],
        "layers": [z((B, H), bt), z((B, 1), np.float32), z((D // 2, B), bt), z((D // 2, B), bt),
                   z((B, HKV, MAX_PAGES), np.int32), z((1, B, HQ, 1), np.uint8), z((B * HKV, 1), np.uint32),
                   z((LAYERS, 1, H), bt), z((LAYERS, H, (HQ + 2 * HKV) * D), bt), z((LAYERS, 1, D), bt),
                   z((LAYERS, 1, D), bt), z((LAYERS, HQ * D, H), bt), z((LAYERS, 1, H), bt),
                   z((LAYERS, H, F), bt), z((LAYERS, H, F), bt), z((LAYERS, F, H), bt),
                   *[cache.copy() for _ in range(2 * LAYERS)]],
    }[part]


STEP_ARGS = ("x", "pos_ids", "cos", "sin", "block_tables", "mask", "kv_rows")


def layers_source(n_layers):
    """Source of the all-layers kernel: stacked weights, and each layer's KV cache as its own argument
    (k_cache_<i>, v_cache_<i>), returned so NKI updates them in place. Generated because the cache
    count is a signature property and NKI kernels take no variadic or list arguments."""
    caches = [f"{c}_{i}" for c in ("k_cache", "v_cache") for i in range(n_layers)]
    sig = ", ".join((*STEP_ARGS, *LAYER_WEIGHTS, *caches))
    body = [f"    h = decoder_layer({i}, h, {', '.join(STEP_ARGS[1:])}, {', '.join(LAYER_WEIGHTS)}, "
            f"k_cache_{i}, v_cache_{i})" for i in range(n_layers)]
    return "\n".join([
        "# AUTO-GENERATED by engines.qwen3_8b.device.layers_source; do not edit.",
        "import nki",
        "from engines.qwen3_8b.kernels.step import decoder_layer, store_out",
        "", "",
        "@nki.jit",
        f"def layers({sig}):",
        "    h = x",
        *body,
        f"    return (store_out(h), {', '.join(caches)})",
        "",
    ])


STEP_TP_IN = ("tokens", "positions", "embed", "cos_table", "sin_table")
STEP_TP_HEAD = ("norm", "lm_head_shard", "vocab_base")


def step_source_tp(n_layers):
    """Source of the one-NEFF TP decode step: prep, n_layers TP layers and head_tp in one kernel, so a step is
    one launch instead of three (each collective NEFF launch costs about 0.4 ms over its device time)."""
    caches = [f"{c}_{i}" for c in ("k_cache", "v_cache") for i in range(n_layers)]
    sig = ", ".join((*STEP_TP_IN, *STEP_ARGS[1:2], *STEP_ARGS[4:], *LAYER_WEIGHTS, *caches, *STEP_TP_HEAD))
    body = [f"    h = decoder_layer_tp4({i}, h, {', '.join(STEP_ARGS[1:])}, {', '.join(LAYER_WEIGHTS)}, "
            f"k_cache_{i}, v_cache_{i}, group, h_private=True)" for i in range(n_layers)]
    return "\n".join([
        "# AUTO-GENERATED by engines.qwen3_8b.device.step_source_tp; do not edit.",
        "import nki",
        "import nki.collectives as ncc",
        "from engines.qwen3_8b.kernels.step import _private_shared_hbm, decoder_layer_tp4, head_tp_body, prep_body",
        "", "",
        "@nki.jit",
        f"def step_tp({sig}):",
        f"    group = ncc.ReplicaGroup([list(range({TP4}))])",
        "    with _private_shared_hbm():  # every rank computes the same rows; keep them out of the shared pair buffer",
        "        x, cos, sin = prep_body(tokens, positions, embed, cos_table, sin_table)",
        "    h = x",
        *body,
        f"    return (head_tp_body(h, norm, lm_head_shard, vocab_base, group), {', '.join(caches)})",
        "",
    ])


def example_args_step_tp(n_layers=LAYERS):
    """Zero arrays for step_tp in signature order (per-rank shapes)."""
    a = example_args_tp4()
    lw = [w[:n_layers] for w in a[7:7 + len(LAYER_WEIGHTS)]]
    caches = a[7 + len(LAYER_WEIGHTS):][: 2 * n_layers]
    return [*example_args("prep", MAX_POS_TP4), a[1], *a[4:7], *lw, *caches,
            *example_args("head_tp", MAX_POS_TP4)[1:]]


def calls_step_tp(neff="step_tp", extra_bind=None):
    """One call per decode step: the fused step_tp NEFF."""
    return [{"neff": neff, "ranks": TP4, "bind": {
        "pos_ids": "positions_f32", "block_tables": "block_tables_hm", "output_0": "next_tokens",
        **{f"{c}_{i}": f"l{i}.{c}" for i in range(LAYERS) for c in ("k_cache", "v_cache")}, **(extra_bind or {})}}]


def _add_rank_resident(m: dict, out: Path, name: str, make, dt: str):
    """Write a small per-rank resident weight (make(rank) -> array) next to the manifest and list it."""
    files = []
    for r in range(m["tp"]):
        a = make(r)
        a.tofile(out / f"rank{r}" / f"{name}.bin")
        files.append(f"rank{r}/{name}.bin")
    m["resident"] = [x for x in m["resident"] if x["name"] != name] + [
        {"name": name, "kind": "weight", "shape": list(a.shape), "dtype": dt, "bytes": a.nbytes, "files": files}]


def _manifest_b(m: dict) -> int:
    """Decode rows of the build the manifest came from (its `mask` is [1, B, hq, 1]); else this process's B."""
    shape = next((x.get("shape") for x in m.get("resident", []) if x["name"] == "mask"), None)
    return shape[1] if shape else B


def add_mixed_tp4(manifest: dict, out, c: int, b: int | None = None) -> dict:
    """Add the mixed:b program (kernels/mixed_tp: one back-padded C-row prefill chunk plus b decode rows per
    step; b defaults to this process's USMITH_DECODE_B). For the manifest's own B (its `mask` is [1, B, hq, 1])
    the NEFF is neff/mixed_<c>/kernel.neff and the head's [B + 1, 1] vocab_base is written as vocab_base_m.
    Another b runs neff/mixed_<c>_b<b>/kernel.neff (compiled with USMITH_DECODE_B=b and the manifest's
    USMITH_KV_SEQS) with its b-shaped residents as mask_b<b> / vocab_base_m_b<b>, so one manifest carries
    mixed:8 and mixed:16. The engine runs the smallest mixed:<b> that holds the running requests."""
    out, m = Path(out), dict(manifest)
    b = B if b is None else b
    sfx = "" if b == _manifest_b(m) else f"_b{b}"
    vr = V // m["tp"]
    _add_rank_resident(m, out, f"vocab_base_m{sfx}", lambda r: np.full((b + 1, 1), r * vr, np.float32), "fp32")
    key = f"mixed_{c}{sfx}"
    m["neffs"] = {**m["neffs"], key: f"neff/{key}/kernel.neff"}
    bind = {**{f"{k}_{i}": f"l{i}.{k}" for i in range(LAYERS) for k in ("k_cache", "v_cache")},
            "block_tables": "block_tables_hm", "vocab_base": f"vocab_base_m{sfx}", "output_0": "next_tokens"}
    if sfx:
        _add_rank_resident(m, out, f"mask_b{b}", lambda r: np.ones((1, b, HQ_PER_RANK, 1), np.uint8), "uint8")
        bind["mask"] = f"mask_b{b}"
    m["programs"] = {**m["programs"], f"mixed:{b}": {
        "calls": [{"neff": key, "ranks": TP4, "bind": bind}],
        "paged_kv": {"heads": HKV_PER_RANK, "page_size": PAGE_TP4, "prior": prefill_prior(c, True), "chunk": c}}}
    m["mixed_chunk"] = c
    return m


def add_prior_variants(manifest: dict, priors, prefill_neff="neff/prefill_{c}c_p{p}/kernel.neff",
                       mixed_neff=None) -> dict:
    """For each chunked program (prefill:<c> with paged_kv.prior, mixed:<b>), add variants `<key>@p<p>` whose
    NEFF gathers and attends over a p-position prefix buffer instead of the full context. The executor runs
    the smallest variant whose buffer holds the chunk's start (staged::pick), so short prefixes pay less.
    A mixed variant's NEFF is neff/<its neff key>/kernel.neff (mixed_<c>_p<p>, mixed_<c>_b<b>_p<p>) unless
    `mixed_neff` (a format of c, p and b) is given."""
    m = dict(manifest)
    progs, neffs = dict(m["programs"]), dict(m["neffs"])
    for key, prog in m["programs"].items():
        kv = prog.get("paged_kv") or {}
        if "@" in key or not kv.get("prior"):
            continue
        phase = key.split(":")[0]
        c = kv.get("chunk") or int(key.split(":")[1])
        for p in priors:
            if p >= kv["prior"]:
                continue
            nk = f"{prog['calls'][0]['neff']}_p{p}"
            if phase == "mixed":
                b = int(key.split(":")[1])
                neffs[nk] = f"neff/{nk}/kernel.neff" if mixed_neff is None else mixed_neff.format(c=c, p=p, b=b)
            else:
                neffs[nk] = prefill_neff.format(c=c, p=p)
            progs[f"{key}@p{p}"] = {**prog, "calls": [{**prog["calls"][0], "neff": nk}],
                                    "paged_kv": {**kv, "prior": p}}
    m["programs"], m["neffs"] = progs, neffs
    return m


def compile_mixed_tp4(out_dir, c, n_layers=LAYERS, tp=TP4, prior=None):
    """Compile the mixed NEFF (C chunk rows + B decode rows) into out_dir (NKI_ARTIFACTS_DIR must be out_dir).
    `prior` overrides the prefix-buffer size (see add_prior_variants)."""
    import importlib.util

    import nki

    from .kernels import mixed_tp as X
    prior = prefill_prior(c, True) if prior is None else prior
    src = Path(out_dir) / "mixed_kernel.py"
    src.write_text(X.mixed_source(c, n_layers, tp, V, NUM_PAGES_TP4, MAX_POS_TP4, prior))
    spec = importlib.util.spec_from_file_location(f"qwen3_mixed_{c}_kernel", src)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {src}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    args = X.example_args(c, n_layers, tp, V, NUM_PAGES_TP4, MAX_POS_TP4, prior)
    try:
        getattr(nki, "multi_rank_execute")(mod.mixed, world_size=tp,  # noqa: B009
                                           per_rank_inputs=[(args, {}) for _ in range(tp)])
    except ImportError as e:
        if not (Path(out_dir) / "kernel.neff").exists():
            raise
        print(f"compiled mixed_{c} ({e.__cause__ or e})")


def add_decode_step_tp(manifest: dict, out, b: int, neff_rel: str) -> dict:
    """Add a decode:b program running another fused step NEFF (compiled with USMITH_DECODE_B=b and the
    manifest's USMITH_KV_SEQS, so it shares the resident KV caches and weights). Its B-shaped residents
    (mask [1, b, hq, 1], vocab_base [b, 1]) are written as mask_b<b> / vocab_base_b<b>. b = 1 also routes
    one-token prefill through it (prefill:1)."""
    out, m = Path(out), dict(manifest)
    vr = V // m["tp"]
    _add_rank_resident(m, out, f"mask_b{b}", lambda r: np.ones((1, b, HQ_PER_RANK, 1), np.uint8), "uint8")
    _add_rank_resident(m, out, f"vocab_base_b{b}", lambda r: np.full((b, 1), r * vr, np.float32), "fp32")
    key = f"step_tp_b{b}"
    m["neffs"] = {**m["neffs"], key: neff_rel}
    progs = dict(m["programs"])
    progs[f"decode:{b}"] = {"calls": calls_step_tp(key, {"mask": f"mask_b{b}", "vocab_base": f"vocab_base_b{b}"}),
                            "paged_kv": {"heads": HKV_PER_RANK, "page_size": PAGE_TP4}}
    if b == 1:
        progs["prefill:1"] = {"same_as": "decode:1"}
        m["prefill_buckets"] = sorted({1, *m["prefill_buckets"]})
    m["programs"] = progs
    m["decode_buckets"] = sorted({b, *m["decode_buckets"]})
    return m


def add_decode_ctx_variants(manifest: dict, ctxs, neff_dir_fmt="{dir}_c{ctx}") -> dict:
    """For each decode:<b> program, add `decode:<b>@c<ctx>` running a NEFF compiled with USMITH_DECODE_CTX=ctx
    (in the directory `neff_dir_fmt`, e.g. neff/step_tp_c2048/kernel.neff). It walks only the first ctx / page
    block-table pages of each row, so it reads ctx / context of the KV; the executor runs the smallest
    variant whose context exceeds every row's position (staged::PagedKv::fits)."""
    m = dict(manifest)
    progs, neffs = dict(m["programs"]), dict(m["neffs"])
    for key, prog in m["programs"].items():
        if not key.startswith("decode:") or "@" in key or "calls" not in prog:
            continue
        for ctx in ctxs:
            if ctx >= CTX_TP4 or ctx % PAGE_TP4:
                continue
            calls = []
            for c in prog["calls"]:
                nk = f"{c['neff']}_c{ctx}"
                path = Path(neffs[c["neff"]])
                neffs[nk] = str(Path(neff_dir_fmt.format(dir=path.parent, ctx=ctx)) / path.name)
                calls.append({**c, "neff": nk})
            progs[f"{key}@c{ctx}"] = {**prog, "calls": calls, "paged_kv": {**prog["paged_kv"], "ctx": ctx}}
    m["programs"], m["neffs"] = progs, neffs
    return m


def example_args_tp4():
    """Zero arrays for the TP4 layers kernel (per-rank shapes), for compiling."""
    bt, z = bf16(), np.zeros
    cache = z((NUM_PAGES_TP4, HKV_PER_RANK, PAGE_TP4, D), bt)
    return [
        z((B, H), bt),                                              # x
        z((B, 1), np.float32),                                      # pos_ids
        z((D // 2, B), bt),                                         # cos
        z((D // 2, B), bt),                                         # sin
        z((B, HKV_PER_RANK, DECODE_PAGES_TP4), np.int32),           # block_tables (per-rank, 2 KV heads)
        z((1, B, HQ_PER_RANK, 1), np.uint8),                        # mask
        z((B * HKV_PER_RANK, 1), np.uint32),                        # kv_rows (2 KV heads per rank)
        # stacked layer weights (per-rank shapes):
        z((LAYERS, 1, H), bt),                                   # ln1
        z((LAYERS, H, (HQ_PER_RANK + 2 * HKV_PER_RANK) * D), bt),  # wqkv  [H, 1536]
        z((LAYERS, 1, D), bt),                                   # q_norm
        z((LAYERS, 1, D), bt),                                   # k_norm
        z((LAYERS, HQ_PER_RANK * D, H), bt),                     # wo     [1024, H]
        z((LAYERS, 1, H), bt),                                   # ln2
        z((LAYERS, H, F // TP4), bt),                            # w_gate [H, 3072]
        z((LAYERS, H, F // TP4), bt),                            # w_up   [H, 3072]
        z((LAYERS, F // TP4, H), bt),                            # w_down [3072, H]
        *[cache.copy() for _ in range(2 * LAYERS)],                # k_cache_i, v_cache_i
    ]


def example_args_tp4_1L():
    """Zero arrays for the 1-layer TP4 layers kernel (per-rank shapes), for compiling."""
    bt, z = bf16(), np.zeros
    cache = z((NUM_PAGES_TP4, HKV_PER_RANK, PAGE_TP4, D), bt)
    return [
        z((B, H), bt),                                              # x
        z((B, 1), np.float32),                                      # pos_ids
        z((D // 2, B), bt),                                         # cos
        z((D // 2, B), bt),                                         # sin
        z((B, HKV_PER_RANK, DECODE_PAGES_TP4), np.int32),           # block_tables
        z((1, B, HQ_PER_RANK, 1), np.uint8),                        # mask
        z((B * HKV_PER_RANK, 1), np.uint32),                        # kv_rows
        # single-layer weights (shape (1, ...) so ln1[0] etc. work):
        z((1, 1, H), bt),                                           # ln1
        z((1, H, (HQ_PER_RANK + 2 * HKV_PER_RANK) * D), bt),       # wqkv
        z((1, 1, D), bt),                                           # q_norm
        z((1, 1, D), bt),                                           # k_norm
        z((1, HQ_PER_RANK * D, H), bt),                             # wo
        z((1, 1, H), bt),                                           # ln2
        z((1, H, F // TP4), bt),                                    # w_gate
        z((1, H, F // TP4), bt),                                    # w_up
        z((1, F // TP4, H), bt),                                    # w_down
        cache.copy(), cache.copy(),                                  # k_cache_0, v_cache_0
    ]


def layers_source_tp4(n_layers):
    """Source of the TP4 all-layers kernel.  Identical signature to layers_source except:
    - uses decoder_layer_tp4 (adds all-reduces after o_proj and down_proj),
    - kv_cache tensors have shape [NUM_PAGES, HKV_PER_RANK, PAGE, D],
    - ReplicaGroup for TP4 is created inside the kernel (compile-time constant).
    Generated for the same reason as layers_source: variadic cache count.
    """
    caches = [f"{c}_{i}" for c in ("k_cache", "v_cache") for i in range(n_layers)]
    sig = ", ".join((*STEP_ARGS, *LAYER_WEIGHTS, *caches))
    body = [f"    h = decoder_layer_tp4({i}, h, {', '.join(STEP_ARGS[1:])}, {', '.join(LAYER_WEIGHTS)}, "
            f"k_cache_{i}, v_cache_{i}, group)" for i in range(n_layers)]
    return "\n".join([
        "# AUTO-GENERATED by engines.qwen3_8b.device.layers_source_tp4; do not edit.",
        "import nki",
        "import nki.collectives as ncc",
        "from engines.qwen3_8b.kernels.step import decoder_layer_tp4, store_out",
        "", "",
        "@nki.jit",
        f"def layers_tp4({sig}):",
        f"    group = ncc.ReplicaGroup([list(range({TP4}))])",
        "    h = x",
        *body,
        f"    return (store_out(h), {', '.join(caches)})",
        "",
    ])


def shard_weights(weights: dict, rank: int, tp: int = TP4) -> dict:
    """Return a copy of the stacked mega weights sharded for rank `rank` of `tp` (shapes below for TP4).

    Input shapes (TP1 mega):
      wqkv  [L, H, (HQ+2*HKV)*D] = [36, 4096, 6144]
      wo    [L, HQ*D, H]          = [36, 4096, 4096]
      w_gate / w_up [L, H, F]     = [36, 4096, 12288]
      w_down [L, F, H]            = [36, 12288, 4096]

    Output shapes per rank:
      wqkv  [L, H, (HQ_PER_RANK + 2*HKV_PER_RANK)*D] = [36, 4096, 1536]
      wo    [L, HQ_PER_RANK*D, H]                     = [36, 1024, 4096]
      w_gate / w_up [L, H, F//TP4]                    = [36, 4096, 3072]
      w_down [L, F//TP4, H]                           = [36, 3072, 4096]

    Non-weight tensors (ln1, q_norm, k_norm, ln2, embed, etc.) are replicated.
    """
    r = rank
    hq, hkv, f = HQ // tp, HKV // tp, F // tp  # per-rank Q heads, KV heads, MLP columns
    out = {}
    for name, arr in weights.items():
        if name == "wqkv":
            # cols: 0..HQ*D = Q heads, then HKV*D = K heads, then HKV*D = V heads
            q_start, q_end = r * hq * D, (r + 1) * hq * D
            k_start, k_end = HQ * D + r * hkv * D, HQ * D + (r + 1) * hkv * D
            v_start, v_end = (HQ + HKV) * D + r * hkv * D, (HQ + HKV) * D + (r + 1) * hkv * D
            out[name] = np.concatenate([arr[..., q_start:q_end],
                                         arr[..., k_start:k_end],
                                         arr[..., v_start:v_end]], axis=-1)
        elif name == "wo":
            # row-shard: each rank gets hq*D rows out of HQ*D
            start, end = r * hq * D, (r + 1) * hq * D
            out[name] = arr[..., start:end, :]
        elif name in ("w_gate", "w_up"):
            # column-shard: each rank gets F//tp columns
            start, end = r * f, (r + 1) * f
            out[name] = arr[..., start:end]
        elif name == "w_down":
            # row-shard: each rank gets F//tp rows
            start, end = r * f, (r + 1) * f
            out[name] = arr[..., start:end, :]
        elif name == "mask":
            # mask has shape [1, B, HQ, 1]; shard to [1, B, hq, 1]
            start, end = r * hq, (r + 1) * hq
            out[name] = arr[..., start:end, :]
        else:
            out[name] = arr  # replicated: ln1, q_norm, k_norm, ln2, embed, lm_head (prefill), etc.
        if name == "lm_head" and HEAD_TP:
            vr = arr.shape[-1] // tp
            out["lm_head_shard"] = np.ascontiguousarray(arr[..., r * vr:(r + 1) * vr])
            out["vocab_base"] = np.full((B, 1), r * vr, np.float32)
    return out


def _kernel(part, out_dir):
    if part not in ("layers", "layers_tp4", "layers_tp4_1L", "step_tp"):
        from .kernels import step
        return getattr(step, part)
    import importlib.util
    if part == "layers_tp4":
        src = Path(out_dir) / "layers_tp4_kernel.py"
        src.write_text(layers_source_tp4(LAYERS))
        mod_name = "qwen3_layers_tp4_kernel"
        fn_name = "layers_tp4"
    elif part == "step_tp":
        src = Path(out_dir) / "step_tp_kernel.py"
        src.write_text(step_source_tp(STEP_LAYERS))
        mod_name = "qwen3_step_tp_kernel"
        fn_name = "step_tp"
    elif part == "layers_tp4_1L":
        src = Path(out_dir) / "layers_tp4_1L_kernel.py"
        src.write_text(layers_source_tp4(1))
        mod_name = "qwen3_layers_tp4_1L_kernel"
        fn_name = "layers_tp4"
    else:
        src = Path(out_dir) / "layers_kernel.py"
        src.write_text(layers_source(LAYERS))
        mod_name = "qwen3_layers_kernel"
        fn_name = "layers"
    spec = importlib.util.spec_from_file_location(mod_name, src)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {src}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, fn_name)


def compile_part(part, out_dir, tp: int = 1):
    """Compile one kernel to `out_dir/kernel.neff` (NKI_ARTIFACTS_DIR must be `out_dir`).

    When ``tp > 1`` (TP4 build), ALL NEFFs are compiled with ``multi_rank_execute``
    so the executor can load them all with ``nrt_load_collectives``.  Prep and head have
    no inter-rank collectives; they run identically on every rank.
    """
    import nki
    if tp > 1 or part in ("layers_tp4", "layers_tp4_1L", "step_tp"):
        # Collective-aware compile: all tp ranks, identical example args.
        # For prep/head: no ReplicaGroup → runs independently on each rank.
        # For layers_tp4/layers_tp4_1L: contains ncc.all_reduce; NKI_LNC1_SHARED_HBM=1 must be set.
        execute = getattr(nki, "multi_rank_execute")  # noqa: B009
        if part == "layers_tp4":
            args_list = example_args_tp4()
            args_tuple = tuple(args_list)
        elif part == "layers_tp4_1L":
            args_list = example_args_tp4_1L()
            args_tuple = tuple(args_list)
        elif part == "step_tp":
            args_tuple = tuple(example_args_step_tp(STEP_LAYERS))
        else:
            args_tuple = tuple(example_args(part, MAX_POS_TP4))
        per_rank = [(args_tuple, {}) for _ in range(TP4)]
        try:
            execute(_kernel(part, out_dir), world_size=TP4, per_rank_inputs=per_rank)
        except ImportError as e:
            if not (Path(out_dir) / "kernel.neff").exists():
                raise
            print(f"compiled {part} ({e.__cause__ or e})")
        return
    execute = getattr(nki, "execute")  # noqa: B009  NKI 0.8 API
    try:
        execute(_kernel(part, out_dir), *example_args(part))
    except ImportError as e:  # NKI's own runtime (nrtpy) is not in the image; the Rust executor runs the NEFF
        if not (Path(out_dir) / "kernel.neff").exists():
            raise
        print(f"compiled {part} ({e.__cause__ or e})")


# ------------------------------------------------------------------ weights and manifest

def load_hf(model_dir):
    import torch
    from safetensors.torch import load_file
    sd = {}
    for f in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
        sd.update(load_file(f))
    return {k: v.to(torch.float32).numpy() for k, v in sd.items()}


def layer_weights(sd, i):
    p = f"model.layers.{i}."
    return {
        "ln1": sd[p + "input_layernorm.weight"][None],
        "wqkv": np.concatenate([sd[p + "self_attn.q_proj.weight"], sd[p + "self_attn.k_proj.weight"],
                                sd[p + "self_attn.v_proj.weight"]], 0).T,
        "q_norm": sd[p + "self_attn.q_norm.weight"][None], "k_norm": sd[p + "self_attn.k_norm.weight"][None],
        "wo": sd[p + "self_attn.o_proj.weight"].T, "ln2": sd[p + "post_attention_layernorm.weight"][None],
        "w_gate": sd[p + "mlp.gate_proj.weight"].T, "w_up": sd[p + "mlp.up_proj.weight"].T,
        "w_down": sd[p + "mlp.down_proj.weight"].T,
    }


def global_weights(sd, max_pos=MAX_POS):
    ang = np.arange(max_pos, dtype=np.float32)[:, None] * THETA ** (-np.arange(0, D, 2, dtype=np.float32) / D)
    lm = sd["lm_head.weight"] if "lm_head.weight" in sd else sd["model.embed_tokens.weight"]
    return {"embed": sd["model.embed_tokens.weight"], "cos_table": np.cos(ang), "sin_table": np.sin(ang),
            "mask": np.ones((1, B, HQ, 1), np.uint8), "norm": sd["model.norm.weight"][None], "lm_head": lm.T}


def calls_mega():
    """prep -> all layers in one NEFF (stacked weights, in-kernel KV write) -> head."""
    return [{"neff": "prep", "bind": {"output_0": "x0", "output_1": "cos", "output_2": "sin"}},
            {"neff": "layers", "bind": {"x": "x0", "pos_ids": "positions_f32", "block_tables": "block_tables_hm",
                                        "output_0": "x1",
                                        **{f"{c}_{i}": f"l{i}.{c}" for i in range(LAYERS) for c in ("k_cache", "v_cache")}}},
            {"neff": "head", "bind": {"x": "x1", "output_0": "next_tokens"}}]


def calls():
    """Split mode: per layer an attention and an MLP NEFF (74 calls per step)."""
    out = [{"neff": "prep", "bind": {"output_0": "x0", "output_1": "cos", "output_2": "sin"}}]
    for i in range(LAYERS):
        xi, xo = f"x{i % 2}", f"x{(i + 1) % 2}"
        lw = {w: f"l{i}.{w}" for w in ("ln1", "wqkv", "q_norm", "k_norm", "wo", "ln2", "w_gate", "w_up", "w_down",
                                       "k_cache", "v_cache")}
        out.append({"neff": "attn", "bind": {**lw, "x": xi, "pos_ids": "positions_f32",
                                             "block_tables": "block_tables_hm",
                                             "output_0": "a", "output_1": "k_new", "output_2": "v_new"}})
        out.append({"neff": "mlp", "bind": {**lw, "x": xi, "output_0": xo}})
    out.append({"neff": "head", "bind": {"x": f"x{LAYERS % 2}", "output_0": "next_tokens"}})
    return out


def calls_mega_tp4():
    """prep -> TP4 all-layers -> head (same call structure as mega, different NEFF key)."""
    return [{"neff": "prep", "ranks": TP4, "bind": {"output_0": "x0", "output_1": "cos", "output_2": "sin"}},
            {"neff": "layers_tp4", "ranks": TP4, "bind": {"x": "x0", "pos_ids": "positions_f32",
                                            "block_tables": "block_tables_hm",
                                            "output_0": "x1",
                                            **{f"{c}_{i}": f"l{i}.{c}" for i in range(LAYERS)
                                               for c in ("k_cache", "v_cache")}}},
            {"neff": HEAD_PART, "ranks": TP4, "bind": {"x": "x1", "output_0": "next_tokens"}}]


def build_tp4(model_path, out, reuse_neffs=False):
    """Build the TP4 mega engine: compile all 3 NEFFs with TP=4 and export per-rank weights.

    All NEFFs (prep, layers_tp4, head) are compiled with multi_rank_execute(TP=4) so the
    executor can load them all with nrt_load_collectives.  Prep and head have no collective
    operations and run identically on each rank.  layers_tp4 uses ncc.all_reduce and
    NKI_LNC1_SHARED_HBM=1 for real cross-rank communication.
    """
    from usmith.runtime.export import export_staged
    out = Path(out)
    parts = ("step_tp",) if FUSED_STEP else (*PARTS["tp4"][:2], HEAD_PART)  # ("prep", "layers_tp4", head)
    procs = []
    for part in parts:
        d = out / "neff" / part
        if reuse_neffs and (d / "kernel.neff").exists():
            continue
        d.mkdir(parents=True, exist_ok=True)
        log = open(d / "compile.log", "w")  # noqa: SIM115
        env = {**os.environ, "NKI_ARTIFACTS_DIR": str(d), "NEURON_LOGICAL_NC_CONFIG": "1",
               "NKI_LNC1_SHARED_HBM": "1"}
        procs.append((part, log, subprocess.Popen(
            [sys.executable, "-m", "engines.qwen3_8b.device", "compile", part, str(d), "--tp", str(TP4)],
            env=env, stdout=log, stderr=subprocess.STDOUT,
        )))
    print("exporting TP4 weights ...")
    sd = load_hf(model_path)
    global_w = global_weights(sd, MAX_POS_TP4)
    # Build stacked weights (TP1 mega format), then shard per rank.
    per = {w: [] for w in LAYER_WEIGHTS}
    for i in range(LAYERS):
        for k, v in layer_weights(sd, i).items():
            per[k].append(np.asarray(v).astype(bf16()))
    stacked = dict(global_w)
    stacked.update({k: np.stack(v) for k, v in per.items()})
    del per
    # Per-rank weight dicts (each rank gets its shard, global weights are replicated).
    weights_by_rank = [shard_weights(stacked, r) for r in range(TP4)]
    dtypes = {k: {"mask": "uint8", "vocab_base": "fp32"}.get(k, "bf16") for k in weights_by_rank[0]}
    # KV cache: HKV_PER_RANK heads per rank (2 KV heads, allocated zeroed).
    # TP4 KV cache uses PAGE_TP4=16 to match the NEFF's auto-reduced block_length.
    state = {f"l{i}.{c}": ((NUM_PAGES_TP4, HKV_PER_RANK, PAGE_TP4, D), "bf16")
             for i in range(LAYERS) for c in ("k_cache", "v_cache")}
    bad = []
    for part, log, p in procs:
        if p.wait() != 0 or not (out / "neff" / part / "kernel.neff").exists():
            bad.append(part)
        log.close()
    if bad:
        raise SystemExit(f"compile failed for {bad}; see {out}/neff/<part>/compile.log")
    m = export_staged(
        out, weights_by_rank[0], dtypes, state,
        neffs={p: f"neff/{p}/kernel.neff" for p in parts},
        calls=calls_step_tp() if FUSED_STEP else calls_mega_tp4(), buckets=(B,),
        layout={"page_size": PAGE_TP4, "num_pages": NUM_PAGES_TP4, "max_pages_per_seq": MAX_PAGES_TP4},
        # paged_kv uses HKV_PER_RANK and PAGE_TP4=16 to match the NEFF's internal block_length.
        paged_kv={"heads": HKV_PER_RANK, "page_size": PAGE_TP4},
        vocab=V, eos_id=_eos(model_path),
        tokenizer=str(Path(model_path) / "tokenizer.json"),
        tp=TP4, extra_rank_weights=weights_by_rank[1:],
    )
    n = len(m["programs"][f"decode:{B}"]["calls"])
    print(f"wrote {out}/manifest.json (tp{TP4}, B={B}): {len(m['resident'])} resident tensors, {n} calls per step")


def calls_split_tp4():
    """Split TP4: prep + 36 × 1-layer TP4 + head (38 calls per step).

    Each layer call uses the same `layers_tp4_1L` NEFF, binding layer i's
    resident weights and KV cache.  The hidden state alternates between x0
    and x1 (ping-pong) to avoid copies.
    """
    out = [{"neff": "prep", "ranks": TP4, "bind": {"output_0": "x0", "output_1": "cos", "output_2": "sin"}}]
    for i in range(LAYERS):
        xi, xo = f"x{i % 2}", f"x{(i + 1) % 2}"
        lw = {w: f"l{i}.{w}" for w in LAYER_WEIGHTS}
        out.append({"neff": "layers_tp4_1L", "ranks": TP4, "bind": {
            **lw,
            "x": xi,
            "pos_ids": "positions_f32",
            "block_tables": "block_tables_hm",
            "k_cache_0": f"l{i}.k_cache",
            "v_cache_0": f"l{i}.v_cache",
            "output_0": xo,
        }})
    out.append({"neff": HEAD_PART, "ranks": TP4, "bind": {"x": f"x{LAYERS % 2}", "output_0": "next_tokens"}})
    return out


def build_split_tp4(model_path, out, reuse_neffs=False):
    """Build the TP4 split engine: compile 1-layer NEFF + export per-layer per-rank weights.

    Uses the same prep and head NEFFs as mega TP4, compiled with multi_rank_execute(TP=4).
    The layers_tp4_1L NEFF is called 36 times per decode step, once per layer, with
    layer-i's resident weights.  Expected step time ~26 ms vs ~23 ms for the 36-layer
    single NEFF (extra ~0.1 ms per launch × 36 layers).
    """
    from usmith.runtime.export import export_staged
    out = Path(out)
    parts = (*PARTS["tp4_split"][:2], HEAD_PART)  # ("prep", "layers_tp4_1L", head)
    procs = []
    for part in parts:
        d = out / "neff" / part
        if reuse_neffs and (d / "kernel.neff").exists():
            continue
        d.mkdir(parents=True, exist_ok=True)
        log = open(d / "compile.log", "w")  # noqa: SIM115
        env = {**os.environ, "NKI_ARTIFACTS_DIR": str(d), "NEURON_LOGICAL_NC_CONFIG": "1",
               "NKI_LNC1_SHARED_HBM": "1"}
        procs.append((part, log, subprocess.Popen(
            [sys.executable, "-m", "engines.qwen3_8b.device", "compile", part, str(d), "--tp", str(TP4)],
            env=env, stdout=log, stderr=subprocess.STDOUT,
        )))
    print("exporting TP4 split weights ...")
    sd = load_hf(model_path)
    global_w = global_weights(sd, MAX_POS_TP4)
    # Build stacked weights for sharding.
    per = {w: [] for w in LAYER_WEIGHTS}
    for i in range(LAYERS):
        for k, v in layer_weights(sd, i).items():
            per[k].append(np.asarray(v).astype(bf16()))
    stacked = dict(global_w)
    stacked.update({k: np.stack(v) for k, v in per.items()})
    del per
    # Rank-0 weights: shard global tensors (including mask) + per-layer weights.
    weights = shard_weights(global_w, 0)  # shards mask to HQ_PER_RANK per rank
    for i in range(LAYERS):
        layer_i = {k: stacked[k][i:i+1] for k in LAYER_WEIGHTS}
        sharded_i = shard_weights(layer_i, 0)
        weights.update({f"l{i}.{k}": v for k, v in sharded_i.items()})
    # Ranks 1-3 weights.
    extra_rank_weights = []
    for r in range(1, TP4):
        rw = shard_weights(global_w, r)  # shards mask for this rank
        for i in range(LAYERS):
            layer_i = {k: stacked[k][i:i+1] for k in LAYER_WEIGHTS}
            sharded_i = shard_weights(layer_i, r)
            rw.update({f"l{i}.{k}": v for k, v in sharded_i.items()})
        extra_rank_weights.append(rw)
    dtypes = {k: {"mask": "uint8", "vocab_base": "fp32"}.get(k, "bf16") for k in weights}
    # KV state: per-layer, HKV_PER_RANK heads, PAGE_TP4-sized pages.
    state = {f"l{i}.{c}": ((NUM_PAGES_TP4, HKV_PER_RANK, PAGE_TP4, D), "bf16")
             for i in range(LAYERS) for c in ("k_cache", "v_cache")}
    bad = []
    for part, log, p in procs:
        if p.wait() != 0 or not (out / "neff" / part / "kernel.neff").exists():
            bad.append(part)
        log.close()
    if bad:
        raise SystemExit(f"compile failed for {bad}; see {out}/neff/<part>/compile.log")
    m = export_staged(
        out, weights, dtypes, state,
        neffs={p: f"neff/{p}/kernel.neff" for p in parts},
        calls=calls_split_tp4(),
        layout={"page_size": PAGE_TP4, "num_pages": NUM_PAGES_TP4, "max_pages_per_seq": MAX_PAGES_TP4},
        paged_kv={"heads": HKV_PER_RANK, "page_size": PAGE_TP4},
        vocab=V, eos_id=_eos(model_path),
        tokenizer=str(Path(model_path) / "tokenizer.json"),
        tp=TP4, extra_rank_weights=extra_rank_weights,
    )
    n = len(m["programs"]["decode:1"]["calls"])
    print(f"wrote {out}/manifest.json (tp4-split): {len(m['resident'])} resident tensors, {n} calls per step")


def _eos(model_path):
    """All end-of-sequence ids: generation_config.json lists both <|im_end|> and <|endoftext|> for Qwen3;
    the engine stops on any of them."""
    ids = []
    for f in ("generation_config.json", "config.json"):
        p = Path(model_path) / f
        e = json.loads(p.read_text()).get("eos_token_id") if p.exists() else None
        for i in e if isinstance(e, list) else [e]:
            if i is not None and i not in ids:
                ids.append(i)
    return ids or None


def build(model_path, out, reuse_neffs=False, mode="mega"):
    from usmith.runtime.export import export_staged
    out = Path(out)
    procs = []
    parts = PARTS[mode]
    for part in parts:  # each compile needs its own NKI_ARTIFACTS_DIR, so one process per kernel
        d = out / "neff" / part
        if reuse_neffs and (d / "kernel.neff").exists():
            continue
        d.mkdir(parents=True, exist_ok=True)
        log = open(d / "compile.log", "w")  # noqa: SIM115  closed after the compile exits
        # LNC1: the kernels are written for one physical core (gather needs B divisible by the LNC degree)
        env = {**os.environ, "NKI_ARTIFACTS_DIR": str(d), "NEURON_LOGICAL_NC_CONFIG": "1"}
        procs.append((part, log, subprocess.Popen([sys.executable, "-m", "engines.qwen3_8b.device", "compile", part, str(d)],
                                                  env=env, stdout=log, stderr=subprocess.STDOUT)))
    print("exporting weights ...")
    sd = load_hf(model_path)
    weights = global_weights(sd)
    if mode == "mega":  # stacked [L, ...] in bf16, built layer by layer to bound host memory
        per = {w: [] for w in LAYER_WEIGHTS}
        for i in range(LAYERS):
            for k, v in layer_weights(sd, i).items():
                per[k].append(np.asarray(v).astype(bf16()))
        weights.update({k: np.stack(v) for k, v in per.items()})
        del per
    else:
        for i in range(LAYERS):
            weights.update({f"l{i}.{k}": v for k, v in layer_weights(sd, i).items()})
    state = {f"l{i}.{c}": ((NUM_PAGES, HKV, PAGE, D), "bf16") for i in range(LAYERS) for c in ("k_cache", "v_cache")}
    dtypes = {k: ("uint8" if k == "mask" else "bf16") for k in weights}
    bad = []
    for part, log, p in procs:
        if p.wait() != 0 or not (out / "neff" / part / "kernel.neff").exists():
            bad.append(part)
        log.close()
    if bad:
        raise SystemExit(f"compile failed for {bad}; see {out}/neff/<part>/compile.log")
    m = export_staged(
        out, weights, dtypes, state,
        neffs={p: f"neff/{p}/kernel.neff" for p in parts}, calls=calls_mega() if mode == "mega" else calls(),
        layout={"page_size": PAGE, "num_pages": NUM_PAGES, "max_pages_per_seq": MAX_PAGES},
        paged_kv={"heads": HKV, "page_size": PAGE}, vocab=V, eos_id=_eos(model_path),
        tokenizer=str(Path(model_path) / "tokenizer.json"),
    )
    n = len(m["programs"]["decode:1"]["calls"])
    print(f"wrote {out}/manifest.json ({mode}): {len(m['resident'])} resident tensors, {n} calls per step")


# One chunk per prompt (the kernel attends within its chunk only), so the largest bucket is the whole context.
PREFILL_BUCKETS_TP4 = tuple(b for b in (256, 1024, 2048, 3584) if b < CTX_TP4) + (CTX_TP4,)


def prefill_prior(bucket, chunked):
    """Prior positions a chunked prefill NEFF gathers: the rest of the context (0 = prefix-0 chunks)."""
    return CTX_TP4 - bucket if chunked else 0


def prefill_program_tp4(bucket, chunked=False):
    """Manifest program for one TP4 prefill bucket: a single NEFF (embed, 36 layers, last-row head) that
    writes the same resident KV caches as decode and returns the next token. `chunked`: the NEFF attends to
    the sequence's cached prefix (paged_kv.prior positions) and expects back-padded chunks."""
    kv = {"heads": HKV_PER_RANK, "page_size": PAGE_TP4}
    if chunked:
        kv["prior"] = prefill_prior(bucket, True)
    return {"calls": [{"neff": f"prefill_{bucket}", "ranks": TP4,
                       "bind": {**{f"{c}_{i}": f"l{i}.{c}" for i in range(LAYERS) for c in ("k_cache", "v_cache")},
                                "output_0": "next_tokens"}}],
            "paged_kv": kv}


def add_prefill_tp4(manifest: dict, buckets=PREFILL_BUCKETS_TP4, chunked=False) -> dict:
    """Point the manifest's prefill buckets at the prefill NEFFs (neff/prefill_<C>/kernel.neff). Decode
    programs and resident weights are unchanged; prefill:1 keeps running through the decode NEFF.
    `chunked`: every bucket is a chunked NEFF; the engine back-pads and splits long prompts into chunks."""
    if chunked:  # a chunk as long as the context has no prefix buffer (and no last_row input): drop it
        buckets = tuple(b for b in buckets if prefill_prior(b, True) > 0)
        assert buckets, "chunked prefill needs a bucket shorter than the context"
    m = dict(manifest)
    m["neffs"] = {**m["neffs"], **{f"prefill_{b}": f"neff/prefill_{b}/kernel.neff" for b in buckets}}
    # prefill:1 (one token through the decode NEFF) only exists with a B=1 decode program: a B-row decode
    # NEFF cannot take B tokens of one prompt (each row writes its K/V during the step the next row reads).
    one = "decode:1" in m["programs"]
    progs = {k: v for k, v in m["programs"].items() if not k.startswith("prefill:") or (k == "prefill:1" and one)}
    progs.update({f"prefill:{b}": prefill_program_tp4(b, chunked) for b in buckets})
    m["programs"] = progs
    m["prefill_buckets"] = sorted({*([1] if one else []), *buckets})
    m["prefill_back_pad"] = chunked
    return m


def compile_prefill_tp4(out_dir, bucket, n_layers=LAYERS, tp=TP4, chunked=False, prior=None):
    """Compile the prefill NEFF for one bucket into out_dir (NKI_ARTIFACTS_DIR must be out_dir). `tp` and
    `n_layers` other than 4 and 36 are for device checks (TP8, one layer against NumPy). `chunked`: attend to
    the cached prefix (see prefill_prior); `prior` overrides the prefix-buffer size (a variant for short
    prefixes, see add_prior_variants)."""
    prior = prefill_prior(bucket, chunked) if prior is None else prior
    import importlib.util

    import nki

    from .kernels import prefill_tp4 as P
    src = Path(out_dir) / "prefill_kernel.py"
    src.write_text(P.prefill_source(bucket, n_layers, tp, V, NUM_PAGES_TP4, MAX_POS_TP4, prior))
    spec = importlib.util.spec_from_file_location(f"qwen3_prefill_{bucket}_kernel", src)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {src}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    args = P.example_args(bucket, n_layers, tp, V, NUM_PAGES_TP4, MAX_POS_TP4, prior)
    try:
        getattr(nki, "multi_rank_execute")(mod.prefill, world_size=tp,  # noqa: B009
                                           per_rank_inputs=[(args, {}) for _ in range(tp)])
    except ImportError as e:
        if not (Path(out_dir) / "kernel.neff").exists():
            raise
        print(f"compiled prefill_{bucket} ({e.__cause__ or e})")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compile")
    c.add_argument("part", choices=sorted({"head_tp", "step_tp", *(p for ps in PARTS.values() for p in ps)}))
    c.add_argument("out")
    c.add_argument("--tp", type=int, default=1, help="TP degree (use 4 for TP4 build)")
    b = sub.add_parser("build")
    b.add_argument("--model-path", required=True)
    b.add_argument("-o", "--out", required=True)
    b.add_argument("--mode", choices=sorted(k for k in PARTS if k not in ("tp4", "tp4_split")), default="mega")
    b.add_argument("--reuse-neffs", action="store_true", help="keep existing out/neff/<part>/kernel.neff")
    t = sub.add_parser("build-tp4")
    t.add_argument("--model-path", required=True)
    t.add_argument("-o", "--out", required=True)
    t.add_argument("--reuse-neffs", action="store_true")
    s = sub.add_parser("build-tp4-split")
    s.add_argument("--model-path", required=True)
    s.add_argument("-o", "--out", required=True)
    s.add_argument("--reuse-neffs", action="store_true")
    pc = sub.add_parser("compile-prefill-tp4")
    pc.add_argument("bucket", type=int)
    pc.add_argument("out")
    pc.add_argument("--tp", type=int, default=TP4)
    pc.add_argument("--layers", type=int, default=LAYERS)
    pc.add_argument("--chunked", action="store_true", help="attend to the cached prefix (back-padded chunks)")
    pc.add_argument("--prior", type=int, help="prefix-buffer size (default: context - bucket)")
    pm = sub.add_parser("add-prefill-tp4", help="add prefill programs to an existing TP4 manifest")
    pm.add_argument("manifest")
    pm.add_argument("--buckets", type=int, nargs="+", default=list(PREFILL_BUCKETS_TP4))
    pm.add_argument("--chunked", action="store_true")
    cm = sub.add_parser("compile-mixed-tp4")
    cm.add_argument("chunk", type=int)
    cm.add_argument("out")
    cm.add_argument("--tp", type=int, default=TP4)
    cm.add_argument("--layers", type=int, default=LAYERS)
    cm.add_argument("--prior", type=int, help="prefix-buffer size (default: context - chunk)")
    am = sub.add_parser("add-mixed-tp4", help="add a mixed:b program (default b: USMITH_DECODE_B) to a manifest")
    am.add_argument("manifest")
    am.add_argument("chunk", type=int)
    am.add_argument("--b", type=int, help="decode rows (default: USMITH_DECODE_B)")
    pd = sub.add_parser("add-decode-step-tp", help="add a decode:B fused step sharing the manifest's caches")
    pd.add_argument("manifest")
    pd.add_argument("b", type=int)
    pd.add_argument("neff", help="NEFF path relative to the manifest")
    a = ap.parse_args(argv)
    if a.cmd == "compile-prefill-tp4":
        compile_prefill_tp4(a.out, a.bucket, a.layers, a.tp, a.chunked, a.prior)
    elif a.cmd == "add-prefill-tp4":
        mp = Path(a.manifest)
        mp.write_text(json.dumps(add_prefill_tp4(json.loads(mp.read_text()), tuple(a.buckets), a.chunked), indent=1))
    elif a.cmd == "compile-mixed-tp4":
        compile_mixed_tp4(a.out, a.chunk, a.layers, a.tp, a.prior)
    elif a.cmd == "add-mixed-tp4":
        mp = Path(a.manifest)
        mp.write_text(json.dumps(add_mixed_tp4(json.loads(mp.read_text()), mp.parent, a.chunk, a.b), indent=1))
    elif a.cmd == "add-decode-step-tp":
        mp = Path(a.manifest)
        mp.write_text(json.dumps(add_decode_step_tp(json.loads(mp.read_text()), mp.parent, a.b, a.neff), indent=1))
    elif a.cmd == "compile":
        compile_part(a.part, a.out, tp=a.tp)
    elif a.cmd == "build-tp4":
        model = a.model_path
        if os.path.basename(model.rstrip("/")) == "snapshots":
            model = max(glob.glob(os.path.join(model, "*")))
        build_tp4(model, a.out, a.reuse_neffs)
    elif a.cmd == "build-tp4-split":
        model = a.model_path
        if os.path.basename(model.rstrip("/")) == "snapshots":
            model = max(glob.glob(os.path.join(model, "*")))
        build_split_tp4(model, a.out, a.reuse_neffs)
    else:
        model = a.model_path
        if os.path.basename(model.rstrip("/")) == "snapshots":
            model = max(glob.glob(os.path.join(model, "*")))
        build(model, a.out, a.reuse_neffs, a.mode)


if __name__ == "__main__":
    main()
