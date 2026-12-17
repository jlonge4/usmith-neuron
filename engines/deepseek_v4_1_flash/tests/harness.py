"""Shared driver of the DeepSeek-V4.1 golden tests: small configs, the usmith programs at world=1
through ``CpuExecutor``, and one serving scenario run against the golden.

The scenario: sequences A and B are prefilled (prefill program), then decode together in one
batched decode program with two padded rows. At the second decode step a mixed program carries the
two decode rows plus the whole prompt of sequence C as its chunk; C then joins the decode batch.
Every sequence has its own slot. The golden runs each sequence alone (batch 1, its own model copy)
on the same tokens (teacher forced), so every usmith logit row has a golden row.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from engines.deepseek_v4_1_flash.config import DSV41Config
from engines.deepseek_v4_1_flash.golden import loader as L
from engines.deepseek_v4_1_flash.model import (
    build_decode,
    build_mixed,
    build_prefill,
    opts_from,
)
from usmith.models.qwen3 import Layout
from usmith.runtime.executor import CpuExecutor

CHUNK, BATCH, SLOTS = 24, 4, 4  # slot 0 is scratch; A, B, C use slots 1, 2, 3
PROMPTS = {"A": 21, "B": 14, "C": 11}
SLOT = {"A": 1, "B": 2, "C": 3}
STEPS = 6  # decode steps of A and B; C is prefilled in the mixed step (step 1) and decodes from step 2
MIXED_STEP = 1
LAYOUT = Layout(tp=1, page_size=8, num_pages=64, max_pages_per_seq=8, moe_layout="tp", weight_dtype=None)

_BASE: dict[str, Any] = {"vocab": 256, "dim": 128, "n_heads": 4, "head_dim": 64, "rope_dim": 16, "q_lora": 64, "o_lora": 32,
         "o_groups": 2, "window": 8, "index_heads": 16, "index_dim": 32, "index_topk": 4, "experts": 8, "top_k": 2,
         "moe_inter": 32, "engram_rows": (1, 1), "engram_ngram": 3, "engram_heads": 2, "engram_dim": 32,
         "original_seq_len": 32, "rope_factor": 4.0}

# A: ratios 0 / 2 / 2 / 1. Layer 1 is the ratio-2 KV and index source, layer 2 reuses its compressed
#    KV and its top-k, layer 3 is a ratio-1 KV and index source. Engram on layers 0 and 2.
CFG_A = DSV41Config(**_BASE, n_layers=4, compress_ratios=(0, 2, 2, 1), kv_sources=(1, 3), index_sources=(1, 3),
                    candidate_source=-1, candidate_blocks=0, candidate_block_size=0, engram_layers=(0, 2))
# B: ratios 0 / 2 / 1 / 1 with candidate blocks that bind (2 blocks of 4 < up to 27 positions).
#    Layer 2 is the ratio-1 KV, index and candidate source; layer 3 is an index source that reads
#    layer 2's index keys and compressed KV and masks its scores to layer 2's candidate blocks.
CFG_B = DSV41Config(**_BASE, n_layers=4, compress_ratios=(0, 2, 1, 1), kv_sources=(1, 2), index_sources=(1, 2, 3),
                    candidate_source=2, candidate_blocks=2, candidate_block_size=4, engram_layers=(3,))
CONFIGS = {"A": CFG_A, "B": CFG_B}


def env_opts() -> dict:
    return opts_from(os.environ.get("USMITH_DSV41_OPTS"))


def programs(cfg: DSV41Config, opts: dict) -> dict:
    lay = LAYOUT
    return {("prefill", CHUNK): build_prefill(cfg, lay, CHUNK, 0, SLOTS, opts),
            ("decode", 1): build_decode(cfg, lay, 1, 0, SLOTS, opts),
            ("decode", BATCH): build_decode(cfg, lay, BATCH, 0, SLOTS, opts),
            ("mixed", (BATCH, CHUNK)): build_mixed(cfg, lay, BATCH, CHUNK, 0, SLOTS, opts)}


def tokens(cfg: DSV41Config, seed: int = 1) -> dict:
    """Each sequence's whole token list: prompt then the decode tokens (teacher forced)."""
    rng = np.random.default_rng(seed)
    n_dec = {"A": STEPS, "B": STEPS, "C": STEPS - MIXED_STEP - 1}
    return {k: rng.integers(0, cfg.vocab, PROMPTS[k] + n_dec[k]).astype(np.int32) for k in PROMPTS}


class Pyref:
    """The usmith programs on CpuExecutor; ``pad_rng`` fills padded rows with garbage (None: zeros)."""

    def __init__(self, cfg, model, opts, pad_rng=None):
        self.cfg = cfg
        self.progs = programs(cfg, opts)
        any_prog = self.progs[("decode", 1)]
        self.ex = CpuExecutor(self.progs, L.program_weights(model, cfg, any_prog))
        self.pad = pad_rng
        self.n_e = len(cfg.engram_layers)
        self.cols = cfg.n_hash_cols

    def _fill(self, shape, hi, dtype=np.int32):
        if self.pad is None:
            return np.zeros(shape, dtype)
        return self.pad.integers(0, hi, shape).astype(dtype)

    def _rows(self, n, rows, sfx=""):
        """Decode rows [(slot, token, pos, eids)] padded to n rows."""
        k = len(rows)
        tok = self._fill((n,), self.cfg.vocab)
        pos = self._fill((n,), 50)
        sl = np.zeros(n, np.int32)
        eid = self._fill((n, self.n_e, self.cols), min(self.cfg.engram_rows))
        for r, (s, t, p, e) in enumerate(rows):
            tok[r], pos[r], sl[r], eid[r] = t, p, s, e
        d = {f"tokens{sfx}": tok, f"positions{sfx}": pos, f"slots{sfx}": sl,
             f"nvalid{sfx}": np.array([k], np.int32), f"engram_ids{sfx}": eid,
             f"engram_row0{sfx}": np.zeros(self.n_e, np.int32)}
        return d

    def _chunk(self, slot, toks, eids, sfx=""):
        n = len(toks)
        tok = self._fill((CHUNK,), self.cfg.vocab)
        tok[:n] = toks
        eid = self._fill((CHUNK, self.n_e, self.cols), min(self.cfg.engram_rows))
        eid[:n] = eids
        return {f"tokens{sfx}": tok, f"positions{sfx}": np.arange(CHUNK, dtype=np.int32),
                f"slots{sfx}": np.full(CHUNK, slot, np.int32), f"nvalid{sfx}": np.array([n], np.int32),
                f"engram_ids{sfx}": eid, f"engram_row0{sfx}": np.zeros(self.n_e, np.int32)}

    def _strip(self, key, d):
        names = {n for n, t in self.progs[key].tensors.items() if t.kind == "input"}
        return {k: v for k, v in d.items() if k in names}

    def prefill(self, slot, toks, eids):
        key = ("prefill", CHUNK)
        return self.ex.run(key, self._strip(key, self._chunk(slot, toks, eids)))["logits"][0]

    def decode(self, rows, batch=BATCH):
        key = ("decode", batch)
        return self.ex.run(key, self._strip(key, self._rows(batch, rows)))["logits"][:len(rows)]

    def mixed(self, rows, slot, toks, eids):
        key = ("mixed", (BATCH, CHUNK))
        d = {**self._rows(BATCH, rows, "_dec"), **self._chunk(slot, toks, eids, "_chunk")}
        out = self.ex.run(key, self._strip(key, d))
        return out["logits_dec"][:len(rows)], out["logits_chunk"][0]

    def seq_state(self, slot):
        """Every state tensor's row of one slot."""
        return {k: v[slot].copy() for k, v in self.ex.state.items()}


@dataclass
class Run:
    logits: dict = field(default_factory=dict)  # (seq, step) -> [V]; step -1 is the prefill
    states: dict = field(default_factory=dict)  # seq -> state rows of its slot
    ties: dict = field(default_factory=dict)  # (seq, step) -> fp8 blocks with a value near a rounding midpoint


def _eids(model, toks):
    e = L.engram_ids(model, toks)
    return e if e is not None else np.zeros((len(toks), 0, 0), np.int32)


def run_batched(cfg, model, opts, pad_rng=None) -> Run:
    tk = tokens(cfg)
    ids = {k: _eids(model, v) for k, v in tk.items()}
    py = Pyref(cfg, model, opts, pad_rng)
    run = Run()
    for k in ("A", "B"):
        p = PROMPTS[k]
        run.logits[(k, -1)] = py.prefill(SLOT[k], tk[k][:p], ids[k][:p])
    live = ["A", "B"]
    for step in range(STEPS):
        rows = []
        for k in live:
            p = PROMPTS[k] + step - (0 if k != "C" else MIXED_STEP + 1)
            rows.append((SLOT[k], tk[k][p], p, ids[k][p]))
        if step == MIXED_STEP:
            pc = PROMPTS["C"]
            lg, lc = py.mixed(rows, SLOT["C"], tk["C"][:pc], ids["C"][:pc])
            run.logits[("C", -1)] = lc
        else:
            lg = py.decode(rows)
        for k, row in zip(live, lg):
            run.logits[(k, step - (0 if k != "C" else MIXED_STEP + 1))] = row
        if step == MIXED_STEP:
            live = ["A", "B", "C"]
    run.states = {k: py.seq_state(SLOT[k]) for k in SLOT}
    return run


def run_alone(cfg, model, opts) -> Run:
    """Each sequence alone: prefill program, then the B=1 decode program, in its own executor."""
    tk = tokens(cfg)
    run = Run()
    for k, p in PROMPTS.items():
        py = Pyref(cfg, model, opts)
        ids = _eids(model, tk[k])
        run.logits[(k, -1)] = py.prefill(SLOT[k], tk[k][:p], ids[:p])
        for j, q in enumerate(range(p, len(tk[k]))):
            run.logits[(k, j)] = py.decode([(SLOT[k], tk[k][q], q, ids[q])], batch=1)[0]
        run.states[k] = py.seq_state(SLOT[k])
    return run


TIE_REL = 1e-5  # an fp8 quant input this close (relative) to a rounding midpoint may round either way


def fp8_ties(x, block_size, scale_fmt, rel=TIE_REL) -> int:
    """Blocks of the golden's act_quant input [.., N] holding a value (or, for power-of-2 scales, an
    amax) within ``rel`` of a rounding midpoint: fp32 summation order alone can flip those."""
    import torch

    from engines.deepseek_v4_1_flash.golden import kernel_cpu as K

    z = x.detach().float().reshape(-1, x.size(-1) // block_size, block_size)
    amax = z.abs().amax(-1).clamp_min(1e-4)
    inv = 1.0 / K.FP8_MAX
    s = K.fast_round_scale(amax, inv) if scale_fmt is not None else amax * inv
    v = (z / s[..., None]).clamp(-K.FP8_MAX, K.FP8_MAX)
    f8 = lambda t: t.to(torch.float8_e4m3fn).float()
    tie = (f8(v * (1 - rel)) != f8(v * (1 + rel))).any(-1)
    if scale_fmt is not None:
        tie |= K.fast_round_scale(amax * (1 - rel), inv) != K.fast_round_scale(amax * (1 + rel), inv)
    return int(tie.sum())


class _TieRecorder:
    """Counts fp8 midpoint ties at the golden's act_quant calls into ``run.ties[key]``."""

    def __init__(self, run):
        from engines.deepseek_v4_1_flash.golden import model as G

        self.G, self.run, self.key = G, run, None

    def __enter__(self):
        orig = self.orig = self.G.act_quant

        def act_quant(x, block_size=128, scale_fmt=None, *a, **kw):
            self.run.ties[self.key] = self.run.ties.get(self.key, 0) + fp8_ties(x, block_size, scale_fmt)
            return orig(x, block_size, scale_fmt, *a, **kw)

        self.G.act_quant = act_quant  # ty: ignore[invalid-assignment]
        return self

    def __exit__(self, *exc):
        self.G.act_quant = self.orig  # ty: ignore[invalid-assignment]


def run_golden(cfg, model, ties=False) -> Run:
    """``ties``: also count the fp8 midpoint ties of every step (``Run.ties``)."""
    tk = tokens(cfg)
    run = Run()
    rec = _TieRecorder(run) if ties else None
    if rec:
        rec.__enter__()
    try:
        for k, p in PROMPTS.items():
            g = L.GoldenSeq(model)
            if rec:
                rec.key = (k, -1)
            run.logits[(k, -1)] = g.prefill(tk[k][:p])
            for j, q in enumerate(range(p, len(tk[k]))):
                if rec:
                    rec.key = (k, j)
                run.logits[(k, j)] = g.decode(tk[k][q])
    finally:
        if rec:
            rec.__exit__()
    return run


def tie_exposed(ref: Run) -> set:
    """Rows whose sequence met an fp8 midpoint tie at or before that step (the tie's rounding is
    carried forward in the KV / compressed state, so every later row of the sequence may move)."""
    out = set()
    for k in PROMPTS:
        steps = sorted(s for (q, s) in ref.logits if q == k)
        hit = [s for s in steps if ref.ties.get((k, s), 0)]
        out |= {(k, s) for s in steps if hit and s >= hit[0]}
    return out


def row_rel_l2(got: Run, ref: Run) -> dict:
    return {k: float(np.linalg.norm(got.logits[k] - ref.logits[k]) / np.linalg.norm(ref.logits[k]))
            for k in ref.logits}


def compare(got: Run, ref: Run, exclude=()) -> dict:
    keys = sorted(k for k in ref.logits if k not in exclude)
    a = np.stack([got.logits[k] for k in keys])
    b = np.stack([ref.logits[k] for k in keys])
    d = np.abs(a - b)
    rel_l2 = np.linalg.norm(a - b, axis=-1) / np.linalg.norm(b, axis=-1)
    return {"rows": len(keys), "max_abs": float(d.max()), "max_rel": float(d.max() / np.abs(b).max()),
            "rel_l2_max": float(rel_l2.max()), "rel_l2_mean": float(rel_l2.mean()),
            "rel_l2_median": float(np.median(rel_l2)),
            "top1": float((a.argmax(-1) == b.argmax(-1)).mean())}


def fmt(m: dict) -> str:
    return (f"rows={m['rows']} max_abs={m['max_abs']:.3e} max_rel={m['max_rel']:.3e} "
            f"rel_l2 max={m['rel_l2_max']:.3e} median={m['rel_l2_median']:.3e} top1={m['top1']:.3f}")
