"""The Qwen4 step programs (``engines.qwen4_35b_a3b.model``) on the CPU ``pyref`` executor vs transformers.

A 2- and a 4-layer random-weight model (PLE on layer index 1, one full-attention layer). The programs
run at tp=1 (the executor simulates one rank; the TP8 sharding of every node is checked in
``test_sharding.py``). Prefill, two-chunk prefill, decode and mixed steps are driven like the engine
drives them: KV slots from block tables, per-sequence DeltaNet and PLE state, ``ple_rows`` from the host
n-gram hasher. Every logit row is compared with transformers' full-sequence forward, which runs the QSA
indexer: matching it also checks that QSA equals dense attention at these lengths.
"""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers.models.qwen4_moe", reason="needs transformers with Qwen4-MoE")

from dataclasses import replace

import numpy as np

from engines.qwen4_35b_a3b.hf_map import program_weights
from engines.qwen4_35b_a3b.model import (
    Qwen4Config,
    build_decode,
    build_mixed,
    build_prefill,
)
from engines.qwen4_35b_a3b.ngram import NGramHasher, gather_rows
from engines.qwen4_35b_a3b.tests.hf_util import (
    EOS,
    hf_logits,
    state_dict_np,
    tiny_model,
)
from usmith.models.qwen3 import Layout
from usmith.runtime.executor import CpuExecutor

LAY = Layout(tp=1, page_size=4, num_pages=64, max_pages_per_seq=16)
PAGES = LAY.max_pages_per_seq


def _close(got, ref, what):
    err = np.abs(got - ref).max() / max(np.abs(ref).max(), 1e-6)
    print(f"{what}: max err / max |ref| = {err:.2e}")
    assert err < 2e-5, what


class Seq:
    """One request: its tokens, KV pages, n-gram history and HF oracle logits."""

    def __init__(self, model, ids, k):
        self.ids = np.asarray(ids)
        self.bt = k * PAGES + np.arange(PAGES)
        self.ref = hf_logits(model, ids)
        self.hist = None
        self.pos = 0

    def take(self, hasher, table, n):
        """The next n tokens: (tokens, positions, slots, ple_rows); advances the sequence."""
        t = self.ids[self.pos:self.pos + n]
        pos = np.arange(self.pos, self.pos + n)
        ids, self.hist = hasher.ids(t, self.hist)
        self.pos += n
        slots = self.bt[pos // LAY.page_size] * LAY.page_size + pos % LAY.page_size
        return t.astype(np.int32), pos.astype(np.int32), slots.astype(np.int32), gather_rows(table, ids)


def _setup(layer_types, seed):
    model = tiny_model(layer_types, seed=seed)
    cfg = Qwen4Config.from_hf(model.config, hc_shard=False)
    hasher = NGramHasher.from_hf(model.config)
    table = model.model.layers[1].ple.ple_embedding.ngram_embedding.weight.detach().numpy()
    progs = {("prefill", 12): build_prefill(cfg, LAY, 12), ("prefill", 7): build_prefill(cfg, LAY, 7),
             ("prefill", 5): build_prefill(cfg, LAY, 5), ("decode", 1): build_decode(cfg, LAY, 1),
             ("mixed", 9): build_mixed(cfg, LAY, 2, 9), ("mixed", 6): build_mixed(cfg, LAY, 2, 6)}
    ex = CpuExecutor(progs, program_weights(state_dict_np(model), cfg, 1, 0))
    for p in progs.values():  # the executor allocates the first program's state only
        for t in p.tensors.values():
            if t.kind == "state" and t.name not in ex.state:
                ex.state[t.name] = np.zeros(t.shape, np.float32)
    return model, cfg, hasher, table, ex


def _zero_chunk_state(ex):
    for k, v in ex.state.items():
        if ".bs0." in k:
            v[...] = 0


def _row_state(ex, src_b, dst_b, dst_row):
    """Copy the chunk path's per-sequence state (``bs0``) into row ``dst_row`` of the B-row state."""
    for k in list(ex.state):
        dst = k.replace(f".bs{src_b}.", f".bs{dst_b}.")
        if f".bs{src_b}." in k and dst in ex.state:
            ex.state[dst][dst_row] = ex.state[k]


def _prefill(ex, s, hasher, table, n, key):
    t, pos, slots, rows = s.take(hasher, table, n)
    return ex.run(("prefill", key), {"tokens": t, "positions": pos, "slots": slots, "block_table": s.bt,
                                     "ple_rows": rows})["logits"][0]


LAYERS = {
    "4L": ["linear_attention", "linear_attention", "indexed_attention", "linear_attention"],
    "2L": ["indexed_attention", "linear_attention"],
}


@pytest.mark.parametrize("name", sorted(LAYERS))
def test_prefill_and_decode_match_transformers(name):
    model, _cfg, hasher, table, ex = _setup(LAYERS[name], seed=11)
    rng = np.random.default_rng(1)
    ids = rng.integers(6, 256, 20)
    ids[9] = EOS  # a new n-gram segment starts inside the sequence
    s = Seq(model, ids, 0)
    _zero_chunk_state(ex)
    _close(_prefill(ex, s, hasher, table, 12, 12), s.ref[11], f"{name} prefill:12")
    _row_state(ex, 0, 1, 0)
    for _ in range(8):
        p = s.pos
        t, pos, slots, rows = s.take(hasher, table, 1)
        out = ex.run(("decode", 1), {"tokens": t, "positions": pos, "slots": slots, "block_tables": s.bt[None],
                                     "seq_lens": pos + 1, "ple_rows": rows})
        _close(out["logits"][0], s.ref[p], f"{name} decode pos {p}")


def test_two_chunk_prefill_matches_transformers():
    model, _cfg, hasher, table, ex = _setup(LAYERS["4L"], seed=12)
    ids = np.random.default_rng(2).integers(6, 256, 12)
    ids[5] = EOS
    s = Seq(model, ids, 0)
    _zero_chunk_state(ex)
    _close(_prefill(ex, s, hasher, table, 7, 7), s.ref[6], "chunk 1 of 2")
    _close(_prefill(ex, s, hasher, table, 5, 5), s.ref[11], "chunk 2 of 2 (PLE, DeltaNet state and KV carried)")


def test_mixed_steps_match_transformers():
    model, _cfg, hasher, table, ex = _setup(LAYERS["4L"], seed=13)
    rng = np.random.default_rng(3)
    a, c, e = (Seq(model, rng.integers(6, 256, n), k) for k, n in ((0, 16), (1, 14), (2, 15)))
    for s, n, row in ((a, 12, 0), (c, 7, 1)):  # prompts prefilled alone, then decoded inside mixed steps
        _zero_chunk_state(ex)
        key = 12 if n == 12 else 7
        _close(_prefill(ex, s, hasher, table, n, key), s.ref[n - 1], f"prompt {row} prefill")
        _row_state(ex, 0, 2, row)
    _zero_chunk_state(ex)
    for chunk in (9, 6):
        dec = [s.take(hasher, table, 1) for s in (a, c)]
        pc = [s.pos - 1 for s in (a, c)]
        tc, posc, slotc, rowc = e.take(hasher, table, chunk)
        out = ex.run(("mixed", chunk), {
            "tokens_dec": np.concatenate([d[0] for d in dec]), "positions_dec": np.concatenate([d[1] for d in dec]),
            "slots_dec": np.concatenate([d[2] for d in dec]), "block_tables_dec": np.stack([a.bt, c.bt]),
            "seq_lens_dec": np.concatenate([d[1] for d in dec]) + 1,
            "tokens_chunk": tc, "positions_chunk": posc, "slots_chunk": slotc, "block_table_chunk": e.bt,
            "chunk_len": np.array([chunk], np.int32),
            "ple_rows": np.concatenate([rowc] + [d[3] for d in dec])})
        _close(out["logits_dec"][0], a.ref[pc[0]], f"mixed {chunk}: decode row 0")
        _close(out["logits_dec"][1], c.ref[pc[1]], f"mixed {chunk}: decode row 1")
        _close(out["logits_chunk"][0], e.ref[e.pos - 1], f"mixed {chunk}: chunk")


def test_config_from_hf_real_shapes():
    from engines.qwen4_35b_a3b.tests.hf_util import tiny_config
    cfg = Qwen4Config.from_hf(tiny_config(LAYERS["4L"]))
    assert cfg.ple_layers == (1,) and cfg.output_gate == "sigmoid" and cfg.hc_lowrank == 16
    assert replace(cfg, hc_shard=True).hc_rank(8)["dr"] == 8


def test_qsa_equals_dense_at_2048_tokens():
    """A 2048-token prefill through two attention layers matches transformers with its QSA indexer:
    up to the 2048-token budget every key block is selected, so dense attention is exact."""
    model, _cfg, hasher, table, _ = _setup(["indexed_attention", "linear_attention", "indexed_attention"], seed=14)
    cfg = Qwen4Config.from_hf(model.config, hc_shard=False)
    lay = replace(LAY, num_pages=512, max_pages_per_seq=512)
    ex = CpuExecutor({("prefill", 2048): build_prefill(cfg, lay, 2048)},
                     program_weights(state_dict_np(model), cfg, 1, 0))
    ids = np.random.default_rng(4).integers(6, 256, 2048)
    ref = hf_logits(model, ids)
    rows = gather_rows(table, hasher.ids(ids)[0])
    pos = np.arange(2048, dtype=np.int32)
    out = ex.run(("prefill", 2048), {"tokens": ids.astype(np.int32), "positions": pos, "slots": pos,
                                     "block_table": np.arange(512, dtype=np.int32), "ple_rows": rows})
    _close(out["logits"][0], ref[-1], "prefill:2048 last row (QSA in transformers, dense here)")


@pytest.mark.parametrize("change", ["silu_gate", "no_ple"])
def test_negative_controls(change):
    """The goldens notice the two Qwen4 changes a port is most likely to miss."""
    model, _cfg, hasher, table, _ = _setup(LAYERS["4L"], seed=11)
    over = {"output_gate": "silu"} if change == "silu_gate" else {"ple_layers": ()}
    cfg = Qwen4Config.from_hf(model.config, hc_shard=False, **over)
    ex = CpuExecutor({("prefill", 12): build_prefill(cfg, LAY, 12)}, program_weights(state_dict_np(model), cfg, 1, 0))
    s = Seq(model, np.random.default_rng(1).integers(6, 256, 12), 0)
    got = _prefill(ex, s, hasher, table, 12, 12)
    err = np.abs(got - s.ref[11]).max() / np.abs(s.ref[11]).max()
    print(f"negative control {change}: max err / max |ref| = {err:.2e}")
    assert err > 1e-2
