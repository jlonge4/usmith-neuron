"""The TP8 step programs (kernels/step.py) in ``nki.multi_rank_simulate`` against transformers.

A random-weight transformers Qwen4-MoE text model at the real per-layer dims (hidden 2048, 4 streams, 256
experts, PLE 2048; vocab 4096 and a small n-gram table to keep the simulator fast) is exported with the
engine's own export code (``export.step_layer4`` / ``step_globals4``), so a sharding or layout bug fails
here. One sequence runs a prefill chunk (C = 128, ``N0`` real rows, fresh state) and then one decode step
from the state and KV the prefill wrote (nonzero DeltaNet, PLE and KV state). The programs return the
LM-head input x; x @ lm_head is compared with transformers' full-sequence logits at both positions
(rel L2 <= 2e-2, every rank), and the next token with the golden argmax.

Set USMITH_Q4_DEVICE=1 to run the same check on the NeuronCores (3 runs, bit-identical; lease the cores
and hold the device lock). Neuron host only (needs nki, nkilib, torch, transformers with Qwen4-MoE); about 8 simulated ranks at real
shapes, so run one case at a time.
"""
import os
import warnings

import numpy as np
import pytest

nki = pytest.importorskip("nki", reason="needs NKI")
pytest.importorskip("nkilib", reason="needs nkilib")
torch = pytest.importorskip("torch")
pytest.importorskip("transformers.models.qwen4_moe", reason="needs transformers with Qwen4-MoE")

import ml_dtypes

from engines.qwen3_6_35b_a3b.export import Checkpoint
from engines.qwen4_35b_a3b.export import _dtype, step_globals4, step_layer4
from engines.qwen4_35b_a3b.model import Qwen4Config
from engines.qwen4_35b_a3b.ngram import NGramHasher, gather_rows
from engines.qwen4_35b_a3b.tests.hf_util import randomize, state_dict_np, tiny_config

warnings.filterwarnings("ignore")
TP, D, V = 8, 2048, 4096
PAGE, PAGES = 32, 8            # KV cache rows = 256; the sequence uses pages 1.. (page 0 scratch)
PRIOR = 128                    # prior_max of both programs
C, N0 = 128, 100               # prefill bucket, real rows
SLOTS, SLOT = 3, 2             # state slots (0 scratch); the sequence holds slot 2
TOL = 2e-2

REAL = {"hidden_size": 2048, "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
        "linear_num_key_heads": 16, "linear_num_value_heads": 32, "linear_key_head_dim": 128,
        "linear_value_head_dim": 128, "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512,
        "num_experts": 256, "num_experts_per_tok": 8, "vocab_size": V, "hc_lowrank": 256, "ple_embed_dim": 2048,
        "ngram_vocab_size_base": 997, "make_ngram_vocab_size_divisible_by": 8, "max_position_embeddings": 4096,
        "eos_token_id": 5, "indexer_n_heads": 4, "indexer_kv_heads": 1, "indexer_head_dim": 128}


def real_model(kinds, ple, seed=0):
    types = ["linear_attention" if k == "g" else "full_attention" for k in kinds]
    cfg = tiny_config(types, **{**REAL, "ple_layer_ids": [i + 1 for i in ple]})
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM
    torch.manual_seed(seed)
    model = randomize(Qwen4MoeForCausalLM(cfg).float().eval(), seed)
    with torch.no_grad():  # a peaked router (as trained): no 8th/9th near-ties for the bf16 device router
        for layer in model.model.layers:
            layer.mlp.gate.weight.mul_(6.0)
    return model


def bf(a):
    return np.asarray(a, np.float32).astype(ml_dtypes.bfloat16)


def cast(name, a):
    base = name.split("_", 1)[1] if name[:1] == "l" and name.split("_", 1)[0][1:].isdigit() else name
    dt = _dtype(base, a, "bf16")
    return {"int32": lambda x: np.asarray(x, np.int32), "fp32": lambda x: np.asarray(x, np.float32),
            "bf16": bf}[dt](a)


def rank_tensors(model, cfg, kinds):
    ck = Checkpoint(state_dict_np(model))
    out = []
    for r in range(TP):
        t = step_globals4(ck, cfg, TP, r, 4096)
        for i in range(len(kinds)):
            t.update({f"l{i}_{k}": v for k, v in step_layer4(ck, cfg, i, TP, r, ck.experts(i, cfg)).items()})
        out.append({k: cast(k, v) for k, v in t.items()})
    return out


def init_states(cfg, kinds, ple):
    """Zero state (a fresh request) in the engine's shapes, per rank."""
    s = {}
    for i, k in enumerate(kinds):
        if k == "g":
            s[f"l{i}_conv_state"] = bf(np.zeros((SLOTS, 1024, 3)))
            s[f"l{i}_rec_state"] = np.zeros((SLOTS, 4, 128, 128), np.float32)
        else:
            s[f"l{i}_k_cache"] = bf(np.zeros((PAGES * PAGE, 1, 256)))
            s[f"l{i}_v_cache"] = bf(np.zeros((PAGES * PAGE, 1, 256)))
        if i in ple:
            s[f"l{i}_ple_state"] = np.zeros((SLOTS, 1024, 9), np.float32)
    return [dict(s) for _ in range(TP)]


def kv_row(p):
    return PAGE + p  # page 1 onward, contiguous


def hf_run(model, ids):
    """(logits [T, V], LM-head input [T, D]) of the full sequence."""
    got = {}

    def hook(m, i, o):  # returns None: the module output is kept
        got["x"] = i[0][0].detach().float().numpy()

    h = model.lm_head.register_forward_hook(hook)
    with torch.no_grad():
        logits = model(torch.as_tensor(ids, dtype=torch.long)[None], use_cache=False).logits[0].float().numpy()
    h.remove()
    return logits, got["x"]


def rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def _params(kernel):
    import inspect
    fn = getattr(kernel, "func", None) or getattr(kernel, "fn", None) or kernel
    return list(inspect.signature(fn).parameters)


def args_for(kernel, named):
    return tuple(named[n] for n in _params(kernel))


DEVICE = os.environ.get("USMITH_Q4_DEVICE") == "1"  # run on the NeuronCores (multi_rank_execute), 3 times
DEVICE_RUNS = 3
RUN_TP = os.environ.get("USMITH_NRT_RUN_TP", "nrt_run_tp")  # rust/usmith-serve example binary


class UniqueNames:
    """The device tracer rejects two buffers with one name; the simulator does not. While active, every named
    ``nl.ndarray`` is counted; the simulator may trace the kernel once per rank, so every name must occur the
    same number of times (a name made twice in one trace occurs more often than the others)."""

    def __enter__(self):
        import collections

        import nki.language as nl
        self.nl, self.orig, self.count = nl, nl.ndarray, collections.Counter()

        def ndarray(*a, **k):
            if k.get("name"):
                self.count[k["name"]] += 1
            return self.orig(*a, **k)

        nl.ndarray = ndarray
        return self

    def __exit__(self, *exc):
        self.nl.ndarray = self.orig
        if exc[0] is None and self.count:
            low = min(self.count.values())
            dup = sorted(n for n, c in self.count.items() if c > low)
            assert not dup, f"buffer names made twice in one trace (the device tracer rejects them): {dup[:10]}"


def run(make, per_rank, states, work, n_out=2):
    """Rank outputs (next tokens, x, then ``states``) of the kernel ``make()`` returns. On the device the NEFF
    runs DEVICE_RUNS times through ``nrt_run_tp`` (the engine's libnrt path) and every run must be bit-identical."""
    kernel = make()
    ins = [(args_for(kernel, n), {}) for n in per_rank]
    if not DEVICE:
        with UniqueNames():
            return nki.multi_rank_simulate(kernel, world_size=TP, per_rank_inputs=ins)
    import subprocess
    art = work / "cmp"
    os.environ["NKI_ARTIFACTS_DIR"] = str(art)
    try:  # compiles the NEFF, then fails without nki.runtime (no nrtpy on the host)
        nki.multi_rank_execute(kernel, world_size=TP, per_rank_inputs=ins)
    except Exception:
        if not (art / "kernel.neff").exists():
            raise
    names = _params(kernel)
    for r in range(TP):
        d = work / "in" / f"rank{r}"
        d.mkdir(parents=True, exist_ok=True)
        for n, a in zip(names, ins[r][0]):
            (d / f"{n}.bin").write_bytes(np.ascontiguousarray(a).tobytes())
    runs = []
    for k in range(DEVICE_RUNS):
        out = work / f"out{k}"
        p = subprocess.run([RUN_TP, str(art / "kernel.neff"), str(work / "in"), str(out), str(TP), "0"],
                           capture_output=True, text=True, check=False)
        assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
        rank = []
        for r in range(TP):
            d, src = out / f"rank{r}", dict(zip(names, ins[r][0]))
            nt = np.fromfile(d / "output_0.bin", np.uint32)
            xs = [(np.fromfile(d / f"output_{j}.bin", np.uint16).astype(np.uint32) << 16).view(np.float32)
                  for j in range(1, n_out)]
            st = [np.fromfile(d / f"{n}.bin", src[n].dtype).reshape(src[n].shape) for n in states]
            rank.append((nt, *xs, *st))
        runs.append(rank)
    for k, other in enumerate(runs[1:], 1):
        for r in range(TP):
            for j, (a, b) in enumerate(zip(runs[0][r], other[r])):
                assert np.array_equal(np.asarray(a), np.asarray(b)), f"run {k} rank {r} output {j} differs"
    print(f"device: {DEVICE_RUNS} runs identical")
    return runs[0]


def state_names(kinds, ple):
    from engines.qwen4_35b_a3b.kernels.step import layer_args
    out = []
    for i, k in enumerate(kinds):
        out += layer_args(i, k, ple)[1]
    return out


def prefill_case(kinds, ple, tmp_path):
    """The prefill chunk on the real-dims model, checked at its last row; returns what the decode step needs."""
    from engines.qwen4_35b_a3b.kernels.step import load, prefill_source
    model = real_model(kinds, ple)
    cfg = Qwen4Config.from_hf(model.config)
    rng = np.random.default_rng(1)
    ids = rng.integers(6, V, N0 + 1).astype(np.int32)
    ref, xref = hf_run(model, ids)
    w = rank_tensors(model, cfg, kinds)
    st = init_states(cfg, kinds, ple)
    if ple:
        hasher = NGramHasher.from_hf(model.config)
        table = model.model.layers[ple[0]].ple.ple_embedding.ngram_embedding.weight.detach().numpy()
        nid, hist = hasher.ids(ids[:N0])
        rows_p = np.zeros((C, 2048), np.float32)
        rows_p[:N0] = gather_rows(table, nid)
        rows_d = gather_rows(table, hasher.ids(ids[N0:], hist)[0])
    else:
        rows_p, rows_d = np.zeros((C, 2048)), np.zeros((1, 2048))
    names = state_names(kinds, ple)
    pre = prefill_inputs(ids, rows_p)
    src = prefill_source(list(kinds), C, PRIOR, ple)
    n_load = iter(range(100))
    outs = run(lambda: load(src, tmp_path / f"pre{next(n_load)}.py"), [{**w[r], **st[r], **pre} for r in range(TP)],
               names, tmp_path / "pre")
    check(outs, ref[N0 - 1], xref[N0 - 1], w, "prefill")
    st = [dict(zip(names, (np.asarray(o) for o in outs[r][2:]))) for r in range(TP)]
    return model, ids, ref, xref, w, st, rows_d, names, n_load


def prefill_inputs(ids, rows_p):
    """prefill: N0 real rows, pad rows to scratch KV rows (page 0) and token 0"""
    tok = np.zeros(C, np.int32)
    tok[:N0] = ids[:N0]
    pos = np.arange(C, dtype=np.int32)
    slots = np.where(pos < N0, kv_row(pos), pos % PAGE).astype(np.int32)
    pre = {"tokens": tok, "positions": pos, "chunk_len": np.full((1, 1), N0, np.int32), "slots": slots,
           "prior_rows": np.zeros(PRIOR, np.int32), "prior_used": np.zeros(1, np.int32),
           "state_slot": np.array([SLOT], np.int32), "ple_rows": bf(rows_p)}
    try:
        from nkilib.experimental.gdn.gdn_cte_utils import build_mask_pack
        pre["mask_pack"] = build_mask_pack().astype(np.float32)
    except ImportError:
        pre["mask_pack"] = np.zeros((1, 1), np.float32)
    return pre


@pytest.mark.parametrize("kinds,ple", [(("g",), (0,)), (("a",), ()), (("a", "g"), (1,))],
                         ids=["g_ple", "a", "ag_ple"])
def test_prefill_then_decode(kinds, ple, tmp_path):
    from engines.qwen4_35b_a3b.kernels.step import decode_source, load
    _, ids, ref, xref, w, st, rows_d, names, n_load = prefill_case(kinds, ple, tmp_path)

    # decode: token N0 at position N0, attending to the N0 cached rows
    dec = {"tokens": ids[N0:N0 + 1], "positions": np.array([N0], np.int32),
           "slots": np.array([kv_row(N0)], np.int32),
           "prior_rows": np.where(np.arange(PRIOR) < N0, kv_row(np.arange(PRIOR)), 0).astype(np.int32)[None],
           "prior_used": np.array([N0], np.int32), "state_slots": np.array([SLOT], np.int32),
           "ple_rows": bf(rows_d)}
    src = decode_source(list(kinds), 1, PRIOR, ple)
    outs = run(lambda: load(src, tmp_path / f"dec{next(n_load)}.py"), [{**w[r], **st[r], **dec} for r in range(TP)],
               names, tmp_path / "dec")
    check(outs, ref[N0], xref[N0], w, "decode")


def check(outs, ref, xref, w, what):
    lm = np.concatenate([np.asarray(w[r]["lm_head"], np.float32) for r in range(TP)], axis=1)  # [D, V]
    for r in range(TP):
        x = np.asarray(outs[r][1], np.float32).reshape(-1)
        ex, el = rel(x, xref), rel(x @ lm, ref)
        print(f"{what} rank {r}: x rel L2 {ex:.2e}, logits rel L2 {el:.2e}")
        assert ex < TOL and el < TOL, f"{what} rank {r}"
    tok = int(np.asarray(outs[0][0]).reshape(-1)[0])
    best = int(ref.argmax())
    g2 = np.argsort(-ref)[:2]
    d = np.asarray(outs[0][1], np.float32).reshape(-1) @ lm
    d2 = np.argsort(-d)[:2]
    print(f"{what}: token {tok} golden {best}; golden top-2 {g2[0]}:{ref[g2[0]]:.4f} {g2[1]}:{ref[g2[1]]:.4f} "
          f"(gap {ref[g2[0]] - ref[g2[1]]:.3e}); device top-2 {d2[0]}:{d[d2[0]]:.4f} {d2[1]}:{d[d2[1]]:.4f}")
    assert tok == best or ref[best] - ref[tok] < TOL * np.abs(ref).max(), what
    for r in range(1, TP):
        assert int(np.asarray(outs[r][0]).reshape(-1)[0]) == tok, f"rank {r} token"


def test_prefill_all_rows(tmp_path):
    """The logits gate's prefill variant: x of every real chunk row against transformers, every rank."""
    from engines.qwen4_35b_a3b.kernels.step import load, prefill_source
    kinds, ple = ("a", "g"), (1,)
    model = real_model(kinds, ple)
    cfg = Qwen4Config.from_hf(model.config)
    ids = np.random.default_rng(1).integers(6, V, N0 + 1).astype(np.int32)
    ref, xref = hf_run(model, ids)
    w = rank_tensors(model, cfg, kinds)
    st = init_states(cfg, kinds, ple)
    hasher = NGramHasher.from_hf(model.config)
    table = model.model.layers[ple[0]].ple.ple_embedding.ngram_embedding.weight.detach().numpy()
    rows_p = np.zeros((C, 2048), np.float32)
    rows_p[:N0] = gather_rows(table, hasher.ids(ids[:N0])[0])
    pre = prefill_inputs(ids, rows_p)
    src = prefill_source(list(kinds), C, PRIOR, ple, all_rows=True)
    outs = run(lambda: load(src, tmp_path / "rows.py"), [{**w[r], **st[r], **pre} for r in range(TP)],
               state_names(kinds, ple), tmp_path / "rows", n_out=3)
    lm = np.concatenate([np.asarray(w[r]["lm_head"], np.float32) for r in range(TP)], axis=1)
    for r in range(TP):
        x = np.asarray(outs[r][2], np.float32).reshape(C, -1)[:N0]
        assert np.array_equal(x[N0 - 1], np.asarray(outs[r][1], np.float32).reshape(-1)), f"rank {r}: last row"
        ex = max(rel(x[i], xref[i]) for i in range(N0))
        el = max(rel(x[i] @ lm, ref[i]) for i in range(N0))
        print(f"all rows rank {r}: max over {N0} rows x rel L2 {ex:.2e}, logits rel L2 {el:.2e}")
        assert ex < TOL and el < TOL, f"rank {r}"


# ------------------------------------------------------------------ image prompts (vision=True programs)
IMG_ID, ENC_ROWS, IMG_OFF = 4000, 512, 37
IMG_GRID = (1, 16, 18)                       # 72 image tokens


def test_image_prefill_then_decode(tmp_path):
    """vision=True prefill (image rows spliced from ``enc_cache``, M-RoPE rows from the host) and one decode
    at position + delta, against transformers fed the same spliced embeddings and 3-axis positions (what
    ``Qwen4MoeModel.forward`` does; ``tests/test_vision_text.py`` checks that equivalence on the CPU)."""
    from engines.qwen4_35b_a3b import mrope
    from engines.qwen4_35b_a3b.kernels.step import decode_source, load, prefill_source
    kinds, ple = ("a", "g"), (1,)
    model = real_model(kinds, ple)
    cfg = Qwen4Config.from_hf(model.config)
    rng = np.random.default_rng(7)
    n_img = IMG_GRID[1] * IMG_GRID[2] // 4
    ids = np.concatenate([rng.integers(6, IMG_ID, 10), [IMG_ID] * n_img,
                          rng.integers(6, IMG_ID, N0 + 1 - 10 - n_img)]).astype(np.int32)
    rows = bf(rng.standard_normal((n_img, D)) * 0.05)
    pos3, delta = mrope.rope_index(ids, [IMG_GRID], IMG_ID, 2)
    pos3 = pos3.copy()
    pos3[:, N0] = N0 + delta  # the decode token: position + delta on every axis
    with torch.no_grad():
        emb = model.model.embed_tokens(torch.as_tensor(ids, dtype=torch.long)[None]).clone()
        emb[0, 10:10 + n_img] = torch.as_tensor(np.asarray(rows, np.float32))
        got = {}
        h = model.lm_head.register_forward_hook(lambda m, i, o: got.__setitem__("x", i[0][0].float().numpy()))
        ref = model(inputs_embeds=emb, position_ids=torch.as_tensor(pos3)[:, None, :],
                    ple_input_ids=torch.as_tensor(ids, dtype=torch.long)[None], use_cache=False).logits[0].numpy()
        h.remove()
    xref = got["x"]
    w = rank_tensors(model, cfg, kinds)
    st = init_states(cfg, kinds, ple)
    hasher = NGramHasher.from_hf(model.config)
    table = model.model.layers[ple[0]].ple.ple_embedding.ngram_embedding.weight.detach().numpy()
    nid, hist = hasher.ids(ids[:N0])
    rows_p = np.zeros((C, 2048), np.float32)
    rows_p[:N0] = gather_rows(table, nid)
    cos_t, sin_t = w[0]["cos_table"], w[0]["sin_table"]
    pos_p = np.zeros((3, C), np.int64)
    pos_p[:, :N0] = pos3[:, :N0]
    pos_p[:, N0:] = np.arange(N0, C)
    slots_img = np.full(C, ENC_ROWS, np.int32)
    slots_img[10:10 + n_img] = IMG_OFF + np.arange(n_img)
    cache = np.zeros((ENC_ROWS, D), np.float32)
    cache[IMG_OFF:IMG_OFF + n_img] = np.asarray(rows, np.float32)
    pre = prefill_inputs(ids, rows_p)
    del pre["positions"]
    pre.update(rope_cos=mrope.rope_rows(cos_t, pos_p), rope_sin=mrope.rope_rows(sin_t, pos_p),
               image_slots=slots_img, enc_cache=bf(cache))
    names = state_names(kinds, ple)
    n_load = iter(range(100))
    src = prefill_source(list(kinds), C, PRIOR, ple, vision=True)
    outs = run(lambda: load(src, tmp_path / f"vpre{next(n_load)}.py"), [{**w[r], **st[r], **pre} for r in range(TP)],
               names, tmp_path / "vpre")
    check(outs, ref[N0 - 1], xref[N0 - 1], w, "image prefill")
    st = [dict(zip(names, (np.asarray(o) for o in outs[r][2:]))) for r in range(TP)]
    p1 = np.full((3, 1), N0 + delta)
    dec = {"tokens": ids[N0:N0 + 1], "slots": np.array([kv_row(N0)], np.int32),
           "prior_rows": np.where(np.arange(PRIOR) < N0, kv_row(np.arange(PRIOR)), 0).astype(np.int32)[None],
           "prior_used": np.array([N0], np.int32), "state_slots": np.array([SLOT], np.int32),
           "ple_rows": bf(gather_rows(table, hasher.ids(ids[N0:], hist)[0])),
           "rope_cos": mrope.rope_rows(cos_t, p1), "rope_sin": mrope.rope_rows(sin_t, p1)}
    src = decode_source(list(kinds), 1, PRIOR, ple, vision=True)
    outs = run(lambda: load(src, tmp_path / f"vdec{next(n_load)}.py"), [{**w[r], **st[r], **dec} for r in range(TP)],
               names, tmp_path / "vdec")
    check(outs, ref[N0], xref[N0], w, "image decode")
