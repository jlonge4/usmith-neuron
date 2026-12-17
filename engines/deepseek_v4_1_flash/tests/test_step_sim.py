"""The lowered decode step kernel in nki.multi_rank_simulate at 64 ranks (LNC2 TP64) against the lockstep
NumPy executor (step_sim.py) on the same random per-rank weights, caches and inputs.

Every node is checked locally: its reference runs on the kernel's own inputs (the step exposes every
intermediate), so a node's error is its own, not what it inherits. Bounds: bf16 output rounding (4e-3);
the bf16 all-reduce of 64 partials (2e-2: the collective adds in bf16); integer outputs (router experts,
top-k positions, argmax) exact. The written caches are checked against the lockstep executor end to end.
The end-to-end logit error is printed, not bounded: with random weights the fp8 quantizers inside the
layer (kv rows, attention output) amplify bf16 rounding differences into full fp8 steps.
"""
import re

import numpy as np
import pytest

nki = pytest.importorskip("nki", reason="needs NKI (the Neuron SDK, or the NKI CPU simulator)")
if not hasattr(nki, "multi_rank_simulate"):
    pytest.skip("this NKI build has no multi_rank_simulate (run on a Neuron host)", allow_module_level=True)

from engines.deepseek_v4_1_flash import step_sim
from engines.deepseek_v4_1_flash.config import DSV41_FLASH as C

OPTS = "cache_dtype=bf16,hc_dtype=bf16"
TOL = {"all_reduce": 2e-2}
EXACT = {"ds_router", "argmax", "ds_index_select", "all_gather", "ds_embed_hc", "ds_onehot_pre", "ds_slice_ids"}


def _inputs(n, seed, ctx=8192, slots=34):
    rng = np.random.default_rng(seed)
    return {"tokens": rng.integers(0, 129280, n), "positions": rng.integers(130, ctx - 1, n),
            "slots": rng.permutation(slots)[:n], "nvalid": np.array([n]),
            "engram_ids": rng.integers(0, 384006168, (n, 2, 24))}


def _chunk_inputs(n, nvalid, p0, slot=3, seed=6):
    rng = np.random.default_rng(seed)
    return {"tokens": rng.integers(0, 129280, n), "positions": p0 + np.arange(n), "slots": np.full(n, slot),
            "nvalid": np.array([nvalid]), "engram_ids": rng.integers(0, 384006168, (n, 2, 24))}


def _state_err(name, got, ref, inputs, phase):
    """Relative L2 of a final state. A decode row of an open compression group (ratio > 1) writes its next
    compressed entry p // r with a partial value that no row reads (it is past (p + 1) // r) and the next
    row of the group overwrites; the reference leaves the entry alone, so those entries are not compared."""
    got, ref = np.asarray(got, np.float32).copy(), np.asarray(ref, np.float32)
    m = re.fullmatch(r"l(\d+)\.(ckv|idxk)", name)
    if m and phase == "decode":
        r = C.ratio(int(m.group(1)))
        if r > 1:
            for k in range(int(inputs["nvalid"][0])):
                p, s = int(inputs["positions"][k]), int(inputs["slots"][k])
                if (p + 1) % r:
                    got[s, p // r] = ref[s, p // r]
    return float(np.linalg.norm(got - ref) / np.linalg.norm(ref))


def check_step(layers, n, out_dir, ranks=(0, 63), opts=OPTS, phase="decode", inputs=None):
    inputs = inputs if inputs is not None else _inputs(n, 5)
    outs, envs, progs, data = step_sim.run(phase, n, layers, opts, inputs, out_dir, expose=True)
    kenv = step_sim.exposed_envs(progs, data, outs)
    bad = []
    for name, kernel, err in step_sim.local_errors(progs, kenv, ranks=ranks):
        tol = 0.0 if kernel in EXACT else TOL.get(kernel, 4e-3)
        if kernel == "ds_router":  # indices exact, weights to fp32 rounding
            tol = 1e-5
        print(f"{name:28s} {kernel:18s} {err:.3e}")
        if err > tol:
            bad.append((name, kernel, err))
    for t in progs[0].tensors.values():
        if t.kind == "state" and "out:" + t.name in kenv[0]:
            e = max(_state_err(t.name, kenv[r]["out:" + t.name], envs[r][t.name], inputs, phase) for r in ranks)
            print(f"state {t.name:22s} {e:.3e}")
            if e > 2e-2:
                bad.append((t.name, "state", e))
    rl = lambda ev: max(float(np.linalg.norm(kenv[r]["out:logits"] - ev[r]["logits"]) / np.linalg.norm(ev[r]["logits"]))
                        for r in ranks)
    lg = rl(envs)
    # teacher forcing at the quantizers and the discrete picks: the remaining error is the bf16 chain
    tf = step_sim.lockstep(progs, data, forced=(step_sim.QUANTIZERS, kenv))
    lf = rl(tf)
    for j, n0 in enumerate(progs[0].nodes):  # fp8 quantizers vs their reference on the kernel's own inputs
        if n0.kernel in ("ds_kv_new", "ds_o_post"):
            for w, y in zip(n0.writes, step_sim.local_ref(progs, kenv, j, 0)):
                fr, one = step_sim.fp8_step_flips(kenv[0]["out:" + w], y)
                print(f"fp8 {w:22s} differs {fr:.2%} of elements, {one:.1%} of those by one fp8 step")
    print(f"end-to-end logits rel L2 {lg:.3e}; teacher-forced at {', '.join(step_sim.QUANTIZERS)}: {lf:.3e}")
    # forced, what is left is bf16 rounding plus the bf16 all-reduces (2 per layer, ~9e-3 each)
    assert lf < (1.5e-2 if "ar_wire=fp32" in opts else 2.5e-2) * len(layers), lf
    assert not bad, bad


@pytest.mark.parametrize("layers,n", [([0], 1), ([0], 8), ([1], 1), ([2, 3], 1), ([2, 3], 8), ([20, 24], 1)])
def test_decode_step(layers, n, tmp_path):
    check_step(layers, n, tmp_path)


@pytest.mark.parametrize("layers,n", [([0], 8), ([2, 3], 8)])
def test_decode_step_fp32_all_reduce(layers, n, tmp_path):
    """ar_wire=fp32: the attention / MoE all-reduces add their 64 partials in fp32 (T007)."""
    TOL["all_reduce"] = 4e-3
    try:
        check_step(layers, n, tmp_path, opts=OPTS + ",ar_wire=fp32")
    finally:
        TOL["all_reduce"] = 2e-2


@pytest.mark.parametrize("layers,n,nvalid,p0", [([0], 256, 250, 1000), ([2, 3], 256, 256, 3001), ([20, 24], 256, 200, 0)])
def test_prefill_step(layers, n, nvalid, p0, tmp_path):
    """A back-padded prefill chunk (the chunk kernels run on any multiple of 128 rows; the NEFFs are built
    at 1024 / 2048)."""
    check_step(layers, n, tmp_path, phase="prefill", inputs=_chunk_inputs(n, nvalid, p0))
