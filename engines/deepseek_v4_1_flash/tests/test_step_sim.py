"""The lowered decode step kernel in nki.multi_rank_simulate at 64 ranks (LNC2 TP64) against the lockstep
NumPy executor (step_sim.py) on the same random per-rank weights, caches and inputs.

Every node is checked locally: its reference runs on the kernel's own inputs (the step exposes every
intermediate), so a node's error is its own, not what it inherits. Bounds: bf16 output rounding (4e-3);
the bf16 all-reduce of 64 partials (2e-2: the collective adds in bf16); integer outputs (router experts,
top-k positions, argmax) exact. The written caches are checked against the lockstep executor end to end.
The end-to-end logit error is printed, not bounded: with random weights the fp8 quantizers inside the
layer (kv rows, attention output) amplify bf16 rounding differences into full fp8 steps.
"""
import numpy as np
import pytest

nki = pytest.importorskip("nki", reason="needs NKI (the Neuron SDK, or the NKI CPU simulator)")

from engines.deepseek_v4_1_flash import step_sim

OPTS = "cache_dtype=bf16,hc_dtype=bf16"
TOL = {"all_reduce": 2e-2}
EXACT = {"ds_router", "argmax", "ds_index_select", "all_gather", "ds_embed_hc", "ds_onehot_pre", "ds_slice_ids"}


def _inputs(n, seed, ctx=8192, slots=34):
    rng = np.random.default_rng(seed)
    return {"tokens": rng.integers(0, 129280, n), "positions": rng.integers(130, ctx - 1, n),
            "slots": rng.permutation(slots)[:n], "nvalid": np.array([n]),
            "engram_ids": rng.integers(0, 384006168, (n, 2, 24))}


def check_step(layers, n, out_dir, ranks=(0, 63)):
    outs, envs, progs, data = step_sim.run("decode", n, layers, OPTS, _inputs(n, 5), out_dir, expose=True)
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
            e = max(float(np.linalg.norm(kenv[r]["out:" + t.name] - envs[r][t.name]) / np.linalg.norm(envs[r][t.name]))
                    for r in ranks)
            print(f"state {t.name:22s} {e:.3e}")
            if e > 2e-2:
                bad.append((t.name, "state", e))
    lg = max(float(np.linalg.norm(kenv[r]["out:logits"] - envs[r]["logits"]) / np.linalg.norm(envs[r]["logits"]))
             for r in ranks)
    print(f"end-to-end logits rel L2 {lg:.3e}")
    assert not bad, bad


@pytest.mark.parametrize("layers,n", [([0], 1), ([0], 8), ([1], 1), ([2, 3], 1), ([2, 3], 8), ([20, 24], 1)])
def test_decode_step(layers, n, tmp_path):
    check_step(layers, n, tmp_path)
