"""Compile the Qwen3.6 kernels with neuronx-cc on CPU (no Neuron device).

Usage:
    python -m engines.qwen3_6_35b_a3b.compile_cpu --kernel gdn --out build/compile/gdn.json

``nki.execute`` compiles the kernel to a NEFF and then raises ImportError
because libnrt is absent; that is the expected end of a CPU compile. The script
records wall time, peak RSS and the NEFF size. The allocation report from this
minimal pipeline is empty (0), so SBUF use is not available from it; a device
host's full `neuronx-cc` run is needed for that number.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import time

import numpy as np


def _bf(a):
    import ml_dtypes
    return np.asarray(a, dtype=np.float32).astype(ml_dtypes.bfloat16)


def _qk_norm_rope():
    from engines.qwen3_6_35b_a3b.kernels.qk_norm_rope import qk_norm_rope_gated
    rng = np.random.default_rng(0)
    t, d, hq, hkv, rot = 128, 256, 2, 1, 64
    qgate = _bf(rng.standard_normal((t, hq * 2 * d)) * 0.2)
    k = _bf(rng.standard_normal((t, hkv * d)) * 0.2)
    qw, kw = _bf(rng.random(d) + 0.5), _bf(rng.random(d) + 0.5)
    inv = 1.0 / (1e7 ** (np.arange(0, rot, 2) / rot))
    c = np.cos(np.arange(t)[:, None] * inv[None, :]).astype(np.float32)
    s = np.sin(np.arange(t)[:, None] * inv[None, :]).astype(np.float32)
    return qk_norm_rope_gated, (qgate, k, qw, kw, c, s, 1e-6), {}


def _gdn():
    from nkilib.experimental.gdn import gdn_tkg
    rng = np.random.default_rng(0)
    b, hv, dk, dv = 8, 4, 128, 128
    return gdn_tkg, (
        _bf(rng.standard_normal((b * hv, dk)) * 0.1), _bf(rng.standard_normal((b * hv, dk)) * 0.1),
        _bf(rng.standard_normal((b * hv, dv)) * 0.1), rng.standard_normal(b * hv).astype(np.float32),
        rng.standard_normal(b * hv).astype(np.float32),
        np.log(rng.uniform(0.01, 16, hv)).astype(np.float32),
        rng.standard_normal(hv).astype(np.float32), _bf(rng.standard_normal((b * hv, dv)) * 0.1),
        _bf(rng.random(dv) + 0.5), (rng.standard_normal((b * hv, dk, dv)) * 0.01).astype(np.float32),
    ), {}


def _attention():
    from nkilib.core.attention.attention_cte import attention_cte
    rng = np.random.default_rng(0)
    h, s, d, prior = 2, 128, 256, 128
    return attention_cte, (), {
        "q": _bf(rng.standard_normal((h, s, d)) * 0.1),
        "k": _bf(rng.standard_normal((1, s, d)) * 0.1), "v": _bf(rng.standard_normal((1, s, d)) * 0.1),
        "scale": d ** -0.5, "causal_mask": True, "tp_k": True,
        "k_prior": _bf(rng.standard_normal((1, prior, d)) * 0.1),
        "v_prior": _bf(rng.standard_normal((1, prior, d)) * 0.1),
        "prior_used_len": np.array([prior], np.int32)}


def _moe():
    from nkilib.core.moe.moe_tkg.moe_tkg import moe_tkg
    rng = np.random.default_rng(0)
    t, h, i, e, k = 8, 2048, 64, 256, 8
    idx = np.stack([rng.choice(e, size=k, replace=False) for _ in range(t)]).astype(np.int32)
    aff = np.zeros((t, e), np.float32)
    for row in range(t):
        aff[row, idx[row]] = 1.0 / k
    return moe_tkg, (
        _bf(rng.standard_normal((t, h)) * 0.02), _bf(rng.standard_normal((e, h, 2, i)) * 0.02),
        _bf(rng.standard_normal((e, i, h)) * 0.02), aff, idx, False,
    ), {}


def _gdn_mixed():
    from nkilib.experimental.gdn.gdn_cte_utils import build_mask_pack

    from engines.qwen3_6_35b_a3b.kernels.mixed_gdn import gdn_mixed_mixer
    rng = np.random.default_rng(0)
    _d, hk, hv, dk, dv, bsz, chunk = 2048, 2, 4, 128, 128, 1, 128
    cc = 2 * hk * dk + hv * dv
    f32 = lambda *shape: rng.standard_normal(shape).astype(np.float32) * 0.02
    return gdn_mixed_mixer, (
        _bf(f32(chunk, cc)), _bf(f32(chunk, hv * dv)), f32(chunk, hv), f32(chunk, hv),
        _bf(f32(bsz, cc)), _bf(f32(bsz, hv * dv)), f32(bsz, hv), f32(bsz, hv),
        _bf(rng.standard_normal((cc, 4)) * 0.1), rng.standard_normal(hv).astype(np.float32),
        rng.standard_normal(hv).astype(np.float32), _bf(rng.random(dv) + 0.5),
        _bf(f32(cc, 3)), np.zeros((hv, dk, dv), np.float32),
        _bf(f32(bsz, cc, 3)), np.zeros((bsz, hv, dk, dv), np.float32),
        build_mask_pack().astype(np.float32), np.array([[chunk]], np.int32), chunk, bsz, hk, hv, dk, dv,
    ), {}


def _attention_mixed():
    from engines.qwen3_6_35b_a3b.kernels.mixed_attention import attention_mixed_mixer
    rng = np.random.default_rng(0)
    hq, d, rot, chunk, bsz, prior, slots = 2, 256, 64, 128, 8, 128, 512
    inv = 1.0 / (1e7 ** (np.arange(0, rot, 2) / rot))
    table = lambda pos: (np.cos(pos[:, None] * inv[None, :]).astype(np.float32),
                         np.sin(pos[:, None] * inv[None, :]).astype(np.float32))
    pos_c, pos_d = np.arange(prior, prior + chunk), np.full(bsz, prior)  # cos/sin tables
    cos_c, sin_c = table(pos_c)
    cos_d, sin_d = table(pos_d)
    f32 = lambda *shape: (rng.standard_normal(shape) * 0.2).astype(np.float32)
    return attention_mixed_mixer, (
        _bf(f32(chunk, hq * 2 * d)), _bf(f32(chunk, d)), _bf(f32(chunk, d)),
        np.arange(prior, prior + chunk, dtype=np.int32),
        np.arange(prior, dtype=np.int32), np.array([prior], np.int32),
        _bf(f32(bsz, hq * 2 * d)), _bf(f32(bsz, d)), _bf(f32(bsz, d)),
        np.full(bsz, prior, np.int32),
        np.tile(np.arange(prior, dtype=np.int32), (bsz, 1)), np.full(bsz, prior, np.int32),
        _bf(rng.random(d) + 0.5), _bf(rng.random(d) + 0.5),
        cos_c, sin_c, cos_d, sin_d,
        _bf(np.zeros((slots, d))), _bf(np.zeros((slots, d))),
        _bf(np.zeros((slots, d))), _bf(np.zeros((slots, d))),
        chunk, bsz, hq, d, prior, prior,
    ), {}


def _moe_mixed():
    from engines.qwen3_6_35b_a3b.kernels.mixed_moe import moe_mixed_mixer
    rng = np.random.default_rng(0)
    # moe_tkg caps batch*seqlen at 128 for the selective-expert path
    hid, e, k, il, chunk, bsz = 2048, 256, 8, 64, 120, 8
    f32 = lambda *shape: (rng.standard_normal(shape) * 0.02).astype(np.float32)
    return moe_mixed_mixer, (
        _bf(rng.standard_normal((chunk, hid))), _bf(rng.standard_normal((bsz, hid))),
        _bf(f32(hid, e)), np.zeros((1, e), np.float32),
        _bf(f32(e, hid, 2, il)), _bf(f32(e, il, hid)),
        chunk, bsz, hid, e, k,
    ), {}


def _moe_prefill(T=1024):
    from engines.qwen3_6_35b_a3b.kernels.moe_prefill import moe_prefill_kernel
    rng = np.random.default_rng(0)
    hid, e, k, il = 2048, 256, 8, 64
    f32 = lambda *shape: (rng.standard_normal(shape) * 0.02).astype(np.float32)
    return moe_prefill_kernel, (
        _bf(rng.standard_normal((T, hid))), _bf(f32(hid, e)), np.zeros((1, e), np.float32),
        _bf(f32(e, hid, 2, il)), _bf(f32(e, il, hid)), _bf(f32(hid, 2 * il)), _bf(f32(il, hid)),
        f32(1, hid),
    ), {"top_k": k}


def _layer_zeros(kinds):
    """Zero weights and state tensors for the layers in ``kinds`` at real TP8 per-rank shapes, in the
    step/prefill entry order (``step.layer_args``)."""
    import ml_dtypes
    bf = ml_dtypes.bfloat16
    D, CONV, HV, DK, DV, HQ, HD, E, IE, S, SLOTS = 2048, 1024, 4, 128, 128, 2, 256, 256, 64, 9, 4096
    z = lambda shape, dt=bf: np.zeros(shape, dt)
    weights, states = [], []
    for kind in kinds:
        if kind == "g":
            weights += [z((1, D), np.float32), z((D, 1544)), z((CONV, 4)), z((HV,), np.float32), z((HV,), np.float32),
                        z((DV,)), z((HV * DV, D))]
            states += [z((S, CONV, 3)), z((S, HV, DK, DV), np.float32)]
        else:
            weights += [z((1, D), np.float32), z((D, HQ * 2 * HD + 2 * HD)), z((HD,)), z((HD,)), z((HQ * HD, D))]
            states += [z((SLOTS, HD)), z((SLOTS, HD))]
        weights += [z((1, D), np.float32), z((D, E)), z((1, E), np.float32), z((E, D, 2, IE)), z((E, IE, D)),
                    z((D, 2 * IE)), z((IE, D)), z((1, D), np.float32)]
    return weights, states


def _prefill(kinds, T=1024, prior=128):
    """Prefill step program at real TP8 per-rank shapes, except a 4096-row vocab (the head code is the
    same; a 248320-row embedding does not fit this box). Weight values are zeros: compile only."""
    import ml_dtypes
    from nkilib.experimental.gdn.gdn_cte_utils import build_mask_pack

    from engines.qwen3_6_35b_a3b.kernels.prefill import load_prefill
    bf = ml_dtypes.bfloat16
    D, V = 2048, 4096
    z = lambda shape, dt=bf: np.zeros(shape, dt)
    args = [np.arange(T, dtype=np.int32), np.arange(prior, prior + T, dtype=np.int32), np.array([[T]], np.int32),
            z((V, D)), z((4096, 32), np.float32), z((4096, 32), np.float32), np.arange(prior, prior + T, dtype=np.int32),
            np.arange(prior, dtype=np.int32), np.array([prior], np.int32), np.array([1], np.int32),
            build_mask_pack().astype(np.float32), z((1, D), np.float32), z((D, V // 8)), z((1, 1), np.float32)]
    weights, states = _layer_zeros(kinds)
    out = os.path.join("build", "compile", "src")
    os.makedirs(out, exist_ok=True)
    return load_prefill(list(kinds), T, prior, out), tuple(args + weights + states), {}


def _mixed(kinds, T=1024, B=8, prior=128):
    """Mixed step (chunk T + B decode rows) at real TP8 per-rank shapes (4096-row vocab)."""
    import ml_dtypes
    from nkilib.experimental.gdn.gdn_cte_utils import build_mask_pack

    from engines.qwen3_6_35b_a3b.kernels.mixed_step import load_mixed
    bf = ml_dtypes.bfloat16
    D, V = 2048, 4096
    i32 = lambda a: np.asarray(a, np.int32)
    args = [i32(np.arange(T)), i32(np.arange(prior, prior + T)), i32([[T]]), i32(np.arange(prior, prior + T)),
            i32(np.arange(prior)), i32([prior]), i32([1]), build_mask_pack().astype(np.float32),
            i32(np.zeros(B)), i32(np.full(B, prior)), i32(np.arange(2048, 2048 + B)),
            i32(np.tile(np.arange(prior), (B, 1))), i32(np.full(B, prior)), i32(np.arange(2, B + 2)),
            np.zeros((V, D), bf), np.zeros((4096, 32), np.float32), np.zeros((4096, 32), np.float32)]
    from engines.qwen3_6_35b_a3b.kernels.mixed_step import MIXED_IN, mixed_in
    if len(mixed_in(kinds)) > len(MIXED_IN):  # ragged: the chunk's page table, the decode rows' (max_pages_per_seq)
        args += [i32(np.arange(128).reshape(1, 128)), i32(np.tile(np.arange(128), (B, 1)))]
    args += [np.zeros((1, D), np.float32), np.zeros((D, V // 8), bf), np.zeros((1, 1), np.float32)]
    weights, states = _layer_zeros(kinds)
    out = os.path.join("build", "compile", "src")
    os.makedirs(out, exist_ok=True)
    return load_mixed(list(kinds), T, B, prior, prior, out), tuple(args + weights + states), {}


def _step(kinds, moe="gather", B=1, prior=128):
    """Decode step at real TP8 per-rank shapes (4096-row vocab as in ``_prefill``), MoE path ``moe``."""
    import ml_dtypes

    from engines.qwen3_6_35b_a3b.kernels import step
    step.MOE_IMPL = moe  # read by moe_block at trace time
    bf = ml_dtypes.bfloat16
    D, V = 2048, 4096
    args = [np.zeros(B, np.int32), np.full(B, prior, np.int32), np.zeros((V, D), bf),
            np.zeros((4096, 32), np.float32), np.zeros((4096, 32), np.float32), np.arange(prior, prior + B, dtype=np.int32),
            np.tile(np.arange(prior, dtype=np.int32), (B, 1)), np.full(B, prior, np.int32), np.arange(1, B + 1, dtype=np.int32),
            np.zeros((1, D), np.float32), np.zeros((D, V // 8), bf), np.zeros((1, 1), np.float32)]
    weights, states = _layer_zeros(kinds)
    out = os.path.join("build", "compile", "src")
    os.makedirs(out, exist_ok=True)
    return step.load_step(list(kinds), B, prior, out), tuple(args + weights + states), {}


CASES = {"qk_norm_rope": _qk_norm_rope, "gdn_tkg": _gdn, "attention_cte": _attention,
         "moe_tkg": _moe, "gdn_mixed": _gdn_mixed, "attention_mixed": _attention_mixed,
         "moe_mixed": _moe_mixed, "moe_prefill": _moe_prefill,
         "moe_prefill_t256": lambda: _moe_prefill(256),
         "prefill_g": lambda: _prefill("g"), "prefill_a": lambda: _prefill("a"),
         "prefill_ga": lambda: _prefill("ga"),
         "step_g_gather": lambda: _step("g"), "step_ga_gather": lambda: _step("ga"),
         "step_g_gather_b8": lambda: _step("g", B=8),
         "mixed_g": lambda: _mixed("g"), "mixed_a": lambda: _mixed("a"), "mixed_ga": lambda: _mixed("ga"),
         "mixed_g_t256": lambda: _mixed("g", T=256)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel", choices=sorted(CASES), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--artifacts", default=None,
                    help="where neuronx-cc writes its IR/NEFF (default: build/compile/<kernel>)")
    a = ap.parse_args()
    artifacts = a.artifacts or os.path.join("build", "compile", a.kernel)
    os.makedirs(artifacts, exist_ok=True)
    os.environ["NKI_ARTIFACTS_DIR"] = artifacts
    kernel, args, kwargs = CASES[a.kernel]()
    t0 = time.time()
    result = "executed"
    try:
        import nki
        nki.execute(kernel, *args, **kwargs)
    except ImportError as e:  # expected: libnrt is absent on the CPU box
        result = f"ImportError: {str(e)[:120]}"
    except Exception as e:  # noqa: BLE001  a real compile failure must be visible
        result = f"{type(e).__name__}: {str(e)[:400]}"
    rec = {
        "kernel": a.kernel,
        "result": result,
        "wall_s": round(time.time() - t0, 2),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        "peak_rss_children_mb": round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024, 1),
        "neff_bytes": os.path.getsize(os.path.join(artifacts, "kernel.neff"))
        if os.path.exists(os.path.join(artifacts, "kernel.neff")) else None,
        "sbuf": "not reported by nki.execute's minimal pipeline (0)",
    }
    with open(a.out, "w") as f:
        json.dump(rec, f, indent=2)
    print(json.dumps(rec))


if __name__ == "__main__":
    main()
