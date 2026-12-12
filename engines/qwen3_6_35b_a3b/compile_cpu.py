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
    return attention_cte, (), dict(
        q=_bf(rng.standard_normal((h, s, d)) * 0.1),
        k=_bf(rng.standard_normal((1, s, d)) * 0.1), v=_bf(rng.standard_normal((1, s, d)) * 0.1),
        scale=d ** -0.5, causal_mask=True, tp_k=True,
        k_prior=_bf(rng.standard_normal((1, prior, d)) * 0.1),
        v_prior=_bf(rng.standard_normal((1, prior, d)) * 0.1),
        prior_used_len=np.array([prior], np.int32))


def _moe():
    from nkilib.core.moe.moe_tkg.moe_tkg import moe_tkg
    from nkilib.core.utils.common_types import ActFnType, ExpertAffinityScaleMode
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
    from engines.qwen3_6_35b_a3b.kernels.mixed_gdn import gdn_mixed_mixer
    from nkilib.experimental.gdn.gdn_cte_utils import build_mask_pack
    rng = np.random.default_rng(0)
    d, hk, hv, dk, dv, bsz, chunk = 2048, 2, 4, 128, 128, 1, 128
    cc = 2 * hk * dk + hv * dv
    f32 = lambda *shape: rng.standard_normal(shape).astype(np.float32) * 0.02
    return gdn_mixed_mixer, (
        _bf(f32(chunk, cc)), _bf(f32(chunk, hv * dv)), f32(chunk, hv), f32(chunk, hv),
        _bf(f32(bsz, cc)), _bf(f32(bsz, hv * dv)), f32(bsz, hv), f32(bsz, hv),
        _bf(rng.standard_normal((cc, 4)) * 0.1), rng.standard_normal(hv).astype(np.float32),
        rng.standard_normal(hv).astype(np.float32), _bf(rng.random(dv) + 0.5),
        _bf(f32(cc, 3)), np.zeros((hv, dk, dv), np.float32),
        _bf(f32(bsz, cc, 3)), np.zeros((bsz, hv, dk, dv), np.float32),
        build_mask_pack().astype(np.float32), chunk, bsz, hk, hv, dk, dv,
    ), {}


CASES = {"qk_norm_rope": _qk_norm_rope, "gdn_tkg": _gdn, "attention_cte": _attention,
         "moe_tkg": _moe, "gdn_mixed": _gdn_mixed}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel", choices=sorted(CASES), required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    artifacts = os.path.join(os.path.dirname(a.out), a.kernel)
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
    except Exception as e:  # a real compile failure must be visible
        result = f"{type(e).__name__}: {str(e)[:400]}"
    rec = {
        "kernel": a.kernel,
        "result": result,
        "wall_s": round(time.time() - t0, 2),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        "neff_bytes": os.path.getsize(os.path.join(artifacts, "kernel.neff"))
        if os.path.exists(os.path.join(artifacts, "kernel.neff")) else None,
        "sbuf": "not reported by nki.execute's minimal pipeline (0)",
    }
    with open(a.out, "w") as f:
        json.dump(rec, f, indent=2)
    print(json.dumps(rec))


if __name__ == "__main__":
    main()
