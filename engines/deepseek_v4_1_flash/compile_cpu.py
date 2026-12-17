"""Compile the DeepSeek-V4.1 kernels with neuronx-cc on CPU (no Neuron device).

Usage:
    python -m engines.deepseek_v4_1_flash.compile_cpu --kernel rmsnorm_n32 --out build/compile/rmsnorm_n32.json

``nki.execute`` compiles the kernel to a NEFF and then raises ImportError because libnrt is absent;
that is the expected end of a CPU compile. Shapes are the LNC2 TP64 per-rank shapes (T001).
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import resource
import time

import numpy as np

D, E, K = 5120, 384, 6


def _bf(a):
    import ml_dtypes
    return np.asarray(a, dtype=np.float32).astype(ml_dtypes.bfloat16)


def _rmsnorm(n):
    from engines.deepseek_v4_1_flash.kernels.norm_router import ds_rmsnorm
    rng = np.random.default_rng(0)
    return ds_rmsnorm, (_bf(rng.standard_normal((n, D))), np.ones(D, np.float32)), {"eps": 1e-20}


def _router(n):
    from engines.deepseek_v4_1_flash.kernels.norm_router import ds_router
    rng = np.random.default_rng(0)
    return ds_router, (_bf(rng.standard_normal((n, D))), _bf(rng.standard_normal((D, E)) * 0.02),
                       np.zeros(E, np.float32)), {"top_k": K, "route_scale": 1.5}


def _experts(n):
    import ml_dtypes

    from engines.deepseek_v4_1_flash.kernels.experts import ds_experts_decode
    rng = np.random.default_rng(0)
    I = 2304 // 64
    idx = np.stack([rng.choice(E, K, replace=False) for _ in range(n)]).astype(np.int32)
    f8 = ml_dtypes.float8_e4m3
    return ds_experts_decode, (_bf(rng.standard_normal((n, D)) * 0.02), idx, np.full((n, K), 0.25, np.float32),
                               np.zeros((E, D, 2 * I), f8), np.zeros((E, I, D), f8)), {"limit": 10.0}


def _hc_mix(n):
    from engines.deepseek_v4_1_flash.kernels.hc_mix import ds_hc_mix
    rng = np.random.default_rng(0)
    return ds_hc_mix, (_bf(rng.standard_normal((n, 4, D))), _bf(np.zeros((4 * D, 24))), np.ones(3, np.float32),
                       np.zeros(24, np.float32)), {"iters": 20, "hc_eps": 1e-6, "norm_eps": 1e-20}


CASES = {}
for _n in (1, 8, 32):
    CASES[f"experts_b{_n}"] = functools.partial(_experts, _n)
for _n in (1, 8, 32, 128, 1024, 2048):
    CASES[f"hc_mix_n{_n}"] = functools.partial(_hc_mix, _n)
for _n in (1, 8, 32, 128, 1024, 2048):
    CASES[f"rmsnorm_n{_n}"] = functools.partial(_rmsnorm, _n)
for _n in (1, 8, 32, 128):
    CASES[f"router_n{_n}"] = functools.partial(_router, _n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel", choices=sorted(CASES), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--artifacts", default=None)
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
    neff = os.path.join(artifacts, "kernel.neff")
    rec = {"kernel": a.kernel, "result": result, "wall_s": round(time.time() - t0, 2),
           "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
           "peak_rss_children_mb": round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024, 1),
           "neff_bytes": os.path.getsize(neff) if os.path.exists(neff) else None}
    with open(a.out, "w") as f:
        json.dump(rec, f, indent=2)
    print(json.dumps(rec))


if __name__ == "__main__":
    main()
