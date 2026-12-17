import json
import os
import re
import time

import pytest

os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

# DSV41_COMPILE_DIR=<dir>: every nki.simulate call in the kernel tests compiles the same kernel at the same
# per-rank shapes with neuronx-cc instead (nki.execute; the ImportError from the absent libnrt ends a CPU
# compile), writes <dir>/<test id>/kernel.neff and <dir>/<test id>.json, and skips the test's comparison (only the first simulate call of a test).
# `pytest -n 64 engines/deepseek_v4_1_flash/tests/test_nki_*.py` then compiles every simulated case.
COMPILE_DIR = os.environ.get("DSV41_COMPILE_DIR")


@pytest.fixture(autouse=True)
def _compile_instead_of_simulate(request, monkeypatch):
    if not COMPILE_DIR:
        yield
        return
    nki = pytest.importorskip("nki")
    tid = re.sub(r"[^A-Za-z0-9_.-]+", "_", request.node.nodeid.split("::", 1)[-1])

    def compile_kernel(kernel):
        def run(*args, **kwargs):
            name = tid
            art = os.path.join(COMPILE_DIR, name)  # ty: ignore[no-matching-overload]
            os.makedirs(art, exist_ok=True)
            os.environ["NKI_ARTIFACTS_DIR"] = art
            t0, result = time.time(), "executed"
            try:
                nki.execute(kernel, *args, **kwargs)
            except ImportError as e:
                result = f"ImportError: {str(e)[:120]}"
            except Exception as e:  # noqa: BLE001  a real compile failure must be visible
                result = f"{type(e).__name__}: {str(e)[:400]}"
            neff = os.path.join(art, "kernel.neff")
            rec = {"case": name, "kernel": getattr(kernel, "__name__", str(kernel)), "result": result,
                   "wall_s": round(time.time() - t0, 2),
                   "neff_bytes": os.path.getsize(neff) if os.path.exists(neff) else None}
            with open(os.path.join(COMPILE_DIR, name + ".json"), "w") as f:  # ty: ignore[no-matching-overload]
                json.dump(rec, f, indent=2)
            if rec["neff_bytes"]:
                pytest.skip(f"compiled ({rec['neff_bytes']} B NEFF)")
            pytest.fail(f"compile failed: {result}")
        return run

    monkeypatch.setattr(nki, "simulate", compile_kernel)
    yield
