"""Shared NKI hardware-execution hook for ``engines/*/tests/``.

Set ``USMITH_NKI_DEVICE=1`` on a Trainium2 host (e.g. ``trn2.3xlarge`` Spot CI) to route every
``nki.simulate(kernel)(*args, **kwargs)`` call in engine kernel tests through ``nki.execute`` on real
silicon while keeping every numerical assertion intact.

Optional: ``USMITH_NKI_ARTIFACTS_DIR=<dir>`` writes each call's ``kernel.neff`` and compiler logs to an
isolated subdirectory ``<dir>/<test_id>_<call_idx>`` for failure debugging.

When ``DSV41_COMPILE_DIR`` is set, this hook yields to DeepSeek's compile-only fixture.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import pytest


def sanitize_nodeid(nodeid: str) -> str:
    tail = nodeid.split("::", 1)[-1] if "::" in nodeid else nodeid
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", tail).strip("_") or "case"


def make_device_simulator(nki_mod: Any, nodeid: str, artifacts_dir: str | None = None):
    """Return a drop-in replacement for ``nki.simulate`` that executes kernels on Trn2 hardware."""
    base_name = sanitize_nodeid(nodeid)
    call_idx = 0

    def device_simulate(kernel: Any):
        def run(*args: Any, **kwargs: Any) -> Any:
            nonlocal call_idx
            idx = call_idx
            call_idx += 1
            prev_art = os.environ.get("NKI_ARTIFACTS_DIR")
            try:
                if artifacts_dir:
                    art = Path(artifacts_dir) / f"{base_name}_{idx}"
                    art.mkdir(parents=True, exist_ok=True)
                    os.environ["NKI_ARTIFACTS_DIR"] = str(art)
                return nki_mod.execute(kernel, *args, **kwargs)
            finally:
                if artifacts_dir:
                    if prev_art is None:
                        os.environ.pop("NKI_ARTIFACTS_DIR", None)
                    else:
                        os.environ["NKI_ARTIFACTS_DIR"] = prev_art

        return run

    return device_simulate


@pytest.fixture(autouse=True)
def _nki_device_execute(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch):
    if os.environ.get("USMITH_NKI_DEVICE") != "1" or os.environ.get("DSV41_COMPILE_DIR"):
        yield
        return
    nki = pytest.importorskip("nki", reason="USMITH_NKI_DEVICE=1 requires the AWS Neuron SDK (nki)")
    artifacts_dir = os.environ.get("USMITH_NKI_ARTIFACTS_DIR") or None
    monkeypatch.setattr(nki, "simulate", make_device_simulator(nki, request.node.nodeid, artifacts_dir))
    yield
