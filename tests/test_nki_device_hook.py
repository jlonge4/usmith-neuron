"""CPU unit tests for the Trn2 hardware-execution pytest hook and scripts/run_hw_kernels.py."""
from __future__ import annotations

import importlib.util
import os
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from engines.conftest import make_device_simulator, sanitize_nodeid


def _load_runner() -> Any:
    path = Path(__file__).resolve().parents[1] / "scripts" / "run_hw_kernels.py"
    spec = importlib.util.spec_from_file_location("run_hw_kernels", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


R = _load_runner()


def test_make_device_simulator_routes_to_execute_and_isolates_artifacts(tmp_path, monkeypatch):
    calls: list[tuple[str, tuple, dict, str | None]] = []

    def fake_execute(kernel, *args, **kwargs):
        calls.append((kernel.__name__, args, kwargs, os.environ.get("NKI_ARTIFACTS_DIR")))
        return ("ok", args, kwargs)

    fake_nki = types.SimpleNamespace(execute=fake_execute)
    monkeypatch.setenv("NKI_ARTIFACTS_DIR", "/keep/original")

    def sample_kernel():
        return None

    sim = make_device_simulator(fake_nki, "engines/deepseek/tests/test_x.py::test_fn[128-bf16]", str(tmp_path))
    r0 = sim(sample_kernel)(1, 2, flag=True)
    r1 = sim(sample_kernel)(3, flag=False)

    assert r0 == ("ok", (1, 2), {"flag": True})
    assert r1 == ("ok", (3,), {"flag": False})
    assert len(calls) == 2
    assert calls[0][3] == str(tmp_path / "test_fn_128-bf16_0")
    assert calls[1][3] == str(tmp_path / "test_fn_128-bf16_1")
    assert Path(calls[0][3]).is_dir() and Path(calls[1][3]).is_dir()  # ty: ignore[invalid-argument-type]
    # Original NKI_ARTIFACTS_DIR restored after every call
    assert os.environ["NKI_ARTIFACTS_DIR"] == "/keep/original"


def test_make_device_simulator_restores_env_on_exception(tmp_path, monkeypatch):
    monkeypatch.delenv("NKI_ARTIFACTS_DIR", raising=False)

    def boom(_kernel, *_args, **_kwargs):
        raise RuntimeError("device fault")

    fake_nki = types.SimpleNamespace(execute=boom)
    sim = make_device_simulator(fake_nki, "test_a.py::test_fail", str(tmp_path))
    with pytest.raises(RuntimeError, match="device fault"):
        sim(lambda: None)()
    assert "NKI_ARTIFACTS_DIR" not in os.environ


def test_sanitize_nodeid():
    assert sanitize_nodeid("a/b/test_x.py::test_k[128, bf16/fp8]") == "test_k_128_bf16_fp8"


def test_all_registered_hw_kernel_test_files_exist():
    root = Path(__file__).resolve().parents[1]
    for name, suite in R.SUITES.items():
        assert suite.lnc in (1, 2), name
        assert suite.tests, name
        for rel in suite.tests:
            assert (root / rel).is_file(), f"missing test file in {name}: {rel}"


def test_detect_and_resolve_engines():
    assert R.detect_engines(["engines/deepseek_v4_1_flash/kernels/hc_mix.py"]) == ["deepseek"]
    assert R.detect_engines([
        "engines/qwen3_6_35b_a3b/kernels/moe_prefill.py",
        "engines/qwen4_35b_a3b/kernels/hc.py",
    ]) == ["qwen36", "qwen4"]
    assert R.detect_engines(["engines/conftest.py"]) == ["deepseek", "qwen36", "qwen4"]
    assert R.detect_engines(["README.md", "usmith/cli.py"]) == []
    assert R.resolve_engines("all") == ["deepseek", "qwen36", "qwen4"]
    assert R.resolve_engines("deepseek,qwen4") == ["deepseek", "qwen4"]
    with pytest.raises(ValueError, match="unknown engine"):
        R.resolve_engines("bogus")


def test_build_pytest_invocation_pins_lnc_per_engine(tmp_path):
    cmd_ds, env_ds = R.build_pytest_invocation(
        R.SUITES["deepseek"],
        python_exe="/opt/venv/bin/python",
        device=True,
        artifacts_dir=tmp_path / "art",
        junit_dir=tmp_path / "junit",
    )
    assert env_ds["NEURON_LOGICAL_NC_CONFIG"] == "2"
    assert env_ds["USMITH_NKI_DEVICE"] == "1"
    assert env_ds["NEURON_PLATFORM_TARGET_OVERRIDE"] == "trn2"
    assert f"--junitxml={tmp_path / 'junit' / 'deepseek.xml'}" in cmd_ds

    _, env_q4 = R.build_pytest_invocation(
        R.SUITES["qwen4"],
        python_exe="/opt/venv/bin/python",
        device=False,
        artifacts_dir=None,
        junit_dir=None,
    )
    assert env_q4["NEURON_LOGICAL_NC_CONFIG"] == "1"
    assert env_q4["USMITH_NKI_DEVICE"] == "0"


def test_run_hw_kernels_cli_dry_run(capsys):
    rc = R.main(["--engines", "deepseek,qwen36", "--device", "--compile-smoke", "--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "NEURON_LOGICAL_NC_CONFIG=2" in out
    assert "NEURON_LOGICAL_NC_CONFIG=1" in out
    assert "USMITH_NKI_DEVICE=1" in out
    assert "compile-smoke" in out
