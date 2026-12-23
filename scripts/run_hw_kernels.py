#!/usr/bin/env python3
"""Run single-chip Trainium2 (trn2.3xlarge) NKI kernel correctness suites by engine.

Each engine runs in its own ``pytest`` subprocess so its ``NEURON_LOGICAL_NC_CONFIG`` pin
(LNC1 for Qwen3.6 / Qwen4, LNC2 for DeepSeek-V4.1-Flash) never leaks across engines.

Examples:
    # Real silicon on trn2.3xlarge (all engines):
    python scripts/run_hw_kernels.py --engines all --device

    # Auto-detect engines changed against origin/main:
    python scripts/run_hw_kernels.py --engines auto --base origin/main --device

    # Print commands without executing (CI dry-run / local inspection):
    python scripts/run_hw_kernels.py --engines all --device --dry-run
"""
from __future__ import annotations

import argparse
import dataclasses
import os
import subprocess
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclasses.dataclass(frozen=True)
class EngineSuite:
    name: str
    path_prefix: str
    lnc: int
    tests: tuple[str, ...]
    # Optional compile-only smoke test command (relative to repo root, run with python)
    compile_smoke_args: tuple[str, ...] = ()


# Single-chip kernel correctness suites suitable for trn2.3xlarge (1 Trainium2 chip:
# 8 physical NeuronCore-v3 = 4 LNC2 cores, 96 GB HBM, 128 GiB host RAM).
# Multi-chip 64-rank tests (test_step_sim.py, test_nki_collectives.py) are intentionally excluded.
SUITES: dict[str, EngineSuite] = {
    "deepseek": EngineSuite(
        name="deepseek",
        path_prefix="engines/deepseek_v4_1_flash/",
        lnc=2,
        tests=(
            "engines/deepseek_v4_1_flash/tests/test_nki_quant.py",
            "engines/deepseek_v4_1_flash/tests/test_nki_norm_router.py",
            "engines/deepseek_v4_1_flash/tests/test_nki_attn_rows.py",
            "engines/deepseek_v4_1_flash/tests/test_nki_linear_hc.py",
            "engines/deepseek_v4_1_flash/tests/test_nki_hc_mix.py",
            "engines/deepseek_v4_1_flash/tests/test_nki_engram.py",
            "engines/deepseek_v4_1_flash/tests/test_nki_compressor.py",
            "engines/deepseek_v4_1_flash/tests/test_nki_indexer.py",
            "engines/deepseek_v4_1_flash/tests/test_nki_sparse_attn.py",
            "engines/deepseek_v4_1_flash/tests/test_nki_experts.py",
            "engines/deepseek_v4_1_flash/tests/test_nki_experts_prefill.py",
            "engines/deepseek_v4_1_flash/tests/test_nki_step_ops.py",
            "engines/deepseek_v4_1_flash/tests/test_inplace_outs.py",
        ),
        compile_smoke_args=(
            "-m",
            "engines.deepseek_v4_1_flash.build_step",
            "--phase",
            "prefill",
            "--bucket",
            "128",
            "--layers",
            "0",
            "--opts",
            "cache_dtype=bf16,hc_dtype=bf16,lin_dtype=bf16,engram_dtype=bf16,expert_scale=1",
        ),
    ),
    "qwen36": EngineSuite(
        name="qwen36",
        path_prefix="engines/qwen3_6_35b_a3b/",
        lnc=1,
        tests=(
            "engines/qwen3_6_35b_a3b/tests/test_decode_attention.py",
            "engines/qwen3_6_35b_a3b/tests/test_moe_decode.py",
            "engines/qwen3_6_35b_a3b/tests/test_moe_prefill.py",
            "engines/qwen3_6_35b_a3b/tests/test_validate_gdn.py",
            "engines/qwen3_6_35b_a3b/tests/test_nki_kernels.py",
            "engines/qwen3_6_35b_a3b/tests/test_mixed_layers.py",
        ),
    ),
    "qwen4": EngineSuite(
        name="qwen4",
        path_prefix="engines/qwen4_35b_a3b/",
        lnc=1,
        tests=(
            "engines/qwen4_35b_a3b/tests/test_hc_kernels.py",
            "engines/qwen4_35b_a3b/tests/test_ple_kernels.py",
            "engines/qwen4_35b_a3b/tests/test_gdn_sigmoid_gate.py",
            "engines/qwen4_35b_a3b/tests/test_splice.py",
            "engines/qwen4_35b_a3b/tests/test_vit_mlp.py",
            "engines/qwen4_35b_a3b/tests/test_vit_block.py",
            "engines/qwen4_35b_a3b/tests/test_vit_step.py",
            "engines/qwen4_35b_a3b/tests/test_vit_encoder_sim.py",
        ),
    ),
}

SHARED_TRIGGER_PATHS = (
    "engines/conftest.py",
    "scripts/run_hw_kernels.py",
    "usmith/graph/lower_nki.py",
)


def detect_engines(changed_files: Iterable[str]) -> list[str]:
    """Select which engine suites need hardware verification given changed repo-relative paths."""
    files = [f.strip().lstrip("./") for f in changed_files if f.strip()]
    if any(f in SHARED_TRIGGER_PATHS for f in files):
        return list(SUITES)
    selected: list[str] = []
    for name, suite in SUITES.items():
        if any(f.startswith(suite.path_prefix) for f in files):
            selected.append(name)
    return selected


def resolve_engines(spec: str, changed_files: Iterable[str] = ()) -> list[str]:
    spec = spec.strip().lower()
    if spec == "all":
        return list(SUITES)
    if spec == "auto":
        return detect_engines(changed_files)
    names = [s.strip() for s in spec.split(",") if s.strip()]
    unknown = [n for n in names if n not in SUITES]
    if unknown:
        raise ValueError(f"unknown engine(s): {unknown}; valid: {sorted(SUITES)}")
    return names


def git_changed_files(base: str, head: str = "HEAD") -> list[str]:
    cp = subprocess.run(
        ["git", "diff", "--name-only", f"{base}...{head}"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return [line.strip() for line in cp.stdout.splitlines() if line.strip()]


def build_pytest_invocation(
    suite: EngineSuite,
    *,
    python_exe: str,
    device: bool,
    artifacts_dir: Path | None,
    junit_dir: Path | None,
    pytest_args: Sequence[str] = (),
) -> tuple[list[str], dict[str, str]]:
    cmd = [python_exe, "-m", "pytest", "-v", "--tb=short"]
    if junit_dir is not None:
        cmd.append(f"--junitxml={junit_dir / f'{suite.name}.xml'}")
    cmd.extend(pytest_args)
    cmd.extend(suite.tests)

    env = {
        "NEURON_LOGICAL_NC_CONFIG": str(suite.lnc),
        "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2",
        "USMITH_NKI_DEVICE": "1" if device else "0",
    }
    if artifacts_dir is not None:
        env["USMITH_NKI_ARTIFACTS_DIR"] = str(artifacts_dir / suite.name)
    return cmd, env


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--engines", default="all", help="all | auto | comma-separated subset of deepseek,qwen36,qwen4")
    ap.add_argument("--base", default="origin/main", help="git base ref when --engines auto")
    ap.add_argument("--head", default="HEAD", help="git head ref when --engines auto")
    ap.add_argument("--device", action="store_true", help="set USMITH_NKI_DEVICE=1 (execute kernels on Trn2 silicon)")
    ap.add_argument("--compile-smoke", action="store_true", help="also compile 1-layer smoke NEFFs where configured")
    ap.add_argument("--artifacts-dir", default=None, help="directory for per-test NEFF artifacts")
    ap.add_argument("--junit-dir", default=None, help="directory for per-engine JUnit XML reports")
    ap.add_argument("--list-only", action="store_true", help="print resolved engines as comma-separated list and exit")
    ap.add_argument("--dry-run", action="store_true", help="print planned commands and env without running them")
    ap.add_argument("--pytest-arg", action="append", default=[], help="extra argument forwarded to pytest (repeatable)")
    args = ap.parse_args(argv)

    changed = git_changed_files(args.base, args.head) if args.engines.strip().lower() == "auto" else []
    selected = resolve_engines(args.engines, changed)

    if args.list_only:
        print(",".join(selected))
        return 0

    if not selected:
        print("No matching engine changes detected; skipping hardware kernel tests.")
        return 0

    art_dir = Path(args.artifacts_dir) if args.artifacts_dir else None
    junit_dir = Path(args.junit_dir) if args.junit_dir else None
    if not args.dry_run:
        if art_dir is not None:
            art_dir.mkdir(parents=True, exist_ok=True)
        if junit_dir is not None:
            junit_dir.mkdir(parents=True, exist_ok=True)

    rc = 0
    for name in selected:
        suite = SUITES[name]
        cmd, extra_env = build_pytest_invocation(
            suite,
            python_exe=sys.executable,
            device=args.device,
            artifacts_dir=art_dir,
            junit_dir=junit_dir,
            pytest_args=args.pytest_arg,
        )
        print(f"=== [{name}] LNC={suite.lnc} device={args.device} ({len(suite.tests)} test files) ===", flush=True)
        print("ENV:", " ".join(f"{k}={v}" for k, v in sorted(extra_env.items())), flush=True)
        print("CMD:", " ".join(cmd), flush=True)
        if not args.dry_run:
            run_env = {**os.environ, **extra_env}
            cp = subprocess.run(cmd, cwd=ROOT, env=run_env, check=False)
            if cp.returncode != 0:
                rc = cp.returncode
        if args.compile_smoke and suite.compile_smoke_args:
            smoke_out = (art_dir / f"{name}_compile_smoke") if art_dir else (ROOT / f".hw_ci_{name}_smoke")
            smoke_cmd = [sys.executable, *suite.compile_smoke_args, "--out", str(smoke_out)]
            print(f"=== [{name}] compile-smoke ===", flush=True)
            print("CMD:", " ".join(smoke_cmd), flush=True)
            if not args.dry_run:
                run_env = {**os.environ, **extra_env}
                cp = subprocess.run(smoke_cmd, cwd=ROOT, env=run_env, check=False)
                if cp.returncode != 0:
                    rc = cp.returncode
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
