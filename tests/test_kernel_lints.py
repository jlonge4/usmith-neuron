"""Tests for static LNC1 HBM-pair lint and static DMA-count/row-size lint."""
from __future__ import annotations

from pathlib import Path

from usmith.graph import dma_lint, hbm_lint

ROOT = Path(__file__).resolve().parents[1]


def test_hbm_lint_catches_unwrapped_shared_hbm():
    bad = """
import nki.language as nl
def k():
    x = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.shared_hbm)
"""
    assert len(hbm_lint.violations(bad)) == 1


def test_hbm_lint_allows_private_context_annotation_and_private_hbm():
    good = """
import nki.language as nl
def k():
    a = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.hbm)
    b = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.shared_hbm)  # hbm-lint: allowed
    with private_shared_hbm():
        c = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.shared_hbm)
"""
    assert hbm_lint.violations(good) == []


def test_lower_nki_entry_arguments_annotated():
    src = (ROOT / "usmith" / "graph" / "lower_nki.py").read_text()
    assert "hbm-lint: allowed (NEFF entry argument)" in src


def test_dma_lint_flags_high_dma_count_and_short_rows():
    bad = """
import nki.isa as nisa
import nki.language as nl

EXPERTS = 256

def slow_moe(w, out):
    tile = nl.ndarray((128, 64), dtype=nl.bfloat16)
    for e in nl.affine_range(EXPERTS):
        nisa.dma_copy(dst=tile, src=w[e])
"""
    rep = dma_lint.analyze(bad, "slow.py")
    assert rep.counts_by_func["slow_moe"] == 256
    assert any("128 B" in v for v in rep.violations)
    assert any("256 static DMAs" in v for v in rep.violations)


def test_dma_lint_allows_coalesced_large_row_kernel_and_opt_out():
    good = """
import nki.isa as nisa
import nki.language as nl

def fast_kernel(w):
    tile = nl.ndarray((128, 512), dtype=nl.bfloat16)
    for i in nl.affine_range(8):
        nisa.dma_copy(dst=tile, src=w[i])

def tiny_intentional(x):  # dma-lint: allowed
    t = nl.ndarray((128, 32), dtype=nl.bfloat16)
    for i in range(200):
        nisa.dma_copy(dst=t, src=x[i])  # dma-lint: allowed
"""
    assert dma_lint.violations(good, "good.py") == []


def test_check_paths_combines_hbm_and_dma_lints(tmp_path):
    f = tmp_path / "k.py"
    f.write_text(
        "import nki.isa as nisa\nimport nki.language as nl\n"
        "def k(x):\n"
        "    t = nl.ndarray((128, 64), dtype=nl.bfloat16, buffer=nl.shared_hbm)\n"
        "    nisa.dma_copy(dst=t, src=x)\n"
    )
    errs = dma_lint.check_paths([tmp_path])
    assert any("shared_hbm" in e for e in errs)
    assert any("128 B" in e for e in errs)
