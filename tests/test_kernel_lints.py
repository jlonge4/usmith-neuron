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
        "    for i in nl.affine_range(8):\n"
        "        nisa.dma_copy(dst=t, src=x[i])\n"
    )
    errs = dma_lint.check_paths([tmp_path])
    assert any("shared_hbm" in e for e in errs)
    assert any("128 B" in e for e in errs)
    assert len(hbm_lint.check_tree([f])) == 1


def test_dma_lint_uses_hardware_profile_cutoffs():
    from dataclasses import replace

    from usmith.hw import TRN2_LNC1

    # 32 KiB total transfer using 256 B rows: passes strict-bulk (64 KiB) profile, fails tighter (16 KiB) profile
    src = """
import nki.isa as nisa
import nki.language as nl
def k(w):
    tile = nl.ndarray((128, 128), dtype=nl.bfloat16)  # 256 B rows, 32 KiB tile
    nisa.dma_copy(dst=tile, src=w)
"""
    hw_loose = replace(TRN2_LNC1, min_dma_row_bytes=512, min_dma_bulk_bytes=64 * 1024)
    hw_tight = replace(TRN2_LNC1, min_dma_row_bytes=512, min_dma_bulk_bytes=16 * 1024)
    hw_narrow = replace(TRN2_LNC1, min_dma_row_bytes=128, min_dma_bulk_bytes=16 * 1024)

    assert dma_lint.violations(src, "k.py", hw=hw_loose) == []
    assert any("256 B" in v for v in dma_lint.violations(src, "k.py", hw=hw_tight))
    assert dma_lint.violations(src, "k.py", hw=hw_narrow) == []


def test_dma_lint_ignores_small_scalar_index_loads_and_resolves_runtime_dims():
    # Small 4 B index load (512 B total < bulk cutoff) must NOT false-positive
    scalar_src = """
import nki.isa as nisa
import nki.language as nl
def load_idx(ids):
    idx = nl.ndarray((128, 1), dtype=nl.int32)
    nisa.dma_copy(dst=idx, src=ids)
"""
    assert dma_lint.violations(scalar_src, "idx.py") == []

    # Synthetic runtime-bounded nested loop is caught when dims are supplied
    nested_src = """
import nki.isa as nisa
import nki.language as nl
def per_head_copy(src, dst, batch, heads):
    for b in nl.affine_range(batch):
        for h in nl.affine_range(heads):
            t = nl.ndarray((1, 1), dtype=nl.bfloat16)
            nisa.dma_copy(dst=t, src=src[b, h])
            nisa.dma_copy(dst=dst[b, h], src=t)
            nisa.dma_copy(dst=t, src=src[b, h])
            nisa.dma_copy(dst=dst[b, h], src=t)
            nisa.dma_copy(dst=t, src=src[b, h])
"""
    rep_unk = dma_lint.analyze(nested_src, "nested.py")
    assert rep_unk.violations == []
    assert any("unresolved bound `batch`" in w and "count unknown" in w for w in rep_unk.warnings)
    assert any("unresolved bound `heads`" in w and "count unknown" in w for w in rep_unk.warnings)

    rep = dma_lint.analyze(nested_src, "nested.py", dims={"batch": 8, "heads": 4})
    assert rep.warnings == []
    assert rep.counts_by_func["per_head_copy"] == 160
    assert any("160 static DMAs" in v for v in rep.violations)

    # Multi-arg range expression suggests binding only the unbound variable (`rows`), not the full call
    range_src = """
import nki.isa as nisa
import nki.language as nl
def tiled(src, dst, rows):
    k_tile = 128
    t = nl.ndarray((128, 512), dtype=nl.bfloat16)
    for r in nl.sequential_range(0, rows, k_tile):
        nisa.dma_copy(dst=t, src=src[r])
"""
    rep_range = dma_lint.analyze(range_src, "tiled.py")
    assert len(rep_range.warnings) == 1
    assert "--dim rows=<N>" in rep_range.warnings[0]
    assert "--dim nl.sequential_range" not in rep_range.warnings[0]
