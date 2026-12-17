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


# ---- budgets, repeated-small-transfer message, lint_dims.json (synthetic dense + MoE kernels)
DENSE_ROWS = """
import nki.isa as nisa
import nki.language as nl
def per_row_norm(x, rows):
    t = nl.ndarray((1, 64), dtype=nl.float32)
    for r in nl.affine_range(rows):
        nisa.dma_copy(dst=t, src=x[r]){ann}
"""

MOE_EXPERTS = """
import nki.isa as nisa
import nki.language as nl
def routed_experts(w, top_k, rows):{fn_ann}
    t = nl.ndarray((128, 1024), dtype=nl.bfloat16)
    for b in nl.affine_range(rows):
        for k in nl.affine_range(top_k):
            nisa.dma_copy(dst=t, src=w[k]){ann}
"""


def test_dma_lint_repeated_small_transfer_message_names_calls_not_bulk():
    src = DENSE_ROWS.format(ann="")
    v = [x for x in dma_lint.violations(src, "dense.py", dims={"rows": 512}) if "contiguous rows" in x]
    assert len(v) == 1  # (512 calls also trips the per-function count limit: a separate violation)
    assert "repeated small transfer (~512 calls x 256 B" in v[0]
    assert "bulk transfer" not in v[0]
    # one genuinely bulk call with short rows keeps the bulk wording
    bulk = """
import nki.isa as nisa
import nki.language as nl
def one_call(x):
    t = nl.ndarray((128, 128), dtype=nl.float32)
    nisa.dma_copy(dst=t, src=x)
"""
    from dataclasses import replace

    from usmith.hw import TRN2_LNC1
    hw = replace(TRN2_LNC1, min_dma_row_bytes=1024, min_dma_bulk_bytes=16 * 1024)
    vb = dma_lint.violations(bulk, "bulk.py", hw=hw)
    assert len(vb) == 1 and "bulk transfer (64 KiB)" in vb[0]
    # a budget bounds the call count only: a bulk call with short rows still fails (HARNESS §4)
    budgeted = bulk.replace("src=x)", "src=x)  # dma-lint: budget=1")
    vbb = dma_lint.violations(budgeted, "bulk.py", hw=hw)
    assert len(vbb) == 1 and "bulk transfer (64 KiB)" in vbb[0]


def test_dma_lint_site_budget_passes_within_and_fails_above():
    dense_ok = DENSE_ROWS.format(ann="  # dma-lint: budget=512")
    assert dma_lint.violations(dense_ok, "dense.py", dims={"rows": 512}) == []
    v = dma_lint.violations(dense_ok, "dense.py", dims={"rows": 1024})
    assert len(v) == 1 and "~1024 times" in v[0] and "budget=512" in v[0]

    moe = MOE_EXPERTS.format(fn_ann="", ann="  # dma-lint: budget=64")
    assert dma_lint.violations(moe, "moe.py", dims={"rows": 8, "top_k": 8}) == []
    assert any("budget=64" in x for x in dma_lint.violations(moe, "moe.py", dims={"rows": 16, "top_k": 8}))


def test_dma_lint_budget_with_unresolved_bound_still_warns():
    rep = dma_lint.analyze(MOE_EXPERTS.format(fn_ann="", ann="  # dma-lint: budget=64"), "moe.py")
    assert rep.violations == []
    assert any("unresolved bound `rows`" in w for w in rep.warnings)


def test_dma_lint_function_budget_replaces_limit():
    src = MOE_EXPERTS.format(fn_ann="  # dma-lint: budget=200", ann="")
    assert dma_lint.violations(src, "moe.py", dims={"rows": 16, "top_k": 8}) == []  # 128 <= 200
    v = dma_lint.violations(src, "moe.py", dims={"rows": 32, "top_k": 8})
    assert len(v) == 1 and "~256 static DMAs (> `dma-lint: budget=200`" in v[0]
    # the default limit is still enforced without the annotation
    plain = MOE_EXPERTS.format(fn_ann="", ann="")
    assert any("static DMAs" in x for x in dma_lint.violations(plain, "moe.py", dims={"rows": 32, "top_k": 8}))


def test_lint_dims_files_nearest_wins_and_cli_overrides(tmp_path):
    import json

    import pytest
    (tmp_path / ".git").mkdir()
    (tmp_path / "lint_dims.json").write_text(json.dumps({"rows": 8, "top_k": 8}))
    eng = tmp_path / "engines" / "e" / "kernels"
    eng.mkdir(parents=True)
    (eng.parent / "lint_dims.json").write_text(json.dumps({"rows": 32}))
    f = eng / "moe.py"
    f.write_text(MOE_EXPERTS.format(fn_ann="", ann=""))

    assert dma_lint.dims_from_files(f) == {"rows": 32, "top_k": 8}
    errs, warns = dma_lint.inspect_paths([eng], check_hbm=False)
    assert warns == [] and any("~256 static DMAs" in e for e in errs)
    errs, warns = dma_lint.inspect_paths([eng], check_hbm=False, dims={"rows": 2})
    assert warns == [] and errs == []

    (eng.parent / "lint_dims.json").write_text(json.dumps({"rows": "32"}))
    with pytest.raises(ValueError, match="NAME: int"):
        dma_lint.dims_from_files(f)


def test_lint_dims_files_stop_at_repo_root(tmp_path):
    import json
    (tmp_path / "lint_dims.json").write_text(json.dumps({"rows": 99}))  # outside the repository
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    (repo / "k").mkdir()
    assert dma_lint.dims_from_files(repo / "k" / "x.py") == {}


def test_isa_lint_flags_float_tensor_tensor_divide():
    from usmith.graph import isa_lint

    bad = """
import nki.isa as nisa
import nki.language as nl
def k(a, b, c):
    nisa.tensor_tensor(a, b, c, nl.divide)
    nisa.tensor_tensor(dst=a, data1=b, data2=c, op=nl.divide)
"""
    assert len(isa_lint.violations(bad)) == 2
    good = """
import nki.isa as nisa
import nki.language as nl
def k(a, b, c, i):
    nisa.reciprocal(dst=c, data=c)
    nisa.tensor_tensor(a, b, c, nl.multiply)
    nisa.tensor_scalar(a, b, op0=nl.divide, operand0=2.0)
    nisa.tensor_tensor(i, i, i, nl.divide)  # isa-lint: allowed (int32 tiles)
"""
    assert isa_lint.violations(good) == []


def test_isa_lint_runs_in_usmith_lint(tmp_path):
    f = tmp_path / "k.py"
    f.write_text("import nki.isa as nisa\nimport nki.language as nl\n"
                 "def k(a, b, c):\n    nisa.tensor_tensor(a, b, c, op=nl.divide)\n")
    errs, _ = dma_lint.inspect_paths([f])
    assert any("op=divide" in e for e in errs)


def test_isa_lint_flags_bf16_tensor_scalar_operand():
    from usmith.graph import isa_lint

    src = """
import nki.isa as nisa
import nki.language as nl
bf = nl.bfloat16

def k(x):
    a = nl.ndarray((128, 1), dtype=bf, buffer=nl.sbuf)
    b = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(x, x, op0=nl.add, operand0=a)
    nisa.tensor_scalar(x, x, nl.add, a[0:128, 0:1])
    nisa.scalar_tensor_tensor(dst=x, data=x, op0=nl.multiply, operand0=b, op1=nl.add, operand1=x)
    nisa.tensor_scalar(x, x, op0=nl.add, operand0=b)
    nisa.tensor_scalar(x, x, op0=nl.add, operand0=a)  # isa-lint: allowed
    a = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(x, x, op0=nl.add, operand0=a)

def other(x):
    b = nl.ndarray((128, 1), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_scalar_reduce(dst=x, data=x, op0=nl.greater_equal, operand0=b, reduce_op=nl.add)
"""
    v = isa_lint.violations(src)
    assert [int(s.split(":")[1]) for s in v] == [9, 10, 19], v


def test_isa_lint_flags_implicit_accumulate_into_psum_slice():
    from usmith.graph import isa_lint
    src = """
import nki.isa as nisa
def k(ps, a, b):
    nisa.nc_matmul(dst=ps[0:128, 0:3], stationary=a, moving=b)
    nisa.nc_matmul(dst=ps.ap(pattern=[[3, 128], [1, 3]], offset=3), stationary=a, moving=b)
    nisa.nc_matmul(dst=ps[0:128, 0:3], stationary=a, moving=b, accumulate=False)
    nisa.nc_matmul(dst=ps, stationary=a, moving=b)
    nisa.nc_matmul(ps[0:128, 3:6], a, b)
"""
    v = isa_lint.violations(src, "k.py")
    assert [int(x.split(":")[1]) for x in v] == [4, 5, 8], v
