"""The LNC1 HBM-pair lint: shared_hbm writes must be private or explicitly excused."""
from pathlib import Path

from usmith.graph.hbm_lint import check_file, check_tree, violations

ROOT = Path(__file__).resolve().parents[1]


def test_shared_hbm_outside_private_is_a_violation():
    src = '''
import nki.language as nl
def kernel():
    x = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.shared_hbm)
'''
    assert len(violations(src)) == 1


def test_private_context_allows_library_intermediates():
    src = '''
import nki.language as nl
from usmith.kernels.nki_utils import private_shared_hbm
def kernel():
    with private_shared_hbm():
        y = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.shared_hbm)
'''
    assert violations(src) == []


def test_annotated_collective_is_allowed():
    src = '''
import nki.language as nl
def kernel():
    out = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.shared_hbm)  # hbm-lint: allowed
'''
    assert violations(src) == []


def test_private_hbm_is_clean():
    src = '''
import nki.language as nl
def kernel():
    out = nl.ndarray((128, 128), dtype=nl.float32, buffer=nl.hbm)
'''
    assert violations(src) == []


def test_engine_kernels_pass_the_lint():
    files = sorted((ROOT / "engines" / "qwen3_6_35b_a3b" / "kernels").glob("*.py"))
    assert files, "no engine kernels found"
    found = check_tree(files)
    assert found == [], "\n".join(found)


def test_lowerer_entry_arguments_are_annotated():
    # NEFF entry arguments are ABI-required shared_hbm; the lint must only accept
    # them with the explicit annotation. Intermediates stay private (nl.hbm).
    src = (ROOT / "usmith" / "graph" / "lower_nki.py").read_text()
    assert "hbm-lint: allowed (NEFF entry argument)" in src
    assert "buffer=nl.hbm" in src
