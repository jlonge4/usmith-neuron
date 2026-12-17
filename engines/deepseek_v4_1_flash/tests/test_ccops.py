"""Every collective of every bucket program posts in a device-supported form (usmith cclint rules): no SBUF
collective above 16 KB per partition (prefill op 362, [128, 8192] fp32 sb2sb, failed to post at 966ed07) and,
by default, no HBM collective (the HBM all-gather gave all-zero logits on device at ac838bb)."""
import pytest

pytest.importorskip("nki", reason="the plans live in the NKI collectives module")

from engines.deepseek_v4_1_flash.ccops import program_ccops
from usmith.graph.cc_lint import check

BUCKETS = [("decode", "1"), ("decode", "8"), ("decode", "32"), ("prefill", "1024"), ("prefill", "2048"),
           ("mixed", "8x1024"), ("mixed", "32x1024")]


@pytest.mark.parametrize("phase,bucket", BUCKETS)
def test_no_flagged_collective(phase, bucket, monkeypatch):
    monkeypatch.setenv("USMITH_AR", "hbm")
    monkeypatch.setenv("USMITH_AG", "hbm")
    res = check(program_ccops(phase, bucket))
    assert res and not [(i, op, w) for i, op, w in res if w]
    n = {"decode": int(bucket.split("x")[0])}.get(phase)
    if n == 1:  # decode B1 keeps the one-row SBUF form
        assert all(op.src_mem == "sbuf" for _, op, _ in res if op.kind == "all_reduce")


def test_prefill_index_score_reduce_is_one_hbm_op(monkeypatch):
    monkeypatch.setenv("USMITH_AR", "hbm")
    ops = [op for _, op, _ in check(program_ccops("prefill", "1024")) if op.name == "l20.i_ar"]
    assert [(o.src_mem, o.dst_mem, o.rows, o.cols, o.dtype) for o in ops] == [("hbm", "hbm", 1024, 8192, "fp32")]


SB = {"sb_row1_max_bytes": 32768, "sb_max_rows": 128, "sb_dtypes": ("bf16", "fp32"), "sb_max_bytes": 16384, "flag_hbm": True}


@pytest.mark.parametrize("phase,bucket", BUCKETS)
def test_sb_forms_have_no_hbm_and_fit_16k(phase, bucket, monkeypatch):
    """Default (sb): every collective is an SBUF tile of <= 128 rows and <= 16 KB per partition."""
    monkeypatch.delenv("USMITH_AR", raising=False)
    monkeypatch.delenv("USMITH_AG", raising=False)
    res = check(program_ccops(phase, bucket), **SB)
    assert res and not [(i, op, w) for i, op, w in res if w]


def test_sb_index_score_reduce_splits_in_two(monkeypatch):
    monkeypatch.delenv("USMITH_AR", raising=False)
    ops = [op for _, op, _ in check(program_ccops("prefill", "1024")) if op.name == "l20.i_ar"]
    assert len(ops) == 16 and {(o.rows, o.cols, o.dtype) for o in ops} == {(128, 4096, "fp32")}


WIRE32 = "cache_dtype=bf16,hc_dtype=bf16,lin_dtype=bf16,engram_dtype=bf16,expert_scale=1,ar_wire=fp32"


def test_decode_b1_fp32_wire_keeps_one_collective_per_all_reduce(monkeypatch):
    """One-row all-reduces stay whole up to 32 KB per partition ([1, 5120] / [1, 8192] fp32, the B1-gated
    a759614 / ac838bb form): 103 collectives per decode:1 step, not 188 as with 16 KB tiles at every row count."""
    monkeypatch.delenv("USMITH_AR", raising=False)
    monkeypatch.delenv("USMITH_AG", raising=False)
    res = check(program_ccops("decode", "1", WIRE32), **SB)
    assert len(res) == 103 and not [w for _, _, w in res if w]
    assert {(o.rows, o.cols) for _, o, _ in res if o.kind == "all_reduce" and o.dtype == "fp32"} == {
        (1, 5120), (1, 8192), (1, 4096)}
