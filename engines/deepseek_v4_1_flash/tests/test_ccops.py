"""Every collective of every bucket program posts in a device-supported form (usmith cclint rules): no SBUF
collective above 16 KB per partition (prefill op 362, [128, 8192] fp32 sb2sb, failed to post at 966ed07) and,
by default, no HBM collective (the HBM all-gather gave all-zero logits on device at ac838bb)."""
import pytest

from engines.deepseek_v4_1_flash.ccops import program_ccops, segment_ccops
from usmith.graph.cc_lint import check

BUCKETS = [("decode", "1"), ("decode", "8"), ("decode", "32"), ("prefill", "128"), ("prefill", "256"),
           ("prefill", "1024"), ("prefill", "2048"), ("mixed", "8x1024"), ("mixed", "32x1024")]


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


SB = {"sb_max_rows": 128, "sb_dtypes": ("bf16", "fp32"), "sb_max_bytes": 16384, "flag_hbm": True}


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


def test_prefill_128_and_segmented_1024_stay_within_decode_collective_budget(monkeypatch):
    """prefill:128 monolithic (108 collectives, same as decode:1) and segmented prefill:1024 (index rule,
    56-128 collectives per NEFF) stay inside the device-proven <= 128-row, <= 16 KB SBUF collective regime."""
    monkeypatch.delenv("USMITH_AR", raising=False)
    monkeypatch.delenv("USMITH_AG", raising=False)
    dec1 = check(program_ccops("decode", "1"), **SB)
    pre128 = check(program_ccops("prefill", "128"), **SB)
    assert len(pre128) == len(dec1) == 108
    assert not [(i, op, w) for i, op, w in pre128 if w]
    segs = segment_ccops("prefill", "1024", rule="index")
    assert len(segs) == 6
    for _, _, ops in segs:
        res = check(ops, **SB)
        assert len(res) <= 128
        assert not [(i, op, w) for i, op, w in res if w]
