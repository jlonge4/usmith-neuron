"""usmith cclint: collective listing and the sb2sb / memory-mismatch flags."""
import sys
import types
from typing import Any

from usmith.graph.cc_lint import CcOp, check, flags, main


def _op(src, dst, rows, dtype, cols=5120):
    return CcOp("all_reduce", "x", src, dst, rows, cols, dtype)


def test_sb2sb_rows_and_dtype_flags():
    assert flags(_op("sbuf", "sbuf", 1, "bf16")) == []
    assert flags(_op("sbuf", "sbuf", 1, "fp32")) == []            # one-row fp32 decode form posts
    assert flags(_op("sbuf", "sbuf", 128, "bf16")) == ["sb2sb with 128 rows > 1"]
    why = flags(_op("sbuf", "sbuf", 128, "fp32", 8192))           # the op that failed to post on device
    assert any("rows" in w for w in why) and any("dtype fp32" in w for w in why)
    assert flags(_op("sbuf", "sbuf", 32, "fp32"), sb_max_rows=32, sb_dtypes=("bf16", "fp32")) == []
    assert flags(_op("hbm", "hbm", 1024, "fp32", 8192)) == []
    assert flags(_op("hbm", "sbuf", 1, "bf16")) == ["src hbm != dst sbuf"]


def test_sb2sb_bytes_and_hbm_flags():
    kw: dict[str, Any] = {"sb_max_rows": 128, "sb_dtypes": ("bf16", "fp32"), "sb_max_bytes": 16384}
    assert flags(_op("sbuf", "sbuf", 128, "fp32", 4096), **kw) == []          # posted on device
    assert flags(_op("sbuf", "sbuf", 128, "bf16", 8192), **kw) == []
    assert flags(_op("sbuf", "sbuf", 128, "fp32", 8192), **kw) == ["sb2sb 32768 B per partition > 16384"]
    assert flags(_op("hbm", "hbm", 1024, "fp32", 8192), flag_hbm=True) == ["hbm collective (not device-proven)"]
    assert flags(_op("sbuf", "sbuf", 1, "fp32", 8192), **kw, sb_row1_max_bytes=32768) == []   # B1-gated form
    assert flags(_op("sbuf", "sbuf", 1, "fp32", 8192), **kw) == ["sb2sb 32768 B per partition > 16384"]


def test_check_numbers_ops_in_order():
    res = check([_op("hbm", "hbm", 8, "bf16"), _op("sbuf", "sbuf", 8, "bf16")])
    assert [(i, bool(w)) for i, _, w in res] == [(0, False), (1, True)]


def test_main_lists_and_exits_nonzero_on_flags(capsys, monkeypatch):
    mod = types.ModuleType("_cc_hook")
    mod.__dict__["ops"] = lambda phase, bucket: [_op("hbm", "hbm", int(bucket), "fp32"), _op("sbuf", "sbuf", int(bucket), "fp32")]
    monkeypatch.setitem(sys.modules, "_cc_hook", mod)
    assert main(["--ops", "_cc_hook:ops", "--phase", "prefill", "--bucket", "128"]) == 1
    out = capsys.readouterr().out
    assert "hbm->hbm" in out and "FLAG: sb2sb 20480 B per partition > 16384" in out and "2 collectives, 1 flagged" in out
    assert main(["--ops", "_cc_hook:ops", "--bucket", "1", "--sb-max-bytes", "32768"]) == 0
    assert main(["--ops", "_cc_hook:ops", "--bucket", "1", "--sb-max-bytes", "32768", "--flag-hbm"]) == 1
