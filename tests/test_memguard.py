"""usmith memguard: cgroup v2 reads, page-cache drop, watch and wait against a fake cgroup directory."""
import os

import pytest

from usmith.loop import memguard

GIB = memguard.GIB


def _cg(tmp_path, current, inactive=0, mx="max"):
    (tmp_path / "memory.current").write_text(f"{current}\n")
    (tmp_path / "memory.max").write_text(f"{mx}\n")
    (tmp_path / "memory.stat").write_text(f"anon {current // 2}\nfile {current // 2}\ninactive_file {inactive}\n"
                                          "active_file 0\nshmem 0\n")
    return tmp_path


def test_read_stats_treats_max_as_unlimited(tmp_path):
    st = memguard.read_stats(_cg(tmp_path, 100 * GIB, 5 * GIB))
    assert st == {"current": 100 * GIB, "max": 0, "anon": 50 * GIB, "file": 50 * GIB,
                  "inactive_file": 5 * GIB, "active_file": 0}
    assert memguard.read_stats(_cg(tmp_path, GIB, mx=str(118 * GIB)))["max"] == 118 * GIB


@pytest.mark.skipif(not hasattr(os, "posix_fadvise"), reason="needs posix_fadvise (Linux)")
def test_drop_cache_touches_regular_files_only(tmp_path):
    d = tmp_path / "export"
    (d / "rank0").mkdir(parents=True)
    (d / "rank0" / "w.bin").write_bytes(b"x" * 4096)
    (d / "manifest.json").write_text("{}")
    (d / "link").symlink_to(d / "manifest.json")
    assert memguard.drop_cache([d]) == 4096 + 2
    assert memguard.drop_cache([d / "rank0" / "w.bin"]) == 4096


@pytest.mark.skipif(not hasattr(os, "posix_fadvise"), reason="needs posix_fadvise (Linux)")
def test_watch_drops_only_above_high(tmp_path):
    (tmp_path / "cg").mkdir()
    cg = _cg(tmp_path / "cg", 50 * GIB)
    data = tmp_path / "data"
    data.mkdir()
    (data / "a.bin").write_bytes(b"0" * 10)
    logs = []
    assert not memguard.watch_once([data], 80 * GIB, cg, log=lambda *a, **k: logs.append(a[0]))
    _cg(cg, 100 * GIB)
    assert memguard.watch_once([data], 80 * GIB, cg, log=lambda *a, **k: logs.append(a[0]))
    assert len(logs) == 1 and "dropped: current 100.0 GiB" in logs[0]


def test_wait_below_counts_inactive_file_as_free(tmp_path):
    cg = _cg(tmp_path, 100 * GIB, inactive=50 * GIB)
    assert memguard.wait_below(60 * GIB, timeout=0, root=cg)
    _cg(cg, 100 * GIB, inactive=10 * GIB)
    assert not memguard.wait_below(60 * GIB, timeout=0, root=cg, sleep=lambda s: None)


def test_cli_status_and_wait_rc(tmp_path, capsys):
    from usmith.cli import main
    cg = _cg(tmp_path, 70 * GIB, inactive=0)
    assert main(["memguard", "--cgroup", str(cg), "status"]) == 0
    assert "cap 118 GiB (--cap-gib)" in capsys.readouterr().out
    assert main(["memguard", "--cgroup", str(cg), "wait", "--below-gib", "60", "--timeout", "0"]) == 1
    assert main(["memguard", "--cgroup", str(cg), "wait", "--below-gib", "80", "--timeout", "0"]) == 0
