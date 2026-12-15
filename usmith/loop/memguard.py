"""Container memory guard for device hosts: keep file page cache from pushing the pod over its cap.

On the trn2 hosts the pod is killed when its cgroup memory passes the cap (about 118 GiB). Page cache
from files a job reads counts against that cap: every ``nrt_run_tp`` run re-reads a 70 GB weight
export, and a golden forward memory-maps the checkpoint. ``free -g`` "available" does not show this,
so a guard on it lets the pod die. The cgroup's own ``memory.max`` reads ``max`` inside the container;
the cap is set above it, so pass it with ``--cap-gib``.

  usmith memguard status [--cap-gib 118]
  usmith memguard drop  DIR [DIR ...]              # evict DIRs' files from the page cache
  usmith memguard watch DIR [DIR ...] [--high-gib 80] [--interval 5]
  usmith memguard wait  [--below-gib 60] [--timeout 600]   # before a heavy step: rc 0 when below

``watch`` drops DIRs' cached pages whenever the cgroup's ``memory.current`` passes ``--high-gib``, and
logs each drop with the numbers before and after.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

GIB = 1 << 30
CGROUP = Path("/sys/fs/cgroup")


def read_stats(root: Path = CGROUP) -> dict[str, int]:
    """cgroup v2 memory numbers in bytes: current, max (0 when unlimited), file, inactive_file, anon."""
    cur = int((root / "memory.current").read_text())
    mx = (root / "memory.max").read_text().strip()
    st = {"current": cur, "max": 0 if mx == "max" else int(mx)}
    for line in (root / "memory.stat").read_text().splitlines():
        k, _, v = line.partition(" ")
        if k in ("anon", "file", "inactive_file", "active_file"):
            st[k] = int(v)
    return st


def drop_cache(dirs) -> int:
    """Evict the page cache of every regular file under ``dirs`` (POSIX_FADV_DONTNEED); returns bytes of
    files touched (0 where the OS has no posix_fadvise, e.g. macOS). Files in use stay readable; their
    pages are re-read from disk on next access."""
    fadvise = getattr(os, "posix_fadvise", None)
    if fadvise is None:
        return 0
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", 4)  # 4 on Linux
    n = 0
    for d in dirs:
        for p in [Path(d)] if Path(d).is_file() else Path(d).rglob("*"):
            if not p.is_file() or p.is_symlink():
                continue
            try:
                fd = os.open(p, os.O_RDONLY)
            except OSError:
                continue
            try:
                fadvise(fd, 0, 0, dontneed)
                n += p.stat().st_size
            finally:
                os.close(fd)
    return n


def _fmt(st: dict[str, int]) -> str:
    return (f"current {st['current'] / GIB:.1f} GiB, file {st.get('file', 0) / GIB:.1f}, "
            f"anon {st.get('anon', 0) / GIB:.1f}")


def watch_once(dirs, high: int, root: Path = CGROUP, log=print) -> bool:
    """One check: drop ``dirs``' cache if current > ``high`` bytes. Returns True when it dropped."""
    st = read_stats(root)
    if st["current"] <= high:
        return False
    drop_cache(dirs)
    log(f"{time.strftime('%H:%M:%S')} dropped: {_fmt(st)} -> {_fmt(read_stats(root))}", flush=True)
    return True


def wait_below(limit: int, timeout: float, interval: float = 5.0, root: Path = CGROUP,
               sleep=time.sleep) -> bool:
    """Wait until cgroup current minus inactive file pages is below ``limit`` bytes."""
    t0 = time.monotonic()
    while True:
        st = read_stats(root)
        if st["current"] - st.get("inactive_file", 0) < limit:
            return True
        if time.monotonic() - t0 >= timeout:
            return False
        sleep(interval)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="usmith memguard", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cgroup", default=str(CGROUP), help=argparse.SUPPRESS)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("status")
    s.add_argument("--cap-gib", type=float, default=118.0)
    d = sub.add_parser("drop")
    d.add_argument("dirs", nargs="+")
    w = sub.add_parser("watch")
    w.add_argument("dirs", nargs="+")
    w.add_argument("--high-gib", type=float, default=80.0)
    w.add_argument("--interval", type=float, default=5.0)
    w.add_argument("--once", action="store_true", help=argparse.SUPPRESS)
    t = sub.add_parser("wait")
    t.add_argument("--below-gib", type=float, default=60.0)
    t.add_argument("--timeout", type=float, default=600.0)
    a = ap.parse_args(argv)
    root = Path(a.cgroup)
    if a.cmd == "status":
        st = read_stats(root)
        cap = st["max"] or a.cap_gib * GIB
        print(f"{_fmt(st)}, inactive_file {st.get('inactive_file', 0) / GIB:.1f}; "
              f"cap {cap / GIB:.0f} GiB ({'cgroup' if st['max'] else '--cap-gib'})")
        return 0
    if a.cmd == "drop":
        print(f"dropped cache of {drop_cache(a.dirs) / GIB:.1f} GiB of files")
        return 0
    if a.cmd == "watch":
        while True:
            watch_once(a.dirs, int(a.high_gib * GIB), root)
            if a.once:
                return 0
            time.sleep(a.interval)
    ok = wait_below(int(a.below_gib * GIB), a.timeout, root=root)
    if not ok:
        print(f"memory did not drop below {a.below_gib} GiB within {a.timeout:.0f} s: {_fmt(read_stats(root))}",
              file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
