"""Benchmark client and Pareto comparison. The end-to-end case drives the Rust
server (rust/usmith-serve, toy model through the Python step worker)."""
import asyncio
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

from usmith.bench import client, pareto

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "rust" / "usmith-serve" / "target" / "release" / "usmith-serve"


def test_frontier():
    f = pareto.frontier([(10, 5), (20, 3), (15, 1), (5, 6), (20, 2)])
    assert f == [(5, 6), (10, 5), (20, 3)]
    assert pareto.throughput_at(f, 12) == 3


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@pytest.mark.skipif(not BINARY.exists(), reason="build it first: cd rust/usmith-serve && cargo build --release")
def test_bench_against_rust_server():
    port = free_port()
    env = dict(os.environ, USMITH_PYTHON=sys.executable)
    proc = subprocess.Popen([str(BINARY), "--repo", str(ROOT), "--campaign", "tests/fixtures/batched", "--toy",
                             "--port", str(port)], env=env, stderr=subprocess.PIPE)
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(100):
            try:
                urllib.request.urlopen(f"{url}/health", timeout=1)
                break
            except OSError:
                time.sleep(0.1)
        else:
            assert proc.stderr is not None
            proc.terminate()
            pytest.fail("usmith-serve did not come up: " + proc.stderr.read().decode())
        rows = []
        for c in (1, 3):
            res = asyncio.run(client.run(url, "toy", c, 2.0, isl=6, osl=5, vocab=512))
            s = client.summarize(res, cores=1, label="usmith", concurrency=c)
            assert s["requests"] >= c and s["interactivity_p50"] > 0 and s["throughput_per_core"] > 0
            rows.append(s)
        rows.append({"label": "base", "interactivity_p90": rows[0]["interactivity_p90"] / 2,
                     "throughput_per_core": rows[0]["throughput_per_core"] / 2})
        cmp = pareto.compare(rows, "usmith", ["base"])
        assert cmp["beats_everywhere"] and cmp["single_user"]["speedup"] == pytest.approx(2.0)
    finally:
        proc.terminate()
        proc.wait(timeout=10)
