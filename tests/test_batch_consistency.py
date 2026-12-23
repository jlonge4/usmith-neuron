"""Tests for issue #39: batch consistency leak gate + margin-at-divergence report.

Proves without Trainium hardware:
1. Unit tests: bit-identical top-5 logprobs pass; 1-ULP logprob leak fails even when argmax token ID
   is unchanged; token-ID flip fails; margin-at-divergence classifies near-ties (<= 0.25) vs large
   margins (> 0.25) and persists full token_ids and logprobs.
2. Live HTTP negative tests against a local ThreadingHTTPServer that injects cross-filler leakage
   (both 1-ULP logprob contamination and token-ID flip), proving the CLI gate exits non-zero.
3. Live HTTP positive end-to-end test against the real Rust `usmith-serve --toy` binary (CPU pyref
   worker on campaigns/qwen3-8b-latency) when the binary is built.
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from usmith.batch_consistency import (
    ProbeResult,
    check_leak,
    extract_top_logprobs,
    margin_at_divergence,
    run_http_leak_test,
)

ROOT = Path(__file__).resolve().parents[1]


def _lp(pairs: list[tuple[str, float]]) -> list[list[tuple[str, float]]]:
    return [pairs]


def test_leak_gate_logprobs_bit_identical_passes_and_1ulp_leak_fails():
    top_a = _lp([("42", -0.10), ("7", -1.20), ("9", -2.50), ("1", -3.10), ("2", -4.00)])
    top_same = _lp([("42", -0.10), ("7", -1.20), ("9", -2.50), ("1", -3.10), ("2", -4.00)])
    # 1e-5 perturbation on rank-2 token: argmax token ID (42) is unchanged, but logprobs leaked!
    top_leaked = _lp([("42", -0.10), ("7", -1.20001), ("9", -2.50), ("1", -3.10), ("2", -4.00)])

    a = [ProbeResult("p0", [42, 10], top_a), ProbeResult("p1", [8, 9], top_a)]
    b_clean = [ProbeResult("p0", [42, 10], top_same), ProbeResult("p1", [8, 9], top_same)]
    b_leak = [ProbeResult("p0", [42, 10], top_leaked), ProbeResult("p1", [8, 9], top_same)]

    ok = check_leak(a, b_clean, top_k=5)
    assert ok["passed"] is True
    assert ok["mode"] == "logprobs"
    assert ok["n_leaked"] == 0

    bad = check_leak(a, b_leak, top_k=5)
    assert bad["passed"] is False
    assert bad["mode"] == "logprobs"
    assert bad["n_leaked"] == 1
    assert bad["rows"][0]["ids_equal"] is True
    assert bad["rows"][0]["logprobs_bit_identical"] is False
    assert bad["rows"][0]["max_logprob_abs_diff"] == pytest.approx(1e-5, rel=1e-3)
    assert bad["rows"][1]["passed"] is True


def test_leak_gate_token_ids_mode_and_require_logprobs():
    a = [ProbeResult("p0", [1, 2, 3]), ProbeResult("p1", [4, 5, 6])]
    b_same = [ProbeResult("p0", [1, 2, 3]), ProbeResult("p1", [4, 5, 6])]
    b_diff = [ProbeResult("p0", [1, 2, 3]), ProbeResult("p1", [4, 9, 6])]

    ok = check_leak(a, b_same)
    assert ok["passed"] is True and ok["mode"] == "token_ids"

    bad = check_leak(a, b_diff)
    assert bad["passed"] is False and bad["n_leaked"] == 1
    assert bad["rows"][1]["first_id_diff"] == 1

    req = check_leak(a, b_same, require_logprobs=True)
    assert req["passed"] is False and req["mode"] == "missing_logprobs"


def test_margin_at_divergence_separates_near_ties_from_real_bugs_and_stores_ids_and_logprobs():
    # p0: identical
    # p1: diverges at pos 1 where ref top-2 margin is 0.12 (<= 0.25 -> near_tie)
    # p2: diverges at pos 0 where ref top-2 margin is 1.85 (> 0.25 -> large_margin bug)
    ref = [
        ProbeResult("p0", [10, 20, 30], [[("10", -0.1), ("11", -2.0)]] * 3),
        ProbeResult(
            "p1",
            [10, 20, 30],
            [
                [("10", -0.1), ("11", -2.0)],
                [("20", -0.60), ("21", -0.72), ("22", -3.0)],
                [("30", -0.2), ("31", -1.5)],
            ],
        ),
        ProbeResult(
            "p2",
            [50, 60],
            [
                [("50", -0.05), ("51", -1.90), ("52", -2.40)],
                [("60", -0.2), ("61", -1.0)],
            ],
        ),
    ]
    cand = [
        ProbeResult("p0", [10, 20, 30]),
        ProbeResult("p1", [10, 21, 99]),
        ProbeResult("p2", [52, 60]),
    ]
    rep = margin_at_divergence(ref, cand, tie_threshold=0.25)
    assert rep["n_identical"] == 1
    assert rep["n_diverged"] == 2
    assert rep["n_near_tie"] == 1
    assert rep["n_large_margin"] == 1
    assert rep["n_unknown_margin"] == 0

    r1 = rep["rows"][1]
    assert r1["first_diff"] == 1
    assert r1["ref_token"] == 20 and r1["cand_token"] == 21
    assert r1["top2_margin"] == pytest.approx(0.12, abs=1e-6)
    assert r1["ref_minus_cand_margin"] == pytest.approx(0.12, abs=1e-6)
    assert r1["classification"] == "near_tie"
    assert r1["ref_token_ids"] == [10, 20, 30] and r1["cand_token_ids"] == [10, 21, 99]
    assert "ref_top_logprobs" in r1

    r2 = rep["rows"][2]
    assert r2["first_diff"] == 0
    assert r2["top2_margin"] == pytest.approx(1.85, abs=1e-6)
    assert r2["ref_minus_cand_margin"] == pytest.approx(2.35, abs=1e-6)
    assert r2["classification"] == "large_margin"


def test_extract_top_logprobs_both_openai_formats():
    cmpl = {"choices": [{"logprobs": {"top_logprobs": [{"b": -1.5, "a": -0.2}]}}]}
    assert extract_top_logprobs(cmpl, top_k=2) == [[("a", -0.2), ("b", -1.5)]]
    chat = {
        "choices": [
            {
                "logprobs": {
                    "content": [
                        {"top_logprobs": [{"token": "x", "logprob": -0.5}, {"token": "y", "logprob": -0.1}]}
                    ]
                }
            }
        ]
    }
    assert extract_top_logprobs(chat, top_k=2) == [[("y", -0.1), ("x", -0.5)]]


def _start_mock_server(inject_leak: str | None):
    """Local OpenAI-compatible HTTP server tracking active fillers; injects a cross-row leak when
    filler set B is concurrently active."""
    lock = threading.Lock()
    counts = {"active_b": 0, "mixed_steps": 0}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            if self.path == "/stats":
                with lock:
                    body = {"prefill": {"steps": 4}, "decode": {"steps": 10}, "mixed": {"steps": counts["mixed_steps"]}}
                raw = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(raw)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length))
            prompt = str(req.get("prompt") or req.get("messages", [{}])[0].get("content", ""))
            is_filler_b = "culinary" in prompt or "observatory" in prompt or "mountain" in prompt or "counterpoint" in prompt
            is_filler = prompt.startswith("[filler ")
            if is_filler:
                if is_filler_b:
                    with lock:
                        counts["active_b"] += 1
                time.sleep(0.15)
                if is_filler_b:
                    with lock:
                        counts["active_b"] -= 1
                resp = {"choices": [{"text": "filler", "token_ids": [1, 2, 3]}]}
            else:
                with lock:
                    leaking = counts["active_b"] > 0
                    counts["mixed_steps"] += 1
                tok0 = 100 + (len(prompt) % 17)
                lp2 = -1.25
                if leaking and inject_leak == "logprob" and "Trainium" in prompt:
                    lp2 = -1.2501  # subtle 1e-4 cross-row logprob leak, same argmax token
                if leaking and inject_leak == "token" and "Trainium" in prompt:
                    tok0 += 1
                choice = {"text": f"t{tok0}", "token_ids": [tok0, tok0 + 1]}
                if req.get("logprobs"):
                    choice["logprobs"] = {
                        "top_logprobs": [
                            {str(tok0): -0.15, str(tok0 + 1): lp2, str(tok0 + 2): -2.5},
                            {str(tok0 + 1): -0.20, str(tok0 + 2): -1.80},
                        ]
                    }
                resp = {"choices": [choice]}
            raw = json.dumps(resp).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(raw)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


@pytest.mark.parametrize("inject_leak,expect_rc", [(None, 0), ("logprob", 1), ("token", 1)])
def test_http_cli_catches_injected_cross_filler_leaks(tmp_path, inject_leak, expect_rc):
    srv, url = _start_mock_server(inject_leak)
    out_file = tmp_path / "report.json"
    try:
        p = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/batch_consistency.py"),
                "--url",
                url,
                "--batch",
                "2",
                "--probe-tokens",
                "2",
                "--filler-tokens",
                "4",
                "--filler-lead-s",
                "0.03",
                "--request-logprobs",
                "--require-logprobs",
                "--compare-alone",
                "--out",
                str(out_file),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert p.returncode == expect_rc, f"stdout={p.stdout}\nstderr={p.stderr}"
        rep = json.loads(out_file.read_text())
        assert rep["leak"]["passed"] is (expect_rc == 0)
        assert rep["leak"]["mode"] == "logprobs"
        assert rep["leak"]["stats_filler_a"]["mixed_steps"] > 0
        assert rep["leak"]["stats_filler_b"]["mixed_steps"] > 0
        assert rep["divergence"]["n_prompts"] == 8
    finally:
        srv.shutdown()
        srv.server_close()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_end_to_end_leak_test_against_live_usmith_serve_toy(tmp_path):
    """Spins up the real Rust `usmith-serve --toy` binary (CPU pyref worker on Qwen3-8B) and runs
    the real HTTP leak test + alone-vs-batched divergence check against it."""
    bin_path = ROOT / "rust/usmith-serve/target/debug/usmith-serve"
    if not bin_path.exists():
        pytest.skip("usmith-serve binary not built (run `cargo build` in rust/usmith-serve)")
    port = _free_port()
    url = f"http://127.0.0.1:{port}"
    env = {**os.environ, "USMITH_PYTHON": sys.executable}
    proc = subprocess.Popen(
        [
            str(bin_path),
            "--executor",
            "pyref",
            "--repo",
            str(ROOT),
            "--campaign",
            "campaigns/qwen3-8b-latency",
            "--toy",
            "--port",
            str(port),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    try:
        # wait for /health
        deadline = time.time() + 30.0
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(f"{url}/health", timeout=1.0) as r:
                    if r.status == 200:
                        break
            except (urllib.error.URLError, OSError):
                assert proc.poll() is None, f"usmith-serve exited early: {proc.stderr.read().decode() if proc.stderr else ''}"
                time.sleep(0.1)
        else:
            pytest.fail("usmith-serve did not become healthy within 30 s")

        probes = [
            ("p0", {"prompt": "The capital of France is", "max_tokens": 4, "temperature": 0, "ignore_eos": True, "return_token_ids": True}),
            ("p1", {"prompt": "Trainium is", "max_tokens": 4, "temperature": 0, "ignore_eos": True, "return_token_ids": True}),
        ]
        fillers_a = [
            {"prompt": "filler alpha one", "max_tokens": 8, "temperature": 0, "ignore_eos": True, "return_token_ids": True},
            {"prompt": "filler alpha two", "max_tokens": 8, "temperature": 0, "ignore_eos": True, "return_token_ids": True},
        ]
        fillers_b = [
            {"prompt": "filler beta one", "max_tokens": 8, "temperature": 0, "ignore_eos": True, "return_token_ids": True},
            {"prompt": "filler beta two", "max_tokens": 8, "temperature": 0, "ignore_eos": True, "return_token_ids": True},
        ]
        verdict = run_http_leak_test(url, "/v1/completions", probes, fillers_a, fillers_b, filler_lead_s=0.05)
        assert verdict["passed"] is True
        assert verdict["mode"] == "token_ids"
        assert verdict["n_probes"] == 2 and verdict["n_leaked"] == 0
        assert all(len(r["filler_a"]["token_ids"]) == 4 for r in verdict["rows"])
        assert verdict["stats_filler_a"]["decode_steps"] > 0
        assert verdict["stats_filler_b"]["decode_steps"] > 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_qwen4_vision_coh_script_stores_token_ids_margins_and_runs_leak(tmp_path):
    """Exercises campaigns/qwen4-35b-a3b-vision/bench/coh.py end-to-end against a local mock
    /v1/chat/completions server (non-streaming + SSE streaming + 2-filler-set leak gate)."""
    pytest.importorskip("PIL")
    calls = {"n": 0}
    lock = threading.Lock()

    class ChatHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length))
            max_tok = int(req.get("max_tokens", 64))
            content = req["messages"][0]["content"]
            is_img = isinstance(content, list)
            with lock:
                calls["n"] += 1
            if req.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                chunks = [
                    {"choices": [{"delta": {"reasoning_content": "ok ", "content": ""}}]},
                    {"choices": [{"delta": {"reasoning_content": "", "content": "answer"}}]},
                    {"choices": [], "usage": {"prompt_tokens": 227, "completion_tokens": max_tok, "total_tokens": 227 + max_tok}},
                ]
                for ch in chunks:
                    self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
                return
            toks = list(range(10, 10 + max_tok))
            resp = {
                "choices": [
                    {
                        "token_ids": toks,
                        "message": {"reasoning_content": "ok", "content": "answer"},
                        "logprobs": {
                            "content": [
                                {"top_logprobs": [{"token": str(t), "logprob": -0.1}, {"token": str(t + 1), "logprob": -0.2}]}
                                for t in toks
                            ]
                        },
                    }
                ],
                "usage": {"prompt_tokens": 227 if is_img else 12, "completion_tokens": max_tok, "total_tokens": (227 if is_img else 12) + max_tok},
            }
            raw = json.dumps(resp).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(raw)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), ChatHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    out_file = tmp_path / "coh8.json"
    try:
        port = srv.server_address[1]
        p = subprocess.run(
            [
                sys.executable,
                str(ROOT / "campaigns/qwen4-35b-a3b-vision/bench/coh.py"),
                str(port),
                str(out_file),
                "conc",
                "--batch",
                "2",
                "--filler-tokens",
                "4",
                "--leak-probe-tokens",
                "4",
                "--request-logprobs",
                "--require-logprobs",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert p.returncode == 0, f"stdout={p.stdout}\nstderr={p.stderr}"
        data = json.loads(out_file.read_text())
        assert data["all_ok"] is True
        assert data["leak"]["passed"] is True
        assert data["leak"]["mode"] == "logprobs"
        assert data["leak"]["n_probes"] == 8
        assert len(data["rows"]) == 8
        assert len(data["rows"][0]["seq_token_ids"]) == 64
        assert "seq_top_logprobs" in data["rows"][0]
    finally:
        srv.shutdown()
        srv.server_close()

