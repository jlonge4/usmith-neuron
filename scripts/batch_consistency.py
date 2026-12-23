"""Batch consistency gate: filler-set leak test (hard gate) + margin-at-divergence report (issue #39).

1. **Leak test (hard gate):** sends each probe prompt concurrently next to B long-running decode
   fillers under two completely different filler sets (A and B). Fails (exit 1) if any probe's
   first-token top-k logprobs (when returned by the server) or generated token IDs differ between
   filler sets A and B.
2. **Margin at divergence (reported):** optionally runs the same probes sequentially (alone) vs
   concurrently (batched) and reports the reference top-2 margin at each first divergent token
   (from server logprobs or an fp32 HF checkpoint via ``--hf-model``). Always stores full token IDs
   and logprobs in ``--out``.

Examples::

  # Text completions server (usmith-serve or vLLM)
  python scripts/batch_consistency.py --url http://127.0.0.1:8000 --batch 4 --out batch_check.json

  # Require first-token top-5 logprobs (e.g. vLLM / logprobs-capable server)
  python scripts/batch_consistency.py --url http://127.0.0.1:8000 --request-logprobs --require-logprobs
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from usmith.batch_consistency import (
    DEFAULT_TIE_THRESHOLD,
    ProbeResult,
    extract_text,
    extract_token_ids,
    extract_top_logprobs,
    hf_margins_at_divergences,
    margin_at_divergence,
    post_json,
    run_http_leak_test,
)

DEFAULT_PROBES = [
    "The capital of France is",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "Explain the difference between a mutex and a semaphore in two sentences.",
    "Trainium is",
    "In 1969, Apollo 11 landed on the Moon and",
    "List three prime numbers greater than one hundred:",
    "SELECT department, COUNT(*) FROM employees GROUP BY",
    "The speed of light in vacuum is approximately",
]

FILLER_SET_A = [
    "Write a long, detailed essay about the history of ocean navigation from ancient Polynesia to GPS:",
    "Count slowly from one to five hundred, writing each number in English words on its own line:",
    "Describe every planet and major moon in the solar system in thorough scientific detail:",
    "Explain how modern compilers perform parsing, type checking, register allocation, and codegen:",
]

FILLER_SET_B = [
    "Compose an extended culinary encyclopedia of breads, cheeses, and fermentation across continents:",
    "Narrate a multi-chapter story set in a mountain observatory during a century-long winter storm:",
    "Summarize the geology, climate, flora, and river basins of every major mountain range on Earth:",
    "Provide a step-by-step treatise on classical counterpoint, harmony, orchestration, and acoustics:",
]


def _make_body(
    prompt: str | list[int],
    *,
    mode: str,
    model: str,
    max_tokens: int,
    request_logprobs: bool,
    top_k: int,
) -> dict[str, Any]:
    if mode == "chat":
        body: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "ignore_eos": True,
            "return_token_ids": True,
        }
        if request_logprobs:
            body["logprobs"] = True
            body["top_logprobs"] = top_k
        return body
    body = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
        "ignore_eos": True,
        "return_token_ids": True,
    }
    if request_logprobs:
        body["logprobs"] = top_k
    return body


def _make_fillers(
    templates: list[str],
    count: int,
    *,
    mode: str,
    model: str,
    filler_tokens: int,
) -> list[dict[str, Any]]:
    return [
        _make_body(
            f"[filler {i}] {templates[i % len(templates)]}",
            mode=mode,
            model=model,
            max_tokens=filler_tokens,
            request_logprobs=False,
            top_k=0,
        )
        for i in range(count)
    ]


def _probe_from_resp(pid: str, resp: dict[str, Any], top_k: int) -> ProbeResult:
    return ProbeResult(
        prompt_id=pid,
        token_ids=extract_token_ids(resp),
        top_logprobs=extract_top_logprobs(resp, top_k=top_k),
        text=extract_text(resp),
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Batch consistency leak test + margin-at-divergence report")
    ap.add_argument("--url", required=True, help="base URL of OpenAI-compatible server (e.g. http://127.0.0.1:8000)")
    ap.add_argument("--mode", choices=["text", "chat"], default="text")
    ap.add_argument("--model", default="usmith")
    ap.add_argument("--batch", type=int, default=4, help="concurrent decode filler requests during leak test")
    ap.add_argument("--probe-tokens", type=int, default=16, help="tokens generated per probe in the leak test")
    ap.add_argument("--filler-tokens", type=int, default=64, help="decode tokens per filler request")
    ap.add_argument("--filler-lead-s", type=float, default=0.05, help="delay after launching fillers before probing")
    ap.add_argument("--top-logprobs", type=int, default=5, help="top-k logprobs to request and compare")
    ap.add_argument("--request-logprobs", action="store_true", help="include logprobs/top_logprobs in probe requests")
    ap.add_argument("--require-logprobs", action="store_true", help="fail if server does not return top_logprobs")
    ap.add_argument("--prompts-json", help="optional JSON list of prompt strings (or token-id lists for text mode)")
    ap.add_argument("--compare-alone", action="store_true", help="also run sequential vs concurrent divergence report")
    ap.add_argument("--compare-tokens", type=int, default=64, help="tokens per prompt for --compare-alone")
    ap.add_argument("--hf-model", help="optional HF checkpoint for fp32 margins at divergence (text mode)")
    ap.add_argument("--tie-threshold", type=float, default=DEFAULT_TIE_THRESHOLD)
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--out", help="write full JSON report (including token_ids and logprobs) to this path")
    a = ap.parse_args(argv)

    raw_prompts: list[Any] = json.loads(Path(a.prompts_json).read_text()) if a.prompts_json else list(DEFAULT_PROBES)
    endpoint = "/v1/chat/completions" if a.mode == "chat" else "/v1/completions"
    probes = [
        (
            f"p{i}",
            _make_body(
                p,
                mode=a.mode,
                model=a.model,
                max_tokens=a.probe_tokens,
                request_logprobs=a.request_logprobs,
                top_k=a.top_logprobs,
            ),
        )
        for i, p in enumerate(raw_prompts)
    ]
    fillers_a = _make_fillers(FILLER_SET_A, a.batch, mode=a.mode, model=a.model, filler_tokens=a.filler_tokens)
    fillers_b = _make_fillers(FILLER_SET_B, a.batch, mode=a.mode, model=a.model, filler_tokens=a.filler_tokens)

    leak = run_http_leak_test(
        a.url,
        endpoint,
        probes,
        fillers_a,
        fillers_b,
        top_k=a.top_logprobs,
        filler_lead_s=a.filler_lead_s,
        timeout=a.timeout,
        require_logprobs=a.require_logprobs,
    )
    report: dict[str, Any] = {"leak": leak}

    if a.compare_alone:
        ep_url = f"{a.url.rstrip('/')}{endpoint}"
        cmp_bodies = [
            (
                f"p{i}",
                _make_body(
                    p,
                    mode=a.mode,
                    model=a.model,
                    max_tokens=a.compare_tokens,
                    request_logprobs=a.request_logprobs,
                    top_k=a.top_logprobs,
                ),
            )
            for i, p in enumerate(raw_prompts)
        ]
        seq = [_probe_from_resp(pid, post_json(ep_url, b, a.timeout), a.top_logprobs) for pid, b in cmp_bodies]
        with ThreadPoolExecutor(max_workers=len(cmp_bodies)) as pool:
            conc = list(
                pool.map(
                    lambda item: _probe_from_resp(item[0], post_json(ep_url, item[1], a.timeout), a.top_logprobs),
                    cmp_bodies,
                )
            )
        ref_margins = None
        if a.hf_model and a.mode == "text":
            from tokenizers import Tokenizer

            tok = Tokenizer.from_file(f"{a.hf_model}/tokenizer.json")
            pids = {
                f"p{i}": (p if isinstance(p, list) else tok.encode(p).ids) for i, p in enumerate(raw_prompts)
            }
            ref_margins = hf_margins_at_divergences(a.hf_model, pids, seq, conc)
        report["divergence"] = margin_at_divergence(seq, conc, ref_margins=ref_margins, tie_threshold=a.tie_threshold)

    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=1))

    print(
        f"LEAK TEST ({leak['mode']}): {'PASS' if leak['passed'] else 'FAIL'} "
        f"({leak['n_probes'] - leak['n_leaked']}/{leak['n_probes']} bit-identical across filler sets)"
    )
    if leak.get("stats_filler_a") or leak.get("stats_filler_b"):
        print(f"  stats A: {leak['stats_filler_a']} | stats B: {leak['stats_filler_b']}")
    for r in leak["rows"]:
        if not r["passed"]:
            print(f"  LEAK {r['prompt_id']}: ids_equal={r['ids_equal']} first_id_diff={r['first_id_diff']} "
                  f"lp_eq={r.get('logprobs_bit_identical')} max_diff={r.get('max_logprob_abs_diff')}")
    if "divergence" in report:
        div = report["divergence"]
        print(
            f"ALONE vs BATCHED: {div['n_identical']}/{div['n_prompts']} identical, "
            f"{div['n_diverged']} diverged (near_tie={div['n_near_tie']}, "
            f"large_margin={div['n_large_margin']}, unknown_margin={div['n_unknown_margin']})"
        )
    sys.exit(0 if leak["passed"] else 1)


if __name__ == "__main__":
    main()
