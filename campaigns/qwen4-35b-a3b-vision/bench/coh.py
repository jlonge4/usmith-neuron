"""Image chat coherence: 8 different 448x448 JPEGs, sequential vs 8 concurrent, greedy.

Checks (issue #39):
- Stores full token IDs (sequential and concurrent) and optional top-k logprobs, not just text.
- Reports margin-at-divergence for every image whose batched tokens differ from sequential.
- ``--leak`` (hard gate): runs each of the 8 image chats next to B running text decode fillers
  under two distinct filler sets (A and B) and requires bit-identical outputs across filler sets.
- Exact usage (completion = max_tokens with ignore_eos, prompt tokens equal) and streamed text
  equality against non-streamed text.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from usmith.batch_consistency import (
    DEFAULT_TIE_THRESHOLD,
    ProbeResult,
    extract_text,
    extract_token_ids,
    extract_top_logprobs,
    margin_at_divergence,
    run_http_leak_test,
)

MAX = 64
OBJ = [
    ("circle", (220, 30, 30)),
    ("square", (30, 160, 40)),
    ("triangle", (30, 60, 220)),
    ("star", (240, 200, 0)),
    ("circle", (250, 140, 0)),
    ("square", (130, 30, 160)),
    ("triangle", (0, 170, 170)),
    ("text", (0, 0, 0)),
]

FILLERS_A = [
    "Write a long, detailed history of maritime navigation and cartography.",
    "Count slowly in English words from one to three hundred, one per line.",
    "Describe the moons of Jupiter and Saturn in thorough scientific detail.",
    "Explain compiler lexing, parsing, SSA optimization, and register allocation.",
]
FILLERS_B = [
    "Compose an extended guide to traditional breads and cheeses around the world.",
    "Tell a detailed story about a winter storm at a remote mountain observatory.",
    "Describe the geology, climate, and wildlife of the world's largest river basins.",
    "Give a thorough introduction to classical harmony, counterpoint, and orchestration.",
]


def image(k: int) -> str:
    shape, col = OBJ[k]
    im = Image.new("RGB", (448, 448), (245, 245, 245) if k % 2 else (200, 220, 245))
    d = ImageDraw.Draw(im)
    if shape == "circle":
        d.ellipse([104, 104, 344, 344], fill=col)
    elif shape == "square":
        d.rectangle([114, 114, 334, 334], fill=col)
    elif shape == "triangle":
        d.polygon([(224, 80), (380, 360), (68, 360)], fill=col)
    elif shape == "star":
        import math

        pts = [
            (
                224 + (150 if i % 2 == 0 else 60) * math.cos(-math.pi / 2 + i * math.pi / 5),
                224 + (150 if i % 2 == 0 else 60) * math.sin(-math.pi / 2 + i * math.pi / 5),
            )
            for i in range(10)
        ]
        d.polygon(pts, fill=col)
    else:
        d.text((224, 224), "HELLO", fill=col, font=ImageFont.load_default(size=80), anchor="mm")
    b = io.BytesIO()
    im.save(b, "JPEG", quality=90)
    return base64.b64encode(b.getvalue()).decode()


def body(imgs: list[str], k: int, stream: bool, max_tokens: int = MAX, request_logprobs: bool = False,
         top_k: int = 5) -> dict[str, Any]:
    req: dict[str, Any] = {
        "model": "qwen4",
        "max_tokens": max_tokens,
        "temperature": 0,
        "ignore_eos": True,
        "stream": stream,
        "return_token_ids": True,
        "stream_options": {"include_usage": True},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + imgs[k]}},
                    {"type": "text", "text": "Describe this image in one sentence."},
                ],
            }
        ],
    }
    if request_logprobs and not stream:
        req["logprobs"] = True
        req["top_logprobs"] = top_k
    return req


def text_filler(prompt: str, max_tokens: int) -> dict[str, Any]:
    return {
        "model": "qwen4",
        "max_tokens": max_tokens,
        "temperature": 0,
        "ignore_eos": True,
        "stream": False,
        "return_token_ids": True,
        "messages": [{"role": "user", "content": prompt}],
    }


def post(url: str, b: dict[str, Any]) -> dict[str, Any]:
    req = urllib.request.Request(url, json.dumps(b).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        if not b["stream"]:
            return json.loads(r.read())
        text, usage = [], None
        for line in r:
            line = line.decode().strip()
            if line.startswith("data: ") and line != "data: [DONE]":
                d = json.loads(line[6:])
                if d.get("choices"):
                    dl = d["choices"][0]["delta"]
                    text.append((dl.get("reasoning_content") or "") + "\x00" + (dl.get("content") or ""))
                elif d.get("usage"):
                    usage = d["usage"]
        r_, c_ = "", ""
        for t in text:
            a, b2 = t.split("\x00")
            r_ += a
            c_ += b2
        return {"reasoning": r_, "content": c_, "usage": usage}


def run_check(
    port: int,
    out_path: str,
    mode: str = "conc",
    *,
    leak: bool = True,
    filler_batch: int = 4,
    filler_tokens: int = 64,
    leak_probe_tokens: int = 16,
    request_logprobs: bool = False,
    require_logprobs: bool = False,
    top_k: int = 5,
    tie_threshold: float = DEFAULT_TIE_THRESHOLD,
) -> dict[str, Any]:
    base_url = f"http://127.0.0.1:{port}"
    url = f"{base_url}/v1/chat/completions"
    imgs = [image(k) for k in range(8)]
    seq = [post(url, body(imgs, k, False, MAX, request_logprobs, top_k)) for k in range(8)]
    with ThreadPoolExecutor(8) as ex:
        conc = list(ex.map(lambda k: post(url, body(imgs, k, False, MAX, request_logprobs, top_k)), range(8)))
    if mode == "seq":
        strm = [post(url, body(imgs, k, True, MAX)) for k in range(8)]
    else:
        with ThreadPoolExecutor(8) as ex:
            strm = list(ex.map(lambda k: post(url, body(imgs, k, True, MAX)), range(8)))

    seq_probes = [
        ProbeResult(f"img{k}_{OBJ[k][0]}", extract_token_ids(seq[k]), extract_top_logprobs(seq[k], top_k),
                    extract_text(seq[k]))
        for k in range(8)
    ]
    conc_probes = [
        ProbeResult(f"img{k}_{OBJ[k][0]}", extract_token_ids(conc[k]), extract_top_logprobs(conc[k], top_k),
                    extract_text(conc[k]))
        for k in range(8)
    ]
    div = margin_at_divergence(seq_probes, conc_probes, tie_threshold=tie_threshold)

    rows, ok = [], True
    for k in range(8):
        s, c, st, dr = seq[k], conc[k], strm[k], div["rows"][k]
        ids_eq = dr["identical"]
        usage_ok = s["usage"] == c["usage"] == st["usage"] and s["usage"]["completion_tokens"] == MAX
        m = (s if mode == "seq" else c)["choices"][0]["message"]
        stream_eq = st["content"] == m["content"] and st["reasoning"].strip() == (m.get("reasoning_content") or "")
        ok &= ids_eq and usage_ok and stream_eq
        row: dict[str, Any] = {
            "image": k,
            "object": OBJ[k][0],
            "ids_equal": ids_eq,
            "first_diff": dr["first_diff"],
            "top2_margin": dr.get("top2_margin"),
            "ref_minus_cand_margin": dr.get("ref_minus_cand_margin"),
            "classification": dr.get("classification"),
            "seq_token_ids": seq_probes[k].token_ids,
            "conc_token_ids": conc_probes[k].token_ids,
            "usage_ok": usage_ok,
            "usage": s["usage"],
            "stream_equal": stream_eq,
            "reasoning": (s["choices"][0]["message"].get("reasoning_content") or "")[:200],
            **(
                {}
                if stream_eq
                else {"stream_text": [st["reasoning"], st["content"]], "ref_text": [m.get("reasoning_content"), m["content"]]}
            ),
        }
        if seq_probes[k].top_logprobs is not None:
            row["seq_top_logprobs"] = [[list(p) for p in pos] for pos in seq_probes[k].top_logprobs]
        if conc_probes[k].top_logprobs is not None:
            row["conc_top_logprobs"] = [[list(p) for p in pos] for pos in conc_probes[k].top_logprobs]
        rows.append(row)

    leak_report = None
    if leak:
        probes = [
            (f"img{k}_{OBJ[k][0]}", body(imgs, k, False, leak_probe_tokens, request_logprobs, top_k))
            for k in range(8)
        ]
        fa = [text_filler(f"[A{i}] {FILLERS_A[i % len(FILLERS_A)]}", filler_tokens) for i in range(filler_batch)]
        fb = [text_filler(f"[B{i}] {FILLERS_B[i % len(FILLERS_B)]}", filler_tokens) for i in range(filler_batch)]
        leak_report = run_http_leak_test(
            base_url,
            "/v1/chat/completions",
            probes,
            fa,
            fb,
            top_k=top_k,
            require_logprobs=require_logprobs,
        )

    result: dict[str, Any] = {
        "max_tokens": MAX,
        "all_ok": ok,
        "divergence": div,
        "leak": leak_report,
        "rows": rows,
    }
    with open(out_path, "w") as f:
        json.dump(result, f, indent=1)
    for r in rows:
        print(
            r["image"],
            r["object"],
            "ids",
            r["ids_equal"],
            "first_diff",
            r["first_diff"],
            "margin",
            r["top2_margin"],
            r["classification"] or "",
            "usage",
            r["usage_ok"],
            r["usage"]["prompt_tokens"],
            "stream",
            r["stream_equal"],
            "|",
            r["reasoning"][:90].replace("\n", " "),
        )
    if leak_report is not None:
        print(
            f"LEAK ({leak_report['mode']}): {'PASS' if leak_report['passed'] else 'FAIL'} "
            f"({leak_report['n_probes'] - leak_report['n_leaked']}/{leak_report['n_probes']})"
        )
    print("COH", "PASS" if ok else "FAIL")
    return result


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Qwen4 vision coherence + leak test + margin-at-divergence")
    ap.add_argument("port", type=int)
    ap.add_argument("out")
    ap.add_argument("mode", nargs="?", default="conc", choices=["conc", "seq"])
    ap.add_argument("--no-leak", action="store_true", help="skip the two-filler-set leak gate")
    ap.add_argument("--batch", type=int, default=4, help="concurrent decode fillers for the leak test")
    ap.add_argument("--filler-tokens", type=int, default=64)
    ap.add_argument("--leak-probe-tokens", type=int, default=16)
    ap.add_argument("--request-logprobs", action="store_true")
    ap.add_argument("--require-logprobs", action="store_true")
    ap.add_argument("--top-logprobs", type=int, default=5)
    ap.add_argument("--tie-threshold", type=float, default=DEFAULT_TIE_THRESHOLD)
    a = ap.parse_args(argv)
    res = run_check(
        a.port,
        a.out,
        a.mode,
        leak=not a.no_leak,
        filler_batch=a.batch,
        filler_tokens=a.filler_tokens,
        leak_probe_tokens=a.leak_probe_tokens,
        request_logprobs=a.request_logprobs,
        require_logprobs=a.require_logprobs,
        top_k=a.top_logprobs,
        tie_threshold=a.tie_threshold,
    )
    if res["leak"] is not None and not res["leak"]["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
