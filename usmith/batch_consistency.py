"""Batch consistency checks: filler-set leak gate and margin-at-divergence report (issue #39).

Counting identical greedy sequences alone vs concurrent cannot separate bf16 near-tie rounding from
real cross-row leakage (KV slots, state slots, row padding). This module provides two checks:

1. **Leak test (hard gate):** run each probe prompt next to B running decode fillers under two
   distinct filler sets (A and B). With everything about the probe fixed and only the co-scheduled
   decode rows changed, the probe's first-token top-k logprobs (when the server returns them) or
   generated token IDs (on argmax-only servers like ``usmith-serve``) must be **bit-identical**
   between filler sets A and B.
2. **Margin at divergence (reported):** for each sequence that diverges between reference (alone)
   and candidate (batched), report the reference's top-2 margin (and ref-vs-cand margin when
   available) at the first divergent token. Margins <= ``tie_threshold`` (default 0.25, ~1-2 bf16
   ULPs) are near-ties; larger margins indicate a real numerical or isolation bug.
"""
from __future__ import annotations

import json
import math
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

DEFAULT_TIE_THRESHOLD = 0.25  # ~1-2 bf16 ULPs on typical logit magnitudes


def _float_bits_equal(a: float, b: float) -> bool:
    """Bit-identical float equality (rejects NaN, distinguishes -0.0 and +0.0, exact IEEE-754)."""
    if math.isnan(a) or math.isnan(b):
        return False
    return a == b and math.copysign(1.0, a) == math.copysign(1.0, b)


def extract_top_logprobs(resp: dict[str, Any], top_k: int = 5) -> list[list[tuple[str, float]]] | None:
    """Extract per-position sorted top-k ``(token_key, logprob)`` lists from an OpenAI completion or
    chat-completion response, or ``None`` if the response carries no logprobs."""
    choices = resp.get("choices") or []
    if not choices:
        return None
    lp = choices[0].get("logprobs")
    if not lp:
        return None
    # /v1/completions format: {"top_logprobs": [{tok: float, ...}, ...]}
    if isinstance(lp, dict) and "top_logprobs" in lp and isinstance(lp["top_logprobs"], list):
        out: list[list[tuple[str, float]]] = []
        for pos in lp["top_logprobs"]:
            if not isinstance(pos, dict):
                return None
            items = sorted(((str(k), float(v)) for k, v in pos.items()), key=lambda kv: (-kv[1], kv[0]))[:top_k]
            out.append(items)
        return out
    # /v1/chat/completions format: {"content": [{"top_logprobs": [{"token": ..., "logprob": ...}]}]}
    if isinstance(lp, dict) and isinstance(lp.get("content"), list):
        out = []
        for entry in lp["content"]:
            tops = entry.get("top_logprobs")
            if not isinstance(tops, list):
                return None
            items = sorted(
                ((str(t["token"]), float(t["logprob"])) for t in tops),
                key=lambda kv: (-kv[1], kv[0]),
            )[:top_k]
            out.append(items)
        return out
    return None


def extract_token_ids(resp: dict[str, Any]) -> list[int]:
    """Extract ``choices[0].token_ids`` from a ``usmith-serve`` / vLLM response (empty list if absent)."""
    choices = resp.get("choices") or []
    if not choices:
        return []
    ids = choices[0].get("token_ids")
    return [int(x) for x in ids] if isinstance(ids, list) else []


def extract_text(resp: dict[str, Any]) -> str:
    """Extract generated text (completion text or chat reasoning + content) for display only."""
    choices = resp.get("choices") or []
    if not choices:
        return ""
    c0 = choices[0]
    if "text" in c0:
        return str(c0["text"] or "")
    msg = c0.get("message") or {}
    return str(msg.get("reasoning_content") or "") + str(msg.get("content") or "")


@dataclass
class ProbeResult:
    """Stored outcome of one probe run: always keeps token IDs and top-k logprobs, not just text."""

    prompt_id: str
    token_ids: list[int]
    top_logprobs: list[list[tuple[str, float]]] | None = None
    text: str = ""

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"prompt_id": self.prompt_id, "token_ids": self.token_ids}
        if self.top_logprobs is not None:
            d["top_logprobs"] = [[list(pair) for pair in pos] for pos in self.top_logprobs]
        if self.text:
            d["text"] = self.text
        return d


def _first_pos_logprobs_equal(
    a: list[list[tuple[str, float]]], b: list[list[tuple[str, float]]], top_k: int
) -> tuple[bool, float]:
    """Compare first-token top-k ``(token, logprob)`` pairs bit-identically. Returns (equal, max_abs_diff)."""
    if not a or not b:
        return False, float("inf")
    pa, pb = a[0][:top_k], b[0][:top_k]
    if len(pa) != len(pb) or not pa:
        return False, float("inf")
    max_diff = 0.0
    for (ta, va), (tb, vb) in zip(pa, pb):
        if ta != tb or not _float_bits_equal(va, vb):
            diff = abs(va - vb) if ta == tb else float("inf")
            max_diff = max(max_diff, diff)
            return False, max_diff
    return True, 0.0


def check_leak(
    filler_a: list[ProbeResult],
    filler_b: list[ProbeResult],
    top_k: int = 5,
    require_logprobs: bool = False,
) -> dict[str, Any]:
    """Hard gate: compare probe outputs run next to filler set A vs filler set B.

    When every probe carries first-token ``top_logprobs``, requires bit-identical top-``top_k``
    ``(token, logprob)`` pairs (and identical ``token_ids`` when present). Otherwise compares
    ``token_ids`` bit-identically and marks ``mode = "token_ids"`` (or fails if
    ``require_logprobs=True``).
    """
    if len(filler_a) != len(filler_b) or not filler_a:
        raise ValueError(f"filler_a ({len(filler_a)}) and filler_b ({len(filler_b)}) must be non-empty and equal length")
    have_lp = all(r.top_logprobs and r.top_logprobs[0] for r in filler_a) and all(
        r.top_logprobs and r.top_logprobs[0] for r in filler_b
    )
    if require_logprobs and not have_lp:
        return {
            "passed": False,
            "mode": "missing_logprobs",
            "reason": "require_logprobs=True but responses did not include first-token top_logprobs",
            "n_probes": len(filler_a),
            "n_leaked": len(filler_a),
            "rows": [],
        }

    mode = "logprobs" if have_lp else "token_ids"
    rows: list[dict[str, Any]] = []
    n_leaked = 0
    for ra, rb in zip(filler_a, filler_b):
        if ra.prompt_id != rb.prompt_id:
            raise ValueError(f"prompt_id mismatch: {ra.prompt_id!r} vs {rb.prompt_id!r}")
        ids_eq = ra.token_ids == rb.token_ids
        first_id_diff = next((i for i, (x, y) in enumerate(zip(ra.token_ids, rb.token_ids)) if x != y), None)
        if first_id_diff is None and len(ra.token_ids) != len(rb.token_ids):
            first_id_diff = min(len(ra.token_ids), len(rb.token_ids))
        row: dict[str, Any] = {
            "prompt_id": ra.prompt_id,
            "ids_equal": ids_eq,
            "first_id_diff": first_id_diff,
            "filler_a": ra.to_dict(),
            "filler_b": rb.to_dict(),
        }
        if have_lp:
            assert ra.top_logprobs is not None and rb.top_logprobs is not None
            lp_eq, max_diff = _first_pos_logprobs_equal(ra.top_logprobs, rb.top_logprobs, top_k)
            ok = lp_eq and (ids_eq if (ra.token_ids or rb.token_ids) else True)
            row["logprobs_bit_identical"] = lp_eq
            row["max_logprob_abs_diff"] = None if math.isinf(max_diff) else max_diff
        else:
            if not ra.token_ids and not rb.token_ids:
                raise ValueError(f"probe {ra.prompt_id!r} has neither logprobs nor token_ids")
            ok = ids_eq
        row["passed"] = ok
        if not ok:
            n_leaked += 1
        rows.append(row)

    return {
        "passed": n_leaked == 0,
        "mode": mode,
        "top_k": top_k if have_lp else None,
        "n_probes": len(filler_a),
        "n_leaked": n_leaked,
        "rows": rows,
    }


def _margin_from_top_logprobs(
    pos_top: list[tuple[str, float]],
    cand_key: str | None = None,
) -> tuple[float | None, float | None]:
    """Return ``(top1_minus_top2, ref_minus_cand)`` from one position's sorted ``(key, logprob)`` list."""
    if len(pos_top) < 2:
        return None, None
    top2_margin = float(pos_top[0][1] - pos_top[1][1])
    ref_minus_cand = None
    if cand_key is not None:
        by_key = dict(pos_top)
        if cand_key in by_key:
            ref_minus_cand = float(pos_top[0][1] - by_key[cand_key])
    return top2_margin, ref_minus_cand


def margin_at_divergence(
    ref_results: list[ProbeResult],
    cand_results: list[ProbeResult],
    ref_margins: dict[tuple[str, int], tuple[float, float | None]] | None = None,
    tie_threshold: float = DEFAULT_TIE_THRESHOLD,
) -> dict[str, Any]:
    """Report first-divergence position and reference top-2 margin for every pair of sequences.

    ``ref_margins`` optionally supplies ``(prompt_id, pos) -> (top1_top2_margin, ref_minus_cand)``
    (e.g. from an fp32 HF forward pass when the server does not return logprobs). Otherwise, if
    ``ref_results[i].top_logprobs`` covers ``first_diff``, the top-2 margin is read directly from it.
    """
    if len(ref_results) != len(cand_results):
        raise ValueError(f"ref ({len(ref_results)}) and cand ({len(cand_results)}) length mismatch")
    rows: list[dict[str, Any]] = []
    n_diverged = 0
    n_near_tie = 0
    n_large_margin = 0
    n_unknown_margin = 0

    for ref, cand in zip(ref_results, cand_results):
        if ref.prompt_id != cand.prompt_id:
            raise ValueError(f"prompt_id mismatch: {ref.prompt_id!r} vs {cand.prompt_id!r}")
        first = next((i for i, (a, b) in enumerate(zip(ref.token_ids, cand.token_ids)) if a != b), None)
        if first is None and len(ref.token_ids) != len(cand.token_ids):
            first = min(len(ref.token_ids), len(cand.token_ids))

        row: dict[str, Any] = {
            "prompt_id": ref.prompt_id,
            "identical": first is None,
            "first_diff": first,
            "ref_token_ids": ref.token_ids,
            "cand_token_ids": cand.token_ids,
        }
        if ref.top_logprobs is not None:
            row["ref_top_logprobs"] = [[list(p) for p in pos] for pos in ref.top_logprobs]
        if cand.top_logprobs is not None:
            row["cand_top_logprobs"] = [[list(p) for p in pos] for pos in cand.top_logprobs]

        if first is not None:
            n_diverged += 1
            ref_tok = ref.token_ids[first] if first < len(ref.token_ids) else None
            cand_tok = cand.token_ids[first] if first < len(cand.token_ids) else None
            row["ref_token"] = ref_tok
            row["cand_token"] = cand_tok
            top2_margin: float | None = None
            ref_cand_margin: float | None = None
            if ref_margins and (ref.prompt_id, first) in ref_margins:
                top2_margin, ref_cand_margin = ref_margins[(ref.prompt_id, first)]
            elif ref.top_logprobs is not None and first < len(ref.top_logprobs):
                cand_key = str(cand_tok) if cand_tok is not None else None
                top2_margin, ref_cand_margin = _margin_from_top_logprobs(ref.top_logprobs[first], cand_key)
            row["top2_margin"] = top2_margin
            row["ref_minus_cand_margin"] = ref_cand_margin
            if top2_margin is None:
                row["classification"] = "unknown_margin"
                n_unknown_margin += 1
            elif top2_margin <= tie_threshold:
                row["classification"] = "near_tie"
                n_near_tie += 1
            else:
                row["classification"] = "large_margin"
                n_large_margin += 1
        rows.append(row)

    return {
        "n_prompts": len(ref_results),
        "n_identical": len(ref_results) - n_diverged,
        "n_diverged": n_diverged,
        "n_near_tie": n_near_tie,
        "n_large_margin": n_large_margin,
        "n_unknown_margin": n_unknown_margin,
        "tie_threshold": tie_threshold,
        "rows": rows,
    }


def hf_margins_at_divergences(
    model_path: str,
    prompt_ids_by_id: dict[str, list[int]],
    ref_results: list[ProbeResult],
    cand_results: list[ProbeResult],
) -> dict[tuple[str, int], tuple[float, float | None]]:
    """Compute fp32 reference logprob margins ``(top1 - top2, ref - cand)`` at each first divergence
    using a HuggingFace checkpoint (same lazy torch/transformers pattern as ``scripts/logit_gate.py``)."""
    import torch
    from transformers import AutoModelForCausalLM

    needed: list[tuple[ProbeResult, ProbeResult, int]] = []
    for ref, cand in zip(ref_results, cand_results):
        first = next((i for i, (a, b) in enumerate(zip(ref.token_ids, cand.token_ids)) if a != b), None)
        if first is not None and ref.prompt_id in prompt_ids_by_id:
            needed.append((ref, cand, first))
    if not needed:
        return {}
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float32)
    model.eval()
    margins: dict[tuple[str, int], tuple[float, float | None]] = {}
    with torch.no_grad():
        for ref, cand, pos in needed:
            prefix = prompt_ids_by_id[ref.prompt_id] + ref.token_ids[:pos]
            logits = model(torch.tensor([prefix])).logits[0, -1]
            logp = torch.log_softmax(logits, dim=-1)
            top2 = torch.topk(logp, 2).values
            top2_gap = float((top2[0] - top2[1]).item())
            ref_tok, cand_tok = ref.token_ids[pos], cand.token_ids[pos]
            rc_gap = float((logp[ref_tok] - logp[cand_tok]).item())
            margins[(ref.prompt_id, pos)] = (top2_gap, rc_gap)
    return margins


# ------------------------------------------------------------------ HTTP driver
def post_json(url: str, body: dict[str, Any], timeout: float = 600.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def get_stats(base_url: str, timeout: float = 10.0) -> dict[str, Any] | None:
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/stats", timeout=timeout) as resp:
            return json.loads(resp.read())
    except (urllib.error.URLError, OSError, json.JSONDecodeError):
        return None


def _stats_delta(before: dict[str, Any] | None, after: dict[str, Any] | None) -> dict[str, int]:
    if before is None or after is None:
        return {}
    out: dict[str, int] = {}
    for phase in ("prefill", "decode", "mixed"):
        b = int((before.get(phase) or {}).get("steps", 0))
        a = int((after.get(phase) or {}).get("steps", 0))
        out[f"{phase}_steps"] = a - b
    return out


def _run_with_fillers(
    endpoint_url: str,
    base_url: str,
    probes: list[tuple[str, dict[str, Any]]],
    fillers: list[dict[str, Any]],
    top_k: int,
    filler_lead_s: float,
    timeout: float,
    post_fn: Callable[[str, dict[str, Any], float], dict[str, Any]] = post_json,
) -> tuple[list[ProbeResult], dict[str, int]]:
    """Run ``fillers`` concurrently in background threads while firing ``probes`` so each probe
    shares mixed/batched steps with active decode rows."""
    stats_before = get_stats(base_url)
    results: list[ProbeResult] = []
    with ThreadPoolExecutor(max_workers=len(fillers) + 1) as pool:
        filler_futs = [pool.submit(post_fn, endpoint_url, fb, timeout) for fb in fillers]
        if filler_lead_s > 0:
            time.sleep(filler_lead_s)
        for pid, body in probes:
            resp = post_fn(endpoint_url, body, timeout)
            results.append(
                ProbeResult(
                    prompt_id=pid,
                    token_ids=extract_token_ids(resp),
                    top_logprobs=extract_top_logprobs(resp, top_k=top_k),
                    text=extract_text(resp),
                )
            )
        for f in filler_futs:
            f.result()
    stats_after = get_stats(base_url)
    return results, _stats_delta(stats_before, stats_after)


def run_http_leak_test(
    base_url: str,
    endpoint_path: str,
    probes: list[tuple[str, dict[str, Any]]],
    fillers_a: list[dict[str, Any]],
    fillers_b: list[dict[str, Any]],
    top_k: int = 5,
    filler_lead_s: float = 0.05,
    timeout: float = 600.0,
    require_logprobs: bool = False,
    post_fn: Callable[[str, dict[str, Any], float], dict[str, Any]] = post_json,
) -> dict[str, Any]:
    """Run ``probes`` next to ``fillers_a``, then next to ``fillers_b``, and judge bit-identical
    first-token top-k logprobs (or token IDs on argmax-only servers)."""
    endpoint_url = f"{base_url.rstrip('/')}/{endpoint_path.lstrip('/')}"
    res_a, stats_a = _run_with_fillers(
        endpoint_url, base_url, probes, fillers_a, top_k, filler_lead_s, timeout, post_fn
    )
    res_b, stats_b = _run_with_fillers(
        endpoint_url, base_url, probes, fillers_b, top_k, filler_lead_s, timeout, post_fn
    )
    verdict = check_leak(res_a, res_b, top_k=top_k, require_logprobs=require_logprobs)
    verdict["stats_filler_a"] = stats_a
    verdict["stats_filler_b"] = stats_b
    return verdict
