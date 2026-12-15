"""CPU discrete-event simulator of usmith-serve's step policy (`Engine::step`).

Ported from neuron-sched-lab (`usmith/usmith_sim.py`) and parameterized by
``ServingLaw`` so it covers both dense (Qwen3-8B) and MoE (Qwen3.6-35B-A3B,
with ``chunk_fixed_ms``) deployments before spending Trainium compile/bench time.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import deque
from dataclasses import dataclass, field

from .serving_law import PRESETS, ServingLaw

DEFAULT_PREFILL_BUCKETS = (256, 1024, 2048, 3584, 4096)


@dataclass
class SimCost:
    law: ServingLaw
    decode_buckets: tuple[int, ...] = (1, 8)
    prefill_buckets: tuple[int, ...] = DEFAULT_PREFILL_BUCKETS
    # Decode-row buckets of the deployed mixed NEFFs; None = one mixed NEFF at the largest decode bucket
    mixed_buckets: tuple[int, ...] | None = None

    def decode(self, rows: int) -> float:
        b = next((b for b in self.decode_buckets if b >= rows), self.decode_buckets[-1])
        return self.law.t(b)

    def mixed(self, chunk: int, prior: int, rows: int | None = None) -> float:
        # Decode rows are padded to the smallest mixed bucket that holds them (the largest decode bucket
        # when only one mixed NEFF is deployed); the step pays E_active(B + chunk) once
        buckets = self.mixed_buckets or (self.decode_buckets[-1],)
        b = next((b for b in buckets if rows is not None and b >= rows), buckets[-1])
        return self.law.step_mixed_ms(b, chunk, prior)

    def prefill(self, bucket: int, prior: int) -> float:
        # Prefill-only step (b=0): base dense weights (alpha) + E_active(bucket) + chunk cost
        return self.law.alpha + self.law.g(bucket, prior, b=0)


@dataclass
class Req:
    rid: int
    prompt: int
    out: int
    sent: float = 0.0
    prefilled: int = 0
    tokens: list[float] = field(default_factory=list)


def simulate(reqs: list[Req], *, chunk: int = 256, multi_prefill: bool = False,
             max_running: int = 8, cost: SimCost | None = None,
             concurrency: int | None = None) -> tuple[list[Req], list[tuple[str, float]]]:
    """Run closed-loop (``concurrency`` set) or open-loop (using ``req.sent``) simulation."""
    cost = cost or SimCost(PRESETS["qwen3-8b-dc"], decode_buckets=(1, max_running))
    pending = deque(sorted(reqs, key=lambda r: r.sent)) if concurrency is None else deque(reqs)
    waiting: deque[Req] = deque()
    running: list[Req] = []
    done: list[Req] = []
    steps: list[tuple[str, float]] = []
    now = 0.0
    if concurrency:
        for _ in range(min(concurrency, len(pending))):
            r = pending.popleft()
            r.sent = now
            waiting.append(r)
    while pending or waiting or running:
        if concurrency is None:
            while pending and pending[0].sent <= now:
                waiting.append(pending.popleft())
            if not waiting and not running:
                now = pending[0].sent
                continue
        slots = max_running - len(running)
        picks: list[tuple[Req, int]] = []
        if waiting and slots > 0:
            cand = list(waiting)[: (slots if multi_prefill else 1)]
            if running and cost.law.mixed is not None:
                budget = chunk
                for r in cand:
                    n = min(r.prompt - r.prefilled, budget)
                    if n <= 0:
                        break
                    picks.append((r, n))
                    budget -= n
                total = sum(n for _, n in picks)
                dt = cost.mixed(total, picks[0][0].prefilled, rows=len(running))
                kind = "mixed"
            else:
                total = 0
                max_pb = cost.prefill_buckets[-1]
                for r in cand:
                    n = min(r.prompt - r.prefilled, max_pb - total)
                    if n <= 0:
                        break
                    picks.append((r, n))
                    total += n
                b = next((b for b in cost.prefill_buckets if b >= total), max_pb)
                dt = cost.prefill(b, picks[0][0].prefilled)
                kind = "prefill"
        else:
            dt = cost.decode(len(running))
            kind = "decode"
        now += dt
        steps.append((kind, dt))
        if kind != "prefill":
            for r in running:
                r.tokens.append(now)
        joined = []
        for r, n in picks:
            r.prefilled += n
            if r.prefilled >= r.prompt:
                r.tokens.append(now)
                joined.append(r)
        for r in joined:
            waiting.remove(r)
        still = []
        for r in running + joined:
            if len(r.tokens) >= r.out:
                done.append(r)
                if concurrency and pending:
                    nr = pending.popleft()
                    nr.sent = now
                    waiting.append(nr)
            else:
                still.append(r)
        running = still
    return done, steps


def pct(xs: list[float], p: float) -> float:
    s = sorted(xs)
    k = (len(s) - 1) * p / 100.0
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def summarize(done: list[Req]) -> dict[str, float]:
    ttft = [r.tokens[0] - r.sent for r in done]
    tpot = [(r.tokens[-1] - r.tokens[0]) / (len(r.tokens) - 1) for r in done if len(r.tokens) > 1]
    itl = [b - a for r in done for a, b in zip(r.tokens, r.tokens[1:])]
    span = (max(r.tokens[-1] for r in done) - min(r.sent for r in done)) / 1e3
    return {
        "requests": float(len(done)),
        "ttft_p50_ms": round(statistics.median(ttft), 2),
        "ttft_p90_ms": round(pct(ttft, 90), 2),
        "tpot_p50_ms": round(statistics.median(tpot), 2),
        "tpot_p90_ms": round(pct(tpot, 90), 2),
        "itl_p90_ms": round(pct(itl, 90), 2),
        "itl_p99_ms": round(pct(itl, 99), 2),
        "output_tok_s": round(sum(len(r.tokens) for r in done) / span, 2),
    }


def closed_loop(n: int, isl: int, osl: int, range_ratio: float = 0.0, seed: int = 0) -> list[Req]:
    rng = random.Random(seed)

    def j(x: int) -> int:
        return max(1, round(x * rng.uniform(1 - range_ratio, 1 + range_ratio)))

    return [Req(i, j(isl), j(osl)) for i in range(n)]


def open_loop(rate_per_s: float, duration_s: float, isl_mean: int, osl_mean: int,
              seed: int = 0, isl_max: int = 3500) -> list[Req]:
    rng = random.Random(seed)
    t, out = 0.0, []
    while t < duration_s * 1e3:
        t += rng.expovariate(rate_per_s) * 1e3
        isl = min(isl_max, max(16, int(rng.lognormvariate(0, 0.6) * isl_mean)))
        osl = max(8, int(rng.lognormvariate(0, 0.5) * osl_mean))
        out.append(Req(len(out), isl, osl, sent=t))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="usmith sweep", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=sorted(PRESETS), default="qwen3-8b-dc")
    ap.add_argument("--chunks", type=int, nargs="+", default=[256, 512])
    ap.add_argument("--max-running", type=int, nargs="+", default=[8, 16])
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--requests", type=int, default=64)
    ap.add_argument("--isl", type=int, default=1024)
    ap.add_argument("--osl", type=int, default=256)
    ap.add_argument("--chunk-fixed-ms", type=float, default=None)
    ap.add_argument("--range-ratio", type=float, default=0.0,
                    help="prompt/output length spread, as in `vllm bench serve --random-range-ratio` (default 0)")
    ap.add_argument("--decode-buckets", type=int, nargs="+", default=None,
                    help="decode buckets the deployed manifest serves (default: 1 and --max-running)")
    ap.add_argument("--mixed-buckets", type=int, nargs="+", default=None,
                    help="decode-row buckets of the deployed mixed NEFFs (default: the largest decode bucket)")
    ap.add_argument("--prefill-buckets", type=int, nargs="+", default=list(DEFAULT_PREFILL_BUCKETS),
                    help="prefill-only buckets the deployed manifest serves")
    a = ap.parse_args(argv)
    law = PRESETS[a.preset]
    if a.chunk_fixed_ms is not None:
        law = law.model_copy(update={"chunk_fixed_ms": a.chunk_fixed_ms})
    rows = []
    for mr in a.max_running:
        for ch in a.chunks:
            reqs = closed_loop(a.requests, a.isl, a.osl, range_ratio=a.range_ratio)
            dec = tuple(sorted(a.decode_buckets)) if a.decode_buckets else (1, mr)
            mix = tuple(sorted(a.mixed_buckets)) if a.mixed_buckets else None
            cost = SimCost(law, decode_buckets=dec, prefill_buckets=tuple(sorted(a.prefill_buckets)),
                           mixed_buckets=mix)
            done, _ = simulate(reqs, chunk=ch, max_running=mr, cost=cost, concurrency=a.concurrency)
            rows.append({"max_running": mr, "chunk": ch, **summarize(done)})
    print(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    main()
