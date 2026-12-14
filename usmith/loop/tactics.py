"""The optimization log (TACTICS.md + tactics.jsonl).

Every direction the agents try is recorded -- kept or dropped -- with its
measured effect and the lesson. Later proposals (and later campaigns) read the
log to reuse what worked and avoid what failed. The markdown is for humans and
agents; the JSONL is for search and plots.

Categories follow µSmith's four classes:
  kernel      inside one kernel (algorithm, tiles, engine balance, layouts)
  between     kernel boundaries (fusion, schedule/runtime edges, collectives in compute)
  deployment  parallelism, prefill/decode split, buckets
  serving     scheduling, caching, runtime/front end, speculation
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
from pathlib import Path

from ..schemas import GateReceipt, TacticEntry

CATEGORIES = ("kernel", "between", "deployment", "serving")
OUTCOMES = ("kept", "dropped", "reverted", "inconclusive")
# All four categories move step or serving latency: a kept entry must carry a prediction (W/Q or usmith law).
PREDICTED = ("kernel", "between", "deployment", "serving")
GAP_WARN = 2.0  # predicted / floor above this prints a warning: name the Q term that the floor does not see


def _verify_gate_receipt(gate_file: str | Path) -> str:
    p = Path(gate_file)
    if not p.exists():
        raise ValueError(f"gate receipt not found: {p}")
    receipt = GateReceipt.from_json(p)
    if not receipt.passed:
        failed = [r.name for r in receipt.results if not r.ok]
        raise ValueError(f"gate receipt {p} did not pass (failed: {failed})")
    return str(gate_file)


def prediction_problems(*, category: str, outcome: str, predicted_ms: float | None, floor_ms: float | None,
                        basis: str, correctness_only: str) -> list[str]:
    """Why an entry may not be recorded as given (empty when it may).

    A kept kernel, between or deployment change must state a predicted step time, the floor it is
    compared with (usmith entitle), and the basis: how the code as called moves bytes and FLOPs (tiles,
    calls per step, re-reads). The alternative is --correctness-only with the reason, for changes that
    do not alter step time (a lint, a reference fix)."""
    if category not in PREDICTED or outcome != "kept":
        return []
    if correctness_only:
        if predicted_ms is not None or floor_ms is not None:
            return [("--correctness-only and a prediction are exclusive: a change that moves step time is not "
                     "correctness-only")]
        return []
    missing = [n for n, v in (("--predicted-ms", predicted_ms), ("--floor-ms", floor_ms)) if v is None]
    if not basis.strip():
        missing.append("--basis")
    if missing:
        return [(f"a kept {category} change needs {', '.join(missing)} (methodology/LOOP.md: a predicted step "
                 "time from W/Q, compared with the floor, with how the code as called moves its bytes), or "
                 "--correctness-only REASON if it does not change step time")]
    if predicted_ms <= 0 or floor_ms <= 0:
        return ["--predicted-ms and --floor-ms must be positive"]
    return []


def prediction_warning(predicted_ms: float | None, floor_ms: float | None) -> str | None:
    if predicted_ms is None or not floor_ms:
        return None
    r = predicted_ms / floor_ms
    if r <= GAP_WARN:
        return None
    return (f"PREDICTION GAP: predicted {predicted_ms:g} ms is {r:.1f}x the floor {floor_ms:g} ms. Name the Q term "
            "the floor does not see (re-read weights, tiling, calls per step, short DMA rows) in the lesson, and "
            "check whether another kernel or layout removes it before building on this one.")


def add(campaign: str | Path, *, direction: str, category: str, outcome: str, metric: str = "",
        before: float | None = None, after: float | None = None, entitlement: str = "", lesson: str = "",
        evidence: list | None = None, commit: str = "", predicted_ms: float | None = None,
        floor_ms: float | None = None, basis: str = "", correctness_only: str = "",
        gate_file: str = "") -> dict:
    if gate_file:
        gate_file = _verify_gate_receipt(gate_file)
    camp = Path(campaign)
    rows = list(read(camp))
    model = TacticEntry(
        id=len(rows) + 1,
        time=_dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        direction=direction,
        category=category,  # type: ignore[arg-type]
        outcome=outcome,  # type: ignore[arg-type]
        metric=metric,
        before=before,
        after=after,
        delta_pct=(100.0 * (after - before) / before) if (before and after is not None) else None,
        entitlement=entitlement,
        lesson=lesson,
        evidence=list(evidence or []),
        commit=commit,
        gate_file=gate_file,
        predicted_ms=predicted_ms,
        floor_ms=floor_ms,
        basis=basis,
        correctness_only=correctness_only,
        predicted_over_floor=(predicted_ms / floor_ms) if (predicted_ms and floor_ms) else None,
    )
    entry = model.model_dump()
    with (camp / "tactics.jsonl").open("a") as f:
        f.write(json.dumps(entry) + "\n")
    md = camp / "TACTICS.md"
    if not md.exists():
        md.write_text("# TACTICS\n\nOptimization log. Append with `usmith tactic add`; never edit past entries.\n")
    delta = f" ({entry['delta_pct']:+.1f}%)" if entry["delta_pct"] is not None else ""
    lines = [
        f"\n## T{entry['id']:03d} [{category}] {direction} -- **{outcome}**",
        f"- when: {entry['time']}" + (f", commit `{commit}`" if commit else ""),
    ]
    if metric:
        lines.append(f"- {metric}: {before} -> {after}{delta}")
    if entitlement:
        lines.append(f"- entitlement: {entitlement}")
    if predicted_ms is not None or floor_ms is not None:
        ratio = f" ({entry['predicted_over_floor']:.2f}x the floor)" if entry["predicted_over_floor"] else ""
        lines.append(f"- predicted: {predicted_ms} ms vs floor {floor_ms} ms{ratio}" + (f"; basis: {basis}" if basis else ""))
    if correctness_only:
        lines.append(f"- correctness only (no step-time change): {correctness_only}")
    if gate_file:
        lines.append(f"- gate: `{gate_file}`")
    if lesson:
        lines.append(f"- lesson: {lesson}")
    if evidence:
        lines.append("- evidence: " + ", ".join(f"`{e}`" for e in evidence))
    with md.open("a") as f:
        f.write("\n".join(lines) + "\n")
    return entry


def read(campaign: str | Path):
    p = Path(campaign) / "tactics.jsonl"
    if p.exists():
        for line in p.read_text().splitlines():
            if line.strip():
                yield json.loads(line)


def search(campaign: str | Path, term: str = "", category: str | None = None, outcome: str | None = None):
    t = term.lower()
    for e in read(campaign):
        if category and e["category"] != category:
            continue
        if outcome and e["outcome"] != outcome:
            continue
        if t and t not in (e["direction"] + " " + e["lesson"]).lower():
            continue
        yield e


STOP_AFTER = 3


def unkept_streak(campaign: str | Path) -> int:
    """Number of most recent entries in a row whose outcome is not "kept" (the stop rule in
    methodology/LOOP.md: at STOP_AFTER, re-profile and re-rank the gaps before the next direction)."""
    n = 0
    for e in reversed(list(read(campaign))):
        if e.get("outcome") == "kept":
            break
        n += 1
    return n


def stop_message(campaign: str | Path) -> str | None:
    n = unkept_streak(campaign)
    if n < STOP_AFTER:
        return None
    return (f"STOP RULE: the last {n} directions were not kept. Re-profile the current best build, re-rank the "
            "gaps and write the new ranking to STATUS before proposing another direction (methodology/LOOP.md).")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="usmith tactic")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add")
    a.add_argument("campaign")
    a.add_argument("--direction", required=True)
    a.add_argument("--category", required=True, choices=CATEGORIES)
    a.add_argument("--outcome", required=True, choices=OUTCOMES)
    a.add_argument("--metric", default="")
    a.add_argument("--before", type=float)
    a.add_argument("--after", type=float)
    a.add_argument("--entitlement", default="")
    a.add_argument("--lesson", default="")
    a.add_argument("--evidence", nargs="*")
    a.add_argument("--commit", default="")
    a.add_argument("--gate-file", default="", help="path to passing gates/<ts>.json receipt")
    a.add_argument("--predicted-ms", type=float, help="predicted step (or kernel) time from W/Q, before measuring")
    a.add_argument("--floor-ms", type=float, help="the entitlement floor the prediction is compared with")
    a.add_argument("--basis", default="", help="how the code as called moves bytes/FLOPs: tiles, calls, re-reads")
    a.add_argument("--correctness-only", default="", metavar="REASON",
                   help="for a kept kernel/between/deployment change that does not alter step time")
    s = sub.add_parser("search")
    s.add_argument("campaign")
    s.add_argument("term", nargs="?", default="")
    s.add_argument("--category", choices=CATEGORIES)
    s.add_argument("--outcome", choices=OUTCOMES)
    args = ap.parse_args(argv)
    if args.cmd == "add":
        e = add(args.campaign, direction=args.direction, category=args.category, outcome=args.outcome,
                metric=args.metric, before=args.before, after=args.after, entitlement=args.entitlement,
                lesson=args.lesson, evidence=args.evidence, commit=args.commit, predicted_ms=args.predicted_ms,
                floor_ms=args.floor_ms, basis=args.basis, correctness_only=args.correctness_only,
                gate_file=args.gate_file)
        print(json.dumps(e))
        warn = prediction_warning(args.predicted_ms, args.floor_ms)
        if warn:
            print(warn)
        msg = stop_message(args.campaign)
        if msg:
            print(msg)
    else:
        for e in search(args.campaign, args.term, args.category, args.outcome):
            print(f"T{e['id']:03d} [{e['category']}/{e['outcome']}] {e['direction']} :: {e['lesson']}")


if __name__ == "__main__":
    main()
