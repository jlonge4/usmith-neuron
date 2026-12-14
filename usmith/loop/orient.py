"""Compact boot & post-compaction orientation briefing (`usmith orient`).

Replaces manually opening 5 separate files on startup/compaction with one
deterministic briefing containing:
* campaign goal & target hardware/TP/roofs/floor,
* project-init reference status,
* current STATUS.md snapshot,
* ALL tactics as compact one-liners (so nothing is hidden behind search),
* stop-rule status, latest gate receipt, and active host leases.
"""
from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

from ..campaign import load
from ..entitle import entitle
from . import gates, lease, refs, tactics

MAX_STATUS_LINES = 100


def _resolve_campaign_ref(repo: Path, ref: str) -> Path | None:
    s = ref.strip()
    if not s:
        return None
    for cand in (Path(s), repo / s, repo / "campaigns" / s):
        if (cand / "campaign.yaml").exists():
            return cand
    return None


def _campaign_recency(repo: Path, camp: Path) -> tuple[int, float]:
    """Recency key for campaign selection:
    1. If the campaign has dirty/untracked local edits in git, rank by newest file mtime (tier 1).
    2. Otherwise rank by last git commit timestamp touching ``camp`` (immune to clone/checkout/merge
       resetting every file's mtime to the same instant).
    3. Outside git repos, fall back to STATUS.md / tactics.jsonl mtime."""
    mtimes = [p.stat().st_mtime for p in (camp / "STATUS.md", camp / "tactics.jsonl") if p.exists()]
    mtime = max(mtimes) if mtimes else 0.0
    if (repo / ".git").exists():
        try:
            rel = str(camp.resolve().relative_to(repo.resolve()))
        except ValueError:
            rel = str(camp)
        dirty = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain", "--", rel],
            capture_output=True, text=True, check=False,
        )
        if dirty.returncode == 0 and dirty.stdout.strip():
            return (1, mtime)
        log = subprocess.run(
            ["git", "-C", str(repo), "log", "-1", "--format=%ct", "--", rel],
            capture_output=True, text=True, check=False,
        )
        if log.returncode == 0 and log.stdout.strip().isdigit():
            return (0, float(int(log.stdout.strip())))
    return (0, mtime)


def detect_campaign(repo: str | Path = ".") -> Path | None:
    """Resolve the active campaign in priority order:
    1. ``USMITH_CAMPAIGN`` environment variable (name or path),
    2. ``<repo>/.usmith/active`` file (name or path),
    3. Most recently edited or committed non-done, non-waiting campaign under ``campaigns/``."""
    root = Path(repo)
    env_ref = os.environ.get("USMITH_CAMPAIGN", "")
    if env_ref:
        hit = _resolve_campaign_ref(root, env_ref)
        if hit is not None:
            return hit
    active_file = root / ".usmith" / "active"
    if active_file.exists():
        text = active_file.read_text().strip()
        hit = _resolve_campaign_ref(root, text.splitlines()[0] if text else "")
        if hit is not None:
            return hit
    cdir = root / "campaigns"
    if not cdir.exists():
        return None
    cands: list[Path] = []
    for cfg in sorted(cdir.glob("*/campaign.yaml")):
        camp = cfg.parent
        st = camp / "STATUS.md"
        if not st.exists():
            cands.append(camp)
            continue
        head = "\n".join(st.read_text().splitlines()[:12]).lower()
        if "status: done" not in head and "phase: done" not in head and "waiting on " not in head:
            cands.append(camp)
    if not cands:
        return None
    return max(cands, key=lambda c: (*_campaign_recency(root, c), c.name))


def _goal_summary(camp: Path) -> str:
    g = camp / "GOAL.md"
    if not g.exists():
        return "(no GOAL.md)"
    lines = [ln.strip() for ln in g.read_text().splitlines() if ln.strip()]
    title = lines[0] if lines else "(empty)"
    # Grab primary metric / success lines if present
    highlights = [ln for ln in lines[1:30] if ln.startswith(("* **Primary", "* **Success", "* **Budget", "* **Hardware"))]
    return "\n".join([title, *highlights])


def _format_tactic_line(e: dict) -> str:
    tid = f"T{int(e['id']):03d}"
    tag = f"[{e.get('category', '?')}/{e.get('outcome', '?')}]"
    delta = ""
    if e.get("before") is not None and e.get("after") is not None:
        pct = f" ({e['delta_pct']:+.1f}%)" if e.get("delta_pct") is not None else ""
        m = f" {e['metric']}:" if e.get("metric") else ""
        delta = f" |{m} {e['before']}->{e['after']}{pct}"
    lesson = (e.get("lesson") or "").strip().replace("\n", " ")
    if len(lesson) > 110:
        lesson = lesson[:107] + "..."
    tail = f" :: {lesson}" if lesson else ""
    return f"  {tid} {tag:22s} {e.get('direction', '')}{delta}{tail}"


def _fmt_floor(floor_s: float) -> str:
    ms = floor_s * 1e3
    return f"{ms:.2f} ms" if ms >= 0.1 else f"{floor_s * 1e6:.2f} us"


def render(campaign: str | Path, *, hardware: str | None = None, tp: int | None = None,
           lease_file: str | Path | None = None) -> str:
    camp_path = Path(campaign)
    c = load(camp_path, hardware=hardware, tp=tp)
    kv = int(c.cfg["benchmark"]["isl"]) + int(c.cfg["benchmark"]["osl"])
    bucket = c.decode_buckets()[0]
    try:
        ent = entitle(c.programs()[("decode", bucket)], c.hw, {"kv_len": kv})
        floor_line = (f"decode B={bucket} kv={kv} ideal floor={_fmt_floor(ent.floor_ideal)} "
                      f"({1/ent.floor_ideal:.1f} tok/s ceiling)")
    except (NotImplementedError, KeyError, ImportError) as e:
        floor_line = f"decode floor unavailable yet ({type(e).__name__}: {e})"

    out = [
        f"=== USMITH ORIENT: {c.cfg['name']} ({camp_path}) ===",
        (f"Model: {c.cfg['model']} | HW: {c.hw.name} | Layout: TP{c.layout.tp} page={c.layout.page_size} "
         f"dtype={c.layout.dtype} | Buckets: decode={c.decode_buckets()} prefill={c.prefill_buckets()}"),
        f"Roofs: BW={c.hw.hbm_bw.value/1e9:.0f} GB/s ({c.hw.hbm_bw.source}), {floor_line}",
        "",
        "--- GOAL ---",
        _goal_summary(camp_path),
    ]

    # Project-init references
    ref_st = refs.status(camp_path)
    out.append("")
    out.append("--- PROJECT-INIT REFERENCES ---")
    if not ref_st["declared"]:
        out.append("  (none declared in campaign.yaml)")
    elif ref_st["ok"]:
        out.append(f"  OK: all {len(ref_st['declared'])} references reviewed: {', '.join(ref_st['declared'])}")
    else:
        out.append(f"  BLOCKED (must inspect before editing engines/): pending={ref_st['pending']}")
        if ref_st["reviewed"]:
            out.append(f"  already reviewed: {sorted(ref_st['reviewed'])}")

    # STATUS snapshot
    out.append("")
    out.append("--- STATUS.md ---")
    st_path = camp_path / "STATUS.md"
    if st_path.exists():
        st_lines = st_path.read_text().splitlines()
        if len(st_lines) > MAX_STATUS_LINES:
            out.append(f"  WARNING: STATUS.md is {len(st_lines)} lines (limit {MAX_STATUS_LINES}); "
                       "move history to CHANGELOG.md (showing first 60 + last 20 lines).")
            out.extend(st_lines[:60])
            out.append("  ... [truncated] ...")
            out.extend(st_lines[-20:])
        else:
            out.extend(st_lines)
    else:
        out.append("  (no STATUS.md)")

    # ALL tactics (compact 1-liners — never hide past tactics behind search)
    rows = list(tactics.read(camp_path))
    out.append("")
    out.append(f"--- TACTICS ({len(rows)} total) ---")
    if rows:
        out.extend(_format_tactic_line(r) for r in rows)
    else:
        out.append("  (none yet)")
    stop = tactics.stop_message(camp_path)
    if stop:
        out.append(f"  {stop}")

    # Latest gate receipt & leases
    out.append("")
    out.append("--- GATES & LEASES ---")
    rec = gates.latest_receipt(camp_path)
    if rec:
        rpath, r = rec
        status_str = "PASS" if r.passed else "FAIL"
        failed = [x.name for x in r.results if not x.ok]
        extra = f" failed={failed}" if failed else ""
        out.append(f"  Latest gate ({rpath.name}): {status_str} at {r.time} commit={r.git_head or '?'}{extra}")
    else:
        out.append("  Latest gate: (none recorded in gates/)")

    lf = Path(lease_file) if lease_file is not None else Path(lease.DEFAULT)
    if lf.exists():
        active = lease.show(lf)
        out.append(f"  Active leases ({lf}): {active if active else 'none'}")
    else:
        out.append("  Active leases: none")

    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="usmith orient", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("campaign", nargs="?", help="campaign dir (default: first active campaign)")
    ap.add_argument("--hardware", help="override campaign.yaml hardware")
    ap.add_argument("--tp", type=int, help="override campaign.yaml TP")
    ap.add_argument("--repo", default=".")
    a = ap.parse_args(argv)
    camp = Path(a.campaign) if a.campaign else detect_campaign(a.repo)
    if camp is None:
        print("no active campaign found under campaigns/")
        return 1
    print(render(camp, hardware=a.hardware, tp=a.tp))
    return 0


if __name__ == "__main__":
    main()
