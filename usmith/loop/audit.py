"""Check the campaign record before saying it is captured.

  usmith audit CAMPAIGN [--docs README.md ...] [--config trn2-lnc1:1 ...] [--repo .]
               [--vision-config config.json --vision PATCHES:IMAGES:TP ...]

Reports:
* Schemas: campaign.yaml and roofs.json parse cleanly against Pydantic models,
  and roofs.json matches campaign.yaml hardware.
* TACTICS: ids in tactics.jsonl unique and 1..N, and every id has its TACTICS.md heading.
* Floors: every "<n> ms" or "<n> us" next to the word "floor" in the docs matches a
  factory floor (``entitle`` at the campaign config or a ``--config hardware:tp``) within 1%.
  With ``--vision-config``, the image-encoder floors (``entitle --phase vision``) at each
  ``--vision PATCHES:IMAGES:TP`` layout count too, on the campaign's cores and hardware.
* STATUS.md length: must stay a concise snapshot (<= ``--max-status-lines``, default 100).
* Unmerged work: commits on other local branches and dirty worktrees that HEAD does not
  contain (fails); unmerged remote origin/* branches (warning).
* Bench token accounting: every committed vllm bench JSON under ``bench/`` reports
  ``total_output_tokens == completed * OSL`` (runs use ``--ignore-eos``). OSL comes from
  ``osl<N>`` in the file name, else ``benchmark.osl`` in campaign.yaml. Issue #22: the
  client re-tokenizes streamed text when the server sends no usage, and undercounts.
* Stop rule & project-init references (warnings).
Exit code 1 when any check fails.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

from ..campaign import load
from ..entitle import entitle
from ..schemas import CampaignConfig, RoofConfig
from . import refs, tactics

_FLOOR_MS = re.compile(
    r"floor[^.\n|]{0,80}?(\d+(?:\.\d+)?)\s*ms|(\d+(?:\.\d+)?)\s*ms[^.\n|]{0,20}floor",
    re.IGNORECASE,
)
_FLOOR_US = re.compile(
    r"floor[^.\n|]{0,80}?(\d+(?:\.\d+)?)\s*(?:us|µs)|(\d+(?:\.\d+)?)\s*(?:us|µs)[^.\n|]{0,20}floor",
    re.IGNORECASE,
)

MAX_STATUS_LINES = 100


def check_schemas(campaign: str | Path) -> list[str]:
    camp = Path(campaign)
    errs: list[str] = []
    try:
        cfg = CampaignConfig.from_yaml(camp / "campaign.yaml")
    except (OSError, ValueError, TypeError) as e:
        return [f"campaign.yaml schema error: {e}"]
    roof_path = camp / cfg.roofs
    if roof_path.exists():
        try:
            rc = RoofConfig.from_json(roof_path)
            if rc.hardware != cfg.hardware:
                errs.append(f"{roof_path}: hardware {rc.hardware!r} != campaign.yaml hardware {cfg.hardware!r}")
        except (OSError, ValueError, TypeError) as e:
            errs.append(f"{roof_path} schema error: {e}")
    return errs


def check_status_length(campaign: str | Path, max_lines: int = MAX_STATUS_LINES) -> list[str]:
    st = Path(campaign) / "STATUS.md"
    if not st.exists() or max_lines <= 0:
        return []
    n = len(st.read_text().splitlines())
    if n > max_lines:
        return [f"{st}: {n} lines exceeds snapshot limit of {max_lines} (move chronological notes to CHANGELOG.md)"]
    return []


def check_tactics(campaign) -> list[str]:
    ids = [e["id"] for e in tactics.read(campaign)]
    errs = []
    if ids != list(range(1, len(ids) + 1)):
        errs.append(f"tactics.jsonl ids are not 1..{len(ids)}: {ids}")
    md = Path(campaign) / "TACTICS.md"
    heads = re.findall(r"^## T(\d+) ", md.read_text(), re.MULTILINE) if md.exists() else []
    if sorted(int(h) for h in heads) != sorted(ids):
        errs.append(f"TACTICS.md headings {heads} do not match tactics.jsonl ids {ids}")
    return errs


def tactics_warnings(campaign) -> list[str]:
    warns = []
    rows = list(tactics.read(campaign))
    no_ev = [f"T{r['id']:03d}" for r in rows if r.get("outcome") == "kept" and not r.get("evidence")]
    no_commit = [f"T{r['id']:03d}" for r in rows if r.get("outcome") == "kept" and not r.get("commit")]
    if no_ev:
        warns.append(f"kept tactics missing evidence: {', '.join(no_ev)}")
    if no_commit:
        warns.append(f"kept tactics missing commit: {', '.join(no_commit)}")
    return warns


def factory_floors_ms(campaign, configs: list, kv_len: int | None = None) -> dict:
    c0 = load(campaign)
    b = c0.cfg.get("benchmark", {})
    kv = kv_len or (int(b.get("isl", 0)) + int(b.get("osl", 0))) or 2048
    out = {}
    for hw, tp in [(None, None)] + configs:
        c = load(campaign, hw, tp)
        bucket = c.decode_buckets()[0]
        for k in sorted({kv, 2048}):
            e = entitle(c.programs()[("decode", bucket)], c.hw, {"kv_len": k})
            out[f"{c.hw.name} TP{c.layout.tp} kv{k}"] = e.floor_ideal * 1e3
    return out


def vision_floors_ms(campaign, vision_config, layouts: list, configs: list | tuple = ()) -> dict:
    """Image-encoder floors: ``entitle --phase vision`` for each (patches, images, vision_tp) layout, at the
    campaign config and each ``(hardware, tp)`` in ``configs`` (tp = the cores the images spread over)."""
    from ..models.vision import VisionConfig, build_layout
    cfg = VisionConfig.from_hf(vision_config)
    out = {}
    for hw, tp in [(None, None), *configs]:
        c = load(campaign, hw, tp)
        for patches, images, vt in layouts:
            if c.layout.tp % vt:
                continue
            p = build_layout(cfg, patches, images, c.layout.tp, vt, c.layout.dtype)
            e = entitle(p, c.hw, {})
            out[f"{c.hw.name} vision {images}x{patches} TP{vt} on {c.layout.tp} cores"] = e.floor_ideal * 1e3
    return out


def parse_vision_layouts(specs: list) -> list[tuple[int, int, int]]:
    """``PATCHES:IMAGES:TP`` strings -> (patches, images, vision_tp)."""
    out = []
    for s in specs:
        parts = s.split(":")
        if len(parts) != 3 or not all(x.isdigit() and int(x) > 0 for x in parts):
            raise ValueError(f"--vision {s!r}: expected PATCHES:IMAGES:TP, e.g. 784:1:8")
        out.append((int(parts[0]), int(parts[1]), int(parts[2])))
    return out


_PER_LAYER = re.compile(r"(?:/layer\b|per[- ]layer\b|weight floor\b)", re.IGNORECASE)


def _matches_floor(val_ms: float, floors: dict) -> bool:
    return any(
        abs(val_ms - f) <= max(0.01 * f, 0.005)
        or (f >= 0.5 and abs(val_ms - round(f, 1)) < 0.051)
        for f in floors.values()
    )


def check_floors(paths: list, floors: dict) -> list[str]:
    errs = []
    valid = sorted({round(f, 2) for f in floors.values()})
    for p in paths:
        p = Path(p)
        if not p.exists():
            continue
        for i, line in enumerate(p.read_text().splitlines(), 1):
            if _PER_LAYER.search(line):
                continue
            for m in _FLOOR_MS.finditer(line):
                v = float(m.group(1) or m.group(2))
                if not _matches_floor(v, floors):
                    errs.append(f"{p}:{i}: floor {v} ms matches no factory floor {valid}")
            for m in _FLOOR_US.finditer(line):
                v_us = float(m.group(1) or m.group(2))
                if not _matches_floor(v_us / 1e3, floors):
                    errs.append(f"{p}:{i}: floor {v_us} us ({v_us / 1e3:.2f} ms) matches no factory floor {valid}")
    return errs


_OSL_IN_NAME = re.compile(r"osl(\d+)")

# Files measured before the issue #22 fix. They are kept as TACTICS evidence for relative
# comparisons and are not published results. Do not add new entries: rerun the bench instead.
TOKEN_COUNT_EXEMPT = {
    f"qwen3-8b-latency/bench/vllmbench/tp8_{k}_vllmbench_c{c}_osl256_r{r}.json": "pre-#22 undercount"
    for k in ("dc", "pv") for c in (1, 8) for r in (1, 2)
}


def check_bench_tokens(campaign: str | Path) -> list[str]:
    """Every vllm bench result JSON under ``<campaign>/bench`` must count exactly completed * OSL tokens."""
    camp = Path(campaign)
    bench = camp / "bench"
    if not bench.is_dir():
        return []
    osl_cfg = None
    try:
        osl_cfg = CampaignConfig.from_yaml(camp / "campaign.yaml").benchmark.osl
    except (OSError, ValueError, TypeError):
        pass
    errs = []
    for f in sorted(bench.rglob("*.json")):
        try:
            d = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(d, dict) or "total_output_tokens" not in d or "completed" not in d:
            continue
        rel = f"{camp.name}/{f.relative_to(camp).as_posix()}"
        if rel in TOKEN_COUNT_EXEMPT:
            continue
        m = _OSL_IN_NAME.search(f.name)
        osl = int(m.group(1)) if m else osl_cfg
        if not osl:
            errs.append(f"{f}: no OSL (name has no osl<N> and campaign.yaml has no benchmark.osl)")
            continue
        want = int(d["completed"]) * int(osl)
        got = int(d["total_output_tokens"])
        if got != want:
            errs.append(f"{f}: total_output_tokens {got} != completed {d['completed']} x osl {osl} = {want} "
                        "(server usage missing or wrong, or run without --ignore-eos)")
    return errs


def unmerged(repo=".") -> list[str]:
    def git(*a):
        return subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True, check=False).stdout
    out = []
    for b in git("for-each-ref", "--format=%(refname:short)", "refs/heads").split():
        n = git("rev-list", "--count", f"HEAD..{b}").strip()
        if n and n != "0":
            out.append(f"branch {b}: {n} commits not in HEAD")
    for line in git("worktree", "list", "--porcelain").split("\n\n"):
        wt = next((x[9:] for x in line.splitlines() if x.startswith("worktree ")), None)
        if wt and Path(wt).resolve() != Path(repo).resolve():
            dirty = subprocess.run(["git", "-C", wt, "status", "--porcelain", "--untracked-files=no"],
                                   capture_output=True, text=True, check=False).stdout.strip()
            if dirty:
                out.append(f"worktree {wt}: uncommitted changes")
    return out


def unmerged_remotes(repo=".") -> list[str]:
    def git(*a):
        return subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True, check=False).stdout
    out = []
    for b in git("for-each-ref", "--format=%(refname:short)", "refs/remotes/origin").split():
        if b in ("origin", "origin/HEAD", "origin/main"):
            continue
        n = git("rev-list", "--count", f"HEAD..{b}").strip()
        if n and n != "0":
            out.append(f"remote {b}: {n} commits not in HEAD")
    return out


def default_docs(campaign: str | Path, repo: str | Path = ".") -> list[str]:
    """Docs belonging to ``campaign``: its STATUS.md, its engine's NOTES.md, and README.md only
    when README.md references this campaign."""
    camp = Path(campaign)
    root = Path(repo)
    docs = [str(camp / "STATUS.md")]
    cfg_path = camp / "campaign.yaml"
    if cfg_path.exists():
        try:
            cfg = CampaignConfig.from_yaml(cfg_path)
            parts = cfg.engine.split(".")
            if len(parts) >= 2 and parts[0] == "engines":
                notes = root / "engines" / parts[1] / "NOTES.md"
                if notes.exists():
                    docs.append(str(notes))
        except (OSError, ValueError, TypeError):
            pass
    readme = root / "README.md"
    if readme.exists() and f"campaigns/{camp.name}" in readme.read_text():
        docs.insert(0, str(readme))
    return docs


def main(argv=None):
    ap = argparse.ArgumentParser(prog="usmith audit", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("campaign")
    ap.add_argument("--docs", nargs="*", help="default: campaign STATUS.md, its engine NOTES.md, and README.md if linked")
    ap.add_argument("--config", nargs="*", default=[], help="hardware:tp pairs the docs also quote, e.g. trn2-lnc1:1")
    ap.add_argument("--max-status-lines", type=int, default=MAX_STATUS_LINES,
                    help="fail if STATUS.md exceeds this many lines (0 disables)")
    ap.add_argument("--repo", default=".")
    ap.add_argument("--vision-config", help="HF config.json (or its vision_config) of the image encoder")
    ap.add_argument("--vision", nargs="*", default=[], metavar="PATCHES:IMAGES:TP",
                    help="image-encoder layouts whose floors the docs quote (needs --vision-config)")
    a = ap.parse_args(argv)
    if bool(a.vision_config) != bool(a.vision):
        ap.error("--vision-config and --vision go together")
    try:
        vlayouts = parse_vision_layouts(a.vision)
    except ValueError as ex:
        ap.error(str(ex))
    configs = [(h, int(t)) for h, _, t in (c.partition(":") for c in a.config)]
    docs = a.docs if a.docs is not None else default_docs(a.campaign, a.repo)
    errs = check_schemas(a.campaign)
    floors = factory_floors_ms(a.campaign, configs) if not errs else {}
    if floors and vlayouts:
        floors |= vision_floors_ms(a.campaign, a.vision_config, vlayouts, configs)
    vision_warn = []
    if not vlayouts and (Path(a.campaign) / "vision_config.json").exists():
        vc = Path(a.campaign) / "vision_config.json"
        msg = f"image-encoder floors not checked: pass --vision-config {vc} --vision PATCHES:IMAGES:TP"
        vision_warn = [msg + " for the layouts the docs quote"]
    if floors:
        errs += check_floors(docs, floors)
    errs += check_tactics(a.campaign) + check_status_length(a.campaign, a.max_status_lines)
    errs += check_bench_tokens(a.campaign)
    pending = unmerged(a.repo)
    for k, v in floors.items():
        disp = f"{v:.2f} ms" if v >= 0.1 else f"{v * 1e3:.2f} us"
        print(f"factory floor {k}: {disp}")
    for e in errs:
        print("FAIL", e)
    for p in pending:
        print("UNMERGED", p)
    for w in vision_warn + tactics_warnings(a.campaign) + unmerged_remotes(a.repo):
        print("WARN", w)
    pend_refs = refs.pending(a.campaign)
    if pend_refs:
        print(f"WARN project-init references not yet reviewed: {pend_refs}")
    stop = tactics.stop_message(a.campaign)
    if stop:
        print("WARN", stop)
    if not errs and not pending:
        print("audit: ok")
    return 1 if errs or pending else 0
