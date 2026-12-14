"""Claude Code mechanical hooks (`usmith hook <event>`).

Wired into ``.claude/settings.json``. Reads Claude Code's hook payload from
stdin JSON and exits:
  0  allow (stdout injected into context on SessionStart)
  2  hard block (stderr sent back to Claude as the blocking reason)

Enforces:
* SessionStart: prints ``usmith orient`` (live state, all tactics, ref status).
* PreToolUse (Edit|Write):
    1. Blocks edits to ``campaigns/*/GOAL.md`` and ``campaigns/*/campaign.yaml``
       unless ``USMITH_ALLOW_GOAL_EDIT=1``; blocks edits to the human-owned method
       (``methodology/**/*.md`` except ``methodology/hw/``) unless ``USMITH_ALLOW_METHOD_EDIT=1``.
    2. Blocks edits to ``site-packages`` or paths outside the repo (except /tmp, /dev/shm).
    3. Project-init reference hard gate: blocks edits under ``engines/<pkg>/``
       until every entry in the campaign's ``campaign.yaml: references`` has been
       inspected and recorded in ``campaigns/<c>/init_refs.json``.
* PostToolUse (Read|Bash): automatically records inspected references into
  ``campaigns/<c>/init_refs.json`` so the project-init gate unlocks once done.
* PreToolUse (Bash):
    1. Blocks unbracketed ``pkill -f`` / ``pgrep -f``.
    2. Enforces ``usmith lease`` before Neuron device commands when on a Neuron
       host (or when a lease file / ``USMITH_REQUIRE_LEASE=1`` is present).
    3. Runs campaign schema/tactics/STATUS checks before ``git push``.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from . import audit, lease, orient, refs

_PROTECTED_FILES = {"GOAL.md", "campaign.yaml"}


def _is_method_doc(rel: Path) -> bool:
    """Human-owned method text: ``methodology/**/*.md`` outside ``hw/`` (measured chip facts with
    primary evidence stay editable; see methodology/HARNESS.md section 2)."""
    return (len(rel.parts) >= 2 and rel.parts[0] == "methodology" and rel.suffix == ".md"
            and rel.parts[1] != "hw")
_PKILL_F = re.compile(r"\b(?:pkill|pgrep)\b[^\n;|&]*\s-[^\s]*f[^\s]*\s+([^\s;|&]+)")
_DEVICE_CMD = re.compile(
    r"(?:NEURON_RT_VISIBLE_CORES=\S+|\busmith-serve\b|\bnrt_time_tp\b|\bdevice\.py\s+(?:build|compile))",
)
_VISIBLE_CORES = re.compile(r"NEURON_RT_VISIBLE_CORES=([0-9,-]+)")
_GIT_PUSH = re.compile(r"\bgit\s+push\b")


def _repo_root(payload: dict, fallback: str | Path = ".") -> Path:
    cwd = payload.get("cwd") or fallback
    p = Path(cwd).resolve()
    for cur in (p, *p.parents):
        if (cur / ".git").exists():
            return cur
    return p


def _extract_path(payload: dict) -> str:
    ti = payload.get("tool_input") or {}
    return str(ti.get("file_path") or ti.get("path") or ti.get("TargetFile") or "")


def check_pre_edit(payload: dict, repo_root: Path | None = None) -> tuple[int, str]:
    root = repo_root or _repo_root(payload)
    raw_path = _extract_path(payload)
    if not raw_path:
        return 0, ""
    p = Path(raw_path)
    resolved = p.resolve() if p.is_absolute() else (root / p).resolve()
    s_resolved = str(resolved)

    # 1. Block site-packages / outside repo (allow /tmp and /dev/shm scratch)
    if "site-packages" in s_resolved or "dist-packages" in s_resolved:
        return 2, (f"BLOCKED: never modify installed packages ({resolved}). "
                   "Vendor any patched module into engines/<engine>/kernels/ instead.")
    allowed_roots = (root, Path("/tmp").resolve(), Path("/dev/shm").resolve())
    if not any(resolved == ar or ar in resolved.parents for ar in allowed_roots):
        return 2, (f"BLOCKED: edit outside repository worktree ({resolved}). "
                   "Never modify shared clones or files outside your worktree.")

    # Compute repo-relative path
    try:
        rel = resolved.relative_to(root)
    except ValueError:
        return 0, ""

    # 2. Block GOAL.md and campaign.yaml unless human explicitly permits
    if (
        len(rel.parts) == 3
        and rel.parts[0] == "campaigns"
        and rel.parts[2] in _PROTECTED_FILES
        and os.environ.get("USMITH_ALLOW_GOAL_EDIT") != "1"
    ):
        return 2, (f"BLOCKED: {rel} defines campaign success and is human-owned. "
                   "Propose changes under 'Questions for the human' in STATUS.md "
                   "(or set USMITH_ALLOW_GOAL_EDIT=1 after human approval).")
    if _is_method_doc(rel) and os.environ.get("USMITH_ALLOW_METHOD_EDIT") != "1":
        return 2, (f"BLOCKED: {rel} is the human-owned methodology. Propose the change under "
                   "'Questions for the human' in STATUS.md (or set USMITH_ALLOW_METHOD_EDIT=1 after "
                   "human approval). Measured chip facts go in methodology/hw/<chip>.md, engine quirks "
                   "in engines/<engine>/NOTES.md (methodology/HARNESS.md).")

    # 3. Project-init reference hard gate for engines/<pkg>/
    if len(rel.parts) >= 2 and rel.parts[0] == "engines":
        for camp in refs.campaigns_for_engine_path(root, resolved):
            pend = refs.pending(camp)
            if pend:
                return 2, (
                    f"BLOCKED (project-init reference gate for {camp.name}): inspect the provided reference "
                    f"implementations before editing {rel}. Unreviewed references: {pend}. "
                    f"Read them (auto-recorded to {camp / refs.INIT_REFS_FILE}) or run `usmith refs mark`."
                )
    return 0, ""


_NON_INSPECT_CMD = re.compile(
    r"^\s*(?:uv\s+pip|pip3?|python3?\s+-m\s+pip|git\s+(?:add|commit|push|status|checkout|branch|merge|fetch|pull))\b",
)


def handle_post_inspect(payload: dict, repo_root: Path | None = None) -> list[str]:
    root = repo_root or _repo_root(payload)
    ti = payload.get("tool_input") or {}
    cmd = str(ti.get("command") or "")
    if cmd and _NON_INSPECT_CMD.search(cmd):
        return []
    target = str(ti.get("file_path") or ti.get("path") or cmd)
    if not target:
        return []
    camps: list[Path] = []
    seen: set[Path] = set()
    picked = orient.detect_campaign(root)
    if picked is not None:
        camps.append(picked)
        seen.add(picked.resolve())
    for c in orient.active_campaigns(root):
        r = c.resolve()
        if r not in seen:
            seen.add(r)
            camps.append(c)
    recorded: list[str] = []
    for camp in camps:
        for h in refs.record_inspection(camp, target):
            recorded.append(f"{camp.name}:{h}")
    return recorded


def _pushed_changed_files(root: Path) -> list[str]:
    """Files touched in commits about to be pushed (best effort across upstream/main/HEAD)."""
    if not (root / ".git").exists():
        return []
    for git_args in (
        ["diff", "--name-only", "@{u}..HEAD"],
        ["diff", "--name-only", "origin/main..HEAD"],
        ["diff", "--name-only", "main..HEAD"],
        ["diff-tree", "--no-commit-id", "--name-only", "-r", "HEAD"],
    ):
        p = subprocess.run(["git", "-C", str(root), *git_args], capture_output=True, text=True, check=False)
        if p.returncode == 0:
            files = [ln.strip() for ln in p.stdout.splitlines() if ln.strip()]
            if files:
                return files
    return []


def _push_campaigns(root: Path) -> list[Path]:
    """Active campaigns to audit before ``git push``: every active campaign with files
    changed in the commits being pushed, plus any explicitly selected active campaign."""
    active = orient.active_campaigns(root)
    changed = _pushed_changed_files(root)
    targets: list[Path] = []
    seen: set[Path] = set()
    for c in active:
        prefix = f"campaigns/{c.name}/"
        if any(f.startswith(prefix) for f in changed):
            r = c.resolve()
            if r not in seen:
                seen.add(r)
                targets.append(c)
    picked = orient.detect_campaign(root)
    if picked is not None and picked.resolve() not in seen:
        targets.append(picked)
    return targets


def check_pre_bash(payload: dict, repo_root: Path | None = None,
                   lease_file: str | Path | None = None) -> tuple[int, str]:
    root = repo_root or _repo_root(payload)
    cmd = str((payload.get("tool_input") or {}).get("command") or "")
    if not cmd:
        return 0, ""

    # 1. Block unbracketed pkill -f / pgrep -f
    for m in _PKILL_F.finditer(cmd):
        pat = m.group(1).strip("'\"")
        if "[" not in pat:
            return 2, (f"BLOCKED: unbracketed pkill/pgrep -f pattern {pat!r} matches its own shell command. "
                       f"Use a bracket pattern like '[{pat[0]}]{pat[1:]}' (methodology/DEVICE.md).")

    # 2. Enforce NeuronCore leases before device commands on a Neuron host (or when lease tracking active)
    if _DEVICE_CMD.search(cmd) and "--toy" not in cmd and "--executor pyref" not in cmd:
        lf = Path(lease_file) if lease_file is not None else Path(lease.DEFAULT)
        enforce = (
            os.environ.get("USMITH_REQUIRE_LEASE") == "1"
            or Path("/dev/neuron0").exists()
            or lf.exists()
        )
        if enforce:
            cm = _VISIBLE_CORES.search(cmd)
            cores_spec = cm.group(1) if cm else os.environ.get("NEURON_RT_VISIBLE_CORES", "")
            owner = os.environ.get("USMITH_LEASE_OWNER", "")
            active = lease.show(lf) if lf.exists() else {}
            if not active:
                return 2, ("BLOCKED: no active NeuronCore lease found. Run "
                           "`usmith lease acquire --cores <pair> --port <p> --owner <name>` first.")
            if owner and cores_spec:
                try:
                    lease.check(owner, cores_spec, path=lf)
                except RuntimeError as e:
                    return 2, f"BLOCKED: {e}"
            elif cores_spec:
                want = lease.parse_cores(cores_spec)
                if not any(want <= set(v.get("cores", [])) for v in active.values()):
                    return 2, (f"BLOCKED: cores {sorted(want)} are not covered by any active lease in {lf}. "
                               "Run `usmith lease acquire` first.")

    # 3. Schema + tactics integrity check before `git push` (STATUS length is enforced by `usmith audit`)
    if _GIT_PUSH.search(cmd) and "--delete" not in cmd and os.environ.get("USMITH_SKIP_AUDIT") != "1":
        errs = [
            f"{camp.name}: {e}"
            for camp in _push_campaigns(root)
            for e in (audit.check_schemas(camp) + audit.check_tactics(camp))
        ]
        if errs:
            return 2, "BLOCKED: campaign audit failed before git push:\n  " + "\n  ".join(errs)

    return 0, ""


def handle_session_start(payload: dict, repo_root: Path | None = None) -> tuple[int, str]:
    root = repo_root or _repo_root(payload)
    camp = orient.detect_campaign(root)
    if camp is None:
        return 0, orient.ambiguous_campaign_message(root) or ""
    try:
        return 0, orient.render(camp)
    except (OSError, ValueError, TypeError, KeyError) as e:
        return 0, f"usmith orient warning: {e}"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="usmith hook", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("event", choices=["session-start", "pre-edit", "pre-bash", "post-inspect"])
    a = ap.parse_args(argv)
    raw = sys.stdin.read().strip() if not sys.stdin.isatty() else ""
    payload = json.loads(raw) if raw else {}
    if a.event == "session-start":
        code, out = handle_session_start(payload)
        if out:
            print(out)
        sys.exit(code)
    if a.event == "pre-edit":
        code, msg = check_pre_edit(payload)
        if msg:
            print(msg, file=sys.stderr)
        sys.exit(code)
    if a.event == "pre-bash":
        code, msg = check_pre_bash(payload)
        if msg:
            print(msg, file=sys.stderr)
        sys.exit(code)
    hits = handle_post_inspect(payload)
    if hits:
        print(f"project-init references recorded: {', '.join(hits)}")
    sys.exit(0)


if __name__ == "__main__":
    main()
