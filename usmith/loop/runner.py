"""Deterministic 6-state outer optimization loop (`usmith run`).

Keeps the campaign methodology mechanically on track while leaving the inner
coding agent (Claude Code on Bedrock by default) completely free inside the
Implement stage:

  1. ORIENT      check init_refs, stop-rule, schemas, build orient snapshot
  2. PROPOSE     PydanticAI Strategist (Bedrock) commits Hypothesis BEFORE edits
  3. IMPLEMENT   free inner Worker inside an isolated git worktree + core lease
  4. VERIFY      outer loop itself runs lint/tests/gates/bench (never self-reported)
  5. REVIEW      fresh-context PydanticAI Reviewer (Bedrock) judges diff + receipts
  6. LOG & SYNC  merge/discard worktree, `usmith tactic add` with pre-committed
                 prediction + verified gate receipt, sync STATUS.md, release lease
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from ..graph import dma_lint
from . import agents, audit, gates, lease, orient, refs, tactics
from .state import (
    Hypothesis,
    InvestigationPlan,
    IterationRecord,
    Measurement,
    Proposal,
    ReviewVerdict,
    WorkerResult,
    utc_now,
)

STATUS_AUTO_START = "<!-- usmith:auto-status:start -->"
STATUS_AUTO_END = "<!-- usmith:auto-status:end -->"


class Worker(Protocol):
    """Pluggable inner coding agent run inside an isolated worktree (State 3)."""

    def run(self, *, worktree: Path, prompt: str, attempt: int, feedback: str = "") -> WorkerResult: ...


class Verifier(Protocol):
    """Deterministic exit-contract & device/CPU gate+bench verifier (States 3b & 4)."""

    def check_exit_contract(self, worktree: Path, touched_files: list[str]) -> tuple[bool, str]: ...

    def run_gates_and_bench(
        self, worktree: Path, campaign: Path, hypothesis: Hypothesis, commit_sha: str,
    ) -> Measurement: ...

    def run_investigation(self, repo: Path, plan: InvestigationPlan) -> str: ...


def _git(cwd: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True, check=check)


def _tail(text: str, max_chars: int = 2000) -> str:
    return text[-max_chars:] if len(text) > max_chars else text


def _is_forbidden_edit(rel_path: str, *, allow_harness: bool = False) -> bool:
    norm = rel_path.replace("\\", "/").lstrip("./")
    p = Path(norm)
    if len(p.parts) == 3 and p.parts[0] == "campaigns" and p.parts[2] in ("GOAL.md", "campaign.yaml"):
        return True
    if norm.startswith("methodology/") and not norm.startswith("methodology/hw/") and norm.endswith(".md"):
        return True
    return not allow_harness and norm.startswith("usmith/")


def _detect_stateful_campaign(campaign: Path) -> bool:
    """Heuristic: check campaign GOAL/STATUS/campaign.yaml for recurrent/conv/stateful markers."""
    blob = ""
    for fname in ("campaign.yaml", "GOAL.md", "STATUS.md"):
        fp = campaign / fname
        if fp.exists():
            blob += "\n" + fp.read_text().lower()
    return any(tok in blob for tok in ("deltanet", "gdn", "recurrent", "conv_state", "state_slots", "rollout"))


def _harness_checklist(repo: Path) -> str:
    hp = repo / "methodology" / "HARNESS.md"
    if not hp.exists():
        return ""
    text = hp.read_text()
    marker = "## Review checklist"
    return text[text.index(marker):] if marker in text else text[-1200:]


def _build_worker_prompt(campaign: Path, hypothesis: Hypothesis, *, feedback: str = "") -> str:
    parts = [
        f"You are implementing ONE optimization hypothesis for campaign `{campaign.name}` inside this git worktree.",
        "",
        "--- PRE-COMMITTED HYPOTHESIS (do not alter GOAL.md, campaign.yaml, or methodology/*.md) ---",
        hypothesis.model_dump_json(indent=2),
        "",
        "Requirements:",
        "1. Implement the change cleanly inside the engine/campaign scope above.",
        "2. Run local unit / simulator / rollout tests (`pytest`) and `usmith lint` before finishing.",
        "3. Commit your changes in this worktree (the outer loop will run `usmith gates`, benchmarks, and review).",
    ]
    if feedback:
        parts.extend(["", "--- PRIOR ATTEMPT FAILED OUTER-LOOP CHECKS (fix these before finishing) ---", feedback])
    return "\n".join(parts)


class ClaudeCodeWorker:
    """Inner coding worker that invokes `claude -p` (Bedrock-ready) inside the worktree."""

    def __init__(self, *, cli_bin: str = "claude", extra_args: tuple[str, ...] = (), timeout_s: int = 1800):
        self.cli_bin = cli_bin
        self.extra_args = extra_args
        self.timeout_s = timeout_s

    def run(self, *, worktree: Path, prompt: str, attempt: int, feedback: str = "") -> WorkerResult:
        cmd = [self.cli_bin, "-p", prompt, "--output-format", "text", *self.extra_args]
        env = dict(os.environ)
        env.setdefault("CLAUDE_CODE_USE_BEDROCK", "1")
        try:
            proc = subprocess.run(
                cmd, cwd=str(worktree), env=env, capture_output=True, text=True, timeout=self.timeout_s, check=False,
            )
        except FileNotFoundError:
            return WorkerResult(
                ok=False,
                summary=f"worker binary {self.cli_bin!r} not found on PATH",
                stderr_tail=f"FileNotFoundError: {self.cli_bin}",
                attempts=attempt,
            )
        except subprocess.TimeoutExpired as e:
            return WorkerResult(
                ok=False,
                summary=f"worker timed out after {self.timeout_s}s",
                stdout_tail=_tail(str(e.stdout or "")),
                stderr_tail=_tail(str(e.stderr or "")),
                attempts=attempt,
            )
        return WorkerResult(
            ok=proc.returncode == 0,
            summary=_tail(proc.stdout.strip(), 500),
            stdout_tail=_tail(proc.stdout),
            stderr_tail=_tail(proc.stderr),
            attempts=attempt,
        )


class SubprocessVerifier:
    """Deterministic verifier running `usmith lint`, `pytest`, `usmith gates`, and optional `--bench-cmd`."""

    def __init__(self, *, bench_cmd: str = "", python_bin: str | None = None, run_pytest: bool = True):
        self.bench_cmd = bench_cmd
        self.python_bin = python_bin or sys.executable
        self.run_pytest = run_pytest

    def check_exit_contract(self, worktree: Path, touched_files: list[str]) -> tuple[bool, str]:
        failures: list[str] = []
        # 1. Static HBM + DMA lint on any touched kernel python files
        kernel_files: list[str | Path] = [
            worktree / f for f in touched_files
            if f.endswith(".py") and "/kernels/" in f.replace("\\", "/") and (worktree / f).exists()
        ]
        if kernel_files:
            errs = dma_lint.check_paths(kernel_files)
            if errs:
                failures.append("usmith lint failed:\n" + "\n".join(errs))

        # 2. Run pytest on touched test files (or repo tests/ if core files touched)
        if self.run_pytest:
            py_touched = [f for f in touched_files if f.endswith(".py")]
            if py_touched:
                p = subprocess.run(
                    [self.python_bin, "-m", "pytest", "-q", "tests"],
                    cwd=str(worktree), capture_output=True, text=True, check=False,
                )
                if p.returncode != 0:
                    failures.append("pytest failed:\n" + _tail(p.stdout + "\n" + p.stderr, 1500))

        return (len(failures) == 0), "\n\n".join(failures)

    def run_gates_and_bench(
        self, worktree: Path, campaign: Path, hypothesis: Hypothesis, commit_sha: str,
    ) -> Measurement:
        camp_rel = campaign.relative_to(campaign.parent.parent)
        wt_camp = worktree / camp_rel
        p = subprocess.run(
            [self.python_bin, "-m", "usmith.loop.gates", str(wt_camp)],
            cwd=str(worktree), capture_output=True, text=True, check=False,
        )
        latest = gates.latest_receipt(wt_camp)
        receipt_path = ""
        gate_passed = False
        summary = _tail(p.stdout + "\n" + p.stderr, 1000)
        if latest is not None:
            rpath, rec = latest
            receipt_path = str(rpath.relative_to(worktree))
            gate_passed = rec.passed and p.returncode == 0
            failed = [r.name for r in rec.results if not r.ok]
            summary = f"passed={rec.passed} commit={rec.git_head} failed={failed}"

        after_ms: float | None = None
        bench_files: list[str] = []
        if gate_passed and self.bench_cmd:
            bp = subprocess.run(
                self.bench_cmd, shell=True, cwd=str(worktree), capture_output=True, text=True, check=False,
            )
            if bp.returncode == 0:
                parsed = _parse_bench_output(bp.stdout)
                after_ms = parsed[0]
                bench_files = parsed[1]
            else:
                summary += "\nbench_cmd failed: " + _tail(bp.stderr or bp.stdout, 500)

        beats_floor = after_ms is not None and after_ms < hypothesis.floor_ms
        return Measurement(
            commit_sha=commit_sha,
            gate_receipt=receipt_path,
            gate_passed=gate_passed,
            gate_summary=summary,
            before_ms=hypothesis.baseline_ms,
            after_ms=after_ms,
            bench_files=bench_files,
            beats_floor=beats_floor,
        )

    def run_investigation(self, repo: Path, plan: InvestigationPlan) -> str:
        outputs: list[str] = []
        for cmd in plan.commands:
            p = subprocess.run(cmd, shell=True, cwd=str(repo), capture_output=True, text=True, check=False)
            outputs.append(f"$ {cmd}\n[exit={p.returncode}]\n{_tail(p.stdout + p.stderr, 1200)}")
        return "\n\n".join(outputs)


def _parse_bench_output(stdout: str) -> tuple[float | None, list[str]]:
    """Extract ``(after_ms, bench_files)`` from a bench command's JSON output."""
    text = stdout.strip()
    if not text:
        return None, []
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"after_ms\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", text)
        return (float(m.group(1)) if m else None), []
    val = data.get("after_ms") or data.get("median_ms") or data.get("tpot_ms")
    files = data.get("bench_files") or data.get("evidence") or []
    return (float(val) if val is not None else None), [str(x) for x in files]


def sync_status_md(campaign: Path, rec: IterationRecord) -> None:
    """Deterministically sync a compact auto-status block in STATUS.md while keeping <= 100 lines."""
    st = campaign / "STATUS.md"
    if not st.exists():
        return
    text = st.read_text()
    h = rec.proposal if isinstance(rec.proposal, Hypothesis) else None
    m = rec.measurement
    v = rec.verdict
    tactic_tag = f"T{rec.tactic_id:03d}" if rec.tactic_id is not None else "unlogged"
    delta_str = ""
    if m and m.before_ms is not None and m.after_ms is not None:
        delta_str = f"{m.before_ms:g} -> {m.after_ms:g} ms"
    elif h:
        delta_str = f"pred {h.predicted_ms:g} ms (floor {h.floor_ms:g} ms)"
    gate_str = f"gate={'PASS' if (m and m.gate_passed) else 'FAIL'} ({m.gate_receipt or 'none'})" if m else "gate=n/a"
    outcome_str = v.outcome if v else rec.stage
    direction_str = h.direction if h else (rec.proposal.question if isinstance(rec.proposal, InvestigationPlan) else "")
    block = "\n".join([
        STATUS_AUTO_START,
        "## Latest outer-loop run",
        f"- `{rec.iter_id}` ({tactic_tag}, **{outcome_str}**): {direction_str}",
        f"- metric: {delta_str}; {gate_str}; commit `{(m.commit_sha[:8] if m else rec.base_sha[:8])}`",
        STATUS_AUTO_END,
    ])
    if STATUS_AUTO_START in text and STATUS_AUTO_END in text:
        new_text = re.sub(
            re.escape(STATUS_AUTO_START) + r".*?" + re.escape(STATUS_AUTO_END),
            block,
            text,
            flags=re.DOTALL,
        )
    else:
        new_text = text.rstrip() + "\n\n" + block + "\n"

    # Enforce <= MAX_STATUS_LINES by archiving middle lines to CHANGELOG.md only if over limit
    lines = new_text.splitlines()
    if len(lines) > orient.MAX_STATUS_LINES:
        excess = len(lines) - orient.MAX_STATUS_LINES
        changelog = campaign / "CHANGELOG.md"
        # Trim oldest non-header lines right before the auto-status block
        cut_end = next((i for i, ln in enumerate(lines) if ln == STATUS_AUTO_START), len(lines))
        cut_start = max(4, cut_end - excess - 2)
        archived = lines[cut_start:cut_end]
        if archived:
            prev = changelog.read_text() if changelog.exists() else "# CHANGELOG\n"
            changelog.write_text(
                prev.rstrip() + f"\n\n## Archived from STATUS.md ({rec.iter_id})\n" + "\n".join(archived) + "\n"
            )
            lines = lines[:cut_start] + lines[cut_end:]
            new_text = "\n".join(lines) + "\n"
    st.write_text(new_text)


class OuterLoop:
    """Deterministic 6-state campaign orchestrator."""

    def __init__(
        self,
        repo: Path,
        campaign: Path,
        *,
        proposer: Callable[[agents.StrategistDeps], Proposal],
        reviewer: Callable[[agents.ReviewerDeps], ReviewVerdict],
        worker: Worker,
        verifier: Verifier,
        max_retries: int = 2,
        cores: str = "",
        port: int | None = None,
        lease_file: Path | None = None,
        allow_harness: bool = False,
        override_stop: bool = False,
        dry_run: bool = False,
    ):
        self.repo = repo.resolve()
        self.campaign = campaign.resolve()
        self.proposer = proposer
        self.reviewer = reviewer
        self.worker = worker
        self.verifier = verifier
        self.max_retries = max(0, max_retries)
        self.cores = cores
        self.port = port
        self.lease_file = lease_file
        self.allow_harness = allow_harness
        self.override_stop = override_stop
        self.dry_run = dry_run

    def _run_path(self, iter_id: str) -> Path:
        return self.campaign / "runs" / f"{iter_id}.json"

    def _new_iter_id(self) -> str:
        stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        runs_dir = self.campaign / "runs"
        existing = len(list(runs_dir.glob("*.json"))) if runs_dir.exists() else 0
        return f"iter-{existing + 1:03d}-{stamp}"

    def _head_sha(self, cwd: Path) -> str:
        return _git(cwd, "rev-parse", "HEAD").stdout.strip()

    def _ensure_worktree_committed(self, wt: Path, base_sha: str, direction: str) -> tuple[str, list[str]]:
        status = _git(wt, "status", "--porcelain").stdout.strip()
        if status:
            _git(wt, "add", "-A")
            _git(wt, "commit", "-m", f"usmith outer-loop: {direction[:60]}")
        head = self._head_sha(wt)
        diff_out = _git(wt, "diff", "--name-only", f"{base_sha}..{head}").stdout
        touched = [ln.strip() for ln in diff_out.splitlines() if ln.strip()]
        return head, touched

    def _copy_gate_receipt(self, wt: Path, measurement: Measurement) -> None:
        """Copy the gate receipt from the worktree into the main campaign dir before cleanup."""
        if not measurement.gate_receipt:
            return
        src = wt / measurement.gate_receipt
        dst = self.repo / measurement.gate_receipt
        if src.exists() and src.resolve() != dst.resolve():
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(src.read_bytes())

    def run_once(self) -> IterationRecord:
        iter_id = self._new_iter_id()
        base_sha = self._head_sha(self.repo)
        rec = IterationRecord(iter_id=iter_id, campaign=self.campaign.name, base_sha=base_sha, stage="orient")
        rpath = self._run_path(iter_id)
        rec.save(rpath)

        # ---- State 1: ORIENT ----
        pend_refs = refs.pending(self.campaign)
        if pend_refs:
            rec.stage = "paused"
            rec.pause_reason = (
                f"project-init reference gate pending for {self.campaign.name}: {pend_refs}. "
                "Inspect them or run `usmith refs mark` before starting `usmith run`."
            )
            rec.save(rpath)
            return rec

        stop_msg = tactics.stop_message(self.campaign)
        if stop_msg and not self.override_stop:
            rec.stage = "paused"
            rec.pause_reason = stop_msg
            rec.save(rpath)
            return rec

        schema_errs = audit.check_schemas(self.campaign)
        if schema_errs:
            rec.stage = "paused"
            rec.pause_reason = "campaign schema errors:\n  " + "\n  ".join(schema_errs)
            rec.save(rpath)
            return rec

        orient_text = orient.render(self.campaign, lease_file=self.lease_file)
        dropped = [
            str(r.get("direction", ""))
            for r in tactics.read(self.campaign)
            if r.get("outcome") in ("dropped", "reverted")
        ]

        # ---- State 2: PROPOSE (pre-commit prediction BEFORE any worktree/code edit) ----
        rec.stage = "propose"
        rec.save(rpath)
        sdeps = agents.StrategistDeps(
            orient_text=orient_text,
            dropped_directions=dropped,
            has_stateful_kernels=_detect_stateful_campaign(self.campaign),
        )
        proposal = self.proposer(sdeps)
        rec.proposal = proposal
        rec.proposal_committed_at = utc_now()
        rec.save(rpath)

        if self.dry_run:
            rec.stage = "paused"
            rec.pause_reason = "dry-run stopped after committing proposal"
            rec.save(rpath)
            return rec

        if isinstance(proposal, InvestigationPlan):
            rec.investigation_output = self.verifier.run_investigation(self.repo, proposal)
            rec.stage = "done"
            sync_status_md(self.campaign, rec)
            rec.save(rpath)
            return rec

        hypothesis = proposal
        if hypothesis.touches_harness and not self.allow_harness:
            rec.stage = "paused"
            rec.pause_reason = (
                "proposal touches usmith/ or methodology/ (`touches_harness=True`); "
                "human approval required per methodology/HARNESS.md §2 (re-run with --allow-harness)"
            )
            rec.save(rpath)
            return rec

        # ---- State 3 & 4: IMPLEMENT (isolated worktree) + VERIFY (outer loop runs checks) ----
        wt_root = self.repo / ".usmith" / "worktrees" / iter_id
        branch = f"usmith/{self.campaign.name}/{iter_id}"
        wt_root.parent.mkdir(parents=True, exist_ok=True)
        _git(self.repo, "worktree", "add", "-b", branch, str(wt_root), base_sha)
        rec.worktree_path = str(wt_root)
        rec.branch = branch
        rec.stage = "implement"
        rec.save(rpath)

        leased_owner = ""
        if self.cores and self.port is not None:
            leased_owner = iter_id
            lf = self.lease_file if self.lease_file is not None else lease.DEFAULT
            lease.acquire(leased_owner, self.cores, self.port, path=lf)

        keep_merged = False
        try:
            feedback = ""
            commit_sha = base_sha
            measurement: Measurement | None = None
            last_wres: WorkerResult | None = None
            diff_text = ""

            for attempt in range(1, self.max_retries + 2):
                rec.stage = "implement"
                rec.save(rpath)
                prompt = _build_worker_prompt(self.campaign, hypothesis, feedback=feedback)
                wres = self.worker.run(worktree=wt_root, prompt=prompt, attempt=attempt, feedback=feedback)
                commit_sha, touched = self._ensure_worktree_committed(wt_root, base_sha, hypothesis.direction)
                wres = wres.model_copy(update={"commit_sha": commit_sha, "touched_files": touched, "attempts": attempt})
                last_wres = wres
                rec.worker_result = wres
                rec.save(rpath)

                if not wres.ok:
                    feedback = f"Worker exited with failure: {wres.summary}\n{wres.stderr_tail}"
                    rec.errors.append(f"attempt {attempt}: worker failed")
                    continue

                if not touched:
                    feedback = "Worktree has no file changes relative to base_sha; implement the hypothesis."
                    rec.errors.append(f"attempt {attempt}: empty diff")
                    continue

                bad_files = [f for f in touched if _is_forbidden_edit(f, allow_harness=self.allow_harness)]
                if bad_files:
                    feedback = f"Forbidden edits detected: {bad_files}. Revert them immediately."
                    rec.errors.append(f"attempt {attempt}: forbidden files {bad_files}")
                    continue

                ok_exit, exit_err = self.verifier.check_exit_contract(wt_root, touched)
                if not ok_exit:
                    feedback = f"Outer-loop exit contract failed:\n{exit_err}"
                    rec.errors.append(f"attempt {attempt}: exit contract failed")
                    continue

                # ---- State 4: VERIFY (deterministic gates + bench) ----
                rec.stage = "verify"
                rec.save(rpath)
                measurement = self.verifier.run_gates_and_bench(wt_root, self.campaign, hypothesis, commit_sha)
                rec.measurement = measurement
                rec.save(rpath)
                if not measurement.gate_passed:
                    feedback = f"usmith gates FAILED on {commit_sha[:8]}:\n{measurement.gate_summary}"
                    rec.errors.append(f"attempt {attempt}: gate failed")
                    continue

                diff_text = _git(wt_root, "diff", f"{base_sha}..{commit_sha}").stdout
                break

            if last_wres is None or measurement is None:
                rec.stage = "failed"
                rec.pause_reason = feedback or "worker did not produce a verifiable commit"
                rec.save(rpath)
                return rec

            if measurement.beats_floor:
                rec.stage = "paused"
                rec.pause_reason = (
                    f"measured {measurement.after_ms:g} ms beats theoretical floor {hypothesis.floor_ms:g} ms "
                    "(never trust a point beating entitlement — fix roof or Q table first)"
                )
                rec.save(rpath)
                return rec

            if not diff_text and commit_sha != base_sha:
                diff_text = _git(wt_root, "diff", f"{base_sha}..{commit_sha}").stdout

            # ---- State 5: FRESH REVIEW ----
            rec.stage = "review"
            rec.save(rpath)
            rdeps = agents.ReviewerDeps(
                hypothesis=hypothesis,
                measurement=measurement,
                diff_text=diff_text,
                harness_checklist=_harness_checklist(self.repo),
            )
            verdict = self.reviewer(rdeps)

            # Defense-in-depth invariant: NEVER allow outcome="kept" without passing gate receipt
            if verdict.outcome == "kept" and (not measurement.gate_passed or not measurement.gate_receipt):
                rec.stage = "failed"
                rec.pause_reason = "refused outcome='kept' without a passing gate receipt"
                rec.errors.append(rec.pause_reason)
                rec.save(rpath)
                return rec

            rec.verdict = verdict
            rec.save(rpath)

            # ---- State 6: COMMIT, LOG & SYNC ----
            rec.stage = "log"
            rec.save(rpath)
            self._copy_gate_receipt(wt_root, measurement)
            if verdict.outcome == "kept" and verdict.approve_merge:
                _git(self.repo, "merge", "--no-edit", branch)
                keep_merged = True

            gate_arg = str(self.repo / measurement.gate_receipt) if (
                verdict.outcome == "kept" and measurement.gate_receipt
            ) else ""
            if verdict.outcome == "kept":
                # Validate gate receipt explicitly before logging
                entry = tactics.add(
                    self.campaign,
                    direction=hypothesis.direction,
                    category=hypothesis.category,
                    outcome="kept",
                    metric=hypothesis.metric,
                    before=measurement.before_ms,
                    after=measurement.after_ms,
                    entitlement=f"floor {hypothesis.floor_ms:g} ms",
                    lesson=verdict.lesson,
                    evidence=measurement.bench_files,
                    commit=measurement.commit_sha[:8],
                    predicted_ms=hypothesis.predicted_ms,
                    floor_ms=hypothesis.floor_ms,
                    basis=hypothesis.basis,
                    gate_file=gate_arg,
                )
            else:
                entry = tactics.add(
                    self.campaign,
                    direction=hypothesis.direction,
                    category=hypothesis.category,
                    outcome=verdict.outcome,
                    metric=hypothesis.metric,
                    before=measurement.before_ms,
                    after=measurement.after_ms,
                    entitlement=f"floor {hypothesis.floor_ms:g} ms",
                    lesson=verdict.lesson,
                    evidence=measurement.bench_files,
                    commit=measurement.commit_sha[:8],
                    predicted_ms=hypothesis.predicted_ms,
                    floor_ms=hypothesis.floor_ms,
                    basis=hypothesis.basis,
                )
            rec.tactic_id = int(entry["id"])
            rec.stage = "done"
            sync_status_md(self.campaign, rec)
            rec.save(rpath)
            return rec
        finally:
            if leased_owner:
                lf = self.lease_file if self.lease_file is not None else lease.DEFAULT
                lease.release(leased_owner, path=lf)
            _git(self.repo, "worktree", "remove", "--force", str(wt_root), check=False)
            if not keep_merged:
                _git(self.repo, "branch", "-D", branch, check=False)
            else:
                _git(self.repo, "branch", "-d", branch, check=False)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="usmith run", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("campaign", nargs="?", help="campaign dir (default: USMITH_CAMPAIGN / .usmith/active / sole active)")
    ap.add_argument("--repo", default=".")
    ap.add_argument("--max-iters", type=int, default=1, help="maximum outer-loop iterations (default: 1)")
    ap.add_argument("--model", help=f"Bedrock model ID (default: USMITH_BEDROCK_MODEL or {agents.DEFAULT_BEDROCK_MODEL})")
    ap.add_argument("--region", help="AWS region for Bedrock (default: AWS_REGION / IAM role)")
    ap.add_argument("--profile", help="AWS profile name for Bedrock (optional)")
    ap.add_argument("--bench-cmd", default="", help="shell command returning JSON with after_ms and bench_files")
    ap.add_argument("--cores", default="", help="NeuronCore range to lease for State 3 (e.g. 0-7)")
    ap.add_argument("--port", type=int, default=None, help="serving port to lease alongside --cores")
    ap.add_argument("--max-retries", type=int, default=2, help="max State 3 retries on lint/test/gate failure")
    ap.add_argument("--allow-harness", action="store_true", help="allow proposals that edit usmith/")
    ap.add_argument("--override-stop", action="store_true", help="continue even when 3-unkept stop rule is active")
    ap.add_argument("--dry-run", action="store_true", help="run Orient + Propose only and save hypothesis.json")
    ap.add_argument("--claude-bin", default="claude", help="inner coding agent CLI binary (default: claude)")
    a = ap.parse_args(argv)

    repo = Path(a.repo).resolve()
    camp = Path(a.campaign) if a.campaign else orient.detect_campaign(repo)
    if camp is None:
        print(orient.ambiguous_campaign_message(repo) or "no active campaign found under campaigns/", file=sys.stderr)
        return 1

    model = agents.build_bedrock_model(a.model, region=a.region, profile=a.profile)
    strat_agent = agents.build_strategist(model)
    rev_agent = agents.build_reviewer(model)

    loop = OuterLoop(
        repo,
        camp,
        proposer=lambda deps: agents.propose(strat_agent, deps),
        reviewer=lambda deps: agents.review(rev_agent, deps),
        worker=ClaudeCodeWorker(cli_bin=a.claude_bin),
        verifier=SubprocessVerifier(bench_cmd=a.bench_cmd),
        max_retries=a.max_retries,
        cores=a.cores,
        port=a.port,
        allow_harness=a.allow_harness,
        override_stop=a.override_stop,
        dry_run=a.dry_run,
    )

    for _ in range(max(1, a.max_iters)):
        rec = loop.run_once()
        print(json.dumps({
            "iter_id": rec.iter_id,
            "stage": rec.stage,
            "tactic_id": rec.tactic_id,
            "pause_reason": rec.pause_reason,
            "outcome": rec.verdict.outcome if rec.verdict else None,
        }, indent=2))
        if rec.stage in ("paused", "failed"):
            return 2 if rec.stage == "failed" else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
