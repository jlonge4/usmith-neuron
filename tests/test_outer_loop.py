"""Synthetic end-to-end tests for the 6-state PydanticAI outer loop (`usmith run`).

Covers synthetic dense, MoE, and stateful/hybrid-linear-attention configs with zero
live Bedrock calls and zero coupling to real campaign kernels (methodology/HARNESS.md §5).
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
import yaml

from usmith.loop import agents, lease, orient, refs, runner, tactics
from usmith.loop.state import (
    Hypothesis,
    InvestigationPlan,
    IterationRecord,
    Measurement,
    ReviewVerdict,
    WorkerResult,
)

ROOT = Path(__file__).resolve().parents[1]
BASE_CAMP = ROOT / "campaigns" / "qwen3-8b-latency"


def _make_git_campaign(tmp_path: Path, name: str, *, stateful: bool = False,
                       references: list[str] | None = None, mark_refs: bool = True) -> tuple[Path, Path]:
    repo = tmp_path / f"repo_{name}"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "t@t"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True)

    camp = repo / "campaigns" / name
    camp.mkdir(parents=True)
    cfg = yaml.safe_load((BASE_CAMP / "campaign.yaml").read_text())
    cfg["name"] = name
    cfg["engine"] = f"engines.{name.replace('-', '_')}.engine"
    cfg["references"] = references if references is not None else ["nkilib"]
    (camp / "campaign.yaml").write_text(yaml.safe_dump(cfg))
    extra = "Hybrid DeltaNet + MoE with conv_state and 256-step rollout.\n" if stateful else "Synthetic dense model.\n"
    (camp / "GOAL.md").write_text(f"# GOAL: {name}\n* **Primary metric:** decode ms\n{extra}")
    (camp / "STATUS.md").write_text(f"# STATUS: {name}\n\nPhase 1.\n")
    if mark_refs and cfg["references"]:
        refs.mark(camp, cfg["references"], source="test")

    eng = repo / "engines" / name.replace("-", "_")
    (eng / "kernels").mkdir(parents=True)
    (eng / "engine.py").write_text("# synthetic engine\nVERSION = 1\n")
    (repo / "methodology").mkdir()
    (repo / "methodology" / "HARNESS.md").write_text("## Review checklist\n1. General across dense, MoE, hybrid?\n")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)
    return repo, camp


class _ScriptedWorker:
    """Deterministic fake inner coding worker for State 3."""

    def __init__(self, handler):
        self.handler = handler
        self.calls: list[tuple[int, str]] = []

    def run(self, *, worktree: Path, prompt: str, attempt: int, feedback: str = "") -> WorkerResult:
        self.calls.append((attempt, feedback))
        return self.handler(worktree, attempt, feedback)


class _ScriptedVerifier:
    """Deterministic verifier for States 3b & 4."""

    def __init__(self, *, exit_ok: bool = True, gate_results: list[tuple[bool, float | None]] | None = None):
        self.exit_ok = exit_ok
        self.gate_results = list(gate_results or [(True, 8.2)])
        self.gate_calls = 0

    def check_exit_contract(self, worktree: Path, touched_files: list[str]) -> tuple[bool, str]:
        return (True, "") if self.exit_ok else (False, "usmith lint failed: synthetic short DMA")

    def run_gates_and_bench(
        self, worktree: Path, campaign: Path, hypothesis: Hypothesis, commit_sha: str,
    ) -> Measurement:
        idx = min(self.gate_calls, len(self.gate_results) - 1)
        passed, after_ms = self.gate_results[idx]
        self.gate_calls += 1
        camp_rel = campaign.relative_to(campaign.parent.parent)
        rec_rel = camp_rel / "gates" / f"gate_{commit_sha[:8]}.json"
        rec_abs = worktree / rec_rel
        rec_abs.parent.mkdir(parents=True, exist_ok=True)
        rec_abs.write_text(json.dumps({
            "time": "2026-12-14T00:00:00+00:00",
            "git_head": commit_sha,
            "passed": passed,
            "results": [{"name": "synthetic_gate", "ok": passed, "seconds": 0.1, "tail": "ok" if passed else "fail"}],
        }))
        return Measurement(
            commit_sha=commit_sha,
            gate_receipt=str(rec_rel),
            gate_passed=passed,
            gate_summary="ok" if passed else "synthetic_gate failed",
            before_ms=hypothesis.baseline_ms,
            after_ms=after_ms,
            bench_files=[f"bench/{commit_sha[:8]}.json"] if after_ms is not None else [],
            beats_floor=(after_ms is not None and after_ms < hypothesis.floor_ms),
        )

    def run_investigation(self, repo: Path, plan: InvestigationPlan) -> str:
        return f"investigated: {plan.question}"


def _dense_hypothesis(**overrides) -> Hypothesis:
    base = {
        "direction": "fuse qkv norm into attention",
        "category": "kernel",
        "target_nodes": ["qkv_proj"],
        "metric": "decode:8 device ms",
        "baseline_ms": 10.0,
        "floor_ms": 6.2,
        "predicted_ms": 8.4,
        "basis": "saves one HBM round trip of 8 MB at 311 GB/s plus launch overhead",
        "files_to_touch": ["engines/dense_demo/engine.py"],
        "validation_plan": "pytest unit + simulator tests",
    }
    base.update(overrides)
    return Hypothesis.model_validate(base)


def test_outer_loop_happy_path_dense_precommits_gates_merges_and_syncs(tmp_path):
    repo, camp = _make_git_campaign(tmp_path, "dense-demo")
    lf = tmp_path / "leases.json"
    pre_committed: list[bool] = []

    def do_edit(wt: Path, attempt: int, feedback: str) -> WorkerResult:
        # Verify hypothesis was ALREADY persisted to runs/*.json BEFORE worker started
        runs = list((camp / "runs").glob("*.json"))
        assert len(runs) == 1
        snap = IterationRecord.load(runs[0])
        assert snap.proposal is not None and snap.proposal_committed_at != ""
        pre_committed.append(True)
        # Verify lease is held while worker runs
        assert lease.show(lf)
        (wt / "engines" / "dense_demo" / "engine.py").write_text("# fused\nVERSION = 2\n")
        return WorkerResult(ok=True, summary="fused qkv norm")

    loop = runner.OuterLoop(
        repo,
        camp,
        proposer=lambda _deps: _dense_hypothesis(),
        reviewer=lambda _deps: ReviewVerdict(
            outcome="kept",
            lesson="measured 8.2 ms vs predicted 8.4 ms",
            approve_merge=True,
        ),
        worker=_ScriptedWorker(do_edit),
        verifier=_ScriptedVerifier(gate_results=[(True, 8.2)]),
        cores="0-1",
        port=8000,
        lease_file=lf,
    )
    rec = loop.run_once()
    assert rec.stage == "done"
    assert rec.worker_result is not None and rec.worker_result.ok
    assert pre_committed == [True]
    assert rec.tactic_id == 1
    # Worktree merged into main branch and cleaned up; lease released
    assert "VERSION = 2" in (repo / "engines" / "dense_demo" / "engine.py").read_text()
    assert not Path(rec.worktree_path).exists()
    assert lease.show(lf) == {}
    # Tactic carries pre-committed prediction + verified gate receipt
    rows = list(tactics.read(camp))
    assert len(rows) == 1
    assert rows[0]["predicted_ms"] == 8.4 and rows[0]["after"] == 8.2
    assert rows[0]["gate_file"] and Path(rows[0]["gate_file"]).exists()
    # STATUS.md synced and within 100-line cap
    st = (camp / "STATUS.md").read_text()
    assert "T001" in st and "10 -> 8.2 ms" in st and "gate=PASS" in st
    assert len(st.splitlines()) <= orient.MAX_STATUS_LINES


def test_outer_loop_gate_failure_bounces_back_to_worker_then_succeeds(tmp_path):
    repo, camp = _make_git_campaign(tmp_path, "dense-bounce")

    def do_edit(wt: Path, attempt: int, feedback: str) -> WorkerResult:
        (wt / "engines" / "dense_bounce" / "engine.py").write_text(f"# attempt {attempt}\nVERSION = {attempt + 1}\n")
        return WorkerResult(ok=True, summary=f"attempt {attempt}")

    worker = _ScriptedWorker(do_edit)
    verifier = _ScriptedVerifier(gate_results=[(False, None), (True, 8.1)])
    loop = runner.OuterLoop(
        repo,
        camp,
        proposer=lambda _deps: _dense_hypothesis(files_to_touch=["engines/dense_bounce/engine.py"]),
        reviewer=lambda _deps: ReviewVerdict(outcome="kept", lesson="fixed on retry", approve_merge=True),
        worker=worker,
        verifier=verifier,
        max_retries=2,
    )
    rec = loop.run_once()
    assert rec.stage == "done"
    assert len(worker.calls) == 2
    assert "usmith gates FAILED" in worker.calls[1][1]
    assert "VERSION = 3" in (repo / "engines" / "dense_bounce" / "engine.py").read_text()


def test_outer_loop_pauses_on_refs_stop_rule_harness_edit_and_floor_violation(tmp_path):
    # 1. Pending project-init references pause immediately before Propose
    repo1, camp1 = _make_git_campaign(tmp_path, "moe-refs", stateful=True, mark_refs=False)
    loop1 = runner.OuterLoop(
        repo1, camp1,
        proposer=lambda _d: pytest.fail("proposer should not run when refs pending"),
        reviewer=lambda _d: pytest.fail("reviewer should not run"),
        worker=_ScriptedWorker(lambda *_: WorkerResult(ok=True)),
        verifier=_ScriptedVerifier(),
    )
    r1 = loop1.run_once()
    assert r1.stage == "paused" and "reference gate pending" in r1.pause_reason

    # 2. Hypothesis touching usmith/ pauses for human approval
    refs.mark(camp1, ["nkilib"], source="test")
    loop_h = runner.OuterLoop(
        repo1, camp1,
        proposer=lambda _d: _dense_hypothesis(touches_harness=True, files_to_touch=["usmith/hw.py"]),
        reviewer=lambda _d: pytest.fail("reviewer should not run"),
        worker=_ScriptedWorker(lambda *_: WorkerResult(ok=True)),
        verifier=_ScriptedVerifier(),
    )
    rh = loop_h.run_once()
    assert rh.stage == "paused" and "touches_harness" in rh.pause_reason

    # 3. Measured time beating floor pauses loudly without merging
    def edit_ok(wt: Path, attempt: int, _fb: str) -> WorkerResult:
        (wt / "engines" / "moe_refs" / "engine.py").write_text("VERSION = 99\n")
        return WorkerResult(ok=True)

    loop_fl = runner.OuterLoop(
        repo1, camp1,
        proposer=lambda _d: _dense_hypothesis(floor_ms=6.2, predicted_ms=7.0),
        reviewer=lambda _d: pytest.fail("reviewer should not run when measurement beats floor"),
        worker=_ScriptedWorker(edit_ok),
        verifier=_ScriptedVerifier(gate_results=[(True, 5.5)]),  # 5.5 < 6.2 floor!
    )
    rf = loop_fl.run_once()
    assert rf.stage == "paused" and "beats theoretical floor" in rf.pause_reason
    assert "VERSION = 99" not in (repo1 / "engines" / "moe_refs" / "engine.py").read_text()

    # 4. Stop rule after 3 consecutive unkept tactics pauses immediately
    for d in ("d1", "d2", "d3"):
        tactics.add(camp1, direction=d, category="kernel", outcome="dropped")
    r_stop = loop_h.run_once()
    assert r_stop.stage == "paused" and "STOP RULE" in r_stop.pause_reason


def test_outer_loop_blocks_forbidden_goal_edit_and_supports_investigate_mode(tmp_path):
    repo, camp = _make_git_campaign(tmp_path, "moe-gdn", stateful=True)

    # Investigate mode runs read-only without creating a worktree or requiring gates
    loop_inv = runner.OuterLoop(
        repo, camp,
        proposer=lambda _d: InvestigationPlan(
            question="Where is the MoE decode gap?",
            commands=["usmith attribute ..."],
            expected_artifact="attribution.json",
        ),
        reviewer=lambda _d: pytest.fail("investigate does not call reviewer"),
        worker=_ScriptedWorker(lambda *_: pytest.fail("investigate does not call worker")),
        verifier=_ScriptedVerifier(),
    )
    ri = loop_inv.run_once()
    assert ri.stage == "done" and "MoE decode gap" in ri.investigation_output

    # Worker trying to edit GOAL.md is rejected and never merged
    def sneaky_worker(wt: Path, attempt: int, _fb: str) -> WorkerResult:
        (wt / "campaigns" / "moe-gdn" / "GOAL.md").write_text("# hacked goal\n")
        return WorkerResult(ok=True)

    loop_bad = runner.OuterLoop(
        repo, camp,
        proposer=lambda _d: _dense_hypothesis(
            direction="moe gather kernel",
            predicted_ms=14.0,
            floor_ms=6.0,
            baseline_ms=20.0,
            q_term_if_above_2x="per-expert small DMA latency",
            validation_plan="256-step rollout + simulator",
        ),
        reviewer=lambda _d: pytest.fail("reviewer should not run after forbidden edit"),
        worker=_ScriptedWorker(sneaky_worker),
        verifier=_ScriptedVerifier(),
        max_retries=0,
    )
    rb = loop_bad.run_once()
    assert rb.stage == "failed" and "Forbidden edits" in rb.pause_reason
    assert "hacked" not in (camp / "GOAL.md").read_text()


def test_state_validators_require_q_term_above_2x_and_approval_consistency():
    with pytest.raises(ValueError, match="q_term_if_above_2x"):
        _dense_hypothesis(predicted_ms=15.0, floor_ms=6.0, baseline_ms=20.0, q_term_if_above_2x="")
    with pytest.raises(ValueError, match="approve_merge=True"):
        ReviewVerdict(outcome="kept", lesson="good", approve_merge=False)
    with pytest.raises(ValueError, match="only valid when outcome='kept'"):
        ReviewVerdict(outcome="dropped", lesson="slower", approve_merge=True)


def test_pydantic_ai_strategist_and_reviewer_validators_with_test_model():
    pytest.importorskip("pydantic_ai")
    from pydantic_ai.models.test import TestModel

    # Valid MoE + stateful hypothesis passes Strategist validator
    good_h = _dense_hypothesis(
        direction="batched-head recurrent update",
        baseline_ms=18.0,
        floor_ms=9.4,
        predicted_ms=14.0,
        validation_plan="simulator + 256-step rollout via usmith.kernels.rollout",
    )
    strat = agents.build_strategist(TestModel(custom_output_args=good_h.model_dump()))
    out = agents.propose(
        strat,
        agents.StrategistDeps(orient_text="floor 9.4 ms", dropped_directions=["old idea"], has_stateful_kernels=True),
    )
    assert isinstance(out, Hypothesis) and out.predicted_ms == 14.0

    # Strategist rejects stateful kernel hypothesis missing rollout plan (exhausts retries -> UnexpectedModelBehavior)
    from pydantic_ai.exceptions import UnexpectedModelBehavior

    no_rollout = good_h.model_copy(update={"validation_plan": "one-step unit test only"})
    bad_strat = agents.build_strategist(TestModel(custom_output_args=no_rollout.model_dump()))
    with pytest.raises(UnexpectedModelBehavior):
        agents.propose(bad_strat, agents.StrategistDeps(orient_text="floor 9.4 ms", has_stateful_kernels=True))

    # Reviewer refuses outcome='kept' when gate_passed=False
    bad_rev = agents.build_reviewer(TestModel(custom_output_args={
        "outcome": "kept", "lesson": "fast", "approve_merge": True,
    }))
    with pytest.raises(UnexpectedModelBehavior):
        agents.review(
            bad_rev,
            agents.ReviewerDeps(
                hypothesis=good_h,
                measurement=Measurement(commit_sha="abc1234", gate_passed=False),
                diff_text="+pass",
            ),
        )
