"""Typed Pydantic state & phase contracts for the outer optimization loop (`usmith run`).

Every phase boundary is a validated model persisted to ``campaigns/<c>/runs/<iter_id>.json``:
  1. Orient      -> campaign state + attribution snapshot
  2. Propose     -> ``Hypothesis`` (pre-committed BEFORE any worktree/code edit) or ``InvestigationPlan``
  3. Implement   -> ``WorkerResult`` (free inner coding agent inside an isolated git worktree)
  4. Verify      -> ``Measurement`` (deterministic gates + timing run by the outer loop, never self-reported)
  5. Review      -> ``ReviewVerdict`` (fresh-context reviewer seeing only diff + hypothesis + receipts)
  6. Log & Sync  -> tactic recorded with pre-committed prediction + verified gate receipt, STATUS synced
"""
from __future__ import annotations

import datetime as _dt
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, field_validator, model_validator

from ..schemas import StrictModel

GAP_EXPLAIN_RATIO = 2.0


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


class Hypothesis(StrictModel):
    """Pre-committed optimization prediction produced BEFORE any code is edited."""

    mode: Literal["optimize"] = "optimize"
    direction: str = Field(min_length=1)
    category: Literal["kernel", "between", "deployment", "serving"]
    target_nodes: list[str] = Field(min_length=1)
    metric: str = Field(min_length=1)
    baseline_ms: float = Field(gt=0)
    floor_ms: float = Field(gt=0)
    predicted_ms: float = Field(gt=0)
    basis: str = Field(min_length=1)
    files_to_touch: list[str] = Field(default_factory=list)
    validation_plan: str = Field(min_length=1)
    touches_harness: bool = False
    q_term_if_above_2x: str = ""

    @field_validator("direction", "metric", "basis", "validation_plan")
    @classmethod
    def _non_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("field must not be blank")
        return v.strip()

    @model_validator(mode="after")
    def _check_prediction_gap_explained(self) -> Hypothesis:
        ratio = self.predicted_ms / self.floor_ms
        if ratio > GAP_EXPLAIN_RATIO and not self.q_term_if_above_2x.strip():
            raise ValueError(
                f"predicted_ms ({self.predicted_ms:g}) is {ratio:.2f}x floor_ms ({self.floor_ms:g}); "
                "set q_term_if_above_2x naming the Q term the floor omits before building on this direction"
            )
        return self


class InvestigationPlan(StrictModel):
    """Read-only profiling / ablation / microbenchmark turn (no engine edits merged)."""

    mode: Literal["investigate"] = "investigate"
    question: str = Field(min_length=1)
    commands: list[str] = Field(min_length=1)
    expected_artifact: str = Field(min_length=1)

    @field_validator("question", "expected_artifact")
    @classmethod
    def _non_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("field must not be blank")
        return v.strip()


Proposal = Annotated[Hypothesis | InvestigationPlan, Field(discriminator="mode")]


class WorkerResult(StrictModel):
    """Outcome reported by the inner coding worker and verified against git."""

    ok: bool
    summary: str = ""
    commit_sha: str = ""
    touched_files: list[str] = Field(default_factory=list)
    stdout_tail: str = ""
    stderr_tail: str = ""
    attempts: int = Field(default=1, ge=1)


class Measurement(StrictModel):
    """Deterministic verification output produced by the outer loop on ``commit_sha``."""

    commit_sha: str = Field(min_length=1)
    gate_receipt: str = ""
    gate_passed: bool
    gate_summary: str = ""
    before_ms: float | None = Field(default=None, gt=0)
    after_ms: float | None = Field(default=None, gt=0)
    bench_files: list[str] = Field(default_factory=list)
    beats_floor: bool = False


class ReviewVerdict(StrictModel):
    """Independent decision produced by a fresh-context Reviewer agent."""

    outcome: Literal["kept", "dropped", "reverted", "inconclusive"]
    lesson: str = Field(min_length=1)
    q_terms_learned: list[str] = Field(default_factory=list)
    concerns: list[str] = Field(default_factory=list)
    approve_merge: bool = False

    @field_validator("lesson")
    @classmethod
    def _lesson_non_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("lesson must not be blank")
        return v.strip()

    @model_validator(mode="after")
    def _kept_requires_approval(self) -> ReviewVerdict:
        if self.outcome == "kept" and not self.approve_merge:
            raise ValueError("outcome='kept' requires approve_merge=True")
        if self.outcome != "kept" and self.approve_merge:
            raise ValueError("approve_merge=True is only valid when outcome='kept'")
        return self


Stage = Literal["orient", "propose", "implement", "verify", "review", "log", "done", "paused", "failed"]


class IterationRecord(StrictModel):
    """Persisted ledger of a single outer-loop iteration (crash-resumable & auditable)."""

    iter_id: str = Field(min_length=1)
    campaign: str = Field(min_length=1)
    base_sha: str = Field(min_length=1)
    created_at: str = Field(default_factory=utc_now)
    stage: Stage = "orient"
    pause_reason: str = ""
    proposal: Proposal | None = None
    proposal_committed_at: str = ""
    worktree_path: str = ""
    branch: str = ""
    worker_result: WorkerResult | None = None
    measurement: Measurement | None = None
    verdict: ReviewVerdict | None = None
    tactic_id: int | None = None
    investigation_output: str = ""
    errors: list[str] = Field(default_factory=list)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(self.model_dump_json(indent=2) + "\n")
        tmp.replace(p)
        return p

    @classmethod
    def load(cls, path: str | Path) -> IterationRecord:
        return cls.model_validate_json(Path(path).read_text())
