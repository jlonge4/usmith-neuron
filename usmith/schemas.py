"""Strict Pydantic v2 schemas for campaign configs, roofs, tactics, gate receipts and init refs.

Every artifact that crosses an agent/tool boundary is validated here so malformed
configs, missing predictions, unverified gate receipts, or ad-hoc JSON keys fail
fast at write/load time instead of drifting silently.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Category = Literal["kernel", "between", "deployment", "serving"]
Outcome = Literal["kept", "dropped", "reverted", "inconclusive"]
DType = Literal["bf16", "fp16", "fp32", "fp8"]
Source = Literal["measured", "projected"]

PREDICTION_REQUIRED_CATEGORIES = ("kernel", "between", "deployment", "serving")


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class MixedBucketConfig(StrictModel):
    batch: int = Field(gt=0)
    chunk: int = Field(gt=0)


class LayoutConfig(StrictModel):
    tp: int = Field(gt=0)
    page_size: int = Field(gt=0)
    num_pages: int = Field(gt=0)
    max_pages_per_seq: int = Field(gt=0)
    dtype: DType = "bf16"
    kv_dtype: DType = "bf16"
    moe_layout: Literal["tp", "ep"] | None = None


class BucketsConfig(StrictModel):
    decode: list[int] = Field(min_length=1)
    prefill: list[int] = Field(min_length=1)
    mixed: list[MixedBucketConfig] = Field(default_factory=list)

    @field_validator("decode", "prefill")
    @classmethod
    def _positive_buckets(cls, v: list[int]) -> list[int]:
        if any(x <= 0 for x in v):
            raise ValueError("bucket sizes must be positive integers")
        return v


class BudgetConfig(StrictModel):
    neuron_cores: int = Field(gt=0)
    max_campaign_days: int = Field(gt=0)


class BenchmarkConfig(StrictModel):
    isl: int = Field(gt=0)
    osl: int = Field(gt=0)
    concurrency: list[int] = Field(min_length=1)
    duration_s: float = Field(default=300.0, gt=0)
    repeats: int = Field(default=3, gt=0)
    metric: str = Field(min_length=1)

    @field_validator("concurrency")
    @classmethod
    def _positive_concurrency(cls, v: list[int]) -> list[int]:
        if any(x <= 0 for x in v):
            raise ValueError("concurrency entries must be positive integers")
        return v


class BaselineConfig(StrictModel):
    name: str = Field(min_length=1)
    launch: str = Field(min_length=1)


class GateConfig(StrictModel):
    name: str = Field(min_length=1)
    cmd: str = Field(min_length=1)
    timeout: int = Field(default=1800, gt=0)
    milestone: bool = False


class CampaignConfig(StrictModel):
    name: str = Field(min_length=1)
    model: str = Field(min_length=1)
    model_path: str = Field(min_length=1)
    hardware: str = Field(min_length=1)
    roofs: str = "roofs.json"
    engine: str = Field(min_length=1)
    layout: LayoutConfig
    buckets: BucketsConfig
    budget: BudgetConfig
    benchmark: BenchmarkConfig
    baselines: list[BaselineConfig] = Field(default_factory=list)
    gates: list[GateConfig] = Field(default_factory=list)
    # Reference implementations / libraries that must be inspected during project init
    # before writing engine kernels (enforced by the project-init Claude Code hook).
    references: list[str] = Field(default_factory=list)

    @classmethod
    def from_yaml(cls, path: str | Path) -> CampaignConfig:
        raw = yaml.safe_load(Path(path).read_text())
        if not isinstance(raw, dict):
            raise TypeError(f"{path}: expected YAML mapping")
        return cls.model_validate(raw)


class RoofConfig(StrictModel):
    hardware: str = Field(min_length=1)
    hbm_bw: float | None = Field(default=None, gt=0)
    te_peak: dict[str, float] | None = None
    link_bw: float | None = Field(default=None, gt=0)
    collective_latency: dict[str, float] | None = None
    note: str = ""

    @field_validator("te_peak", "collective_latency")
    @classmethod
    def _positive_map(cls, v: dict[str, float] | None) -> dict[str, float] | None:
        if v is not None and any(val <= 0 for val in v.values()):
            raise ValueError("all roof values must be positive")
        return v

    @classmethod
    def from_json(cls, path: str | Path) -> RoofConfig:
        return cls.model_validate(json.loads(Path(path).read_text()))


class GateResult(StrictModel):
    name: str = Field(min_length=1)
    ok: bool
    seconds: float = Field(ge=0)
    tail: str = ""


class GateReceipt(StrictModel):
    time: str = Field(min_length=1)
    milestone: bool = False
    passed: bool
    git_head: str = ""
    git_dirty: bool | None = None
    results: list[GateResult] = Field(default_factory=list)

    @classmethod
    def from_json(cls, path: str | Path) -> GateReceipt:
        return cls.model_validate(json.loads(Path(path).read_text()))


class InitRefsReceipt(StrictModel):
    """Records which declared campaign references were inspected during project init."""

    reviewed: dict[str, str] = Field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path) -> InitRefsReceipt:
        p = Path(path)
        if not p.exists():
            return cls()
        return cls.model_validate(json.loads(p.read_text()))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.model_dump_json(indent=2) + "\n")


class TacticEntry(StrictModel):
    id: int = Field(ge=1)
    time: str = Field(min_length=1)
    direction: str = Field(min_length=1)
    category: Category
    outcome: Outcome
    metric: str = ""
    before: float | None = None
    after: float | None = None
    delta_pct: float | None = None
    entitlement: str = ""
    lesson: str = ""
    evidence: list[str] = Field(default_factory=list)
    commit: str = ""
    gate_file: str = ""
    predicted_ms: float | None = None
    floor_ms: float | None = None
    basis: str = ""
    correctness_only: str = ""
    predicted_over_floor: float | None = None
    # Provenance of ``after``: measured on the target (run evidence in ``evidence``) or projected
    # (``projection_basis`` says from what). None only on entries written before the field existed.
    after_source: Source | None = None
    projection_basis: str = ""

    @model_validator(mode="after")
    def _validate_kept_rules(self) -> TacticEntry:
        if self.outcome == "kept" and (self.before is None or self.after is None):
            raise ValueError("a kept change needs a measured before and after")
        if self.after_source is not None and self.after is None:
            raise ValueError("--measured/--projected describe --after; give --after too")
        if self.after_source == "measured" and not self.evidence:
            raise ValueError("a measured --after needs --evidence naming the run (log, bench JSON, profile)")
        if self.after_source == "projected" and not self.projection_basis.strip():
            raise ValueError("a projected --after needs --projected BASIS (what it is projected from)")
        if self.projection_basis.strip() and self.after_source != "projected":
            raise ValueError("projection_basis is only for a projected --after")
        if self.outcome == "kept" and self.after_source == "projected":
            raise ValueError("a kept change needs a measured --after; measure it, or log it as inconclusive")
        has_pred = (self.predicted_ms is not None or self.floor_ms is not None or bool(self.basis.strip()))
        has_corr = bool(self.correctness_only.strip())
        if has_pred and has_corr:
            raise ValueError("--predicted-ms/--floor-ms/--basis and --correctness-only are mutually exclusive")
        if self.outcome == "kept" and self.category in PREDICTION_REQUIRED_CATEGORIES and not has_corr:
            missing = [
                flag for flag, ok in (
                    ("--predicted-ms", self.predicted_ms is not None),
                    ("--floor-ms", self.floor_ms is not None),
                    ("--basis", bool(self.basis.strip())),
                ) if not ok
            ]
            if missing:
                raise ValueError(
                    f"kept {self.category} change needs {', '.join(missing)} "
                    "(or --correctness-only REASON when it does not change step time)"
                )
        if self.predicted_ms is not None and self.predicted_ms <= 0:
            raise ValueError("--predicted-ms and --floor-ms must be positive")
        if self.floor_ms is not None and self.floor_ms <= 0:
            raise ValueError("--predicted-ms and --floor-ms must be positive")
        return self
