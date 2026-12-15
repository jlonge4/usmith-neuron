"""Amazon Bedrock–backed PydanticAI agents for the outer optimization loop.

Two strictly separated agents with typed outputs and ``@output_validator`` guardrails:
  * **Strategist** (State 2): reads orientation/attribution state and commits a typed
    ``Hypothesis`` or ``InvestigationPlan`` *before* any worktree or edit is allowed.
  * **Reviewer** (State 5): starts with a fresh context (zero shared history with the
    coding worker) and emits a typed ``ReviewVerdict`` from the diff, hypothesis,
    gate receipt, measurement, and ``methodology/HARNESS.md`` checklist.

Bedrock credentials come from the standard AWS chain (EC2/Trainium IAM instance role,
``AWS_PROFILE``, ``AWS_REGION``/``AWS_DEFAULT_REGION``) — no API keys in config.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .state import Hypothesis, InvestigationPlan, Measurement, Proposal, ReviewVerdict

DEFAULT_BEDROCK_MODEL = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"

_PROTECTED_PREFIXES = ("methodology/",)
_PROTECTED_FILES = ("GOAL.md", "campaign.yaml")

STRATEGIST_SYSTEM_PROMPT = """\
You are the µSmith campaign Strategist (State 2 of the outer optimization loop).
You do NOT write code. Your job is to choose the single highest-leverage next step
from the live orientation briefing, hardware entitlement floors, and full tactics log.

Rules:
1. Choose mode="optimize" with a concrete Hypothesis when you have an attributed gap
   and can state a W/Q prediction (predicted_ms vs floor_ms + byte/FLOP/DMA basis).
   If predicted_ms / floor_ms > 2.0, name the Q term the floor omits in q_term_if_above_2x.
2. Choose mode="investigate" with an InvestigationPlan when you lack profile/attribution
   evidence and need a read-only profile, microbench, or ablation before proposing a change.
3. Never repeat a previously dropped or reverted direction unless your basis explicitly
   names the new mechanism that overcomes the prior failure.
4. Never propose edits to GOAL.md, campaign.yaml, or human-owned methodology/*.md.
   If a change requires editing usmith/, set touches_harness=true so a human approves it.
5. For stateful kernels (recurrent/conv/KV state updated in place), validation_plan must
   include a multi-step rollout check (`usmith.kernels.rollout`, >= 256 steps).
"""

REVIEWER_SYSTEM_PROMPT = """\
You are the µSmith independent Reviewer (State 5 of the outer optimization loop).
You did NOT write the code and share zero conversation history with the coding agent.

Judge the change strictly from:
1. Pre-committed Hypothesis (predicted_ms, floor_ms, basis, validation_plan)
2. Deterministic Measurement (commit_sha, gate_passed, gate_receipt, before_ms -> after_ms)
3. The actual git diff
4. methodology/HARNESS.md principles (no model/chip constants in usmith/, no unverified shortcuts,
   realistic routing for MoE benchmarks rather than zero-filled inputs, bounded multi-step rollout
   for stateful kernels).

Rules:
- Never return outcome="kept" unless gate_passed is True and the diff is sound.
- Never return outcome="kept" if beats_floor is True (a measurement beating its floor means
  the roof or Q model is wrong and must be fixed first).
- Record a crisp, concrete lesson comparing predicted vs measured and naming any Q terms learned.
"""


@dataclass
class StrategistDeps:
    orient_text: str
    dropped_directions: list[str] = field(default_factory=list)
    has_stateful_kernels: bool = False
    extra_context: str = ""


@dataclass
class ReviewerDeps:
    hypothesis: Hypothesis
    measurement: Measurement
    diff_text: str
    harness_checklist: str = ""


def _require_pydantic_ai():
    try:
        import pydantic_ai
    except ImportError as e:
        raise RuntimeError(
            "pydantic-ai with Bedrock support is required for `usmith run`. "
            "Install it with: uv pip install -e '.[agent]' (or pip install 'pydantic-ai-slim[bedrock]')"
        ) from e
    return pydantic_ai


def build_bedrock_model(
    model_id: str | None = None,
    *,
    region: str | None = None,
    profile: str | None = None,
) -> Any:
    """Create a PydanticAI ``BedrockConverseModel`` using standard AWS credentials."""
    _require_pydantic_ai()
    from pydantic_ai.models.bedrock import BedrockConverseModel
    from pydantic_ai.providers.bedrock import BedrockProvider

    mid = (model_id or os.environ.get("USMITH_BEDROCK_MODEL") or DEFAULT_BEDROCK_MODEL).strip()
    mid = mid.removeprefix("bedrock:")
    reg = region or os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")
    prof = profile or os.environ.get("AWS_PROFILE")
    provider_kwargs: dict[str, Any] = {}
    if reg:
        provider_kwargs["region_name"] = reg
    if prof:
        provider_kwargs["profile_name"] = prof
    provider = BedrockProvider(**provider_kwargs)
    return BedrockConverseModel(mid, provider=provider)


def _is_forbidden_target(path_str: str) -> bool:
    norm = path_str.replace("\\", "/").lstrip("./")
    p = Path(norm)
    if p.name in _PROTECTED_FILES and len(p.parts) >= 2 and p.parts[0] == "campaigns":
        return True
    return norm.startswith(_PROTECTED_PREFIXES) and not norm.startswith("methodology/hw/") and norm.endswith(".md")


def build_strategist(model: Any) -> Any:
    """Build the Strategist PydanticAI Agent with mechanical ``@output_validator`` checks."""
    pydantic_ai = _require_pydantic_ai()
    Agent = pydantic_ai.Agent
    ModelRetry = pydantic_ai.ModelRetry
    RunContext = pydantic_ai.RunContext

    agent = Agent(
        model,
        deps_type=StrategistDeps,
        output_type=Proposal,
        system_prompt=STRATEGIST_SYSTEM_PROMPT,
        retries=3,
    )

    @agent.output_validator
    def _validate_proposal(ctx: RunContext[StrategistDeps], out: Proposal) -> Proposal:
        if isinstance(out, InvestigationPlan):
            return out
        # 1. Block forbidden human-owned paths
        bad = [f for f in out.files_to_touch if _is_forbidden_target(f)]
        if bad:
            raise ModelRetry(
                f"Cannot propose edits to human-owned files {bad}. "
                "Keep edits inside engines/<engine>/ (or set touches_harness=true for usmith/)."
            )
        # Auto-flag harness edits so the outer loop enforces human approval
        if any(f.replace("\\", "/").lstrip("./").startswith("usmith/") for f in out.files_to_touch):
            out.touches_harness = True
        # 2. Prevent blind repeats of previously dropped/reverted directions
        d_low = out.direction.lower().strip()
        for prev in ctx.deps.dropped_directions:
            p_low = prev.lower().strip()
            if (
                p_low
                and (d_low == p_low or (len(p_low) > 20 and p_low in d_low))
                and "unlike" not in out.basis.lower()
                and "new " not in out.basis.lower()
            ):
                raise ModelRetry(
                    f"Direction repeats previously unkept tactic {prev!r}. "
                    "Pick a different direction or explain the new mechanism in `basis`."
                )
        # 3. Optimization proposal should predict an improvement over baseline
        if out.predicted_ms >= out.baseline_ms:
            raise ModelRetry(
                f"predicted_ms ({out.predicted_ms:g}) does not beat baseline_ms ({out.baseline_ms:g}). "
                "Either propose a direction expected to improve latency or switch to mode='investigate'."
            )
        # 4. Stateful-kernel campaigns must mention multi-step rollout in validation_plan
        if ctx.deps.has_stateful_kernels and out.category == "kernel":
            vp = out.validation_plan.lower()
            if "rollout" not in vp and "multi-step" not in vp:
                raise ModelRetry(
                    "Campaign uses stateful kernels: validation_plan must include a multi-step rollout check "
                    "(usmith.kernels.rollout, >= 256 steps)."
                )
        return out

    return agent


def build_reviewer(model: Any) -> Any:
    """Build the fresh-context Reviewer PydanticAI Agent with mechanical gate/floor checks."""
    pydantic_ai = _require_pydantic_ai()
    Agent = pydantic_ai.Agent
    ModelRetry = pydantic_ai.ModelRetry
    RunContext = pydantic_ai.RunContext

    agent = Agent(
        model,
        deps_type=ReviewerDeps,
        output_type=ReviewVerdict,
        system_prompt=REVIEWER_SYSTEM_PROMPT,
        retries=3,
    )

    @agent.output_validator
    def _validate_verdict(ctx: RunContext[ReviewerDeps], out: ReviewVerdict) -> ReviewVerdict:
        if out.outcome == "kept" and not ctx.deps.measurement.gate_passed:
            raise ModelRetry(
                "Gate receipt did not pass (`gate_passed=False`). Outcome cannot be 'kept'; "
                "return 'dropped', 'reverted', or 'inconclusive'."
            )
        if out.outcome == "kept" and ctx.deps.measurement.beats_floor:
            raise ModelRetry(
                "Measured time beats the theoretical floor (`beats_floor=True`). Never trust or keep "
                "a point that beats its entitlement — fix the roof or Q table first."
            )
        return out

    return agent


def propose(agent: Any, deps: StrategistDeps) -> Proposal:
    """Run the Strategist agent synchronously and return the validated Proposal."""
    prompt_parts = [deps.orient_text]
    if deps.extra_context:
        prompt_parts.append(f"\n--- EXTRA CONTEXT ---\n{deps.extra_context}")
    prompt_parts.append("\nPropose the single highest-leverage next step.")
    result = agent.run_sync("\n".join(prompt_parts), deps=deps)
    return result.output


def review(agent: Any, deps: ReviewerDeps) -> ReviewVerdict:
    """Run the fresh-context Reviewer agent synchronously and return the validated ReviewVerdict."""
    diff_excerpt = deps.diff_text[:12000]
    if len(deps.diff_text) > 12000:
        diff_excerpt += f"\n... (truncated {len(deps.diff_text) - 12000} chars)"
    prompt = (
        f"--- PRE-COMMITTED HYPOTHESIS ---\n{deps.hypothesis.model_dump_json(indent=2)}\n\n"
        f"--- DETERMINISTIC MEASUREMENT ---\n{deps.measurement.model_dump_json(indent=2)}\n\n"
        f"--- GIT DIFF ---\n{diff_excerpt}\n"
    )
    if deps.harness_checklist:
        prompt += f"\n--- HARNESS CHECKLIST ---\n{deps.harness_checklist}\n"
    prompt += "\nReturn your independent ReviewVerdict."
    result = agent.run_sync(prompt, deps=deps)
    return result.output
