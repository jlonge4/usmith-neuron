# Developing the harness

Rules for changing `usmith/`, `methodology/`, hooks and CI. They keep the factory general across
models and chips, and keep the methodology the human's.

## 1. Where things live

| Kind of content | Home | Owner |
|---|---|---|
| Method: entitlement first, floors, predictions vs measurements, simulate first, rollout, gates | `methodology/*.md` | human |
| Measured chip/SDK facts | `methodology/hw/<chip>.md` | evidence |
| One engine's quirks (forked kernels, naming collisions, workarounds) | `engines/<engine>/NOTES.md` | engine |
| One model's state, numbers and history | `campaigns/<campaign>/` | campaign |
| Mechanism (CLI, lints, law, hooks, schemas) | `usmith/` | harness |

A fact goes in the narrowest home that is true. When unsure, go narrower; promote it later.

## 2. The methodology is human-owned

* Changing the method (a rule, a gate, a definition, an order of steps) needs human approval in
  the PR description. An agent proposes it under "Questions for the human" in STATUS.md.
* A fact enters `methodology/hw/<chip>.md` only with primary evidence: a measurement with its
  script and date, or a cited Neuron doc. No remembered or inferred numbers.
* A finding from one model is a hypothesis. It moves into `methodology/` only after it holds on a
  second model, or is shown to follow from the hardware.
* Trimming moves; it never drops. When text leaves a methodology file, the PR names where each fact
  went (`hw/`, engine NOTES, CHANGELOG) or why it is obsolete.

## 3. No model or chip in mechanism

* `usmith/` holds no model constants. Dimensions come from `campaign.yaml` and the model config.
  Chip thresholds (DMA row and bulk sizes, roofs) come from `usmith/hw.py`.
* Defaults are neutral (0, None, or required). A default must never be one model's measurement.
* Formulas cover every model family through one expression. Dense, MoE and hybrid
  linear-attention models are special cases (for example, `E_active(B)` with `moe_expert_ms = 0`),
  not branches keyed on a model.
* Model-specific behaviour lives in the engine or the campaign, never in `usmith/`.

## 4. Fail loud, never guess

* Do not infer intent from incidental signals (file mtimes, commit times, name order). Use an
  explicit selection (`USMITH_CAMPAIGN`, `.usmith/active`). When it is ambiguous, stop and list
  the options.
* A check that cannot decide (unresolved loop bound, missing config) reports WARN with what to
  supply. It never passes silently.
* Messages state only what the code guarantees. A hook that cannot enforce something says so.
* Hooks are guardrails, not security. Do not build process on the assumption that they are airtight.

## 5. Tests prove generality

* Test every harness change on small synthetic configs: at least one dense and one MoE, plus a
  hybrid linear-attention case when state or prefill is involved.
* Never test harness code against a campaign's kernels or numbers. Those are what it was debugged
  on, and passing them proves nothing general.
* A law or fit change needs a round-trip test: generate data from known parameters, fit, and
  recover them.

## 6. Cross-cutting changes

* Before merging a harness PR, test-merge it into every active campaign branch. List the conflicts
  and the steps each branch needs (formatting, `.usmith/active`, renamed APIs) in the PR.
* Before deleting "dead" code, search every live branch, not only `main`.
* CI gates only general checks. Component jobs (Rust, engines) are path-scoped, so one component
  cannot block unrelated work.

## Review checklist

1. Would this be true for a dense model, an MoE, a hybrid linear-attention model, and on another chip?
2. Does any number in `usmith/` or `methodology/` come from one model's run?
3. Does any text leave `methodology/` without a stated destination?
4. Does anything guess where it should ask or warn?
5. Do the tests use synthetic configs and cover more than one model family?
6. Does it merge cleanly into the active campaign branches, or does the PR list the steps?
