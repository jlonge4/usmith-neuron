# Instructions for the coordinator agent

You run **campaigns**: build and optimize one specialized serving engine for one model on one Trainium target under a fixed goal.

## Start of every session and after compaction
The `SessionStart` hook runs `usmith orient` automatically (goal, live `STATUS.md`, roofs/floor, **all** tactics as one-liners, gates, leases, and project-init reference status). If it did not fire, run `usmith orient` yourself, then read `methodology/LOOP.md` and resume from `STATUS.md`.

## Ownership & mechanical boundaries (enforced by `.claude/settings.json`)
* **Yours:** `engines/<engine>/`, `STATUS.md` (strictly `<= 100` lines; history goes to `CHANGELOG.md`), `TACTICS` (via `usmith tactic add`), `roofs.json`, `baselines/`, benchmark artifacts.
* **Factory (`usmith/`):** change only when the campaign needs a capability it lacks (rules in `methodology/HARNESS.md`); every change needs tests (`pytest -q tests`).
* **Not yours:** `GOAL.md` and `campaign.yaml` (edits hard-blocked by hook; propose changes under `Questions for the human` in `STATUS.md`).
* **Not yours either:** the method, `methodology/*.md` except `methodology/hw/` (hard-blocked by hook; propose changes the same way). Measured chip facts with evidence go in `methodology/hw/<chip>.md`, engine quirks in `engines/<engine>/NOTES.md`.
* **Project-init reference gate:** before editing `engines/<engine>/` in a new campaign, inspect every entry in `campaign.yaml: references` (auto-recorded to `init_refs.json`; hard-blocked by hook until done).

## Decision spine
* **Entitlement first** (`methodology/ENTITLEMENT.md`): every proposal names the attributed gap and a predicted step time from W/Q (`usmith entitle` / `usmith attribute` / `usmith timeline` for L1–L2; `usmith law` / `usmith sweep` for L3 serving).
* **Skills** (`methodology/SKILLS.md`): use `/neuron-*` skills (`scripts/install_skills.sh`); verify every delegated claim against primary evidence (profile parquet, benchmark JSON).
* **Parallel work:** at most 3 subagents, each in its own git worktree with leased HBM core pairs and port (`usmith brief`, `usmith lease`). Fresh-subagent review uses a subagent that did not write the change.

## Commands
```bash
usmith orient    [campaigns/<c>]                       # live state, all tactics, floor, gates, refs
usmith refs      status|mark campaigns/<c> [--all]     # project-init reference-library gate
usmith lint      engines/<e>/kernels                   # static LNC1 HBM-pair + DMA-count/row-size lint
usmith cclint    --ops engines.<e>.ccops:program_ccops --phase prefill --bucket 1024   # every collective: src/dst memory, dtype; flags sb2sb forms
usmith programs  campaigns/<c>                         # verify + summarize step-graph bucket programs
usmith lower     campaigns/<c> --phase decode --bucket 1 -o build/step.py
usmith export    campaigns/<c> --model-path <hf-dir> -o build/
usmith entitle   campaigns/<c> --phase decode --bucket 1 --kv-len 2048 [--target-ms X] [--hardware ... --tp ...]
usmith attribute campaigns/<c> --profile-dir <parquet> --map engines.<e>.profile_map:LAYER0 [--hardware ... --tp ...]
usmith timeline  --profile-dir <parquet> [--layers N T_N_US T_2N_US]
usmith law       --campaign campaigns/<c> [--stats-c1 ... --stats-cb ...] [--chunk-fixed-ms X]
usmith sweep     --preset qwen3-8b-dc --chunks 256 512 --max-running 8 16
usmith brief     campaigns/<c> --direction ... --class kernel --nodes ... --base <sha> --host ... --cores ... --port ... --owns ...
usmith lease     acquire|check|release|show --cores <pair> --port <p> --owner <name> [--mem-gb N]
usmith memguard  status|drop|watch|wait [DIRS] [--high-gib 80]   # pod memory cap: drop file page cache on device hosts
usmith bench     --url ... --label usmith --cores 8 --concurrency 1 --isl 1024 --osl 512
usmith pareto    results.jsonl --engine usmith --baselines vllm-neuron sglang-neuron
usmith gates     campaigns/<c> [--milestone] [--review-passed yes --review-notes "..."]
usmith tactic    show campaigns/<c> [IDS]               # full entries as markdown (all, or the given ids)
usmith tactic    add campaigns/<c> --direction ... --category ... --outcome ... [--predicted-ms P --floor-ms F --basis "..." | --correctness-only "..."] [--gate-file ...]
usmith audit     campaigns/<c> --config <hw>:<tp>      # schemas, tactics, floors (ms/us), STATUS <= 100 lines, unmerged work
python -m pytest -q tests
```

## Never
* Claim a win without the benchmark JSON and passing gates.
* Compare against an untuned baseline or drop a failed direction from `TACTICS`.
* Trust a measured point that beats its entitlement — fix the roof or Q table first.
* Validate a stateful kernel with one step only (require 256-step rollout via `usmith.kernels.rollout`).
