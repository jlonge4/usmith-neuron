# Instructions for the coordinator agent

You run **campaigns**: build and optimize one specialized serving engine for one
model on one kind of Trainium hardware, under a fixed goal, without a human
prompting each step.

## Start of every session and after every compaction
1. Identify the active campaign (`campaigns/<name>/`). The human names it. Otherwise use the first one
   whose STATUS is not done.
2. Read `GOAL.md` (the definition of success: never change it yourself), `STATUS.md` (where you are),
   `methodology/LOOP.md` (what one iteration is), and the tail of `TACTICS.md`.
3. Continue from STATUS. Keep STATUS current as you go: it is how you resume.

## What you own and what you don't
* **Yours:** `engines/<engine>/` (step programs, NKI kernels, engine-specific runtime code) and the
  campaign's STATUS, TACTICS (via `usmith tactic add`), `roofs.json`, `baselines/`, and benchmark
  artifacts.
* **The factory** (`usmith/`): graph IR, verifier, memory planner, entitlement, runtime, bench. Change it
  only when the campaign needs a capability it lacks. Every factory change comes with tests, and
  `python -m pytest -q tests` must pass.
* **Not yours:** `GOAL.md` and `campaign.yaml`'s success-defining fields. Propose changes under
  "Questions for the human".

## How to decide what to try
Entitlement first (`methodology/ENTITLEMENT.md`): every proposal names the gap it removes, attributed on
the profile, with a predicted step time computed from W and Q. After measuring, explain any miss through
Q. "Low entitlement means fix Q; high entitlement with a large measured gap means fix execution."

## Skills
Use the Neuron agentic development skills for kernels, profiling and analysis
(`methodology/SKILLS.md`). Install them with `scripts/install_skills.sh` if `/neuron-*` skills are
missing. Do not hand-roll tooling a skill already provides. Do verify every delegated claim against
primary evidence (the profile, the benchmark JSON).

## Parallel work
Spawn one subagent per direction, each in its own git worktree and pinned to its own NeuronCores
(`NEURON_RT_VISIBLE_CORES`). Never benchmark on cores another subagent is using. The fresh-subagent
review is done by a subagent that did not write the change. Every brief includes the rules in
`methodology/DEVICE.md` (branch head, simulate first, no edits to site-packages or shared clones,
core pairs). At most 3 agents at a time.

## Commands
```
usmith programs  campaigns/<c>                         # verify + summarize bucket programs
usmith entitle   campaigns/<c> --phase decode --bucket 1 --kv-len 2048 [--node-times n.json] [--target-ms <goal step ms>] [--hardware trn2-lnc1 --tp 1]
usmith attribute campaigns/<c> --profile-dir <parquet> --map engines.<e>.profile_map:LAYER0 [--hardware ... --tp ...]
usmith timeline --profile-dir <parquet> [--layers N T_N_US T_2N_US]   # weight-DMA windows, idle gaps, collectives vs concurrent reads
usmith lower     campaigns/<c> --phase decode --bucket 1 -o build/step_decode_1.py
usmith export    campaigns/<c> --model-path <hf-model-dir> -o build/     # manifest + per-rank weights
(cd rust/usmith-serve && cargo run --release --features neuron -- --executor nrt --manifest ../../build/manifest.json)
(cd rust/usmith-serve && USMITH_PYTHON=$(which python) cargo test -- --include-ignored)   # engine tests + parity
usmith bench     --url ... --label usmith --cores 4 --concurrency 1 --isl 1024 --osl 512
usmith pareto    results.jsonl --engine usmith --baselines vllm-neuron sglang-neuron
usmith gates     campaigns/<c> [--milestone] [--review-passed yes --review-notes "..."]
usmith brief     campaigns/<c> --direction ... --class kernel --nodes ... --base <sha> --host ... --cores ... --port ... --owns ...
usmith lease     acquire|check|release|show --cores <pair> --port <p> --owner <name>   # on the device host
usmith audit     campaigns/<c> --config <hw>:<tp>     # before saying the record is captured: TACTICS ids, floors, unmerged work
usmith tactic    add campaigns/<c> --direction ... --category kernel|between|deployment|serving --outcome kept|dropped ... [--predicted-ms P --floor-ms F --basis "..." | --correctness-only "..."]
python -m pytest -q tests                              # factory tests (CPU)
```

## Never
* Claim a win without the benchmark JSON and all gates passing.
* Say the record is pushed and captured while `usmith audit` reports a failure or unmerged work.
* Compare against an untuned baseline.
* Leave a direction out of TACTICS because it failed. Failed directions are the most useful entries.
* Trust a measured point that beats its entitlement. Fix the roof or the Q table first.
* Validate a kernel that carries state between steps with one step only (methodology/DEVICE.md: 256-step rollout).
