# LOOP: one iteration of the agentic loop

The coordinator follows these steps every iteration. A campaign spans days and
many context compactions: after each compaction, reread `GOAL.md`, `STATUS.md`
and this file, then continue from STATUS.

## 0. Orient
* Reread `GOAL.md` (the fixed definition of success), `STATUS.md` (plan, current best, open directions)
  and the last 20 entries of `TACTICS.md`.
* `usmith tactic search <campaign> <keyword>` before proposing anything similar to past work.
* **First iteration of a campaign only:** measure the roof on the target with every core loaded at once
  (`scripts/probe/hbm_roof.py` on all cores; a one-core roof overstated a TP8 floor by 2x), then compare
  each GOAL number with its floor (`usmith entitle ... --target-ms <goal step ms>`). A goal below its floor cannot be reached by
  tuning: write that under "Questions for the human" in STATUS before any optimization work.

## 1. Measure where the time goes (profile selectively, at the level you look for a gain)
* **Request path:** queueing, scheduling, prefill, decode steps, host vs exec per step
  (`/stats` on the server, `engine.stats()`). Use this to find runtime overhead outside the step NEFF.
* **Step:** per-node device times from the profile. Kernels lowered by `usmith lower` name instructions
  `<node>::...` (`usmith.profile.neuron.node_times`). Kernels composed from nkilib carry nkilib source
  locations instead. Map source files to nodes in the engine (`engines/<e>/profile_map.py`) and run
  `usmith attribute <c> --profile-dir <parquet> --map <module:dict>` on a 1-layer build: per node, span,
  floor, bytes read vs Q, and % of roof. Skills: `neuron-nki-profiling`,
  `neuron-nki-profile-querying`, `neuron-explorer-profile-schema`; for the baselines,
  `neuron-framework-profiling-vllm-neuron` and `neuron-framework-profile-analysis-vllm-neuron`.
* **Kernel:** the engine timeline inside one kernel (TE / VE / ACT / GpSimd / DMA rows).
* **Per layer, in isolation:** compile the step with N and 2N layers at the served per-rank shapes
  and time both; `usmith timeline --layers N t_N t_2N` gives the per-layer time and the fixed cost
  (prep, head, launch). Every engine provides this short-step build from its first fused step on
  (the Qwen3 engine: `USMITH_STEP_LAYERS=<n>` on `compile step_tp`).
  A short build compiles and times in about a minute, so test kernel changes here, not through the
  server. Profile the 2N build and read one middle layer: the weight-DMA timeline (each weight's load
  window and GB/s), the windows where no weight DMA runs, and what runs on the critical path in those
  windows (collectives, norms, HBM round trips between kernels): `usmith timeline --profile-dir <parquet>`.
* **Check attribution against Q before choosing a target.** A node whose bytes read exceed its Q is
  mis-attributed or does extra traffic. In a fused build, a later kernel's reads can carry an earlier
  kernel's source locations (a head's weight reads showed up under the QKV kernel).

## 2. Entitle and attribute (methodology/ENTITLEMENT.md)
* `usmith entitle <campaign> --phase decode --bucket B --kv-len L --node-times nodes_us.json`
* Split the gap into structure (as_written - ideal) and execution (measured - as_written).
* For the top nodes by gap, attribute with the six-cause checklist. **The parts must sum to the gap.**

## 3. Propose
* Propose one to three directions. Each must state:
  * the class: kernel, between, deployment or serving;
  * the mechanism (which cause it removes);
  * a **predicted** new step time computed from W/Q and the attribution, for the code as it will be
    called (a library kernel tiled into N calls moves N times its per-call bytes);
  * how it will be measured, and which gates it risks.
* Prefer directions that remove the largest attributed gap. Prefer reuse of past wins (TACTICS).
* Generate each brief with `usmith brief` (methodology/BRIEF.md).
* Specialize library kernels largest gap first, following KERNELS.md "Specializing a library kernel to the
  model's shapes": profile the kernel at the engine's shapes, name the loss, remove it in a vendored copy.

## 4. Try directions in parallel
* One subagent per direction, each in its own git worktree and on its own NeuronCores
  (`NEURON_RT_VISIBLE_CORES`). Subagents never share cores with a benchmark run. At most 3 at a time:
  the coordinator must check every reported number against its evidence.
* Brief each one with `methodology/BRIEF.md`. The brief carries the attribution rows and the
  prediction. The subagent's steps and rules are in that file.
* A subagent's job:
  1. Implement: edit `engines/<engine>/engine.py` (program edits) and/or `engines/<engine>/kernels/`
     (NKI). Kernel authoring uses `neuron-nki-writing`, compile errors use `neuron-nki-debugging`, and
     API questions use `neuron-nki-docs`.
  2. Run the kernel tests against the reference (`usmith.kernels.reference` is the oracle).
  3. Entitle the kernel (Level 1) and profile it. Explain measured vs predicted.
  4. Integrate, regenerate the step NEFFs (`usmith lower` -> compile), and measure the step (median of
     >= 5 runs after warmup, with spread). Measure on the whole serving step, or with a full benchmark
     run when the change touches scheduling or deployment.
  5. Report: the diff, the numbers, the prediction vs actual, and the explanation of any miss through Q.

## 5. Gate (a faster change can still be wrong)
* Before relaying a subagent's number, check it against the evidence the report names: profile
  rows, raw timing output, benchmark JSON. A table must sum to the measured total, or, with
  overlapping spans, account for all bytes read. A "PASS" must come from a numeric comparison.
* `usmith gates <campaign>` runs the unit tests, kernel tests vs reference, and the real-checkpoint smoke
  and logit check.
* **Fresh-subagent review:** a new subagent that did not write the change reviews the diff, the numbers
  and the entitlement claims. It checks numerics, races (missing runtime edges, schedule edges with data
  flow, KV aliasing), measurement validity (warmup, same cores, same buckets) and whether the
  explanation sums to the gap. Record the result with `--review-passed yes|no --review-notes ...`.
* At milestones: `usmith gates <campaign> --milestone` runs the full benchmark and the GSM8K accuracy
  gate against the baseline's score.

## 6. Decide and log
* **Keep** only if the goal metric improves beyond noise (non-overlapping spread over >= 5 runs) AND all
  gates pass. Otherwise drop or revert.
* Log every direction, kept or not:
  `usmith tactic add <campaign> --direction ... --category ... --outcome ... --metric ... --before ... --after ... --entitlement "pred X us, got Y us, miss because ..." --lesson ...`
  A **kept** kernel, between or deployment entry is refused without `--predicted-ms`, `--floor-ms`
  and `--basis` (how the code *as called* moves its bytes: tiles, calls per step, re-reads), or
  `--correctness-only REASON` for a change that does not alter step time. A prediction above 2x the floor
  prints PREDICTION GAP: name the Q term the floor does not see, and look for a kernel or layout that
  removes it, before building on that choice.
* Commit kept changes with the tactic id in the message.

## 7. Update STATUS.md
* Plan, current best numbers (with commit), the frontier if relevant, the open directions ranked by
  attributed gap, and blockers for the human.

## Rules
* Never redefine success. `GOAL.md` changes only with the human's approval. Record proposed changes
  under "Questions for the human" in STATUS.
* A measured point that beats its entitlement means a roof or a Q table is wrong. Stop and fix it.
* Don't compare whole-model latency with one op's roof. Entitle and measure the same thing.
* Make one change per measurement. Use the same cores, buckets, SDK and benchmark config as the
  baseline row you compare against.
* The baselines must be tuned honestly (see GOAL.md). A win over a mis-configured baseline is not a win.
* **Stop rule:** after three directions in a row that each move the step by less than run-to-run spread,
  stop proposing; re-profile, re-rank the gaps and write the new ranking to STATUS first.
* Cap a flag or argument sweep at five settings per node unless the profile names the loss each one
  removes. Read where a flag is used in the source before measuring it: several library flags were not
  on the call path at all (no-ops).
* Correctness checks cover every batch size and program the server runs, plus a batched-vs-alone
  greedy comparison. B=1 checks passed while a B=8 layout bug produced wrong text.
* Every long device command runs under a timeout, and a watcher flags a log that stops changing.
  A first collective execution can hang for its bootstrap timeout without failing.

## Prove small, tune, then scale

Every new step program (new TP, LNC, kernel, or layout) goes through these stages in order. Do not start a
stage until the one before passes.

1. **One layer on device against NumPy.** A per-rank runner loads real-shape inputs (nonzero weights,
   nonzero KV history, a nonzero position, several positions including 0 and a page boundary), runs the
   1-layer NEFF on every rank, and compares every rank's output with a NumPy reference at relative
   2e-2. Run each case 3 times: the results must be identical. A 1-layer compile and run takes seconds,
   so iterate here, not through the server.
2. **Bisect inside the layer** when it fails: zero one block's output weights at a time (MLP down,
   attention o_proj) to find the block; add debug outputs for intermediates (before and after each
   collective) and compare each with its NumPy value per rank. Run a known-good control (the TP1 layer,
   or the same layer on one rank) through the same runner first, to prove the runner and the reference.
3. **Tune the layer** (profile, attribute, remove the largest gap) at the 1-layer size.
4. **Scale**: all layers in one NEFF, then greedy tokens against the reference engine, then the benchmark.

A multi-layer engine built on a layer that never passed stage 1 is not evidence of anything.
