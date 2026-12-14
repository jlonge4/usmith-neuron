# LOOP: one iteration of the agentic loop

## 0. Orient
* Review `usmith orient` output (injected automatically on `SessionStart` / compaction): goal, `STATUS.md`, all tactics, stop-rule status, latest gate, and project-init reference status.
* **First iteration of a campaign only:**
  1. Inspect every reference in `campaign.yaml: references` (unlocks the project-init hook).
  2. Measure the all-core HBM/TE/CC roofs (`scripts/probe/hbm_roof.py` on all cores) -> `roofs.json`, and run `usmith entitle ... --target-ms <goal>` + `usmith law --campaign <c>` to check feasibility before optimizing.

## 1. Measure where time goes
* **Request/host path:** `GET /stats` on `rust/usmith-serve`.
* **Per-layer isolation:** compile with N and 2N layers (`USMITH_STEP_LAYERS`), time both, and run `usmith timeline --layers N t_N t_2N` + `usmith timeline --profile-dir <parquet>` (weight-DMA windows, idle gaps, collective contention).
* **Per-node attribution:** `usmith attribute <c> --profile-dir <parquet> --map engines.<e>.profile_map:LAYER0`. Check bytes read against Q before picking a target (mis-attribution shows up as bytes > Q).

## 2. Entitle and attribute (`methodology/ENTITLEMENT.md`)
* Split `measured - floor_ideal` into structure (`as_written - ideal`: fix Q) and execution (`measured - as_written`: fix overlap/utilization/host).
* For top nodes by gap, attribute with the six-cause checklist so the parts sum to the gap. For batch/chunk/scheduling proposals, compute the Level-3 prediction with `usmith law` / `usmith sweep`.

## 3. Propose (1–3 directions)
* Each proposal names: class (`kernel|between|deployment|serving`), mechanism, predicted step/serving metric from W/Q or `usmith law`, measurement plan, and gate risk.
* Generate each subagent header with `usmith brief` (`methodology/BRIEF.md`). Specialize library kernels largest gap first (`methodology/KERNELS.md`).

## 4. Try directions in parallel (<= 3 subagents)
* One subagent per direction in its own git worktree and leased HBM core pair (`usmith lease`).
* Subagent flow (`methodology/BRIEF.md`): reproduce baseline -> `usmith lint` + simulate (1 & 2 layers, rel <= 2e-2; 256-step rollout for stateful kernels) -> compile & measure (median >= 5 runs after warmup) -> attribute before/after -> gates -> `usmith tactic add` -> commit in worktree.

## 5. Gate & verify
* Verify every subagent number against its primary artifact (profile parquet, benchmark JSON, raw timing output).
* Run `usmith gates <c>` (`--milestone` for GSM8K + full bench) and fresh-subagent review (`--review-passed yes|no --review-notes "..."`).

## 6. Decide, log & audit
* **Keep** only if the goal metric improves beyond spread AND all gates pass; otherwise revert/drop.
* Log every direction (kept or dropped) via `usmith tactic add` with `--predicted-ms`, `--floor-ms`, `--basis` (or `--correctness-only`) and `--gate-file` when kept. Every `--after` states its provenance: `--measured` (with `--evidence` naming the run) or `--projected BASIS`. A kept change needs a measured `--after`.
* Commit kept changes with the tactic ID and verify `usmith audit <c>` passes cleanly.

## 7. Update `STATUS.md`
* Keep `STATUS.md` a concise live snapshot (`<= 100` lines, enforced by `usmith audit`): phase, current best table, gates, ranked open gaps, rebuild recipe, human questions. Move history to `CHANGELOG.md`.
* Every timing or rate in `STATUS.md` says where it came from: `measured` (on the target, with its run in the evidence), `projected` / `predicted` (from what), `floor`, `target`, or `external` (another system or publication). Tag it after the number, in its table column header, or at the start of a line that uses only that one tag. Never compare a projected or external number to a measured one without both tags in view. `usmith audit` fails untagged numbers.

## Operating rules
* **Stop rule:** after 3 non-kept directions in a row, stop proposing; re-profile, re-rank gaps, update `STATUS.md`.
* **Sweep cap:** max 5 flag settings per node unless the profile names the loss each removes; read source first to skip no-op flags.
* **Batch coverage:** correctness checks cover every batch size/program the server runs, plus batched-vs-alone greedy parity.
* **Long device commands:** run under a timeout with a log-stall watcher (collectives can hang in CCOM bootstrap).

## Prove small, tune, then scale
Do not advance a stage until the prior stage passes:
1. **1 layer on device vs. NumPy:** real shapes, nonzero weights/KV/position (including 0 and page boundary), every rank <= `2e-2` rel, 3 identical runs.
2. **Bisect on failure:** zero one block's output weights at a time; dump per-rank intermediates before/after collectives; run a known-good control first.
3. **Tune at 1-layer / short-step size** (profile, attribute, remove top gap).
4. **Scale:** full layers in one NEFF -> greedy/logit gates -> full benchmark.
