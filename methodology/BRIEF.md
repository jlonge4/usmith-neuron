# Subagent brief (LOOP.md step 4)

Generate the header with `usmith brief` (never hand-calculate shapes, TP, or floors):
```bash
usmith brief <c> --direction "..." --class kernel --nodes ... --base <sha> \
  --host <box> --cores <pair> --port <p> --owns <files> [--attribution attr.json] [--hardware <hw>]
```

## Subagent steps (in order)
1. **Checkout & lease:** `git checkout -B <name> <sha>` and `usmith lease acquire --cores <pair> --port <p> --owner <name>`.
2. **Reproduce baseline** on your cores (median of >= 5 runs after warmup; keep raw output path).
3. **Lint & simulate first:**
   * Run `usmith lint engines/<e>/kernels` (LNC1 `shared_hbm` + static DMA-count/row-size checks).
   * Run `nki.simulate` (or `multi_rank_simulate`) on 1 and 2 layers at real shapes with nonzero inputs/weights/KV. Pass criterion: `max |out - ref| / max |ref| <= 2e-2` (bf16, 1 layer). For stateful kernels, run 256-step `usmith.kernels.rollout.assert_no_drift`.
   * Localize failures with `nl.device_print(prefix, tile)`. If simulation passes but device output fails, diff manifest bindings, derived inputs, and weight sharding before writing a new harness.
4. **Compile & measure** on device with the exact same measurement as step 2.
5. **Attribute** before and after (`usmith attribute` / `usmith timeline`) and explain any prediction miss via Q, overlap, or bandwidth.
6. **Gates & checks:** `pytest -q tests`, kernel tests, `usmith gates <c>` (plus `ruff check .` on laptop).
7. **Log & commit:** `usmith tactic add` (kept or dropped, with `--predicted-ms`, `--floor-ms`, `--basis` or `--correctness-only`, `--measured` or `--projected BASIS` for any `--after`, and `--gate-file` when kept). Commit in your worktree; do not push.

## Report (under 300 words)
Baseline vs result (median, spread, raw output path), prediction vs actual, attribution before/after, gate receipt, TACTICS ID, commit SHA, and next step. Every number names its file.

*Note: never disable a library assert to get past it — find what it guards and fix the computation in a vendored copy.*
