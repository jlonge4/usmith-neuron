# Device rules and host discipline

Chip-specific measured facts live in `methodology/hw/<chip>.md` (e.g. `methodology/hw/trn2.md`). Add facts only with primary evidence.

## Kernels that carry state between steps

Any kernel whose output state feeds the next step (linear-attention / Gated DeltaNet recurrent state, short-conv history, self-written KV cache) must be validated over **at least 256 consecutive steps, each fed its own previous state**, not one step:

```python
from usmith.kernels.rollout import rollout, assert_no_drift
errs = rollout(kernel_step, ref_step, state0, inputs)   # step(state, x) -> (out, new_state)
assert_no_drift(errs, max_rel=...)                       # bounded late error, no growth
print(errs.summary())                                    # put this in TACTICS lesson
```

Run in `nki.simulate` before the device, then again on device at real dtypes. Keep recurrent state fp32 end-to-end unless the reference is not fp32.

## Shared-host discipline

* **Worktrees:** branch from the campaign head (`git checkout -B <name> <sha>`), not `main`.
* **Simulate & lint before compiling:** run `nki.simulate` (1 and 2 layers, real shapes, nonzero inputs) and `usmith lint engines/<e>/kernels` before a 2–10 min device compile.
* **Core & RAM leases:** cores share HBM in pairs — lease both cores of a pair or neither (`usmith lease acquire --cores <pair> --port <p> --owner <name> --mem-gb <peak>`). `/dev/shm` counts toward host RAM (117.9 GiB cap on `trn2.3xlarge`); put weights, NEFFs, and big logs on local NVMe, never `/dev/shm` or synced home dirs, and run one export/build at a time.
* **Entitlement on the host you run on:** never compute floors by hand — run `usmith entitle ... --hardware <host> --tp <N>` and `usmith attribute`.
* **Mechanical hooks (`.claude/settings.json`):** edits to `GOAL.md`/`campaign.yaml`, method docs (`methodology/*.md` except `hw/`), `site-packages`/outside-repo paths, unbracketed `pkill -f`, un-leased device runs, and pre-init edits to `engines/` are blocked automatically.
