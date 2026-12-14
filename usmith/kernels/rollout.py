"""Multi-step validation for kernels that carry state from one step to the next.

A one-step check against a reference cannot see error that compounds: a recurrent state (Gated DeltaNet,
any linear attention), a conv history, or a KV cache the kernel itself writes is read back on the next step,
so a small per-step error can grow over a 1,000-token reply. `rollout` runs the kernel and the reference side
by side for many steps, each fed its OWN previous state, and records the error at every step;
`assert_no_drift` fails when the error ends too large or is still growing.

    errs = rollout(kernel_step, ref_step, state0, inputs)       # step(state, x) -> (out, new_state)
    assert_no_drift(errs, max_rel=0.05)

Errors are relative to the reference's largest magnitude at that step, so they read as a fraction of scale.
Inputs and states may be numpy arrays, torch tensors, or tuples/lists of them.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np


def _arrays(x: Any) -> list[np.ndarray]:
    if isinstance(x, (tuple, list)):
        return [a for item in x for a in _arrays(item)]
    if hasattr(x, "detach"):  # torch
        x = x.detach().cpu().float().numpy()
    return [np.asarray(x, dtype=np.float64)]


def rel_err(got: Any, ref: Any) -> float:
    """max |got - ref| / max |ref| over every array in got/ref (paired in order)."""
    g, r = _arrays(got), _arrays(ref)
    if len(g) != len(r):
        raise ValueError(f"got {len(g)} arrays, reference {len(r)}")
    num = max(float(np.max(np.abs(a - b))) for a, b in zip(g, r))
    den = max(float(np.max(np.abs(b))) for b in r)
    return num / den if den else num


@dataclass
class RolloutErrors:
    out: list[float]
    state: list[float]

    @property
    def steps(self) -> int:
        return len(self.out)

    def summary(self) -> str:
        n = self.steps
        q = max(1, n // 4)
        return (f"{n} steps: output rel err first {np.mean(self.out[:q]):.2e} last {np.mean(self.out[-q:]):.2e} "
                f"max {max(self.out):.2e}; state rel err first {np.mean(self.state[:q]):.2e} "
                f"last {np.mean(self.state[-q:]):.2e} max {max(self.state):.2e}")


def rollout(kernel_step: Callable, ref_step: Callable, state0: Any, inputs: Iterable[Any]) -> RolloutErrors:
    """Run both steps over `inputs`, each carrying its own state; return per-step output and state errors."""
    ks, rs = state0, state0
    out_e, st_e = [], []
    for x in inputs:
        k_out, ks = kernel_step(ks, x)
        r_out, rs = ref_step(rs, x)
        out_e.append(rel_err(k_out, r_out))
        st_e.append(rel_err(ks, rs))
    if not out_e:
        raise ValueError("no inputs")
    return RolloutErrors(out_e, st_e)


def assert_no_drift(errs: RolloutErrors, *, max_rel: float, max_growth: float = 2.0, min_steps: int = 256) -> None:
    """Fail if the run was too short, any late error exceeds max_rel, or error is still growing.

    Growth compares the mean error of the last quarter of the steps with the second quarter (the first
    quarter is skipped as warm-up, where the state is still small). A bounded kernel stays near 1x;
    compounding error keeps climbing.
    """
    n = errs.steps
    if n < min_steps:
        raise AssertionError(f"rollout of {n} steps is shorter than {min_steps}: drift needs a long run")
    q = n // 4
    for name, e in (("output", errs.out), ("state", errs.state)):
        late = max(e[q:])
        if late > max_rel:
            raise AssertionError(f"{name} rel err reached {late:.3e} > {max_rel:.1e} ({errs.summary()})")
        early, last = float(np.mean(e[q:2 * q])), float(np.mean(e[-q:]))
        if early > 0 and last / early > max_growth:
            raise AssertionError(f"{name} error grew {last / early:.1f}x from the second to the last quarter "
                                 f"(limit {max_growth}x): compounding drift ({errs.summary()})")
