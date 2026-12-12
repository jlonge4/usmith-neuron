"""The drift check catches a compounding per-step error that a one-step check passes."""
import numpy as np
import pytest

from usmith.kernels.rollout import assert_no_drift, rel_err, rollout

D = 32


def make_steps(seed=0):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((D, D)) / np.sqrt(D)
    a *= 0.95 / np.max(np.abs(np.linalg.eigvals(a)))  # a contracting recurrence, like a decayed state
    b = rng.standard_normal((D, D)) / np.sqrt(D)

    def ref(s, x):
        s = a @ s + b @ x
        return np.tanh(s), s

    def bounded(s, x):  # bf16-like rounding of the output and the state, error does not compound
        s = a @ s + b @ x
        s = s * (1 + 1e-3 * np.sign(np.sin(np.arange(D))))
        return np.tanh(s), s

    def biased_decay(s, x):  # decay 0.5% too weak: tiny per step, but the state drifts away
        s = (a * 1.005) @ s + b @ x
        return np.tanh(s), s

    return ref, bounded, biased_decay, rng


def inputs(rng, n):
    return [rng.standard_normal(D) for _ in range(n)]


def test_one_step_check_cannot_tell_them_apart():
    ref, bounded, biased, rng = make_steps()
    s0, x = np.zeros(D), rng.standard_normal(D)
    assert rel_err(bounded(s0, x)[0], ref(s0, x)[0]) < 2e-3
    assert rel_err(biased(s0, x)[0], ref(s0, x)[0]) < 2e-3  # a one-step test passes the biased kernel


def test_bounded_kernel_passes():
    ref, bounded, _, rng = make_steps()
    errs = rollout(bounded, ref, np.zeros(D), inputs(rng, 256))
    assert_no_drift(errs, max_rel=0.05)


def test_compounding_kernel_fails():
    ref, _, biased, rng = make_steps()
    errs = rollout(biased, ref, np.zeros(D), inputs(rng, 256))
    with pytest.raises(AssertionError, match="rel err reached|grew"):
        assert_no_drift(errs, max_rel=0.05)


def test_short_rollouts_are_rejected():
    ref, bounded, _, rng = make_steps()
    errs = rollout(bounded, ref, np.zeros(D), inputs(rng, 16))
    with pytest.raises(AssertionError, match="shorter than 256"):
        assert_no_drift(errs, max_rel=0.05)


def test_tuple_states_and_torch_tensors():
    torch = pytest.importorskip("torch")
    s = (torch.ones(3), np.ones((2, 2)))
    assert rel_err(s, (torch.ones(3), np.ones((2, 2)))) == 0.0
    assert rel_err((torch.ones(3) * 1.1,), (torch.ones(3),)) == pytest.approx(0.1, rel=1e-6)
