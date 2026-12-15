"""The logits gate's pass rule (``usmith.logits_gate.fp32_rule``) and per-path report, CPU only."""
import numpy as np

from usmith.logits_gate import fp32_rule, judge_path, rel_l2


def _case(dev_noise, bf16_noise, n=200, v=64, seed=0):
    rng = np.random.default_rng(seed)
    fp32 = rng.normal(size=(n, v)) * 3
    return fp32 + dev_noise * rng.normal(size=(n, v)), fp32 + bf16_noise * rng.normal(size=(n, v)), fp32


def test_device_closer_to_fp32_passes():
    passed, st = fp32_rule(*_case(0.1, 0.2))
    assert passed
    assert st["dev_median"] < st["bf16_median"] and st["dev_p90"] < st["bf16_p90"]
    assert st["top1_dev"] >= st["top1_bf16"]


def test_device_farther_from_fp32_fails():
    passed, st = fp32_rule(*_case(0.3, 0.1))
    assert not passed
    assert st["dev_median"] > st["bf16_median"]
    assert st["worse"] > st["n"] // 2


def test_worse_p90_alone_fails():
    """Same median as bf16, but a heavier tail: the p90 condition fails the gate."""
    _, bf16, fp32 = _case(0.1, 0.1)
    dev = bf16.copy()
    tail = np.argsort(rel_l2(bf16, fp32))[-40:]  # the worst 20% of bf16's rows, made worse
    dev[tail] = fp32[tail] + 2.0 * (bf16[tail] - fp32[tail])
    passed, st = fp32_rule(dev, bf16, fp32)
    assert st["dev_median"] == st["bf16_median"] and st["top1_dev"] >= st["top1_bf16"] - 0.05
    assert st["dev_p90"] > st["bf16_p90"]
    assert not passed


def test_lower_top1_agreement_fails_even_with_lower_rel_l2():
    dev, bf16, fp32 = _case(0.05, 0.1)
    top = fp32.argmax(-1)
    # move one row's device argmax off fp32's by a small nudge; bf16 keeps fp32's top-1 everywhere
    bf16[np.arange(len(fp32)), top] += 10.0
    dev[0] = fp32[0]
    second = np.argsort(-fp32[0])[1]
    dev[0, second] = fp32[0, top[0]] + 1e-3
    passed, st = fp32_rule(dev, bf16, fp32)
    assert st["dev_median"] < st["bf16_median"]
    assert st["top1_dev"] < st["top1_bf16"] == 1.0
    assert not passed


def test_identical_device_and_bf16_pass():
    _, bf16, fp32 = _case(0.0, 0.2)
    passed, st = fp32_rule(bf16.copy(), bf16, fp32)
    assert passed and st["worse"] == 0


def test_judge_path_reports_rule_and_worst_positions(capsys):
    dev, bf16, fp32 = _case(0.1, 0.2)
    passed, _ = judge_path("X", np.arange(100, 300), dev, bf16, fp32, worst=10)
    out = capsys.readouterr().out
    assert passed and "X: PASS (fp32 rule)" in out
    assert "device vs fp32 rel L2 median" in out and "p90" in out and "p99" in out
    worst = out.split("10 worst")[1].splitlines()[0].split("): ", 1)[1]
    assert len(worst.split(", ")) == 10
