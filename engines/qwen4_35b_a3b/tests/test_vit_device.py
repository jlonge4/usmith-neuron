"""The image-embedding gate (``vit_device.embedding_gate``): the text gate's fp32 rule over rows. NumPy only."""
import numpy as np

from engines.qwen4_35b_a3b.vit_device import embedding_gate


def _case(dev_noise, bf16_noise=1e-2, seed=0):
    rng = np.random.default_rng(seed)
    fp32 = rng.normal(size=(196, 2048)).astype(np.float32)
    bf16 = fp32 + bf16_noise * rng.normal(size=fp32.shape).astype(np.float32)
    dev = fp32 + dev_noise * rng.normal(size=fp32.shape).astype(np.float32)
    return dev, bf16, fp32


def test_gate_passes_when_device_is_closer_than_bf16():
    ok, st = embedding_gate(*_case(0.9e-2), ranks_same=True)
    assert ok and st["n"] == 196 and st["dev_median"] < st["bf16_median"]


def test_gate_fails_on_worse_median_or_p90():
    ok, st = embedding_gate(*_case(1.1e-2), ranks_same=True)
    assert not ok and st["dev_median"] > st["bf16_median"]
    dev, bf16, fp32 = _case(0.9e-2)
    dev[:40] += 0.05 * np.abs(fp32[:40])  # a fifth of the rows much worse: p90 fails, median holds
    ok, st = embedding_gate(dev, bf16, fp32, ranks_same=True)
    assert not ok and st["dev_median"] <= st["bf16_median"] and st["dev_p90"] > st["bf16_p90"]


def test_gate_fails_when_ranks_differ_or_nan():
    assert not embedding_gate(*_case(0.5e-2), ranks_same=False)[0]
    dev, bf16, fp32 = _case(0.5e-2)
    dev[3, 7] = np.nan
    assert not embedding_gate(dev, bf16, fp32, ranks_same=True)[0]


def test_golden_inputs_cast_to_the_neff_dtype():
    import ml_dtypes

    from engines.qwen4_35b_a3b.vit_device import _as_spec
    x = np.array([[0.1, -2.5]], np.float32)
    bits = x.astype(ml_dtypes.bfloat16).view(np.uint16)
    assert _as_spec(x, "fp32").dtype == np.float32
    assert np.array_equal(_as_spec(bits, "fp32"), x.astype(ml_dtypes.bfloat16).astype(np.float32))
    assert _as_spec(x, "bf16").dtype == ml_dtypes.bfloat16
