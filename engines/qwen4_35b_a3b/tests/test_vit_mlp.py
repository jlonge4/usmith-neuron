"""Vision-encoder MLP (LN2 + fc1 + bias + tanh GELU + fc2 + bias) on the vendored nkilib CTE MLP
(``kernels/vit_mlp.py``) in ``nki.simulate`` at TP8 per-rank shapes, all 8 ranks summed as the step's
all-reduce does, vs the TP1 reference kernels (``usmith.kernels.vision``).

Row-parallel fc2: every rank adds its partial sum; only rank 0 passes the real fc2 bias (the others pass
zeros), so the bias is added once. The residual is added after the all-reduce, outside the kernel.
"""
import numpy as np
import pytest

nki = pytest.importorskip("nki", reason="needs NKI (the Neuron SDK, or the NKI CPU simulator)")
pytest.importorskip("nkilib.core.mlp.mlp_cte.mlp_cte", reason="needs nkilib")

import ml_dtypes
from nkilib.core.utils.common_types import ActFnType, NormType

from engines.qwen4_35b_a3b.kernels.vit_mlp import mlp
from usmith.kernels import registry
from usmith.kernels import vision as _vk  # noqa: F401

TP, H, I = 8, 1152, 4304
BF = ml_dtypes.bfloat16


def bf(x):
    return np.asarray(x, np.float32).astype(BF)


def f32(x):
    return np.asarray(x).astype(np.float32)


def _ref(kernel, attrs, *ins):
    return registry.get(kernel).ref(attrs, [f32(t) for t in ins], [])[0]


@pytest.mark.parametrize("rows", [784, 256])
def test_vit_mlp_ranks_sum_to_tp1(rows):
    rng = np.random.default_rng(rows)
    x = bf(rng.normal(size=(rows, H)))
    g, b = bf(1 + 0.1 * rng.normal(size=H)), bf(0.1 * rng.normal(size=H))
    w1, b1 = bf(rng.normal(size=(H, I)) / np.sqrt(H)), bf(0.1 * rng.normal(size=I))
    w2, b2 = bf(rng.normal(size=(I, H)) / np.sqrt(I)), bf(0.1 * rng.normal(size=H))
    h = _ref("layernorm", {"eps": 1e-6}, x, g, b)
    u = _ref("linear_bias", {"act": "gelu_pytorch_tanh"}, h, w1, b1)
    want = _ref("bias_residual", {}, _ref("linear", {}, u, w2), b2)

    ir = I // TP
    total = np.zeros((rows, H), np.float32)
    for r in range(TP):
        cols = slice(r * ir, (r + 1) * ir)
        wu = np.ascontiguousarray(w1[:, cols])
        out = nki.simulate(mlp)(
            x[None], wu, wu, np.ascontiguousarray(w2[cols]),
            normalization_weights_tensor=g[None], normalization_bias_tensor=b[None],
            up_proj_bias_tensor=np.ascontiguousarray(b1[None, cols]),
            down_proj_bias_tensor=b2[None] if r == 0 else bf(np.zeros((1, H))),
            activation_fn=ActFnType.GELU_Tanh_Approx, normalization_type=NormType.LAYER_NORM,
            skip_gate_proj=True, force_cte_mode=True, eps=1e-6)
        total += f32(out[0])[0]
    rel = np.linalg.norm(total - want) / np.linalg.norm(want)
    assert rel <= 2e-2, rel
