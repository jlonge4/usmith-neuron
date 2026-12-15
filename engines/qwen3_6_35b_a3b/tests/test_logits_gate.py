"""The logits gate's host head (``logits_gate.head_logits``) against transformers' Qwen3.5 final norm and LM
head: the export's ``final_norm`` (1 + w, fp32) and ``lm_head`` ([D, V] = HF weight transposed), CPU only."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers.models.qwen3_5_moe", reason="needs transformers with Qwen3.5 MoE (>= 5.2)")
pytest.importorskip("ml_dtypes")

from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeRMSNorm

from engines.qwen3_6_35b_a3b.logits_gate import EPS, head_logits
from usmith.logits_gate import rel_l2


def test_head_logits_matches_hf_norm_and_lm_head():
    rng = np.random.default_rng(0)
    d, v, n = 256, 1000, 16
    h = (rng.normal(size=(n, d)) * 4).astype(np.float32)
    gamma = (0.3 * rng.normal(size=d)).astype(np.float32)
    w = (0.05 * rng.normal(size=(v, d))).astype(np.float32)  # HF lm_head.weight [V, D]
    norm = Qwen3_5MoeRMSNorm(d, eps=EPS)
    norm.weight.data = torch.from_numpy(gamma)
    with torch.no_grad():
        ref = (norm(torch.from_numpy(h)) @ torch.from_numpy(w).T).numpy()
    got = head_logits(h, (1.0 + gamma)[None], w.T)
    assert rel_l2(got, ref).max() < 1e-2  # the bf16 rounding of the normed rows
    assert (got.argmax(-1) == ref.argmax(-1)).all()
