"""Vulture whitelist for symbols invoked dynamically (generated NKI wrappers or diagnostic fields)."""
# ruff: noqa

# Called by code-generated NKI wrapper modules in engines/qwen3_8b/device.py & kernels/*
forward  # type: ignore[name-defined]
decoder_layer  # type: ignore[name-defined]
decoder_layer_tp4  # type: ignore[name-defined]
store_out  # type: ignore[name-defined]

# Public dataclass fields on DmaSite (usmith/graph/dma_lint.py) and Request (usmith/sched_sim.py)
_.row_bytes  # type: ignore[name-defined]
_.total_bytes  # type: ignore[name-defined]
_.rid  # type: ignore[name-defined]

# Qwen3.6 campaign: step builders referenced from generated NKI source (engines/qwen3_6_35b_a3b/kernels/step.py
# step_source), the registry side-effect import, and fixture/roof helpers called from scripts.
gdn_layer  # type: ignore[name-defined]
attn_layer  # type: ignore[name-defined]
moe_block  # type: ignore[name-defined]
head_body  # type: ignore[name-defined]
qwen36_ref  # type: ignore[name-defined]
export_fixture  # type: ignore[name-defined]
rmsnorm  # type: ignore[name-defined]
install_all_to_all_roof  # type: ignore[name-defined]

# Qwen3.6 prefill and mixed-step builders referenced from generated NKI source (kernels/prefill.py
# prefill_source, kernels/mixed_step.py mixed_source); module logger kept in the vendored gdn_tkg.py.
gdn_layer_prefill  # type: ignore[name-defined]
attn_layer_prefill  # type: ignore[name-defined]
moe_layer_prefill  # type: ignore[name-defined]
prep_prefill  # type: ignore[name-defined]
gdn_layer_mixed  # type: ignore[name-defined]
attn_layer_mixed  # type: ignore[name-defined]
moe_layer_mixed  # type: ignore[name-defined]
prep_mixed  # type: ignore[name-defined]
head_rows  # type: ignore[name-defined]
logger  # type: ignore[name-defined]

# Qwen4 campaign: the registry side-effect import in engines/qwen4_35b_a3b/engine.py, and the HF n-gram
# module buffers the n-gram test replaces (engines/qwen4_35b_a3b/tests/test_ngram.py).
qwen4_ref  # type: ignore[name-defined]
ngram_heads_vocab_sizes  # type: ignore[name-defined]
ngram_heads_offsets  # type: ignore[name-defined]
# Qwen4 step kernels called from generated trace source (engines/qwen4_35b_a3b/kernels/step.py), and the
# HF config field the logits gate truncates.
last_hyper  # type: ignore[name-defined]
head4  # type: ignore[name-defined]
dec_layer  # type: ignore[name-defined]
chunk_layer  # type: ignore[name-defined]
mixed_layer  # type: ignore[name-defined]
prep  # type: ignore[name-defined]
head_rows4  # type: ignore[name-defined]
num_hidden_layers  # type: ignore[name-defined]
VISION_START  # type: ignore[name-defined]
VISION_END  # type: ignore[name-defined]
_attn_implementation  # type: ignore[name-defined]
time_map  # type: ignore[name-defined]
vision_weights  # type: ignore[name-defined]
