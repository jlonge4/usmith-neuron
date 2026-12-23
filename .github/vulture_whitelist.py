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

# DeepSeek-V4.1-Flash: step-op lowerings looked up by name from the lowered step source (op_<kernel>), the
# node attributes they accept as keywords, the vendored golden model's config fields, the neuronx-cc
# entry point build_step patches, an autouse fixture, and layer / format tables kept as documentation.
op_embed_hc  # type: ignore[name-defined]
op_onehot_pre  # type: ignore[name-defined]
op_hc_pre  # type: ignore[name-defined]
op_hc_post  # type: ignore[name-defined]
op_linear_fp8dr  # type: ignore[name-defined]
op_grouped_linear  # type: ignore[name-defined]
op_kv_new  # type: ignore[name-defined]
op_o_post  # type: ignore[name-defined]
op_ring_write  # type: ignore[name-defined]
op_all_reduce  # type: ignore[name-defined]
op_all_gather  # type: ignore[name-defined]
op_swiglu  # type: ignore[name-defined]
op_add  # type: ignore[name-defined]
op_argmax  # type: ignore[name-defined]
op_argmax_local  # type: ignore[name-defined]
op_argmax_pairs  # type: ignore[name-defined]
op_take_row  # type: ignore[name-defined]
op_slice_ids  # type: ignore[name-defined]
op_engram_gather  # type: ignore[name-defined]
op_engram_gate  # type: ignore[name-defined]
op_compress  # type: ignore[name-defined]
op_index_score  # type: ignore[name-defined]
op_index_select  # type: ignore[name-defined]
ring_r  # type: ignore[name-defined]
row_first  # type: ignore[name-defined]
cand_blocks  # type: ignore[name-defined]
cand_bs  # type: ignore[name-defined]
uses_cand  # type: ignore[name-defined]
vision_dim  # type: ignore[name-defined]
vision_n_heads  # type: ignore[name-defined]
vision_inter_dim  # type: ignore[name-defined]
vision_patch_size  # type: ignore[name-defined]
vision_rope_theta  # type: ignore[name-defined]
vision_downsample_ratio  # type: ignore[name-defined]
vision_max_n_token  # type: ignore[name-defined]
vision_min_pixels  # type: ignore[name-defined]
vision_max_wh_ratio  # type: ignore[name-defined]
image_token_id  # type: ignore[name-defined]
_.nope_head_dim  # type: ignore[name-defined]
_.run_from_bir  # type: ignore[name-defined]
_.index_source_of  # type: ignore[name-defined]
_compile_instead_of_simulate  # type: ignore[name-defined]
FP8_LINEARS  # type: ignore[name-defined]
FP8DR_LINEARS  # type: ignore[name-defined]

# Batch consistency (issue #39): CLI helper called from scripts/batch_consistency.py and stdlib
# BaseHTTPRequestHandler overrides in tests/test_batch_consistency.py.
hf_margins_at_divergences  # type: ignore[name-defined]
do_GET  # type: ignore[name-defined]
do_POST  # type: ignore[name-defined]
log_message  # type: ignore[name-defined]

