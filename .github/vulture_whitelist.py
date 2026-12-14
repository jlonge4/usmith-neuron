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
