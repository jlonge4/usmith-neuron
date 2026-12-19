"""Qwen4-35B-A3B export: ``manifest.json`` and ``rank{r}/<name>.bin`` in the step kernels' layout (``kernels/step.py``).

The DeltaNet, attention and MoE tensors are Qwen3.6's step layout (``engines.qwen3_6_35b_a3b.export``) without
the layer norms (Qwen4 has none). New per-rank tensors (TACTICS T001: hidden slice r of every stream):

    hc_rank                    [1, 1] int32   = r (the slice index the mixer/PLE kernels read)
    hcf_* / l{i}_hca_* / l{i}_hcm_*  norm [1, S*Dr] fp32 = 1 + w;  w_dn [S*Dr, R (+S)];  w_up [R, S*Dr]
    l{i}_ple_wk [E, S*Dr], l{i}_ple_wv [E, Dr];  ple_nk/nq/nc [1, S*Dr] fp32 = 1 + w;  ple_conv_w [S*Dr, 4] fp32
    l{i}_ple_state             seq_state [slots, S*Dr, 9] fp32 (per sequence slot, zeroed on admit)

The manifest's ``ple`` points the server at the HF checkpoint (n-gram table + hash config); every step then
carries ``ple_rows``.

Image prompts (``mm``, campaign qwen4-35b-a3b-vision): a resident ``enc_cache`` [rows, 2048] bf16 (kind
``enc_cache``, zeroed at load; the server writes each encoded image's rows into it) and a manifest ``mm``
section the server reads (``rust/usmith-serve/src/config.rs`` ``MmSpec``): token ids, M-RoPE section, cache
rows, the image processor settings and the rotary tables' names. The step programs are then built with
``vision=True`` (``build_neffs``). The encoder program itself is the manifest's ``vision`` section
(``vision_export``).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from engines.qwen3_6_35b_a3b.export import (
    LINEAR,
    Checkpoint,
    _check_experts,
    _f,
    programs,
    shard_attention,
    shard_gdn,
    shard_globals,
    shard_moe,
    state_tensors,
    step_globals,
)
from engines.qwen4_35b_a3b.model import Qwen4Config
from usmith.runtime.export import DTYPE_BYTES, _np_dtype

from .hf_map import _streams


def _f32(a):
    return np.asarray(_f(a), dtype=np.float32)


def hc_step(ck, prefix: str, cfg: Qwen4Config, sl: slice, inject=True) -> dict:
    S, D = cfg.hc_count, cfg.hidden
    w_dn = _streams(ck[f"{prefix}.input_mix_weight_down.weight"].T, S, D, sl, 0)
    if inject:
        w_dn = np.concatenate([w_dn, _streams(ck[f"{prefix}.block_inject_weight.weight"].T, S, D, sl, 0)], axis=1)
    return {"norm": (1.0 + _f32(_streams(ck[f"{prefix}.hc_norm.weight"], S, D, sl, 0)))[None],
            "w_dn": w_dn, "w_up": _streams(ck[f"{prefix}.input_mix_weight_up.weight"].T, S, D, sl, 1)}


def ple_step(ck, i: int, cfg: Qwen4Config, sl: slice) -> dict:
    S, D, p = cfg.hc_count, cfg.hidden, f"layers.{i}.ple."
    out = {"ple_wk": _streams(ck[p + "key_proj.weight"].T, S, D, sl, 1),
           "ple_wv": ck[p + "value_proj.weight"].T[:, sl],
           "ple_conv_w": _f32(_streams(ck[p + "conv1d.weight"][:, 0, :], S, D, sl, 0))}
    for k, n in (("ple_nk", "norm_key"), ("ple_nq", "norm_query"), ("ple_nc", "norm_conv")):
        out[k] = (1.0 + _f32(_streams(ck[p + n + ".weight"], S, D, sl, 0)))[None]
    return out


def step_layer4(ck, cfg: Qwen4Config, i: int, tp: int, r: int, experts) -> dict:
    """One rank's layer i in the step layout (names without the ``l{i}_`` prefix)."""
    dr = cfg.hidden // tp
    sl = slice(r * dr, (r + 1) * dr)
    out = {}
    for tag, mod in (("hca", "attn_hyper_connection"), ("hcm", "mlp_hyper_connection")):
        out.update({f"{tag}_{k}": v for k, v in hc_step(ck, f"layers.{i}.{mod}", cfg, sl).items()})
    if cfg.layer_types[i] == LINEAR:
        d = shard_gdn(ck, cfg, i, tp, r)
        out["w_in"] = np.concatenate([_f(d["wqkv"]), _f(d["wz"]), _f(d["wb"]), _f(d["wa"])], axis=1)
        out.update({k: d[k] for k in ("conv_w", "norm_w", "w_out")})
        out.update({k: _f32(d[k]) for k in ("dt_bias", "a_log")})
    else:
        d = shard_attention(ck, cfg, i, tp, r)
        out["w_qkv"] = np.concatenate([_f(d["wqgate"]), _f(d["wk"]), _f(d["wv"])], axis=1)
        out.update({"q_norm": d["q_norm"], "k_norm": d["k_norm"], "w_o": d["wo"]})
    m = shard_moe(ck, cfg, i, tp, r, experts)
    out.update({"router_w": m["router"], "router_b": np.zeros((1, np.shape(m["router"])[1]), np.float32),
                "w_gu": m["w_gu"], "w_d": m["w_d"], "w_sgu": m["w_sgu"], "w_sd": m["w_sd"],
                "w_sgate": _f32(m["w_sgate"]).reshape(1, -1)})
    if i in cfg.ple_layers:
        out.update(ple_step(ck, i, cfg, sl))
    return out


def step_globals4(ck, cfg: Qwen4Config, tp: int, r: int, max_pos: int) -> dict:
    dr = cfg.hidden // tp
    g = step_globals(shard_globals(_NoNorm(ck), cfg, tp, r), tp, r, max_pos)  # ty: ignore[invalid-argument-type]
    del g["final_norm"]
    g["hc_rank"] = np.full((1, 1), r, np.int32)
    for k, v in hc_step(ck, "hyper_connection_mixer", cfg, slice(r * dr, (r + 1) * dr), inject=False).items():
        g[f"hcf_{k}"] = v
    return g


class _NoNorm:  # duck-typed Checkpoint for shard_globals
    """shard_globals reads ``norm.weight``; Qwen4 has no final norm."""

    def __init__(self, ck):
        self.ck = ck

    def __contains__(self, k):
        return k in self.ck

    def __getitem__(self, k):
        return np.zeros(1, np.float32) if k == "norm.weight" else self.ck[k]


FP32 = {"router_b", "w_sgate", "dt_bias", "a_log", "cos_table", "sin_table", "vocab_base", "mask_pack",
        "ple_conv_w", "ple_nk", "ple_nq", "ple_nc", "hca_norm", "hcm_norm", "hcf_norm"}


def _dtype(base: str, a, dtype: str) -> str:
    if base == "hc_rank":
        return "int32"
    if base in FP32:
        return "fp32"
    return "fp32" if np.asarray(a).dtype == np.float32 and base in ("norm_w", "q_norm", "k_norm") else dtype


def export_qwen4(ck: Checkpoint, cfg: Qwen4Config, out_dir, *, tp: int, layout: dict, decode_buckets,
                 prefill_buckets, mixed=None, state_slots=None, dtype="bf16", kv_dtype="bf16", vocab=None,
                 eos_id=None, tokenizer=None, model_path=None, layers: int | None = None,
                 mm: dict | None = None) -> dict:
    """Write the manifest and every rank's tensors. ``layers`` exports only the first N layers (short builds)."""
    out = Path(out_dir)
    for r in range(tp):
        (out / f"rank{r}").mkdir(parents=True, exist_ok=True)
    slots = state_slots or max(decode_buckets) + 1
    nl_ = layers or cfg.layers
    resident = []

    def write(name, per_rank):
        base = name.split("_", 1)[1] if name[:1] == "l" and name.split("_", 1)[0][1:].isdigit() else name
        dt = _dtype(base, per_rank[0], dtype)
        files = []
        for r, a in enumerate(per_rank):
            a = np.ascontiguousarray(np.asarray(a).astype(_np_dtype(dt) if dt != "int32" else np.int32))
            if name.endswith(("_w_gu", "_w_d")):
                _check_experts(name, a)
            rel = f"rank{r}/{name}.bin"
            a.tofile(out / rel)
            files.append(rel)
        shape = list(np.shape(per_rank[0]))
        resident.append({"name": name, "kind": "weight", "shape": shape, "dtype": dt,
                         "bytes": int(np.prod(shape)) * DTYPE_BYTES[dt], "files": files})

    max_pos = layout["page_size"] * layout["max_pages_per_seq"]
    ranks = [step_globals4(ck, cfg, tp, r, max_pos) for r in range(tp)]
    for k in ranks[0]:
        write(k, [w[k] for w in ranks])
    del ranks
    for i in range(nl_):
        experts = ck.experts(i, cfg)
        ranks = [step_layer4(ck, cfg, i, tp, r, experts) for r in range(tp)]
        for k in ranks[0]:
            write(f"l{i}_{k}", [w[k] for w in ranks])
        del ranks, experts
    sub = cfg if nl_ == cfg.layers else _first_layers(cfg, nl_)
    states = state_tensors(sub, tp, slots, layout["num_pages"], layout["page_size"], kv_dtype)
    dr = cfg.hidden // tp
    for i in cfg.ple_layers:
        if i < nl_:
            states.append((f"l{i}_ple_state", "seq_state", (slots, cfg.hc_count * dr, cfg.ple_state), "fp32"))
    for name, kind, shape, dt in states:
        resident.append({"name": name, "kind": kind, "shape": list(shape), "dtype": dt,
                         "bytes": int(np.prod(shape)) * DTYPE_BYTES[dt], "files": []})
    if mm is not None:
        resident.append({"name": "enc_cache", "kind": "enc_cache", "shape": [mm["enc_cache_rows"], cfg.hidden],
                         "dtype": "bf16", "bytes": mm["enc_cache_rows"] * cfg.hidden * 2, "files": []})
    neffs, progs = programs(decode_buckets, prefill_buckets, mixed, layout["page_size"], max_pos)
    manifest = {"model": "qwen4_moe", "tp": tp, "layout": {"tp": tp, **layout},
                "decode_buckets": list(decode_buckets), "prefill_buckets": list(prefill_buckets),
                "vocab": vocab or cfg.vocab, "eos_id": eos_id, "tokenizer": tokenizer,
                "prefill_back_pad": True, "mixed_chunk": mixed[1] if mixed else None,
                "state_slots": slots, "neffs": neffs, "programs": progs, "resident": resident}
    if mm is not None:
        manifest["mm"] = mm
    if model_path is not None:
        manifest["ple"] = {"model_path": os.path.relpath(Path(model_path).resolve(), out.resolve()),
                           "ple_layer_index": 0}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


def _first_layers(cfg: Qwen4Config, n: int) -> Qwen4Config:
    from dataclasses import replace
    return replace(cfg, layers=n, layer_types=cfg.layer_types[:n])


ENC_CACHE_ROWS = 4096  # 20 images of 196 rows; 16 MB per rank


def mm_spec(model_path, cfg: Qwen4Config, enc_cache_rows: int = ENC_CACHE_ROWS) -> dict:
    """The manifest ``mm`` section from the checkpoint's config.json and preprocessor_config.json."""
    p = Path(model_path)
    c = json.loads((p / "config.json").read_text())
    v = c["vision_config"]
    pp_path = p / "preprocessor_config.json"
    pp = json.loads(pp_path.read_text()) if pp_path.exists() else {}
    size = pp.get("size") or {}
    return {"image_token_id": c.get("image_token_id", 248056),
            "vision_start_token_id": c.get("vision_start_token_id", 248053),
            "vision_end_token_id": c.get("vision_end_token_id", 248054),
            "mrope_section": list(cfg.mrope_section), "rope_tables": ["cos_table", "sin_table"],
            "enc_cache": "enc_cache", "enc_cache_rows": enc_cache_rows,
            "patch_size": pp.get("patch_size", v["patch_size"]),
            "temporal_patch_size": pp.get("temporal_patch_size", v.get("temporal_patch_size", 2)),
            "merge_size": pp.get("merge_size", v["spatial_merge_size"]),
            "min_pixels": size.get("shortest_edge", 65536), "max_pixels": size.get("longest_edge", 16777216),
            "image_mean": pp.get("image_mean", [0.5] * 3), "image_std": pp.get("image_std", [0.5] * 3),
            "num_position_embeddings": v["num_position_embeddings"],
            "head_dim": v["hidden_size"] // v["num_heads"],
            "rope_theta": float((v.get("rope_parameters") or {}).get("rope_theta", 10000.0))}


def export_campaign(campaign, model_path, out_dir, state_slots=None, layers=None) -> dict:
    cfg = Qwen4Config.from_hf(model_path)
    lay = campaign.layout
    mixed = (campaign.cfg.get("buckets", {}).get("mixed") or [None])[0]
    cfgj = json.loads((Path(model_path) / "config.json").read_text())
    eos = cfgj.get("text_config", cfgj).get("eos_token_id")
    tok = Path(model_path) / "tokenizer.json"
    layout = {k: getattr(lay, k) for k in ("page_size", "num_pages", "max_pages_per_seq")}
    vision = (Path(campaign.path) / "vision_config.json").exists() and "vision_config" in cfgj
    return export_qwen4(Checkpoint.from_dir(model_path), cfg, out_dir, tp=lay.tp, layout=layout,
                        decode_buckets=campaign.decode_buckets(), prefill_buckets=campaign.prefill_buckets(),
                        mixed=(int(mixed["batch"]), int(mixed["chunk"])) if mixed else None,
                        state_slots=state_slots, dtype=lay.dtype, kv_dtype=lay.kv_dtype, eos_id=eos,
                        tokenizer=str(tok) if tok.exists() else None, model_path=model_path, layers=layers,
                        mm=mm_spec(model_path, cfg) if vision else None)
