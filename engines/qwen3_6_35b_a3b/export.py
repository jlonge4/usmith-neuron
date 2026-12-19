"""Qwen3.6-35B-A3B export: the manifest and per-rank TP weights the step kernels consume.

Text weights only: the vision tower (``model.visual.*``) and the MTP layer (``mtp.*``) are skipped.
Reads either checkpoint form: the hub's ``Qwen3_5MoeForConditionalGeneration`` (names under
``model.language_model.``, fused experts ``mlp.experts.gate_up_proj [E, 2I, D]`` and
``mlp.experts.down_proj [E, D, I]``) or transformers' ``Qwen3_5MoeForCausalLM.save_pretrained``
(names under ``model.``, one ``mlp.experts.<e>.{gate,up,down}_proj.weight`` per expert).

Per-rank layouts (rank ``r`` of ``tp``; ``hk, hv`` DeltaNet key/value heads per rank, ``hq`` query
heads per rank, ``Ir = moe_intermediate / tp``, ``Sr = shared_intermediate / tp``, ``Vr = vocab / tp``).
Every linear weight is ``[in, out]`` (the graph IR's ``linear``: ``y = x @ W``), so it is the
transpose of the HF ``[out, in]`` weight. ``wqkv``, ``conv_w`` and ``w_out`` follow
``engines/qwen3_6_35b_a3b/mixed_gdn_ref.shard_hf_layer``; attention follows
``engines/qwen3_6_35b_a3b/ref_attention.shard_hf_attention``; MoE follows
``engines/qwen3_6_35b_a3b/ref_moe.shard_hf_moe`` (layout ``tp``)::

    embed             [V, D]            replicated (the Qwen3 export convention: every rank gathers rows)
    lm_head           [D, Vr]           vocab rows [r*Vr, (r+1)*Vr) of HF lm_head [V, D], transposed
    norm              [D]               replicated; Qwen3.5 RMSNorm applies (1 + w)
    l{i}_ln1, l{i}_ln2 [D]              replicated; (1 + w)
  DeltaNet layer i:
    l{i}_wqkv         [D, C_r]          C_r = 2*hk*dk + hv*dv: q rows of key heads [r*hk, ...), then k rows
                                        of the same key heads, then v rows of value heads [r*hv, ...)
    l{i}_conv_w       [C_r, K]          the same channel order (HF conv1d.weight [C, 1, K] squeezed)
    l{i}_wz           [D, hv*dv]        value heads [r*hv, ...)
    l{i}_wb, l{i}_wa  [D, hv]
    l{i}_dt_bias, l{i}_a_log [hv]       per value head
    l{i}_norm_w       [dv]              replicated; the gated norm applies w (no +1)
    l{i}_w_out        [hv*dv, D]        row-parallel: the rank's input rows (partial sums, all-reduced)
  Full-attention layer i (KV head g = r // (tp // kv_heads), replicated on tp // kv_heads ranks):
    l{i}_wqgate       [D, hq*2*hd]      query heads [r*hq, ...), per head [q (hd) | gate (hd)]
    l{i}_wk, l{i}_wv  [D, hd]           KV head g
    l{i}_wo           [hq*hd, D]        row-parallel
    l{i}_q_norm, l{i}_k_norm [hd]       replicated; (1 + w)
  MoE (every layer):
    l{i}_router       [D, E]            replicated (HF mlp.gate.weight [E, D] transposed)
    l{i}_w_gu         [E, D, 2, Ir]     nkilib moe_tkg ``expert_gate_up_weights``: [e, :, 0, :] gate columns
                                        [r*Ir, ...), [e, :, 1, :] the same up columns. Same bytes as the graph
                                        IR's [E, D, 2*Ir] (gate | up). One contiguous D*2*Ir block per expert.
    l{i}_w_d          [E, Ir, D]        ``expert_down_weights``: the rank's intermediate rows, contiguous per expert
    l{i}_w_sgu        [D, 2*Sr]         shared expert [gate cols | up cols] of the rank (column-parallel)
    l{i}_w_sd         [Sr, D]           shared expert down, row-parallel
    l{i}_w_sgate      [D, 1]            replicated shared_expert_gate

Summing the ``tp`` ranks' partial outputs (``w_out``, ``wo``, ``w_d``, ``w_sd``) is the layer output; the
column splits concatenate back to the HF tensors (``tests/test_qwen36_export.py`` checks both).

dtypes: everything in ``dtype`` (bf16), except ``a_log``, ``dt_bias`` and the norm weights, which keep the
checkpoint dtype when it is fp32 (the hub checkpoint stores them in bf16, so they are bf16 there).

State (kind ``seq_state``: leading axis = state slots, slot 0 scratch; see rust/usmith-serve)::

    l{i}_conv_state   [S, C_r, K-1]     bf16, DeltaNet layers: the last K-1 pre-conv qkv rows, oldest first
    l{i}_rec_state    [S, hv, dk, dv]   fp32, DeltaNet layers: the recurrent state

and the paged KV cache of the attention layers (kind ``state``)::

    l{i}_k_cache, l{i}_v_cache  [num_pages * page_size, 1, hd]   kv_dtype
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from usmith.graph.lower_nki import neff_output_name
from usmith.runtime.export import DTYPE_BYTES, _np_dtype

from .model import FULL, LINEAR, Qwen36Config

# T002: every rank's per-expert slice must be one contiguous block of at least this many bytes
MIN_EXPERT_BLOCK_BYTES = 16 * 1024


def _f(a) -> np.ndarray:
    """A numpy view of a torch tensor or array (dtype kept)."""
    if hasattr(a, "detach"):
        import torch
        t = a.detach().cpu()
        return t.float().numpy() if t.dtype == torch.bfloat16 else t.numpy()
    return np.asarray(a)


class Checkpoint:
    """Lazy access to a text checkpoint by its unprefixed name (``layers.0.mlp.gate.weight``)."""

    PREFIXES = ("model.language_model.", "model.")

    def __init__(self, tensors: dict):
        self.t = {}
        for k, v in tensors.items():
            if k.startswith(("model.visual.", "mtp.")):
                continue  # vision tower and MTP layer: not served
            name = k
            for p in self.PREFIXES:
                if k.startswith(p):
                    name = k[len(p):]
                    break
            self.t[name] = v

    @classmethod
    def from_dir(cls, path) -> Checkpoint:
        from usmith.models.qwen3 import read_safetensors
        sd = {}
        for f in sorted(Path(path).glob("*.safetensors")):
            sd.update(read_safetensors(f))  # memory-mapped
        return cls(sd)

    def __contains__(self, k):
        return k in self.t

    def __getitem__(self, k) -> np.ndarray:
        return _f(self.t[k])

    def is_fp32(self, k) -> bool:
        """Whether the checkpoint stores ``k`` in fp32."""
        t = self.t[k]
        if hasattr(t, "detach"):
            import torch
            return t.dtype == torch.float32
        return np.asarray(t).dtype == np.float32

    def experts(self, i: int, cfg: Qwen36Config) -> tuple[np.ndarray, np.ndarray]:
        """(gate_up [E, 2I, D], down [E, D, I]) of layer i, from either checkpoint form."""
        p = f"layers.{i}.mlp.experts."
        if p + "gate_up_proj" in self:
            return self[p + "gate_up_proj"], self[p + "down_proj"]
        gu = np.stack([np.concatenate([self[f"{p}{e}.gate_proj.weight"], self[f"{p}{e}.up_proj.weight"]])
                       for e in range(cfg.experts)])
        dn = np.stack([self[f"{p}{e}.down_proj.weight"] for e in range(cfg.experts)])
        return gu, dn


# ---------------------------------------------------------------- per-rank layouts (pure numpy)

def shard_gdn(ck: Checkpoint, cfg: Qwen36Config, i: int, tp: int, r: int) -> dict:
    """DeltaNet layer i on rank r (``mixed_gdn_ref.shard_hf_layer``, linears as [in, out])."""
    hk, hv, dk, dv = cfg.k_heads // tp, cfg.v_heads // tp, cfg.k_dim, cfg.v_dim
    kd = cfg.k_heads * dk
    qs = slice(r * hk * dk, (r + 1) * hk * dk)
    vs = slice(r * hv * dv, (r + 1) * hv * dv)
    hs = slice(r * hv, (r + 1) * hv)
    p = f"layers.{i}.linear_attn."

    def rows(w):
        return np.concatenate([w[qs], w[kd + qs.start:kd + qs.stop], w[2 * kd + vs.start:2 * kd + vs.stop]])

    return {
        "wqkv": rows(ck[p + "in_proj_qkv.weight"]).T,
        "conv_w": rows(ck[p + "conv1d.weight"][:, 0, :]),
        "wz": ck[p + "in_proj_z.weight"][vs].T,
        "wb": ck[p + "in_proj_b.weight"][hs].T,
        "wa": ck[p + "in_proj_a.weight"][hs].T,
        "dt_bias": ck[p + "dt_bias"][hs],
        "a_log": ck[p + "A_log"][hs],
        "norm_w": ck[p + "norm.weight"],
        "w_out": ck[p + "out_proj.weight"][:, vs].T,
    }


def shard_attention(ck: Checkpoint, cfg: Qwen36Config, i: int, tp: int, r: int) -> dict:
    """Gated full-attention layer i on rank r (``ref_attention.shard_hf_attention``)."""
    hq, hd = cfg.heads // tp, cfg.head_dim
    g = r // (tp // cfg.kv_heads)
    p = f"layers.{i}.self_attn."
    q = ck[p + "q_proj.weight"].reshape(cfg.heads, 2 * hd, -1)[r * hq:(r + 1) * hq]
    return {
        "wqgate": q.reshape(hq * 2 * hd, -1).T,
        "wk": ck[p + "k_proj.weight"][g * hd:(g + 1) * hd].T,
        "wv": ck[p + "v_proj.weight"][g * hd:(g + 1) * hd].T,
        "wo": ck[p + "o_proj.weight"][:, r * hq * hd:(r + 1) * hq * hd].T,
        "q_norm": ck[p + "q_norm.weight"],
        "k_norm": ck[p + "k_norm.weight"],
    }


def shard_experts(gu: np.ndarray, dn: np.ndarray, inter: int, tp: int, r: int) -> tuple[np.ndarray, np.ndarray]:
    """Routed experts on rank r (TP layout): (w_gu [E, D, 2, Ir], w_d [E, Ir, D]), C-contiguous."""
    ir = inter // tp
    part = slice(r * ir, (r + 1) * ir)
    gate, up = gu[:, :inter][:, part], gu[:, inter:][:, part]  # [E, Ir, D] each
    w_gu = np.stack([gate, up], axis=1).transpose(0, 3, 1, 2)  # [E, D, 2, Ir]
    w_d = dn[:, :, part].transpose(0, 2, 1)  # [E, Ir, D]
    return np.ascontiguousarray(w_gu), np.ascontiguousarray(w_d)


def shard_moe(ck: Checkpoint, cfg: Qwen36Config, i: int, tp: int, r: int, experts=None) -> dict:
    """MoE block of layer i on rank r (``ref_moe.shard_hf_moe``, layout ``tp``)."""
    p = f"layers.{i}.mlp."
    gu, dn = experts if experts is not None else ck.experts(i, cfg)
    w_gu, w_d = shard_experts(gu, dn, cfg.moe_intermediate, tp, r)
    sr = cfg.shared_intermediate // tp
    sp = slice(r * sr, (r + 1) * sr)
    return {
        "router": ck[p + "gate.weight"].T,
        "w_gu": w_gu,
        "w_d": w_d,
        "w_sgu": np.concatenate([ck[p + "shared_expert.gate_proj.weight"][sp],
                                 ck[p + "shared_expert.up_proj.weight"][sp]]).T,
        "w_sd": ck[p + "shared_expert.down_proj.weight"][:, sp].T,
        "w_sgate": ck[p + "shared_expert_gate.weight"].T,
    }


def shard_globals(ck: Checkpoint, cfg: Qwen36Config, tp: int, r: int) -> dict:
    vr = cfg.vocab // tp
    lm = ck["lm_head.weight"] if "lm_head.weight" in ck else ck["embed_tokens.weight"]
    return {"embed": ck["embed_tokens.weight"], "lm_head": lm[r * vr:(r + 1) * vr].T, "norm": ck["norm.weight"]}


def shard_layer(ck: Checkpoint, cfg: Qwen36Config, i: int, tp: int, r: int, experts=None) -> dict:
    p = f"layers.{i}."
    out = {"ln1": ck[p + "input_layernorm.weight"], "ln2": ck[p + "post_attention_layernorm.weight"]}
    out.update(shard_gdn(ck, cfg, i, tp, r) if cfg.layer_types[i] == LINEAR else shard_attention(ck, cfg, i, tp, r))
    out.update(shard_moe(ck, cfg, i, tp, r, experts))
    return out


# Step-kernel layout (engines/qwen3_6_35b_a3b/kernels/step.py): names and the tensors it takes.
STEP_FP32 = {"ln1", "ln2", "final_norm", "w_sgate", "router_b", "dt_bias", "a_log", "cos_table", "sin_table",
             "vocab_base", "mask_pack"}
ROPE_THETA, ROTARY = 1e7, 64


def step_layer(d: dict, linear: bool) -> dict:
    """One rank's layer tensors in the step kernel's layout: RMSNorm weights as fp32 [1, D] = 1 + w,
    the DeltaNet in-projections fused [D, qkv | z | b | a], attention q|gate, k, v fused [D, 1536],
    the router bias (zeros) and the shared-expert gate as fp32 [1, D]."""
    f32 = lambda a: np.asarray(_f(a), dtype=np.float32)
    out = {"ln1": (1.0 + f32(d["ln1"]))[None], "ln2": (1.0 + f32(d["ln2"]))[None]}
    if linear:
        out["w_in"] = np.concatenate([_f(d["wqkv"]), _f(d["wz"]), _f(d["wb"]), _f(d["wa"])], axis=1)
        out.update({k: d[k] for k in ("conv_w", "norm_w", "w_out")})
        out.update({k: f32(d[k]) for k in ("dt_bias", "a_log")})
    else:
        out["w_qkv"] = np.concatenate([_f(d["wqgate"]), _f(d["wk"]), _f(d["wv"])], axis=1)
        out.update({"q_norm": d["q_norm"], "k_norm": d["k_norm"], "w_o": d["wo"]})
    out.update({"router_w": d["router"], "router_b": np.zeros((1, np.shape(d["router"])[1]), np.float32),
                "w_gu": d["w_gu"], "w_d": d["w_d"], "w_sgu": d["w_sgu"], "w_sd": d["w_sd"],
                "w_sgate": f32(d["w_sgate"]).reshape(1, -1)})
    return out


def step_globals(d: dict, tp: int, r: int, max_pos: int) -> dict:
    """Embedding, head shard, final norm (fp32 1 + w), rotary cos/sin tables [max_pos, ROTARY/2] and
    this rank's vocab offset [1, 1]."""
    inv = 1.0 / (ROPE_THETA ** (np.arange(0, ROTARY, 2, dtype=np.float64) / ROTARY))
    ang = np.arange(max_pos, dtype=np.float64)[:, None] * inv[None]
    vr = np.shape(d["lm_head"])[1]
    out = {"embed": d["embed"], "lm_head": d["lm_head"],
           "final_norm": (1.0 + np.asarray(_f(d["norm"]), np.float32))[None],
           "cos_table": np.cos(ang).astype(np.float32), "sin_table": np.sin(ang).astype(np.float32),
           "vocab_base": np.full((1, 1), r * vr, np.float32)}
    try:  # the DeltaNet chunk kernel's constant masks (prefill and mixed programs); needs nkilib
        from nkilib.experimental.gdn.gdn_cte_utils import build_mask_pack
        out["mask_pack"] = build_mask_pack().astype(np.float32)
    except ImportError:
        pass
    return out


def fp32_source(i: int | None, name: str) -> str | None:
    """The HF tensor behind ``name`` when it is one that keeps an fp32 checkpoint dtype (A_log, dt_bias
    and the norm weights); None for every other tensor (cast to the device dtype)."""
    if i is None:
        return {"norm": "norm.weight"}.get(name)
    p = f"layers.{i}."
    return {"ln1": p + "input_layernorm.weight", "ln2": p + "post_attention_layernorm.weight",
            "a_log": p + "linear_attn.A_log", "dt_bias": p + "linear_attn.dt_bias",
            "norm_w": p + "linear_attn.norm.weight", "q_norm": p + "self_attn.q_norm.weight",
            "k_norm": p + "self_attn.k_norm.weight"}.get(name)


def _check_experts(name: str, a: np.ndarray):
    """T002: the rank's slice of every expert is one contiguous block of >= 16 KB."""
    if not a.flags.c_contiguous:
        raise ValueError(f"{name}: not contiguous")
    block = a[0].nbytes
    if block < MIN_EXPERT_BLOCK_BYTES:
        raise ValueError(f"{name}: per-expert block {block} B < {MIN_EXPERT_BLOCK_BYTES} B (TACTICS T002)")


def state_tensors(cfg: Qwen36Config, tp: int, state_slots: int, num_pages: int, page_size: int,
                  kv_dtype: str = "bf16") -> list:
    """Resident state of one rank: (name, kind, shape, dtype)."""
    hk, hv = cfg.k_heads // tp, cfg.v_heads // tp
    conv_c = 2 * hk * cfg.k_dim + hv * cfg.v_dim
    out = []
    for i, kind in enumerate(cfg.layer_types):
        if kind == LINEAR:
            out.append((f"l{i}_conv_state", "seq_state", (state_slots, conv_c, cfg.conv_k - 1), "bf16"))
            out.append((f"l{i}_rec_state", "seq_state", (state_slots, hv, cfg.k_dim, cfg.v_dim), "fp32"))
        elif kind == FULL:
            for c in ("k_cache", "v_cache"):
                out.append((f"l{i}_{c}", "state", (num_pages * page_size, 1, cfg.head_dim), kv_dtype))
    return out


def programs(decode_buckets, prefill_buckets, mixed: tuple[int, int] | None, page_size: int,
             max_model_len: int, neff_fmt: str = "neff/step_{key}.neff") -> tuple[dict, dict]:
    """(neffs, programs) for the manifest: one NEFF per step program whose argument names are the
    manifest's names (resident tensors, step inputs). NKI names a returned tensor that is not an
    aliased argument ``output_<i>`` by return position, so ``next_tokens`` is the first such return
    (bound ``output_0 -> next_tokens``); the state and KV tensors are returned aliased (updated in place).

    Chunked prefill and mixed programs attend to a cached prefix of up to ``max_model_len`` positions
    (``paged_kv.prior``) and get the derived inputs of ``rust/usmith-serve/src/executor/staged.rs``.
    """
    neffs, progs = {}, {}

    def add(key, kv):
        nk = key.replace(":", "_")
        neffs[nk] = neff_fmt.format(key=nk)
        progs[key] = {"calls": [{"neff": nk, "bind": {neff_output_name(0): "next_tokens"}}],
                      "paged_kv": {"heads": 1, "page_size": page_size, **kv}}

    for b in decode_buckets:  # decode rows get their prefix rows as prior_rows (the step kernel's attention input)
        add(f"decode:{b}", {"prior": max_model_len})
    for c in prefill_buckets:
        add(f"prefill:{c}", {"prior": max_model_len})
    if mixed:
        b, c = mixed
        add(f"mixed:{b}", {"prior": max_model_len, "chunk": c})
    return neffs, progs


def export_qwen36(ck: Checkpoint, cfg: Qwen36Config, out_dir, *, tp: int, layout: dict, decode_buckets,
                  prefill_buckets, mixed: tuple[int, int] | None = None, state_slots: int | None = None,
                  dtype: str = "bf16", kv_dtype: str = "bf16", vocab: int | None = None, eos_id=None,
                  tokenizer: str | None = None) -> dict:
    """Write ``manifest.json`` and ``rank{r}/<name>.bin`` for every rank. Returns the manifest.

    ``state_slots`` defaults to the largest decode bucket + 1 (slot 0 is scratch), so every decode row
    of the largest bucket can hold a request.
    """
    cfg.per_rank(tp, "tp")  # checks that tp divides the heads
    for what, v in (("moe_intermediate", cfg.moe_intermediate), ("shared_intermediate", cfg.shared_intermediate),
                    ("vocab", cfg.vocab)):
        if v % tp:
            raise ValueError(f"tp={tp} does not divide {what}={v}")
    out = Path(out_dir)
    for r in range(tp):
        (out / f"rank{r}").mkdir(parents=True, exist_ok=True)
    slots = state_slots or max(decode_buckets) + 1
    resident = []

    def write(name: str, per_rank: list, src: str | None):
        base = name.split("_", 1)[1] if name[:1] == "l" and name.split("_", 1)[0][1:].isdigit() else name
        dt = "fp32" if base in STEP_FP32 or (src is not None and ck.is_fp32(src)) else dtype
        files = []
        for r, a in enumerate(per_rank):
            a = np.ascontiguousarray(np.asarray(a).astype(_np_dtype(dt)))
            if name.endswith(("_w_gu", "_w_d")):
                _check_experts(name, a)
            if a.shape != np.shape(per_rank[0]):
                raise ValueError(f"{name}: rank {r} shape {a.shape} != rank 0 {np.shape(per_rank[0])}")
            rel = f"rank{r}/{name}.bin"
            a.tofile(out / rel)
            files.append(rel)
        shape = list(np.shape(per_rank[0]))
        resident.append({"name": name, "kind": "weight", "shape": shape, "dtype": dt,
                         "bytes": int(np.prod(shape)) * DTYPE_BYTES[dt], "files": files})

    max_pos = layout["page_size"] * layout["max_pages_per_seq"]
    ranks = [step_globals(shard_globals(ck, cfg, tp, r), tp, r, max_pos) for r in range(tp)]
    for k in ranks[0]:
        write(k, [w[k] for w in ranks], fp32_source(None, k))
    del ranks
    for i in range(cfg.layers):
        experts = ck.experts(i, cfg)  # read once per layer, sliced per rank
        ranks = [step_layer(shard_layer(ck, cfg, i, tp, r, experts), cfg.layer_types[i] == LINEAR)
                 for r in range(tp)]
        for k in ranks[0]:
            write(f"l{i}_{k}", [w[k] for w in ranks], fp32_source(i, k))
        del ranks, experts
    for name, kind, shape, dt in state_tensors(cfg, tp, slots, layout["num_pages"], layout["page_size"], kv_dtype):
        resident.append({"name": name, "kind": kind, "shape": list(shape), "dtype": dt,
                         "bytes": int(np.prod(shape)) * DTYPE_BYTES[dt], "files": []})
    neffs, progs = programs(decode_buckets, prefill_buckets, mixed, layout["page_size"],
                            layout["page_size"] * layout["max_pages_per_seq"])
    manifest = {"model": "qwen3_5_moe", "tp": tp, "layout": {"tp": tp, **layout},
                "decode_buckets": list(decode_buckets), "prefill_buckets": list(prefill_buckets),
                "vocab": vocab or cfg.vocab, "eos_id": eos_id, "tokenizer": tokenizer,
                "prefill_back_pad": True, "mixed_chunk": mixed[1] if mixed else None,
                "state_slots": slots, "neffs": neffs, "programs": progs, "resident": resident}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


def export_campaign(campaign, model_path, out_dir, state_slots: int | None = None) -> dict:
    """``usmith export`` for a Qwen3.6 campaign: shapes from the checkpoint's config, layout and buckets
    from campaign.yaml. The mixed program uses the first ``buckets.mixed`` entry (the Rust engine runs
    one mixed chunk size)."""
    cfg = Qwen36Config.from_hf(model_path)
    lay = campaign.layout
    if lay.moe_layout != "tp":
        raise SystemExit(f"export writes the TP MoE layout only (campaign has moe_layout={lay.moe_layout})")
    mixed = (campaign.cfg.get("buckets", {}).get("mixed") or [None])[0]
    cfgj = json.loads((Path(model_path) / "config.json").read_text())
    eos = cfgj.get("text_config", cfgj).get("eos_token_id")
    tok = Path(model_path) / "tokenizer.json"
    layout = {k: v for k, v in asdict(lay).items() if k in ("page_size", "num_pages", "max_pages_per_seq")}
    return export_qwen36(Checkpoint.from_dir(model_path), cfg, out_dir, tp=lay.tp, layout=layout,
                         decode_buckets=campaign.decode_buckets(), prefill_buckets=campaign.prefill_buckets(),
                         mixed=(int(mixed["batch"]), int(mixed["chunk"])) if mixed else None,
                         state_slots=state_slots, dtype=lay.dtype, kv_dtype=lay.kv_dtype, eos_id=eos,
                         tokenizer=str(tok) if tok.exists() else None)
