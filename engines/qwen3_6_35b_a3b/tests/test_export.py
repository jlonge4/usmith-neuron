"""Qwen3.6-35B-A3B export (engines.qwen3_6_35b_a3b.export): per-rank TP layouts and the manifest.

* numpy only: a random checkpoint in the hub's form (``model.language_model.*``, fused experts, bf16,
  plus vision and MTP tensors that must be skipped) is exported at TP8; the 8 ranks' slices
  concatenate back to every HF tensor exactly, and the row-parallel slices sum to the full product.
* with torch + transformers: a tiny random ``Qwen3_5MoeForCausalLM`` (``save_pretrained`` form: one
  tensor per expert, fp32) is exported, and every rank's tensors equal what the validated goldens'
  shard functions produce for that rank.
"""
import json
import struct

import ml_dtypes
import numpy as np
import pytest

from engines.qwen3_6_35b_a3b.export import (
    Checkpoint,
    export_qwen36,
    shard_globals,
    shard_layer,
    state_tensors,
)
from engines.qwen3_6_35b_a3b.model import QWEN36_35B_A3B, Qwen36Config
from usmith.runtime.export import _np_dtype

BF16 = ml_dtypes.bfloat16
TP = 8
# small, but the TP8 per-rank expert slice keeps the real 64 columns (T002 contiguity check applies)
TINY = Qwen36Config(hidden=128, layers=4, heads=8, kv_heads=2, head_dim=16, k_heads=8, v_heads=16, k_dim=8,
                    v_dim=8, conv_k=4, experts=16, top_k=2, moe_intermediate=512, shared_intermediate=64,
                    vocab=256)
LAYOUT = {"page_size": 4, "num_pages": 16, "max_pages_per_seq": 8}


def hub_state_dict(cfg: Qwen36Config, seed=0) -> dict:
    """A random checkpoint with the hub's names and dtypes (A_log and dt_bias in fp32 to test both)."""
    rng = np.random.default_rng(seed)
    D, kd, vd = cfg.hidden, cfg.k_heads * cfg.k_dim, cfg.v_heads * cfg.v_dim
    r = lambda *s: rng.standard_normal(s).astype(BF16)
    sd = {"model.language_model.embed_tokens.weight": r(cfg.vocab, D), "lm_head.weight": r(cfg.vocab, D),
          "model.language_model.norm.weight": r(D), "model.visual.blocks.0.attn.qkv.weight": r(4, 4),
          "mtp.fc.weight": r(4, 4)}
    for i, kind in enumerate(cfg.layer_types):
        p = f"model.language_model.layers.{i}."
        sd[p + "input_layernorm.weight"] = r(D)
        sd[p + "post_attention_layernorm.weight"] = r(D)
        if kind == "linear_attention":
            a = p + "linear_attn."
            sd[a + "in_proj_qkv.weight"] = r(2 * kd + vd, D)
            sd[a + "in_proj_z.weight"] = r(vd, D)
            sd[a + "in_proj_b.weight"] = r(cfg.v_heads, D)
            sd[a + "in_proj_a.weight"] = r(cfg.v_heads, D)
            sd[a + "conv1d.weight"] = r(2 * kd + vd, 1, cfg.conv_k)
            sd[a + "dt_bias"] = rng.standard_normal(cfg.v_heads).astype(np.float32)
            sd[a + "A_log"] = rng.standard_normal(cfg.v_heads).astype(np.float32)
            sd[a + "norm.weight"] = r(cfg.v_dim)
            sd[a + "out_proj.weight"] = r(D, vd)
        else:
            a = p + "self_attn."
            sd[a + "q_proj.weight"] = r(cfg.heads * 2 * cfg.head_dim, D)
            sd[a + "k_proj.weight"] = r(cfg.kv_heads * cfg.head_dim, D)
            sd[a + "v_proj.weight"] = r(cfg.kv_heads * cfg.head_dim, D)
            sd[a + "o_proj.weight"] = r(D, cfg.heads * cfg.head_dim)
            sd[a + "q_norm.weight"] = r(cfg.head_dim)
            sd[a + "k_norm.weight"] = r(cfg.head_dim)
        m = p + "mlp."
        sd[m + "gate.weight"] = r(cfg.experts, D)
        sd[m + "experts.gate_up_proj"] = r(cfg.experts, 2 * cfg.moe_intermediate, D)
        sd[m + "experts.down_proj"] = r(cfg.experts, D, cfg.moe_intermediate)
        sd[m + "shared_expert.gate_proj.weight"] = r(cfg.shared_intermediate, D)
        sd[m + "shared_expert.up_proj.weight"] = r(cfg.shared_intermediate, D)
        sd[m + "shared_expert.down_proj.weight"] = r(D, cfg.shared_intermediate)
        sd[m + "shared_expert_gate.weight"] = r(1, D)
    return sd


def write_safetensors(path, sd: dict):
    names = {BF16: "BF16", np.dtype(np.float32): "F32"}
    header, off, blobs = {}, 0, []
    for k, a in sd.items():
        b = np.ascontiguousarray(a).tobytes()
        header[k] = {"dtype": names[a.dtype if a.dtype != BF16 else BF16], "shape": list(a.shape),
                     "data_offsets": [off, off + len(b)]}
        off += len(b)
        blobs.append(b)
    h = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def load_ranks(out, manifest) -> list:
    ranks = [{} for _ in range(manifest["tp"])]
    for t in manifest["resident"]:
        for r, f in enumerate(t["files"]):
            a = np.fromfile(out / f, dtype=_np_dtype(t["dtype"]))
            assert a.nbytes == t["bytes"]
            ranks[r][t["name"]] = a.reshape(t["shape"])
    return [unstep(w) for w in ranks]


def unstep(w: dict) -> dict:
    """The step kernel's layout back in the shard functions' names, so the checks below compare each
    piece with the checkpoint: w_in = [wqkv | wz | wb | wa], w_qkv = [wqgate | wk | wv], norms 1 + w."""
    out = dict(w)
    out["norm"] = out.pop("final_norm")[0] - 1.0
    for k in list(w):
        L, _, n = k.partition("_")
        if not (L[:1] == "l" and L[1:].isdigit()):
            continue
        L += "_"
        if n in ("ln1", "ln2"):
            out[k] = w[k][0] - 1.0
        elif n == "w_in":
            c, z, h = w[L + "conv_w"].shape[0], w[L + "w_out"].shape[0], w[L + "dt_bias"].shape[0]
            m = out.pop(k)
            out[L + "wqkv"], out[L + "wz"] = m[:, :c], m[:, c:c + z]
            out[L + "wb"], out[L + "wa"] = m[:, c + z:c + z + h], m[:, c + z + h:]
        elif n == "w_qkv":
            hd, m = w[L + "q_norm"].shape[0], out.pop(k)
            q = 2 * w[L + "w_o"].shape[0]
            out[L + "wqgate"], out[L + "wk"], out[L + "wv"] = m[:, :q], m[:, q:q + hd], m[:, q + hd:]
        elif n == "w_o":
            out[L + "wo"] = out.pop(k)
        elif n == "router_w":
            out[L + "router"] = out.pop(k)
        elif n == "w_sgate":
            out[k] = w[k].reshape(-1, 1)
    return out


@pytest.fixture(scope="module")
def hub_export(tmp_path_factory):
    d = tmp_path_factory.mktemp("q36")
    sd = hub_state_dict(TINY)
    write_safetensors(d / "model.safetensors", sd)
    out = d / "out"
    m = export_qwen36(Checkpoint.from_dir(d), TINY, out, tp=TP, layout=LAYOUT, decode_buckets=[1, 8],
                      prefill_buckets=[16, 32], mixed=(8, 16))
    return sd, m, load_ranks(out, m)


def test_ranks_concatenate_back_to_the_checkpoint(hub_export):
    sd, m, ranks = hub_export
    cfg, cat = TINY, np.concatenate
    g = lambda k: sd["model.language_model." + k]
    assert not any(t["name"].startswith(("visual", "mtp")) for t in m["resident"])
    for w in ranks:
        np.testing.assert_array_equal(w["embed"], g("embed_tokens.weight"))
        np.testing.assert_array_equal(w["norm"], g("norm.weight"))
    np.testing.assert_array_equal(cat([w["lm_head"].T for w in ranks]), sd["lm_head.weight"])
    hk, hv, dk, dv = cfg.k_heads // TP, cfg.v_heads // TP, cfg.k_dim, cfg.v_dim
    for i, kind in enumerate(cfg.layer_types):
        L, p = f"l{i}_", f"layers.{i}."
        if kind == "linear_attention":
            a = p + "linear_attn."
            for name, hf in (("wqkv", g(a + "in_proj_qkv.weight")), ("conv_w", g(a + "conv1d.weight")[:, 0])):
                rows = [w[L + name] if name == "conv_w" else w[L + name].T for w in ranks]
                q = cat([x[:hk * dk] for x in rows])
                k = cat([x[hk * dk:2 * hk * dk] for x in rows])
                v = cat([x[2 * hk * dk:] for x in rows])
                np.testing.assert_array_equal(cat([q, k, v]), hf)
            np.testing.assert_array_equal(cat([w[L + "wz"].T for w in ranks]), g(a + "in_proj_z.weight"))
            np.testing.assert_array_equal(cat([w[L + "wb"].T for w in ranks]), g(a + "in_proj_b.weight"))
            np.testing.assert_array_equal(cat([w[L + "wa"].T for w in ranks]), g(a + "in_proj_a.weight"))
            np.testing.assert_array_equal(cat([w[L + "a_log"] for w in ranks]), g(a + "A_log"))
            np.testing.assert_array_equal(cat([w[L + "dt_bias"] for w in ranks]), g(a + "dt_bias"))
            np.testing.assert_array_equal(cat([w[L + "w_out"] for w in ranks]), g(a + "out_proj.weight").T)
            assert all(np.array_equal(w[L + "norm_w"], g(a + "norm.weight")) for w in ranks)
            assert ranks[0][L + "w_out"].shape == (hv * dv, cfg.hidden)
        else:
            a = p + "self_attn."
            np.testing.assert_array_equal(cat([w[L + "wqgate"] for w in ranks], axis=1), g(a + "q_proj.weight").T)
            np.testing.assert_array_equal(cat([w[L + "wo"] for w in ranks]), g(a + "o_proj.weight").T)
            per = TP // cfg.kv_heads  # KV head g replicated on ranks [g*per, (g+1)*per)
            for nm, hf in (("wk", g(a + "k_proj.weight")), ("wv", g(a + "v_proj.weight"))):
                np.testing.assert_array_equal(cat([ranks[h * per][L + nm] for h in range(cfg.kv_heads)], axis=1),
                                              hf.T)
                for r in range(TP):
                    np.testing.assert_array_equal(ranks[r][L + nm], ranks[(r // per) * per][L + nm])
        mm = p + "mlp."
        gu, dn, inter = g(mm + "experts.gate_up_proj"), g(mm + "experts.down_proj"), cfg.moe_intermediate
        for w in ranks:
            np.testing.assert_array_equal(w[L + "router"], g(mm + "gate.weight").T)
            np.testing.assert_array_equal(w[L + "w_sgate"], g(mm + "shared_expert_gate.weight").T)
        np.testing.assert_array_equal(cat([w[L + "w_gu"][:, :, 0] for w in ranks], axis=2),
                                      gu[:, :inter].transpose(0, 2, 1))
        np.testing.assert_array_equal(cat([w[L + "w_gu"][:, :, 1] for w in ranks], axis=2),
                                      gu[:, inter:].transpose(0, 2, 1))
        np.testing.assert_array_equal(cat([w[L + "w_d"] for w in ranks], axis=1), dn.transpose(0, 2, 1))
        sr = cfg.shared_intermediate // TP
        np.testing.assert_array_equal(cat([w[L + "w_sgu"][:, :sr] for w in ranks], axis=1),
                                      g(mm + "shared_expert.gate_proj.weight").T)
        np.testing.assert_array_equal(cat([w[L + "w_sgu"][:, sr:] for w in ranks], axis=1),
                                      g(mm + "shared_expert.up_proj.weight").T)
        np.testing.assert_array_equal(cat([w[L + "w_sd"] for w in ranks]), g(mm + "shared_expert.down_proj.weight").T)


def test_row_parallel_partials_sum_to_the_layer_output(hub_export):
    sd, _, ranks = hub_export
    f = lambda a: np.asarray(a, np.float32)
    x = np.random.default_rng(1).standard_normal((3, TINY.hidden)).astype(np.float32)
    g = lambda k: f(sd["model.language_model." + k])
    # DeltaNet out_proj: the rank's value-head inputs times its w_out rows, summed over ranks
    vd = TINY.v_heads * TINY.v_dim
    o = np.random.default_rng(2).standard_normal((3, vd)).astype(np.float32)
    per = vd // TP
    part = sum(o[:, r * per:(r + 1) * per] @ f(w["l0_w_out"]) for r, w in enumerate(ranks))
    np.testing.assert_allclose(part, o @ g("layers.0.linear_attn.out_proj.weight").T, rtol=1e-4, atol=1e-4)
    # routed expert 5: silu(gate) * up per rank, then the rank's down rows, summed = the whole expert
    gu, dn, inter = g("layers.0.mlp.experts.gate_up_proj")[5], g("layers.0.mlp.experts.down_proj")[5], 512
    h = x @ gu.T
    want = (h[:, :inter] / (1 + np.exp(-h[:, :inter])) * h[:, inter:]) @ dn.T
    got = 0
    for w in ranks:
        a = x @ f(w["l0_w_gu"][5]).reshape(TINY.hidden, -1)
        ir = a.shape[1] // 2
        got = got + (a[:, :ir] / (1 + np.exp(-a[:, :ir])) * a[:, ir:]) @ f(w["l0_w_d"][5])
    np.testing.assert_allclose(got, want, rtol=1e-3, atol=1e-3)


def test_manifest_states_dtypes_and_programs(hub_export):
    _, m, ranks = hub_export
    res = {t["name"]: t for t in m["resident"]}
    assert m["state_slots"] == 9 and m["prefill_back_pad"] and m["mixed_chunk"] == 16 and m["tp"] == TP
    c_r = 2 * (TINY.k_heads // TP) * TINY.k_dim + (TINY.v_heads // TP) * TINY.v_dim
    for i, kind in enumerate(TINY.layer_types):
        if kind == "linear_attention":
            assert (res[f"l{i}_conv_state"]["kind"], res[f"l{i}_conv_state"]["shape"],
                    res[f"l{i}_conv_state"]["dtype"]) == ("seq_state", [9, c_r, 3], "bf16")
            assert (res[f"l{i}_rec_state"]["kind"], res[f"l{i}_rec_state"]["shape"],
                    res[f"l{i}_rec_state"]["dtype"]) == ("seq_state", [9, 2, 8, 8], "fp32")
            assert res[f"l{i}_a_log"]["dtype"] == "fp32" and res[f"l{i}_dt_bias"]["dtype"] == "fp32"
            assert res[f"l{i}_norm_w"]["dtype"] == "bf16"  # bf16 in this checkpoint
            assert f"l{i}_k_cache" not in res
        else:
            assert res[f"l{i}_k_cache"]["kind"] == "state"
            assert res[f"l{i}_k_cache"]["shape"] == [16 * 4, 1, TINY.head_dim]
            assert f"l{i}_conv_state" not in res
        assert res[f"l{i}_w_gu"]["shape"] == [16, TINY.hidden, 2, 64]
        assert all(t["files"] == [] for t in m["resident"] if t["kind"] != "weight")
    assert res["l0_w_in"]["dtype"] == "bf16"
    assert sorted(m["programs"]) == ["decode:1", "decode:8", "mixed:8", "prefill:16", "prefill:32"]
    assert m["programs"]["mixed:8"]["paged_kv"] == {"heads": 1, "page_size": 4, "prior": 32, "chunk": 16}
    assert m["neffs"]["decode_8"] == "neff/step_decode_8.neff"
    assert m["programs"]["decode:8"]["calls"] == [{"neff": "decode_8", "bind": {"output_0": "next_tokens"}}]
    for w in ranks:
        assert w["l0_w_gu"].flags.c_contiguous and w["l0_w_gu"][0].nbytes >= 16 * 1024


def test_real_model_per_rank_shapes():
    """The contract at the served shapes (rank 0 of TP8), from zero-stride arrays (no 70 GB read)."""
    cfg = QWEN36_35B_A3B
    D, z = cfg.hidden, np.zeros((), BF16)
    shapes = {"embed_tokens.weight": (cfg.vocab, D), "lm_head.weight": (cfg.vocab, D), "norm.weight": (D,)}
    for i in (0, 3):
        p = f"layers.{i}."
        shapes.update({p + "input_layernorm.weight": (D,), p + "post_attention_layernorm.weight": (D,),
                       p + "mlp.gate.weight": (256, D), p + "mlp.experts.gate_up_proj": (256, 1024, D),
                       p + "mlp.experts.down_proj": (256, D, 512),
                       p + "mlp.shared_expert.gate_proj.weight": (512, D),
                       p + "mlp.shared_expert.up_proj.weight": (512, D),
                       p + "mlp.shared_expert.down_proj.weight": (D, 512),
                       p + "mlp.shared_expert_gate.weight": (1, D)})
    a = "layers.0.linear_attn."
    shapes.update({a + "in_proj_qkv.weight": (8192, D), a + "in_proj_z.weight": (4096, D),
                   a + "in_proj_b.weight": (32, D), a + "in_proj_a.weight": (32, D),
                   a + "conv1d.weight": (8192, 1, 4), a + "dt_bias": (32,), a + "A_log": (32,),
                   a + "norm.weight": (128,), a + "out_proj.weight": (D, 4096)})
    s = "layers.3.self_attn."
    shapes.update({s + "q_proj.weight": (8192, D), s + "k_proj.weight": (512, D), s + "v_proj.weight": (512, D),
                   s + "o_proj.weight": (D, 4096), s + "q_norm.weight": (256,), s + "k_norm.weight": (256,)})
    ck = Checkpoint({"model.language_model." + k if k != "lm_head.weight" else k: np.broadcast_to(z, v)
                     for k, v in shapes.items()})
    got = {k: v.shape for k, v in shard_globals(ck, cfg, TP, 0).items()}
    assert got == {"embed": (248320, 2048), "lm_head": (2048, 31040), "norm": (2048,)}
    gdn = {k: v.shape for k, v in shard_layer(ck, cfg, 0, TP, 0).items()}
    assert gdn == {"ln1": (2048,), "ln2": (2048,), "wqkv": (2048, 1024), "conv_w": (1024, 4), "wz": (2048, 512),
                   "wb": (2048, 4), "wa": (2048, 4), "dt_bias": (4,), "a_log": (4,), "norm_w": (128,),
                   "w_out": (512, 2048), "router": (2048, 256), "w_gu": (256, 2048, 2, 64), "w_d": (256, 64, 2048),
                   "w_sgu": (2048, 128), "w_sd": (64, 2048), "w_sgate": (2048, 1)}
    att = {k: v.shape for k, v in shard_layer(ck, cfg, 3, TP, 0).items() if k not in gdn}
    assert att == {"wqgate": (2048, 1024), "wk": (2048, 256), "wv": (2048, 256), "wo": (512, 2048),
                   "q_norm": (256,), "k_norm": (256,)}
    st = {n: (k, s, d) for n, k, s, d in state_tensors(cfg, TP, 9, 2048, 32)}
    assert st["l0_conv_state"] == ("seq_state", (9, 1024, 3), "bf16")
    assert st["l0_rec_state"] == ("seq_state", (9, 4, 128, 128), "fp32")
    assert st["l3_k_cache"] == ("state", (65536, 1, 256), "bf16")
    assert sum(1 for n in st if n.endswith("_rec_state")) == 30 and sum(1 for n in st if n.endswith("k_cache")) == 10
    # T002: per-expert blocks per rank: gate_up 512 KB, down 256 KB
    assert 2048 * 2 * 64 * 2 == 512 * 1024 and 64 * 2048 * 2 == 256 * 1024


def test_matches_the_goldens_on_a_transformers_model(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from engines.qwen3_6_35b_a3b.mixed_gdn_ref import GdnDims, shard_hf_layer
    from engines.qwen3_6_35b_a3b.ref_attention import shard_hf_attention
    from engines.qwen3_6_35b_a3b.ref_moe import shard_hf_moe

    hf_cfg = transformers.Qwen3_5MoeTextConfig(
        hidden_size=128, num_hidden_layers=4, num_attention_heads=8, num_key_value_heads=2, head_dim=16,
        linear_num_key_heads=8, linear_num_value_heads=16, linear_key_head_dim=8, linear_value_head_dim=8,
        linear_conv_kernel_dim=4, num_experts=16, num_experts_per_tok=2, moe_intermediate_size=512,
        shared_expert_intermediate_size=64, vocab_size=256, partial_rotary_factor=0.25)
    torch.manual_seed(0)
    model = transformers.Qwen3_5MoeForCausalLM(hf_cfg).eval()
    with torch.no_grad():  # random norm/bias values, so a dropped or misplaced one shows
        for n, prm in model.named_parameters():
            if prm.ndim == 1:
                prm.normal_()
    model.save_pretrained(tmp_path / "hf")  # writes one tensor per expert
    cfg = Qwen36Config.from_hf(tmp_path / "hf")
    assert cfg.layer_types == TINY.layer_types and cfg.moe_intermediate == 512
    out = tmp_path / "out"
    m = export_qwen36(Checkpoint.from_dir(tmp_path / "hf"), cfg, out, tp=TP, layout=LAYOUT,
                      decode_buckets=[1, 8], prefill_buckets=[16])
    ranks = load_ranks(out, m)
    res = {t["name"]: t for t in m["resident"]}
    assert res["l0_a_log"]["dtype"] == res["l0_ln1"]["dtype"] == res["final_norm"]["dtype"] == "fp32"  # fp32 checkpoint
    assert res["l0_w_in"]["dtype"] == "bf16"

    def eq(got, want, what):
        want = np.asarray(want.detach().float().numpy()).astype(got.dtype)
        np.testing.assert_array_equal(got.reshape(want.shape), want, err_msg=what)

    dims = GdnDims(hidden=128, k_heads=8, v_heads=16, dk=8, dv=8, conv_k=4)
    for r, w in enumerate(ranks):
        for i, layer in enumerate(model.model.layers):
            L = f"l{i}_"
            np.testing.assert_allclose(w[L + "ln1"], layer.input_layernorm.weight.detach().float().numpy(),
                                       rtol=0, atol=1e-6, err_msg="ln1")
            if cfg.layer_types[i] == "linear_attention":
                gr = shard_hf_layer(layer.linear_attn, dims, TP, r)
                for name, want in (("wqkv", gr.w_qkv.T), ("conv_w", gr.conv_w), ("wz", gr.w_z.T), ("wb", gr.w_b.T),
                                   ("wa", gr.w_a.T), ("dt_bias", gr.dt_bias), ("a_log", gr.a_log),
                                   ("norm_w", gr.norm_w), ("w_out", gr.w_out.T)):
                    eq(w[L + name], want, f"rank {r} {L}{name}")
            else:
                ar = shard_hf_attention(layer.self_attn, heads=8, kv_heads=2, head_dim=16, tp=TP, rank=r)
                for name, want in (("wqgate", ar.wqgate), ("wk", ar.wk), ("wv", ar.wv), ("wo", ar.wo),
                                   ("q_norm", ar.q_norm), ("k_norm", ar.k_norm)):
                    eq(w[L + name], want, f"rank {r} {L}{name}")
            mr = shard_hf_moe(layer.mlp, hidden=128, experts=16, inter=512, shared_inter=64, tp=TP, rank=r,
                              layout="tp")
            for name, want in (("router", mr.router), ("w_gu", mr.w_gu), ("w_d", mr.w_d), ("w_sgu", mr.w_sgu),
                               ("w_sd", mr.w_sd), ("w_sgate", mr.w_sgate)):
                eq(w[L + name], want, f"rank {r} {L}{name}")
        eq(w["embed"], model.model.embed_tokens.weight, "embed")
        eq(w["lm_head"], model.lm_head.weight[r * 32:(r + 1) * 32].T, "lm_head")


def test_usmith_export_cli(tmp_path):
    from usmith.cli import main

    d = tmp_path / "hf"
    d.mkdir()
    write_safetensors(d / "model-00001-of-00001.safetensors", hub_state_dict(TINY, seed=3))
    text = {"hidden_size": 128, "num_hidden_layers": 4, "layer_types": list(TINY.layer_types),
            "num_attention_heads": 8, "num_key_value_heads": 2, "head_dim": 16, "linear_num_key_heads": 8,
            "linear_num_value_heads": 16, "linear_key_head_dim": 8, "linear_value_head_dim": 8,
            "linear_conv_kernel_dim": 4, "num_experts": 16, "num_experts_per_tok": 2, "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 64, "vocab_size": 256, "eos_token_id": 7,
            "rope_parameters": {"rope_theta": 1e7, "partial_rotary_factor": 0.25}}
    (d / "config.json").write_text(json.dumps({"model_type": "qwen3_5_moe", "text_config": text}))
    main(["export", "campaigns/qwen3.6-35b-a3b", "--model-path", str(d), "-o", str(tmp_path / "out")])
    m = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert (m["tp"], m["state_slots"], m["eos_id"], m["mixed_chunk"]) == (8, 9, 7, 1024)
    assert m["layout"]["page_size"] == 32 and min(m["programs"]) == "decode:1"
    assert len(load_ranks(tmp_path / "out", m)) == 8


def test_step_globals_rotary_and_vocab_base(hub_export):
    _, _m, ranks = hub_export
    max_pos = LAYOUT["page_size"] * LAYOUT["max_pages_per_seq"]
    inv = 1.0 / (1e7 ** (np.arange(0, 64, 2) / 64))
    for r, w in enumerate(ranks):
        assert w["cos_table"].shape == (max_pos, 32) and w["cos_table"].dtype == np.float32
        np.testing.assert_allclose(w["cos_table"][5], np.cos(5 * inv), rtol=1e-6)
        np.testing.assert_allclose(w["sin_table"][5], np.sin(5 * inv), rtol=1e-6)
        assert w["vocab_base"].shape == (1, 1) and w["vocab_base"][0, 0] == r * w["lm_head"].shape[1]
        assert w["l0_router_b"].dtype == np.float32 and not w["l0_router_b"].any()
