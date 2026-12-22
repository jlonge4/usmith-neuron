"""build_neffs argument assembly on CPU: a small fake export, stub entry kernels (the loaders are replaced),
and a stub ``nki.multi_rank_execute``. No compile, no Neuron device.

The fake-module tests run without NKI. ``test_real_entry_signatures_are_covered`` takes each real entry
signature from the kernel source generators (``step_source`` / ``prefill_source`` / ``mixed_source``), so it
fails when a program gains an input the tool does not feed; it needs nki importable (the kernel modules
import it)."""
import inspect
import json
import re
import sys
import types

import numpy as np
import pytest

from engines.qwen3_6_35b_a3b import build_neffs as bn

ml_dtypes = pytest.importorskip("ml_dtypes")

KINDS = "ggga"
GDN_W = ("ln1", "w_in", "conv_w", "dt_bias", "a_log", "norm_w", "w_out")
ATT_W = ("ln1", "w_qkv", "q_norm", "k_norm", "w_o")
MOE_W = ("ln2", "router_w", "router_b", "w_gu", "w_d", "w_sgu", "w_sd", "w_sgate")
HEAD = ("final_norm", "lm_head", "vocab_base")
GLOBAL = ("embed", "cos_table", "sin_table", "mask_pack")
STEP_IN = ("tokens", "positions", "embed", "cos_table", "sin_table", "slots", "prior_rows", "prior_used",
           "state_slots")
PREFILL_IN = ("tokens", "positions", "chunk_len", "embed", "cos_table", "sin_table", "slots", "prior_rows",
              "prior_used", "state_slot", "mask_pack")
MIXED_IN = ("tokens_c", "positions_c", "chunk_len", "slots_c", "prior_rows", "prior_used", "state_slot",
            "mask_pack", "tokens_d", "positions_d", "slots_d", "prior_rows_d", "prior_used_d", "state_slots",
            "embed", "cos_table", "sin_table")
W = 128  # max_pages_per_seq
P = 32 * W  # prior = page_size * max_pages_per_seq (export_qwen36.programs)


def layer_names(kinds):
    w, s = [], []
    for i, k in enumerate(kinds):
        w += [f"l{i}_{n}" for n in ((GDN_W if k == "g" else ATT_W) + MOE_W)]
        s += [f"l{i}_{n}" for n in (("conv_state", "rec_state") if k == "g" else ("k_cache", "v_cache"))]
    return w, s


def fake_manifest(kinds=KINDS, drop=()):
    w, s = layer_names(kinds)
    res = []
    for j, n in enumerate((*GLOBAL, *HEAD, *w, *s)):
        if n in drop:
            continue
        dt = "fp32" if n.endswith(("ln1", "ln2", "_state", "table", "mask_pack", "vocab_base")) else "bf16"
        res.append({"name": n, "kind": "weight", "shape": [2, 3 + j % 3], "dtype": dt, "bytes": 0, "files": []})
    kv = {"heads": 1, "page_size": 32, "prior": P}
    progs = {"decode:1": {"paged_kv": kv}, "decode:8": {"paged_kv": kv}, "prefill:1024": {"paged_kv": kv},
             "prefill:2048": {"paged_kv": kv}, "mixed:8": {"paged_kv": {**kv, "chunk": 1024}}}
    for k, p in progs.items():
        p["calls"] = [{"neff": k.replace(":", "_"), "bind": {"output_0": "next_tokens"}}]
    return {"tp": 8, "layout": {"tp": 8, "page_size": 32, "num_pages": 2048, "max_pages_per_seq": W},
            "decode_buckets": [1, 8], "prefill_buckets": [1024, 2048], "mixed_chunk": 1024, "tokenizer": None,
            "neffs": {k.replace(":", "_"): f"neff/step_{k.replace(':', '_')}.neff" for k in progs},
            "programs": progs, "resident": res}


def stub(name, params):
    """A function named ``name`` whose signature has the parameters ``params`` (as an NKI entry kernel)."""
    def f(*args):
        pass
    f.__name__ = name
    f.__signature__ = inspect.Signature([inspect.Parameter(n, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                                         for n in params])
    return f


@pytest.fixture
def fake_kernels(monkeypatch):
    """Fake kernel modules (no nki): loaders return stubs with the entry signatures, and record calls."""
    calls = []
    st = types.ModuleType("fake_step")
    st.MOE_IMPL = "gather"

    def load_step(kinds, bsz, prior_max, out_dir, skip_moe=False):
        calls.append(("decode", "".join(kinds), bsz, prior_max, st.MOE_IMPL))
        w, s = layer_names(kinds)
        return stub("decode_step", (*STEP_IN, *HEAD, *w, *s))

    pf = types.ModuleType("fake_prefill")

    def load_prefill(kinds, chunk, prior_max, out_dir, tp=8):
        calls.append(("prefill", "".join(kinds), chunk, prior_max))
        w, s = layer_names(kinds)
        return stub("prefill_step", (*PREFILL_IN, *HEAD, *w, *s))

    mx = types.ModuleType("fake_mixed")
    mx.MIXED_IMPL = "ragged"

    def load_mixed(kinds, chunk, bsz, prior_max_c, prior_max_d, out_dir, tp=8, impl=None, skip_moe=False):
        calls.append(("mixed", "".join(kinds), chunk, bsz, prior_max_c, prior_max_d, impl))
        w, s = layer_names(kinds)
        extra = ("block_table", "block_tables") if impl == "ragged" and "a" in kinds else ()
        return stub("mixed_step", (*MIXED_IN, *extra, *HEAD, *w, *s))

    st.load_step, pf.load_prefill, mx.load_mixed = load_step, load_prefill, load_mixed
    import engines.qwen3_6_35b_a3b.kernels as kpkg
    for name, mod in (("step", st), ("prefill", pf), ("mixed_step", mx)):
        monkeypatch.setitem(sys.modules, f"engines.qwen3_6_35b_a3b.kernels.{name}", mod)
        monkeypatch.setattr(kpkg, name, mod, raising=False)
    return calls


def check_args(k, args, man, step):
    names = bn.entry_names(k)
    assert len(args) == len(names)
    res = {r["name"]: r for r in man["resident"]}
    for n, a in zip(names, args):
        if n in res:
            assert list(a.shape) == res[n]["shape"], n
            assert a.dtype == bn._dtypes()[res[n]["dtype"]], n
            assert not a.any(), n
        else:
            assert a.shape == step[n].shape and a.dtype == step[n].dtype and (a == step[n]).all(), n
    return dict(zip(names, args))


def test_decode_args(tmp_path, fake_kernels):
    man = fake_manifest()
    k, args, key = bn.prepare(tmp_path, man, "decode8")
    assert key == "decode_8" and fake_kernels == [("decode", KINDS, 8, P, "gather")]
    a = check_args(k, args, man, bn.step_inputs("decode", 8, 0, P, W))
    assert a["prior_rows"].shape == (8, P) and a["state_slots"].shape == (8,)
    assert all(a[n].dtype == np.int32 for n in ("tokens", "positions", "slots", "prior_used"))
    _, _, key = bn.prepare(tmp_path, man, "decode1", moe="tkg", layers=2)
    assert key == "decode_1_tkg_L2" and fake_kernels[-1] == ("decode", "gg", 1, P, "tkg")


def test_prefill_args(tmp_path, fake_kernels):
    man = fake_manifest()
    k, args, key = bn.prepare(tmp_path, man, "prefill1024")
    assert key == "prefill_1024" and fake_kernels == [("prefill", KINDS, 1024, P)]
    a = dict(zip(bn.entry_names(k), args))
    assert a["chunk_len"].tolist() == [[1]]
    assert a["positions"].tolist() == list(range(1024)) and a["prior_rows"].shape == (P,)
    assert a["state_slot"].shape == (1,) and a["mask_pack"].dtype == np.float32


def test_mixed_args_ragged_and_split(tmp_path, fake_kernels):
    man = fake_manifest()
    k, args, key = bn.prepare(tmp_path, man, "mixed8")
    assert key == "mixed_8" and fake_kernels[-1] == ("mixed", KINDS, 1024, 8, P, P, "ragged")
    a = check_args(k, args, man, bn.step_inputs("mixed", 8, 1024, P, W))
    assert a["block_table"].shape == (1, W) and a["block_tables"].shape == (8, W)
    assert a["block_table"].dtype == np.int32 and a["prior_rows_d"].shape == (8, P)
    k, args, key = bn.prepare(tmp_path, man, "mixed8", impl="split", layers=2)
    assert key == "mixed_8_split_L2" and "block_table" not in bn.entry_names(k)
    assert bn.neff_path(tmp_path, man, "mixed_8").name == "step_mixed_8.neff"
    assert bn.neff_path(tmp_path, man, "mixed_8_split").name == "step_mixed_8_split.neff"


def test_unknown_parameter_and_bad_flags_fail_loudly(tmp_path, fake_kernels):
    with pytest.raises(SystemExit, match="'mask_pack'.*re-export"):
        bn.prepare(tmp_path, fake_manifest(drop=("mask_pack",)), "prefill1024")
    with pytest.raises(SystemExit, match="'l3_w_o' is neither"):
        bn.prepare(tmp_path, fake_manifest(drop=("l3_w_o",)), "decode1")
    with pytest.raises(SystemExit, match="no program decode:4"):
        bn.prepare(tmp_path, fake_manifest(), "decode4")
    with pytest.raises(SystemExit, match="mixed programs only"):
        bn.prepare(tmp_path, fake_manifest(), "decode1", impl="split")
    with pytest.raises(SystemExit, match="decode programs only"):
        bn.prepare(tmp_path, fake_manifest(), "mixed8", moe="tkg")


def test_layer_kinds_from_config_and_tensors(tmp_path):
    man = fake_manifest()
    assert bn.layer_kinds(man) == list(KINDS)
    (tmp_path / "config.json").write_text(json.dumps({"text_config": {"layer_types": [
        "linear_attention"] * 3 + ["full_attention"]}}))
    assert bn.layer_kinds(man, tmp_path) == list(KINDS)
    (tmp_path / "config.json").write_text(json.dumps({"layer_types": ["linear_attention"] * 4}))
    with pytest.raises(SystemExit, match="!= exported"):
        bn.layer_kinds(man, tmp_path)


def test_build_shares_inputs_across_ranks_and_names_the_neff(tmp_path, fake_kernels, monkeypatch):
    seen = {}

    def multi_rank_execute(k, world_size, per_rank_inputs):
        seen["n"], seen["inputs"] = world_size, per_rank_inputs
        import os
        from pathlib import Path
        (Path(os.environ["NKI_ARTIFACTS_DIR"]) / "kernel.neff").write_bytes(b"neff")

    monkeypatch.setitem(sys.modules, "nki", types.SimpleNamespace(multi_rank_execute=multi_rank_execute))
    man = fake_manifest()
    dst = bn.build(tmp_path, man, "mixed8", impl="split")
    assert dst == tmp_path / "neff" / "step_mixed_8_split.neff" and dst.read_bytes() == b"neff"
    assert (tmp_path / "cmp" / "mixed_8_split" / "kernel.neff").exists()
    ins = seen["inputs"]
    assert seen["n"] == 8 and len(ins) == 8
    assert all(r[0] is ins[0][0] and r[1] == {} for r in ins)  # one argument tuple, shared by every rank


def test_serve_manifest_keeps_built_programs(tmp_path):
    man = fake_manifest()
    (tmp_path / "neff").mkdir()
    for n in ("decode_1", "decode_8", "prefill_1024", "mixed_8_split"):
        (tmp_path / "neff" / f"step_{n}.neff").write_bytes(b"x")
    m = bn.serve_manifest(tmp_path, man)
    assert sorted(m["programs"]) == ["decode:1", "decode:8", "prefill:1024"]
    assert m["prefill_buckets"] == [1024] and m["mixed_chunk"] is None
    m = bn.serve_manifest(tmp_path, man, mixed="split")
    assert m["neffs"]["mixed_8"] == "neff/step_mixed_8_split.neff" and m["mixed_chunk"] == 1024
    assert man["prefill_buckets"] == [1024, 2048]  # the export's manifest is not modified


@pytest.mark.parametrize("program,impl", [("decode1", None), ("decode8", None), ("prefill1024", None),
                                          ("mixed8", "ragged"), ("mixed8", "split")])
def test_real_entry_signatures_are_covered(tmp_path, monkeypatch, program, impl):
    pytest.importorskip("nki", reason="the kernel modules import nki")
    from engines.qwen3_6_35b_a3b.kernels import mixed_step, prefill, step

    def from_source(src, fn):
        return stub(fn, re.search(rf"def {fn}\((.*)\):", src).group(1).split(", "))

    monkeypatch.setattr(step, "MOE_IMPL", step.MOE_IMPL)
    monkeypatch.setattr(step, "load_step", lambda kinds, b, p, out, skip_moe=False:
                        from_source(step.step_source(kinds, b, p), "decode_step"))
    monkeypatch.setattr(prefill, "load_prefill", lambda kinds, c, p, out, tp=8:
                        from_source(prefill.prefill_source(kinds, c, p, tp), "prefill_step"))
    monkeypatch.setattr(mixed_step, "load_mixed", lambda kinds, c, b, pc, pd, out, tp=8, impl=None, skip_moe=False:
                        from_source(mixed_step.mixed_source(kinds, c, b, pc, pd, tp, impl), "mixed_step"))
    man = fake_manifest()
    k, args, _ = bn.prepare(tmp_path, man, program, impl=impl)
    names = bn.entry_names(k)
    assert len(args) == len(names)
    if impl == "ragged":
        assert {"block_table", "block_tables"} <= set(names)
