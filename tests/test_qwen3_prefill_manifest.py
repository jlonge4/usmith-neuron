"""TP4 prefill programs added to a decode manifest (CPU, no device)."""
from engines.qwen3_8b import device as dev


def _decode_manifest():
    return {"neffs": {"layers_tp4": "neff/layers_tp4/kernel.neff"},
            "programs": {"decode:1": {"calls": [{"neff": "layers_tp4"}]}, "prefill:1": {"same_as": "decode:1"}},
            "prefill_buckets": [1], "decode_buckets": [1]}


def test_add_prefill_binds_resident_caches_and_next_token():
    m = dev.add_prefill_tp4(_decode_manifest(), buckets=(256, 1024))
    assert m["prefill_buckets"] == [1, 256, 1024]
    assert m["programs"]["prefill:1"] == {"same_as": "decode:1"}
    assert m["programs"]["decode:1"] == {"calls": [{"neff": "layers_tp4"}]}
    p = m["programs"]["prefill:1024"]
    (call,) = p["calls"]
    assert m["neffs"][call["neff"]] == "neff/prefill_1024/kernel.neff"
    assert call["ranks"] == dev.TP4
    assert call["bind"]["output_0"] == "next_tokens"
    assert call["bind"]["k_cache_35"] == "l35.k_cache" and call["bind"]["v_cache_0"] == "l0.v_cache"
    assert p["paged_kv"] == {"heads": dev.HKV_PER_RANK, "page_size": dev.PAGE_TP4}


def test_chunked_prefill_manifest():
    m = dev.add_prefill_tp4(_decode_manifest(), buckets=(256,), chunked=True)
    assert m["prefill_back_pad"] is True
    assert m["programs"]["prefill:256"]["paged_kv"]["prior"] == dev.CTX_TP4 - 256
    assert dev.add_prefill_tp4(_decode_manifest(), buckets=(256,))["prefill_back_pad"] is False


def test_prior_variants_for_chunked_programs():
    m = dev.add_prefill_tp4(_decode_manifest(), buckets=(256,), chunked=True)
    m["programs"]["mixed:8"] = {"calls": [{"neff": "mixed_256", "ranks": 8, "bind": {}}],
                                "paged_kv": {"heads": 1, "page_size": 16, "prior": dev.CTX_TP4 - 256, "chunk": 256}}
    out = dev.add_prior_variants(m, (512, 1024, 1 << 20))
    p = out["programs"]["prefill:256@p512"]
    assert p["paged_kv"]["prior"] == 512 and out["neffs"][p["calls"][0]["neff"]] == "neff/prefill_256c_p512/kernel.neff"
    q = out["programs"]["mixed:8@p1024"]
    assert q["paged_kv"] == {"heads": 1, "page_size": 16, "prior": 1024, "chunk": 256}
    assert out["neffs"][q["calls"][0]["neff"]] == "neff/mixed_256_p1024/kernel.neff"
    assert "decode:1@p512" not in out["programs"] and not any(k.endswith(f"@p{1 << 20}") for k in out["programs"])
    assert out["programs"]["prefill:256"]["paged_kv"]["prior"] == dev.CTX_TP4 - 256  # the full-context program stays


def test_decode_ctx_variants():
    m = {"programs": {"decode:8": {"calls": [{"neff": "step_tp", "ranks": 8, "bind": {}}],
                                   "paged_kv": {"heads": 1, "page_size": 16}},
                      "prefill:1": {"same_as": "decode:1"}},
         "neffs": {"step_tp": "neff/step_tp/kernel.neff"}}
    half = dev.CTX_TP4 // 2
    out = dev.add_decode_ctx_variants(m, (half, dev.CTX_TP4, 100))
    p = out["programs"][f"decode:8@c{half}"]
    assert p["paged_kv"] == {"heads": 1, "page_size": 16, "ctx": half}
    assert out["neffs"][p["calls"][0]["neff"]] == f"neff/step_tp_c{half}/kernel.neff"
    assert sorted(out["programs"]) == ["decode:8", f"decode:8@c{half}", "prefill:1"]


def test_chunked_prefill_source():
    import pytest
    pytest.importorskip("nkilib")
    from engines.qwen3_8b.kernels import prefill_tp4 as P
    src = P.prefill_source(256, 2, 8, 151936, 513, 4096, 3840)
    assert "P.configure(256, 2, 8, 151936, 513, 4096, 3840)" in src
    assert "def prefill(tokens," in src and "w_down, prior_rows, prior_len, last_row, k_cache_0," in src
    assert "prior_rows=prior_rows, prior_len=prior_len, last_row=last_row)" in src
    assert "prior_rows" not in P.prefill_source(256, 2, 8, 151936, 513, 4096)


def test_add_prefill_replaces_old_prefill_programs():
    m = _decode_manifest()
    m["programs"]["prefill:64"] = {"same_as": "decode:1"}
    out = dev.add_prefill_tp4(m, buckets=(256,))
    assert "prefill:64" not in out["programs"] and out["prefill_buckets"] == [1, 256]


def test_eos_lists_every_end_token(tmp_path):
    import json
    (tmp_path / "generation_config.json").write_text(json.dumps({"eos_token_id": [151645, 151643]}))
    (tmp_path / "config.json").write_text(json.dumps({"eos_token_id": 151645}))
    assert dev._eos(tmp_path) == [151645, 151643]


def test_tp4_context_from_env():
    """USMITH_TP4_CONTEXT sizes the TP4 cache, rope tables and prefill buckets; 2048 is the default."""
    import subprocess
    import sys

    code = ("from engines.qwen3_8b import device as d; "
            "print(d.MAX_PAGES_TP4, d.NUM_PAGES_TP4, d.MAX_POS_TP4, list(d.PREFILL_BUCKETS_TP4))")
    def run(env):
        import os
        return subprocess.run([sys.executable, "-c", code], env={**os.environ, **env}, capture_output=True,
                              text=True, check=True).stdout.strip().split(maxsplit=3)
    assert run({}) == ["128", "257", "2048", "[256, 1024, 2048]"]
    assert run({"USMITH_TP4_CONTEXT": "4096"}) == ["256", "513", "4096", "[256, 1024, 2048, 3584, 4096]"]


def test_tp_degree_from_env():
    """USMITH_TP sets the multi-core build's rank count and per-rank head counts; shard_weights follows it."""
    import os
    import subprocess
    import sys

    code = ("from engines.qwen3_8b import device as d; import numpy as np; "
            "w = d.shard_weights({'wqkv': np.zeros((1, 4096, 6144)), 'w_down': np.zeros((1, 12288, 4096))}, 7); "
            "print(d.TP4, d.HQ_PER_RANK, d.HKV_PER_RANK, w['wqkv'].shape[-1], w['w_down'].shape[1], "
            "d.prefill_program_tp4(256)['calls'][0]['ranks'])")
    out = subprocess.run([sys.executable, "-c", code], env={**os.environ, "USMITH_TP": "8"}, capture_output=True,
                         text=True, check=True).stdout.split()
    assert out == ["8", "4", "1", str((4 + 2) * 128), "1536", "8"]


def test_head_tp_shards_lm_head():
    """At TP > 1 the decode head is head_tp: rank r gets lm_head columns [r*V/TP, (r+1)*V/TP) and vocab_base r*V/TP;
    the full lm_head stays resident for prefill. USMITH_HEAD_TP=0 restores head."""
    import os
    import subprocess
    import sys

    code = ("from engines.qwen3_8b import device as d; import numpy as np; "
            "lm = np.arange(4 * 16, dtype=np.float32).reshape(4, 16); w = d.shard_weights({'lm_head': lm}, 3, 8); "
            "print(d.HEAD_PART, d.calls_mega_tp4()[-1]['neff'], w['lm_head'].shape[1], "
            "int(w['lm_head_shard'][0, 0]), w['lm_head_shard'].shape[1], float(w['vocab_base'][0, 0]))")
    off = ("from engines.qwen3_8b import device as d; import numpy as np; "
           "print(d.HEAD_PART, d.calls_mega_tp4()[-1]['neff'], sorted(d.shard_weights({'lm_head': np.zeros((4, 16))}, 3, 8)))")

    def run(src, **e):
        return subprocess.run([sys.executable, "-c", src], env={**os.environ, "USMITH_TP": "8", **e},
                              capture_output=True, text=True, check=True).stdout.split()

    assert run(code) == ["head_tp", "head_tp", "16", "6", "2", "6.0"]
    assert run(off, USMITH_HEAD_TP="0") == ["head", "head", "['lm_head']"]


def test_step_tp_one_call():
    """The fused TP decode step is one call whose signature is prep inputs, step inputs, layer weights, caches,
    head inputs; the example args follow the same order and per-rank shapes."""
    import os
    import subprocess
    import sys

    code = ("from engines.qwen3_8b import device as d; import json; "
            "src = d.step_source_tp(2); sig = src.split('def step_tp(')[1].split(')')[0].split(', '); "
            "a = d.example_args_step_tp(2); "
            "print(json.dumps([d.FUSED_STEP, len(d.calls_step_tp()), sig[:5], sig[-3:], len(sig) == len(a), "
            "list(a[sig.index('lm_head_shard')].shape), list(a[sig.index('w_down')].shape)]))")
    out = subprocess.run([sys.executable, "-c", code], env={**os.environ, "USMITH_TP": "8"}, capture_output=True,
                         text=True, check=True).stdout
    import json
    assert json.loads(out) == [True, 1, ["tokens", "positions", "embed", "cos_table", "sin_table"],
                               ["norm", "lm_head_shard", "vocab_base"], True, [4096, 151936 // 8], [2, 1536, 4096]]


def test_decode_batch_from_env():
    """USMITH_DECODE_B sizes the decode rows and the KV pool; without decode:1 there is no prefill:1."""
    import json
    import os
    import subprocess
    import sys

    code = ("from engines.qwen3_8b import device as d; import json; "
            "m = d.add_prefill_tp4({'neffs': {}, 'programs': {'decode:8': {}, 'prefill:8': {'same_as': 'decode:8'}}}, (3584,)); "
            "print(json.dumps([d.B, d.NUM_PAGES_TP4, sorted(m['programs']), m['prefill_buckets']]))")
    env = {**os.environ, "USMITH_DECODE_B": "8", "USMITH_TP4_CONTEXT": "4096"}
    out = json.loads(subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                                    check=True).stdout)
    assert out == [8, 8 * 256 + 1, ["decode:8", "prefill:3584"], [3584]]


def test_mixed_programs_per_b(tmp_path):
    """add_mixed_tp4 at the manifest's own B keeps the B-row names (mixed_<c>, vocab_base_m, the build's mask);
    another b gets mixed_<c>_b<b> with mask_b<b> / vocab_base_m_b<b>, so mixed:8 and mixed:16 share one manifest."""
    import numpy as np
    for r in range(dev.TP4):
        (tmp_path / f"rank{r}").mkdir()
    base = {"tp": dev.TP4, "neffs": {}, "programs": {}, "decode_buckets": [1, 8], "prefill_buckets": [1],
            "resident": [{"name": "mask", "kind": "weight", "shape": [1, 8, dev.HQ_PER_RANK, 1]}]}
    m = dev.add_mixed_tp4(base, tmp_path, 512, b=8)
    m = dev.add_mixed_tp4(m, tmp_path, 512, b=16)
    p8, p16 = m["programs"]["mixed:8"], m["programs"]["mixed:16"]
    assert p8["calls"][0]["neff"] == "mixed_512" and m["neffs"]["mixed_512"] == "neff/mixed_512/kernel.neff"
    assert p8["calls"][0]["bind"]["vocab_base"] == "vocab_base_m" and "mask" not in p8["calls"][0]["bind"]
    assert p16["calls"][0]["neff"] == "mixed_512_b16"
    assert m["neffs"]["mixed_512_b16"] == "neff/mixed_512_b16/kernel.neff"
    assert {k: p16["calls"][0]["bind"][k] for k in ("vocab_base", "mask")} == {
        "vocab_base": "vocab_base_m_b16", "mask": "mask_b16"}
    assert p8["paged_kv"] == p16["paged_kv"] == {"heads": dev.HKV_PER_RANK, "page_size": dev.PAGE_TP4,
                                                 "prior": dev.prefill_prior(512, True), "chunk": 512}
    assert m["mixed_chunk"] == 512
    res = {x["name"]: x for x in m["resident"]}
    assert res["vocab_base_m"]["shape"] == [9, 1] and res["vocab_base_m_b16"]["shape"] == [17, 1]
    assert res["mask_b16"]["shape"] == [1, 16, dev.HQ_PER_RANK, 1] and res["mask"]["shape"][1] == 8
    last = dev.TP4 - 1
    vb = np.fromfile(tmp_path / f"rank{last}" / "vocab_base_m_b16.bin", np.float32)
    assert vb.shape == (17,) and (vb == last * (dev.V // dev.TP4)).all()
    out = dev.add_prior_variants(m, (1024,))
    assert out["neffs"][out["programs"]["mixed:8@p1024"]["calls"][0]["neff"]] == "neff/mixed_512_p1024/kernel.neff"
    q = out["programs"]["mixed:16@p1024"]
    assert out["neffs"][q["calls"][0]["neff"]] == "neff/mixed_512_b16_p1024/kernel.neff"
    assert q["calls"][0]["bind"]["mask"] == "mask_b16" and q["paged_kv"]["prior"] == 1024
