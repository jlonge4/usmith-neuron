"""USMITH_EXPOSE debug builds: intermediates become program outputs (dumped by the rollout, checked by
device_check compare); the real outputs stay outputs and states stay states."""
from engines.deepseek_v4_1_flash.build_step import build_program
from usmith.runtime.export import _io


def test_expose_all_and_list(monkeypatch):
    base = build_program("decode", "1", [0], "cache_dtype=bf16,hc_dtype=bf16", 0)
    assert [o["name"] for o in _io(base, "output")] == ["logits", "next_tokens"]
    monkeypatch.setenv("USMITH_EXPOSE", "all")
    p = build_program("decode", "1", [0], "cache_dtype=bf16,hc_dtype=bf16", 0)
    names = [o["name"] for o in _io(p, "output")]
    assert {"logits", "next_tokens", "final_norm_0", "head_0", "embed_0"} <= set(names)
    assert all(t.kind == "state" for n, t in p.tensors.items() if t.kind == "state" and n in base.tensors)
    assert [n for n, t in p.tensors.items() if t.kind == "state"] == [n for n, t in base.tensors.items() if t.kind == "state"]
    monkeypatch.setenv("USMITH_EXPOSE", "final_norm_0,head_0")
    p = build_program("decode", "1", [0], "cache_dtype=bf16,hc_dtype=bf16", 0)
    assert sorted(o["name"] for o in _io(p, "output")) == ["final_norm_0", "head_0", "logits", "next_tokens"]
