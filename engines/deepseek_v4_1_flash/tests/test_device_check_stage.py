"""device_check stage --bucket B: B sequences side by side (slots 1 .. B), per-step inputs shaped as the
decode_B program's, outputs.json naming the NEFF outputs."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from engines.deepseek_v4_1_flash import device_check as D
from engines.deepseek_v4_1_flash.build_step import build_program


@pytest.mark.parametrize("B", [1, 8])
def test_stage_rows(tmp_path, B):
    p = build_program("decode", str(B), [0], "cache_dtype=bf16,hc_dtype=bf16", 0)
    exp = tmp_path / "exp"
    exp.mkdir()
    res = []
    for n, t in p.tensors.items():
        if t.kind == "weight":
            (exp / "w.bin").write_bytes(b"")
            res.append({"program_name": n, "files": ["w.bin"] * 64})
    (exp / "manifest.json").write_text(json.dumps({"tp": 64, "opts": "cache_dtype=bf16,hc_dtype=bf16",
                                                    "resident": res}))
    out = tmp_path / "stage"
    D.stage(SimpleNamespace(export=str(exp), layers="0", opts=None, steps=5, tokenizer=str(tmp_path),
                            engram_tables=None, out=str(out), bucket=B))
    st = json.loads((out / "stage.json").read_text())
    assert st["bucket"] == B and len(st["row_tokens"]) == B
    for k in range(5):
        sd = out / "steps" / str(k)
        tok = np.fromfile(sd / "tokens.bin", np.int32)
        assert tok.shape == p.tensors["tokens"].shape
        assert list(tok) == [st["row_tokens"][r][k] for r in range(B)]
        assert list(np.fromfile(sd / "positions.bin", np.int32)) == [k] * B
        assert list(np.fromfile(sd / "slots.bin", np.int32)) == list(range(1, B + 1))
        assert list(np.fromfile(sd / "nvalid.bin", np.int32)) == [B]
    if B > 1:
        assert st["row_tokens"][0] != st["row_tokens"][1]
    assert set(json.loads((out / "outputs.json").read_text()).values()) == {"logits", "next_tokens"}


@pytest.mark.parametrize("B", [1, 8])
def test_compare_rows(tmp_path, B, monkeypatch):
    """compare on a staged B-row run: one entry per (step, row); a device output equal to the reference
    agrees everywhere, a zeroed row is caught."""
    import ml_dtypes

    from engines.deepseek_v4_1_flash import step_sim
    test_stage_rows(tmp_path, B)
    rng = np.random.default_rng(B)
    V = 129280
    seq = [rng.standard_normal((B, V)).astype(np.float32) for _ in range(5)]
    it = iter(seq)

    def fake_lockstep(progs, envs, inplace=True):
        lg = next(it).astype(ml_dtypes.bfloat16).astype(np.float32)
        envs[0]["logits"], envs[0]["next_tokens"] = lg, lg.argmax(1).astype(np.int32)
        return envs

    monkeypatch.setattr(step_sim, "lockstep", fake_lockstep)
    monkeypatch.setattr(D, "_load_rank_data", lambda *a: [{} for _ in range(64)])
    dev = tmp_path / "dev"
    for k, lg in enumerate(seq):
        d = dev / f"step{k}"
        d.mkdir(parents=True)
        lb = lg.astype(ml_dtypes.bfloat16)
        if k == 4:
            lb[B - 1] = 0
        lb.tofile(d / "logits.bin")
        lg.astype(ml_dtypes.bfloat16).astype(np.float32).argmax(1).astype(np.int32).tofile(d / "next_tokens.bin")
    D.compare(SimpleNamespace(export=str(tmp_path / "exp"), stage=str(tmp_path / "stage"), device_out=str(dev),
                              steps=0))
    res = json.loads((dev / "compare.json").read_text())
    assert len(res["steps"]) == 5 * B and res["summary"]["rows"] == B
    assert res["summary"]["dev_logits_zero_steps"] == 1 and res["summary"]["next_tokens_agree"] == 1.0
    assert [r["row"] for r in res["steps"][:B]] == list(range(B))
