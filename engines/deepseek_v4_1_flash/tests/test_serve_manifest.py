"""serve_manifest.py writes a manifest the Rust nrt executor can bind: every NEFF input of every program is a
resident tensor or a step input the server writes (names read from the Rust sources), states are
``seq_state`` with one state-slot axis, mixed binds its chunk token as ``next_tokens``."""
import json
import re
from pathlib import Path

import numpy as np

from engines.deepseek_v4_1_flash.build_step import build_program
from engines.deepseek_v4_1_flash.export import DEV_OPTS
from engines.deepseek_v4_1_flash.serve_manifest import serve_manifest
from usmith.graph.lower_nki import ident

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "rust/usmith-serve/src"


def _rust_names(path, const):
    s = (SRC / path).read_text()
    body = re.search(rf"pub const {const}: \[&str; \d+\] = \[(.*?)\];", s, re.DOTALL).group(1)
    names = re.findall(r'"([^"]+)"', body)
    if "ENGRAM_IDS" in body:
        names.append("engram_ids")
    if "PLE_ROWS" in body:
        names.append("ple_rows")
    return set(names)


def _fake_export(tmp, layers):
    p = build_program("decode", 1, layers, DEV_OPTS, rank=0)
    res = [{"name": ident(n), "program_name": n, "kind": "weight", "shape": list(t.shape), "dtype": t.dtype,
            "bytes": 0, "files": [f"rank{r}/{ident(n)}.bin" for r in range(64)]}
           for n, t in p.tensors.items() if t.kind == "weight"]
    exp = tmp / "exp"
    exp.mkdir()
    (exp / "manifest.json").write_text(json.dumps({"tp": 64, "opts": DEV_OPTS, "layers": ",".join(map(str, layers)),
                                                   "resident": res}))
    return exp


def test_serve_manifest_binds_every_input(tmp_path):
    layers = [0, 1]
    exp = _fake_export(tmp_path, layers)
    neffs = tmp_path / "neffs"
    for d, o in (("decode_1_Lall", DEV_OPTS + ",ar_wire=fp32"), ("decode_8_Lall", DEV_OPTS),
                 ("prefill_1024_Lall", DEV_OPTS), ("mixed_32x1024_Lall", DEV_OPTS)):
        (neffs / d).mkdir(parents=True)
        (neffs / d / "kernel.neff").write_bytes(b"")
        (neffs / d / "build.json").write_text(json.dumps({"opts": o}))
    ck = tmp_path / "ck"
    ck.mkdir()
    (ck / "config.json").write_text(json.dumps({"eos_token_id": 1}))
    sm = serve_manifest(exp, neffs, ck, engram=False)
    assert sorted(sm["programs"]) == ["decode:1", "decode:8", "mixed:32", "prefill:1024"]
    assert sm["missing_programs"] == ["decode:32", "prefill:2048"]
    assert sm["decode_buckets"] == [1, 8] and sm["prefill_buckets"] == [1024] and sm["mixed_chunk"] == 1024
    assert sm["state_slots"] == 34 and sm["prefill_back_pad"] and sm["eos_id"] == 1
    lay = sm["layout"]
    assert lay["page_size"] * lay["max_pages_per_seq"] == 8192 and lay["num_pages"] == 34 * 256

    res = {r["name"]: r for r in sm["resident"]}
    seq = [r for r in sm["resident"] if r["kind"] == "seq_state"]
    assert seq and all(r["shape"][0] == 34 for r in seq)
    for n in ("engram_row0", "engram_row0_dec", "engram_row0_chunk"):
        assert res[n]["kind"] == "weight" and len(res[n]["files"]) == 64
    row0 = np.fromfile(exp / "rank5/engram_row0.bin", np.int32)
    assert list(row0) == [5 * -(-384006168 // 64), 5 * -(-384016682 // 64)]

    step_inputs = (_rust_names("executor/staged.rs", "ENGINE_INPUTS")
                   | _rust_names("executor/slot_rows.rs", "SLOT_ROW_INPUTS"))
    for key, phase, bucket in (("decode:8", "decode", 8), ("prefill:1024", "prefill", 1024),
                               ("mixed:32", "mixed", "32x1024")):
        p = build_program(phase, bucket, layers, DEV_OPTS, rank=0)
        for n, t in p.tensors.items():
            if t.kind in ("weight", "state", "input"):
                assert ident(n) in res or ident(n) in step_inputs, (key, n)
        bind = sm["programs"][key]["calls"][0]["bind"]
        assert "next_tokens" in bind.values()
        if phase == "mixed":
            assert {"next_tokens", "next_tokens_dec"} <= set(bind.values())
    assert Path(exp / sm["neffs"]["decode_1"]).resolve() == (neffs / "decode_1_Lall/kernel.neff").resolve()
