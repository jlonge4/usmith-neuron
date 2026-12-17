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
    body = re.search(rf"pub const {const}: \[&str; \d+\] = \[(.*?)\];", s, re.DOTALL).group(1)  # ty: ignore[missing-union-attribute]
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


def test_segmented_programs_bind_like_the_rust_loader(tmp_path):
    """A step built as segments: one call per segment; walking the calls the way ``load_program`` does
    (``staged::resolve``), every NEFF input is resident, a step input, or an activation an earlier call wrote,
    and some call writes next_tokens."""
    from engines.deepseek_v4_1_flash import segments as S
    layers = [0, 1, 2, 3, 20, 21]
    exp = _fake_export(tmp_path, layers)
    neffs = tmp_path / "neffs"
    cases = (("decode", 1, "decode:1"), ("prefill", 1024, "prefill:1024"), ("mixed", "32x1024", "mixed:32"))
    for phase, bucket, _ in cases:
        _, parts, gs, _ = S.plan(phase, bucket, layers, DEV_OPTS, "layer")
        for g, ks in enumerate(gs):
            d = S.neff_dir(neffs, phase, bucket, g)
            d.mkdir(parents=True)
            (d / "kernel.neff").write_bytes(b"")
            (d / "build.json").write_text(json.dumps({"opts": DEV_OPTS, "canon": S.canon_hash(parts[ks[0]])}))
        (neffs / f"{phase}_{bucket}_plan.json").write_text(json.dumps({"rule": "layer", "opts": DEV_OPTS}))
    ck = tmp_path / "ck"
    ck.mkdir()
    (ck / "config.json").write_text(json.dumps({"eos_token_id": 1}))
    sm = serve_manifest(exp, neffs, ck, engram=False)
    res = {r["name"] for r in sm["resident"]}
    step_inputs = (_rust_names("executor/staged.rs", "ENGINE_INPUTS")
                   | _rust_names("executor/slot_rows.rs", "SLOT_ROW_INPUTS"))
    from usmith.graph.lower_nki import neff_output_name
    for phase, bucket, key in cases:
        _, parts, gs, _ = S.plan(phase, bucket, layers, DEV_OPTS, "layer")
        calls = sm["programs"][key]["calls"]
        assert len(calls) == len(layers) and sm["programs"][key]["segments"] == [[i] for i in layers]
        acts = set()
        for call in calls:
            g = int(call["neff"].rsplit("_G", 1)[1])
            rep = parts[gs[g][0]]
            b = call["bind"]
            outs = [t for t in rep.tensors.values() if t.kind == "output"]
            for t in rep.tensors.values():
                if t.kind not in ("weight", "state", "input"):
                    continue
                n = b.get(ident(t.name), ident(t.name))
                assert n in res or n in step_inputs or n in acts, (key, call["neff"], t.name, n)
                if t.kind == "state":
                    assert n in res
            acts |= {b[neff_output_name(i)] for i in range(len(outs))}
        assert "next_tokens" in acts
        if phase == "mixed":
            assert "next_tokens_dec" in acts
    # a NEFF built from another structure is refused
    d = S.neff_dir(neffs, "decode", 1, 0)
    (d / "build.json").write_text(json.dumps({"opts": DEV_OPTS, "canon": "0" * 16}))
    import pytest
    with pytest.raises(SystemExit):
        serve_manifest(exp, neffs, ck, engram=False)


def test_prefill_via_decode(tmp_path):
    """--prefill-via-decode: prefill:1 is decode:1 (same_as), no prefill / mixed program or NEFF, and the
    decode:1 NEFF takes every input the Rust slot_rows prefill path writes for a 1-row chunk."""
    layers = [0, 1]
    exp = _fake_export(tmp_path, layers)
    neffs = tmp_path / "neffs"
    for d in ("decode_1_Lall", "decode_8_Lall", "prefill_1024_Lall", "mixed_32x1024_Lall"):
        (neffs / d).mkdir(parents=True)
        (neffs / d / "kernel.neff").write_bytes(b"")
        (neffs / d / "build.json").write_text(json.dumps({"opts": DEV_OPTS}))
    ck = tmp_path / "ck"
    ck.mkdir()
    (ck / "config.json").write_text(json.dumps({"eos_token_id": 1}))
    sm = serve_manifest(exp, neffs, ck, engram=False, prefill_via_decode=True)
    assert sorted(sm["programs"]) == ["decode:1", "decode:8", "prefill:1"]
    assert sm["programs"]["prefill:1"] == {"same_as": "decode:1"}
    assert sm["prefill_buckets"] == [1] and sm["mixed_chunk"] is None and sm["prefill_back_pad"]
    assert sorted(sm["neffs"]) == ["decode_1", "decode_8"]
    assert any(m.startswith("prefill:1024") for m in sm["missing_programs"])
    assert any(m.startswith("mixed:32") for m in sm["missing_programs"])
    # the prefill step's inputs (slot_rows, phase Prefill, 1 row) are the decode program's input names
    pre = {ident(n) for n, t in build_program("prefill", 1024, layers, DEV_OPTS).tensors.items() if t.kind == "input"}
    dec = {ident(n) for n, t in build_program("decode", 1, layers, DEV_OPTS).tensors.items() if t.kind == "input"}
    assert pre == dec
    seq = [r for r in sm["resident"] if r["kind"] == "seq_state"]
    assert seq and all(r["shape"][0] == sm["state_slots"] for r in seq)
