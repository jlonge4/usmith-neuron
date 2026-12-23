"""End-to-end CPU verification of the DeepSeek-V4.1-Flash prefill pipeline.

Proves everything verifiable without Trainium hardware:
1. Monolithic ``prefill:128`` (40 layers, 108 collectives = decode:1 budget) and segmented ``prefill:1024``
   (``--rule index``, 6 unique NEFFs, <= 128 collectives each) lower cleanly to valid NKI Python ASTs and
   pass ``usmith lint`` (0 FAILs) + ``usmith cclint`` (0 flagged collectives).
2. Multi-chunk prefill with back-padding + decode continuation matches token-by-token ``decode:1`` on
   4-layer models covering every layer kind (window, engram, ratio-2 sparse indexer, candidate blocks),
   and padded rows are bit-inert on both logits and every persistent state tensor.
3. ``device_check.py --phase prefill`` stages and compares chunked prefill runs with back-padding.
4. ``serve_manifest.py`` auto-discovers ``prefill:128`` and binds every input of monolithic ``prefill:128``
   and segmented ``prefill:1024`` against the Rust ``usmith-serve`` input tables.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from engines.deepseek_v4_1_flash import build_step, ccops, device_check, segments
from engines.deepseek_v4_1_flash.export import DEV_OPTS
from engines.deepseek_v4_1_flash.serve_manifest import serve_manifest
from engines.deepseek_v4_1_flash.tests.test_serve_manifest import (
    _fake_export,
    _rust_names,
)
from usmith.graph import cc_lint, dma_lint
from usmith.graph.lower_nki import ident, neff_output_name


def test_prefill_lowering_ast_and_kernel_lint(tmp_path):
    """Monolithic prefill:128 and segmented prefill:1024 (--rule index) lower cleanly across all 40 layers,
    and every DeepSeek kernel passes ``usmith lint`` with zero FAILs."""
    # 1. Monolithic prefill:128 (40 layers)
    out128 = tmp_path / "prefill_128_Lall"
    rc = build_step.main(["--phase", "prefill", "--bucket", "128", "--layers", "all",
                          "--opts", DEV_OPTS, "--out", str(out128), "--no-compile"])
    assert rc == 0
    src128 = (out128 / "step.py").read_text()
    ast.parse(src128)
    for op in ("op_experts", "op_sparse_attn", "op_hc_mix", "op_all_reduce", "op_take_row", "op_argmax_local"):
        assert op in src128

    # 2. Segmented prefill:1024 (--rule index, 6 unique NEFFs across 40 layers)
    _, parts, gs, calls = segments.plan("prefill", 1024, None, DEV_OPTS, "index")
    assert len(gs) == 6 and len(calls) == 9
    for g, ks in enumerate(gs):
        out_g = tmp_path / f"prefill_1024_G{g}"
        rc_g = build_step.main(["--phase", "prefill", "--bucket", "1024", "--layers", "all",
                                "--segment", str(ks[0]), "--rule", "index",
                                "--opts", DEV_OPTS, "--out", str(out_g), "--no-compile"])
        assert rc_g == 0
        ast.parse((out_g / "step.py").read_text())
        rep = parts[ks[0]]
        ops = ccops.ccops_of(rep)
        assert len(ops) <= 128
        flagged = [x for x in cc_lint.check(ops, sb_max_rows=128, sb_dtypes=("bf16", "fp32"),
                                            sb_max_bytes=16384, flag_hbm=True) if x[2]]
        assert not flagged, f"G{g} flagged: {flagged}"

    # 3. Monolithic prefill:128 cclint (exact 108-collective budget matching decode:1)
    ops128 = ccops.program_ccops("prefill", "128", DEV_OPTS)
    assert len(ops128) == 108
    flagged128 = [x for x in cc_lint.check(ops128, sb_max_rows=128, sb_dtypes=("bf16", "fp32"),
                                           sb_max_bytes=16384, flag_hbm=True) if x[2]]
    assert not flagged128

    # 4. Kernel lint (DMA + HBM + ISA) across all DeepSeek kernels (0 FAILs)
    kdir = Path(__file__).resolve().parents[1] / "kernels"
    fails = dma_lint.check_paths([kdir])
    assert not fails, fails


@pytest.mark.parametrize("cfg_name", ["A", "B"])
def test_chunked_prefill_matches_decode_and_backpad_is_inert(cfg_name):
    """Multi-chunk prefill with back-padding + decode continuation equals token-by-token decode:1 on
    logits and persistent KV/index/candidate state, and garbage in back-padded rows is bit-inert."""
    pytest.importorskip("torch")
    pytest.importorskip("ml_dtypes")
    from engines.deepseek_v4_1_flash.golden import loader as L
    from engines.deepseek_v4_1_flash.model import build_decode, build_prefill, opts_from
    from engines.deepseek_v4_1_flash.tests import harness as H
    from usmith.runtime.executor import CpuExecutor

    # Use smooth top-k on the small random config so fp32 summation order cannot flip a near-tied discrete pick.
    base = H.CONFIGS[cfg_name]
    cfg = base.small(top_k=base.experts, index_topk=64)
    model, _, cfg = L.build_golden(cfg, 0)
    opts = opts_from("")
    chunk = 16
    slots = 2
    slot = 1
    progs = {
        ("prefill", chunk): build_prefill(cfg, H.LAYOUT, chunk, 0, slots, opts),
        ("decode", 1): build_decode(cfg, H.LAYOUT, 1, 0, slots, opts),
    }
    weights = L.program_weights(model, cfg, progs[("decode", 1)])
    n_e, cols = len(cfg.engram_layers), cfg.n_hash_cols
    total = 20  # chunk 0: 10 real tokens (pos 0..9), chunk 1: 7 real tokens (pos 10..16), decode: 3 tokens (17..19)
    rng = np.random.default_rng(101 + (0 if cfg_name == "A" else 1))
    toks = rng.integers(0, cfg.vocab, total).astype(np.int32)
    eids = np.zeros((total, n_e, cols), np.int32)
    in_names = {k: {n for n, t in p.tensors.items() if t.kind == "input"} for k, p in progs.items()}

    def run_chunked(pad_seed: int):
        prng = np.random.default_rng(pad_seed)
        ex = CpuExecutor(progs, weights)
        out = {}
        pos = 0
        for nv in (10, 7):
            tk = prng.integers(0, cfg.vocab, chunk).astype(np.int32)
            tk[:nv] = toks[pos:pos + nv]
            ps = prng.integers(0, 60, chunk).astype(np.int32)
            ps[:nv] = np.arange(pos, pos + nv, dtype=np.int32)
            ei = prng.integers(0, max(1, min(cfg.engram_rows)), (chunk, n_e, cols)).astype(np.int32)
            ei[:nv] = eids[pos:pos + nv]
            ins = {
                "tokens": tk,
                "positions": ps,
                "slots": np.full(chunk, slot, np.int32),
                "nvalid": np.array([nv], np.int32),
                "engram_ids": ei,
                "engram_row0": np.zeros(n_e, np.int32),
            }
            res = ex.run(("prefill", chunk), {k: v for k, v in ins.items() if k in in_names[("prefill", chunk)]})
            out[pos + nv - 1] = res["logits"][0].copy()
            pos += nv
        for p in range(pos, total):
            ins = {
                "tokens": toks[p:p + 1],
                "positions": np.array([p], np.int32),
                "slots": np.array([slot], np.int32),
                "nvalid": np.array([1], np.int32),
                "engram_ids": eids[p:p + 1],
                "engram_row0": np.zeros(n_e, np.int32),
            }
            res = ex.run(("decode", 1), {k: v for k, v in ins.items() if k in in_names[("decode", 1)]})
            out[p] = res["logits"][0].copy()
        states = {k: v.copy() for k, v in ex.state.items()}
        return out, states

    # Token-by-token decode:1 reference over the same 20 tokens
    ex_dec = CpuExecutor(progs, weights)
    dec_out = {}
    for p in range(total):
        ins = {
            "tokens": toks[p:p + 1],
            "positions": np.array([p], np.int32),
            "slots": np.array([slot], np.int32),
            "nvalid": np.array([1], np.int32),
            "engram_ids": eids[p:p + 1],
            "engram_row0": np.zeros(n_e, np.int32),
        }
        dec_out[p] = ex_dec.run(("decode", 1), {k: v for k, v in ins.items() if k in in_names[("decode", 1)]})["logits"][0].copy()

    c1, s1 = run_chunked(pad_seed=7)
    c2, s2 = run_chunked(pad_seed=999)

    # 1. Back-padding is bit-inert on logits and every state tensor
    for p in c1:
        assert np.array_equal(c1[p], c2[p]), f"{cfg_name}: back-pad leaked into logits at pos {p}"
    for name in s1:
        assert np.array_equal(s1[name], s2[name]), f"{cfg_name}: back-pad leaked into state {name}"

    # 2. Chunked prefill + decode continuation matches token-by-token decode:1
    for p, got in c1.items():
        ref = dec_out[p]
        rel = float(np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1e-30))
        assert rel < 1e-4, f"{cfg_name}: pos {p} rel_l2={rel}"
        assert int(got.argmax()) == int(ref.argmax())


def test_device_check_prefill_stage_and_compare(tmp_path, monkeypatch):
    """device_check --phase prefill stages chunked inputs with back-padding and compares single-row logits."""
    ml_dtypes = pytest.importorskip("ml_dtypes")
    from engines.deepseek_v4_1_flash import step_sim

    bucket, nvalid, steps = 128, 77, 3
    p = build_step.build_program("prefill", bucket, [0], "cache_dtype=bf16,hc_dtype=bf16", 0)
    exp = tmp_path / "exp"
    exp.mkdir()
    res = []
    for n, t in p.tensors.items():
        if t.kind == "weight":
            (exp / "w.bin").write_bytes(b"")
            res.append({"program_name": n, "files": ["w.bin"] * 64})
    (exp / "manifest.json").write_text(json.dumps({"tp": 64, "opts": "cache_dtype=bf16,hc_dtype=bf16", "resident": res}))
    stage_dir = tmp_path / "stage"
    device_check.stage(SimpleNamespace(
        export=str(exp), layers="0", opts=None, phase="prefill", steps=steps, bucket=bucket, nvalid=nvalid,
        tokenizer=str(tmp_path), engram_tables=None, out=str(stage_dir),
    ))
    st = json.loads((stage_dir / "stage.json").read_text())
    assert st["phase"] == "prefill" and st["bucket"] == bucket and st["nvalid"] == nvalid
    assert len(st["tokens"]) == steps * nvalid
    for k in range(steps):
        sd = stage_dir / "steps" / str(k)
        tok = np.fromfile(sd / "tokens.bin", np.int32)
        pos = np.fromfile(sd / "positions.bin", np.int32)
        sl = np.fromfile(sd / "slots.bin", np.int32)
        nv = np.fromfile(sd / "nvalid.bin", np.int32)
        assert tok.shape == (bucket,) and list(nv) == [nvalid] and list(sl) == [device_check.SLOT] * bucket
        assert list(tok[:nvalid]) == st["tokens"][k * nvalid:(k + 1) * nvalid]
        assert np.count_nonzero(tok[nvalid:]) > 0  # non-zero sentinels in back-padded tail
        assert list(pos[:nvalid]) == list(range(k * nvalid, (k + 1) * nvalid))
        assert list(pos[nvalid:]) == [0] * (bucket - nvalid)

    # Mock lockstep & device outputs: step 2 zeroed to ensure compare catches zero logits
    rng = np.random.default_rng(128)
    vocab = 129280
    seq = [rng.standard_normal((1, vocab)).astype(np.float32) for _ in range(steps)]
    it = iter(seq)

    def fake_lockstep(progs, envs, inplace=True):
        lg = next(it).astype(ml_dtypes.bfloat16).astype(np.float32)
        envs[0]["logits"], envs[0]["next_tokens"] = lg, lg.argmax(1).astype(np.int32)
        return envs

    monkeypatch.setattr(step_sim, "lockstep", fake_lockstep)
    monkeypatch.setattr(device_check, "_load_rank_data", lambda *a: [{} for _ in range(64)])
    dev = tmp_path / "dev"
    for k, lg in enumerate(seq):
        d = dev / f"step{k}"
        d.mkdir(parents=True)
        lb = lg.astype(ml_dtypes.bfloat16)
        if k == steps - 1:
            lb[:] = 0
        lb.tofile(d / "logits.bin")
        lg.astype(ml_dtypes.bfloat16).astype(np.float32).argmax(1).astype(np.int32).tofile(d / "next_tokens.bin")
    device_check.compare(SimpleNamespace(export=str(exp), stage=str(stage_dir), device_out=str(dev), steps=0))
    out = json.loads((dev / "compare.json").read_text())
    assert out["summary"]["phase"] == "prefill" and out["summary"]["bucket"] == bucket
    assert out["summary"]["rows"] == 1 and len(out["steps"]) == steps
    assert out["summary"]["dev_logits_zero_steps"] == 1 and out["summary"]["next_tokens_agree"] == 1.0


def test_serve_manifest_discovers_prefill_128_and_segmented_1024(tmp_path):
    """serve_manifest auto-discovers prefill_128_Lall and binds every input of monolithic prefill:128
    and segmented prefill:1024 (--rule index) against Rust ENGINE_INPUTS + SLOT_ROW_INPUTS."""
    layers = [0, 1, 2, 3, 20, 21]
    exp = _fake_export(tmp_path, layers)
    neffs = tmp_path / "neffs"
    for d in ("decode_1_Lall", "prefill_128_Lall"):
        (neffs / d).mkdir(parents=True)
        (neffs / d / "kernel.neff").write_bytes(b"")
        (neffs / d / "build.json").write_text(json.dumps({"opts": DEV_OPTS}))
    # Also add segmented prefill:1024 (--rule index)
    _, parts, gs, _ = segments.plan("prefill", 1024, layers, DEV_OPTS, "index")
    for g, ks in enumerate(gs):
        d = segments.neff_dir(neffs, "prefill", 1024, g)
        d.mkdir(parents=True)
        (d / "kernel.neff").write_bytes(b"")
        (d / "build.json").write_text(json.dumps({"opts": DEV_OPTS, "canon": segments.canon_hash(parts[ks[0]])}))
    (neffs / "prefill_1024_plan.json").write_text(json.dumps({"rule": "index", "opts": DEV_OPTS}))
    ck = tmp_path / "ck"
    ck.mkdir()
    (ck / "config.json").write_text(json.dumps({"eos_token_id": 1}))

    sm = serve_manifest(exp, neffs, ck, engram=False)
    assert sm["prefill_buckets"] == [128, 1024]
    assert "prefill:128" in sm["programs"] and "prefill:1024" in sm["programs"]

    # Pinning --prefill-buckets 128 serves only prefill:128 without missing prefill:1024/2048
    sm128 = serve_manifest(exp, neffs, ck, out_name="serve_128.json", engram=False, prefill_buckets=[128])
    assert sm128["prefill_buckets"] == [128]
    assert not any(m.startswith("prefill:") for m in sm128["missing_programs"])

    res = {r["name"] for r in sm["resident"]}
    step_inputs = (_rust_names("executor/staged.rs", "ENGINE_INPUTS")
                   | _rust_names("executor/slot_rows.rs", "SLOT_ROW_INPUTS"))
    # Monolithic prefill:128 binds every input
    p128 = build_step.build_program("prefill", 128, layers, DEV_OPTS, rank=0)
    for n, t in p128.tensors.items():
        if t.kind in ("weight", "state", "input"):
            assert ident(n) in res or ident(n) in step_inputs, n
    assert "next_tokens" in sm["programs"]["prefill:128"]["calls"][0]["bind"].values()
    # Segmented prefill:1024 binds every input in call order
    acts = set()
    for call in sm["programs"]["prefill:1024"]["calls"]:
        g = int(call["neff"].rsplit("_G", 1)[1])
        rep = parts[gs[g][0]]
        b = call["bind"]
        outs = [t for t in rep.tensors.values() if t.kind == "output"]
        for t in rep.tensors.values():
            if t.kind not in ("weight", "state", "input"):
                continue
            n = b.get(ident(t.name), ident(t.name))
            assert n in res or n in step_inputs or n in acts, (call["neff"], t.name, n)
        acts |= {b[neff_output_name(i)] for i in range(len(outs))}
    assert "next_tokens" in acts
