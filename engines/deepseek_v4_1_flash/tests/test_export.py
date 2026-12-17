"""export.py: checkpoint formats -> device tensors. Synthetic checks always; the real-shard check runs when
DSV41_CKPT points at a checkpoint directory holding the shards of layer 2 (and the embed / head shards)."""
import json
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ml_dtypes = pytest.importorskip("ml_dtypes")

from engines.deepseek_v4_1_flash import export as X

F32 = np.float32


def _e8m0(rng, shape, lo=-8, hi=0):
    return torch.exp2(torch.from_numpy(rng.integers(lo, hi, shape).astype(np.float32))).to(torch.float8_e8m0fnu)


def _fp4_ref(w_i8, scale):
    """Independent reading (inference/convert.py FP4_TABLE, low nibble first, 32-wide blocks), in torch."""
    t = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])
    x = w_i8.view(torch.uint8)
    v = torch.stack([t[(x & 15).long()], t[((x >> 4) & 15).long()]], -1).flatten(1)
    return (v * scale.float().repeat_interleave(32, dim=1)).numpy()


def test_fp4_dequant_and_channel_requant_are_exact():
    rng = np.random.default_rng(0)
    w = torch.from_numpy(rng.integers(-128, 128, (72, 256)).astype(np.int8))
    s = _e8m0(rng, (72, 16))
    v = X.fp4(w, s)
    np.testing.assert_array_equal(v, _fp4_ref(w, s))
    q, sc = X.requant_rows(v)
    assert q.dtype == ml_dtypes.float8_e4m3 and sc.shape == (72,)
    assert (np.abs(q.astype(F32)) <= 240).all()
    np.testing.assert_array_equal(q.astype(F32) * sc[:, None], v)  # block scales within 2^8: lossless


def test_dense_block_dequant():
    rng = np.random.default_rng(1)

    class CK(dict):
        def get(self, k):  # ty: ignore[incompatible-method-override]
            return self[k]

    w = torch.from_numpy(rng.standard_normal((64, 96)).astype(np.float32) * 8).to(torch.float8_e4m3fn)
    s = _e8m0(rng, (2, 3))
    ck = CK({"a.weight": w, "a.scale": s})
    ref = w.float() * s.float().repeat_interleave(32, 0).repeat_interleave(32, 1)
    np.testing.assert_array_equal(X.dense(ck, "a"), ref.numpy())  # ty: ignore[invalid-argument-type]
    bf = ref.to(torch.bfloat16).float().numpy()
    np.testing.assert_array_equal(bf, ref.numpy())  # e4m3fn times 2^k is exact in bf16


CKPT = os.environ.get("DSV41_CKPT")


@pytest.mark.skipif(not CKPT, reason="set DSV41_CKPT to a checkpoint directory with the layer-2 shards")
def test_real_layer_export(tmp_path):
    from engines.deepseek_v4_1_flash.config import DSV41_FLASH as cfg
    from engines.deepseek_v4_1_flash.config import shard
    ck = X.Checkpoint(CKPT)
    tp = 64
    sh = shard(cfg, tp, "tp")
    progs = X._programs([2], X.DEV_OPTS, tp)
    decl = {n: t for n, t in progs[0].tensors.items() if t.kind == "weight"}
    out = X.Out(tmp_path, tp)
    X.export_layer(ck, cfg, sh, tp, 2, out, decl)
    X.export_globals(ck, cfg, sh, tp, out, decl)
    X.check_against_programs(out.rows, progs)
    by = {r["program_name"]: r for r in out.rows}

    def load(name, r):
        e = by[name]
        return np.fromfile(tmp_path / e["files"][r], X._np_dtype(e["dtype"])).reshape(e["shape"]).astype(F32)

    # routed experts: rank r's 36 columns, requantized per channel, against the independent FP4 reading
    e, r = 17, 5
    w1 = _fp4_ref(ck.get(f"layers.2.ffn.experts.{e}.w1.weight"), ck.get(f"layers.2.ffn.experts.{e}.w1.scale"))
    w2 = _fp4_ref(ck.get(f"layers.2.ffn.experts.{e}.w2.weight"), ck.get(f"layers.2.ffn.experts.{e}.w2.scale"))
    g = load("l2.w13", r)[e][:, :36] * load("l2.w13_s", r)[e][None, :36]
    d = load("l2.w2", r)[e] * load("l2.w2_s", r)[e][None, :]
    np.testing.assert_allclose(g, w1[r * 36:(r + 1) * 36].T, rtol=0, atol=0)
    rel = np.linalg.norm(d - w2[:, r * 36:(r + 1) * 36].T) / np.linalg.norm(w2[:, r * 36:(r + 1) * 36])
    assert rel < 1e-6, rel
    # dense fp8 linears: bf16 dequant equals the block-scaled values; heads / groups per rank
    wq_b = ck.get("layers.2.attn.wq_b.weight").float() * \
        ck.get("layers.2.attn.wq_b.scale").float().repeat_interleave(32, 0).repeat_interleave(32, 1)
    np.testing.assert_array_equal(load("l2.wq_b", 9), wq_b[9 * 512:10 * 512].T.numpy())
    wo_a = ck.get("layers.2.attn.wo_a.weight").float() * \
        ck.get("layers.2.attn.wo_a.scale").float().repeat_interleave(32, 0).repeat_interleave(32, 1)
    wo_a = wo_a.reshape(8, 1024, 4096)
    np.testing.assert_array_equal(load("l2.wo_a", 13)[0], wo_a[1, :, 5 * 512:6 * 512].T.numpy())
    assert by["l2.wq_a"]["files"][0] == by["l2.wq_a"]["files"][63]  # replicated: one shared file
    np.testing.assert_array_equal(load("l2.i_wproj", 40)[:, 0],
                                  ck.get("layers.2.attn.indexer.weights_proj.weight")[8].float().numpy())
    (tmp_path / "rows.json").write_text(json.dumps(out.rows))


@pytest.mark.skipif(not CKPT, reason="set DSV41_CKPT to a checkpoint directory with the layer-2 shards")
def test_real_layer_export_fp8dr(tmp_path, capsys):
    """lin_dtype=fp8dr: the dense linears as trn2 e4m3 with a pow2 scale per column; prints how far each
    requantized weight is from the checkpoint's block-scaled values (e4m3fn max 448 vs trn2 max 240)."""
    from engines.deepseek_v4_1_flash.config import DSV41_FLASH as cfg
    from engines.deepseek_v4_1_flash.config import shard
    ck = X.Checkpoint(CKPT)
    tp = 64
    progs = X._programs([2], X.DEV_OPTS.replace("lin_dtype=bf16", "lin_dtype=fp8dr"), tp)
    decl = {n: t for n, t in progs[0].tensors.items() if t.kind == "weight"}
    out = X.Out(tmp_path, tp)
    X.export_layer(ck, cfg, shard(cfg, tp, "tp"), tp, 2, out, decl)
    by = {r["program_name"]: r for r in out.rows}

    def load(name, r):
        e = by[name]
        return np.fromfile(tmp_path / e["files"][r], X._np_dtype(e["dtype"])).reshape(e["shape"]).astype(F32)

    for f, ref in (("wq_a", X.dense(ck, "layers.2.attn.wq_a").T), ("wkv", X.dense(ck, "layers.2.attn.wkv").T)):
        got = load(f"l2.{f}", 0) * load(f"l2.{f}.qs", 0)[None, :]
        rel = float(np.linalg.norm(got - ref) / np.linalg.norm(ref))
        with capsys.disabled():
            print(f"\n[fp8dr export] l2.{f}: rel {rel:.3e}, exact {np.mean(got == ref):.4f}")
        assert rel < 1e-2, (f, rel)
