"""ViT image-encoder programs (usmith.models.vision) on small synthetic configs.

NumPy only: the TP1 program run by the CPU executor equals an independent NumPy transcription of the
transformers Qwen-VL vision forward (Conv3d patch embed, F.interpolate-style bilinear position grid,
axial 2D RoPE, pre-norm blocks, LayerNorm + 2x2 merger); TP-sharded ranks combined by their all-reduces
equal TP1; and the entitlement of each layout counts the work, weights and collectives it should.
"""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from usmith.entitle import entitle
from usmith.graph.verify import verify
from usmith.hw import get_hardware
from usmith.kernels import registry
from usmith.kernels.vision import gelu_erf, gelu_tanh
from usmith.models.vision import (
    VisionConfig,
    build_encoder,
    build_layout,
    images_per_replica,
    pos_taps,
    rope_cos_sin,
    shard_weights,
)
from usmith.runtime.executor import CpuExecutor


def _hf(depth=2, hidden=32, heads=4, inter=48, merge=2, act="gelu_pytorch_tanh", side=4, out=24, **extra):
    return {"vision_config": dict(depth=depth, hidden_size=hidden, num_heads=heads, intermediate_size=inter,
                                  patch_size=2, temporal_patch_size=2, in_channels=3, spatial_merge_size=merge,
                                  out_hidden_size=out, num_position_embeddings=side * side, hidden_act=act,
                                  rope_parameters={"rope_type": "axial", "rope_theta": 100.0}, **extra)}


CONFIGS = {
    "merge2_tanh": VisionConfig.from_hf(_hf()),
    "merge1_erf": VisionConfig.from_hf(_hf(depth=1, hidden=48, heads=6, inter=64, merge=1, act="gelu", side=5)),
}
GRIDS = [(4, 4), (2, 6)]  # two images, (grid_h, grid_w) in patches


def _weights(cfg, prog, seed=0):
    rng = np.random.default_rng(seed)
    w = {}
    for t in prog.tensors.values():
        if t.kind == "weight":
            fan = t.shape[0] if len(t.shape) == 2 else 1
            w[t.name] = (rng.normal(size=t.shape) / math.sqrt(fan)).astype(np.float32)
            if t.name.endswith("norm1_w") or t.name.endswith("norm2_w") or t.name == "merger.norm_w":
                w[t.name] = 1 + 0.1 * w[t.name]
    return w


def _inputs(cfg, rng):
    pix, idx, pw, cos, sin = [], [], [], [], []
    for gh, gw in GRIDS:
        pix.append(rng.normal(size=(gh * gw, cfg.patch_dim)).astype(np.float32))
        i, w = pos_taps(cfg, gh, gw)
        c, s = rope_cos_sin(cfg, gh, gw)
        idx.append(i), pw.append(w), cos.append(c), sin.append(s)
    cat = np.concatenate
    return {"pixels": cat(pix), "pos_idx": cat(idx), "pos_w": cat(pw), "cos": cat(cos), "sin": cat(sin)}


def _ln(x, w, b, eps=1e-6):
    mu = x.mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(((x - mu) ** 2).mean(-1, keepdims=True) + eps) * w + b


def _hf_forward(cfg, W, pixels):
    """Transcription of transformers' Qwen-VL vision forward, written without the usmith helpers."""
    m, side, D, H, d = cfg.spatial_merge_size, cfg.grid_side, cfg.hidden, cfg.heads, cfg.head_dim
    x = pixels @ W["patch_w"] + W["patch_b"]
    pos, cos, sin = [], [], []
    table = W["pos_table"].reshape(side, side, D)
    inv = 1.0 / (cfg.rope_theta ** (np.arange(0, d // 2, 2) / (d // 2)))
    for gh, gw in GRIDS:
        hs, ws = np.linspace(0, side - 1, gh), np.linspace(0, side - 1, gw)   # align_corners=True
        grid = np.zeros((gh, gw, D))
        for i, sh in enumerate(hs):
            for j, sw in enumerate(ws):
                h0, w0 = int(np.floor(sh)), int(np.floor(sw))
                h1, w1 = min(h0 + 1, side - 1), min(w0 + 1, side - 1)
                th, tw = sh - h0, sw - w0
                grid[i, j] = ((1 - th) * (1 - tw) * table[h0, w0] + (1 - th) * tw * table[h0, w1]
                              + th * (1 - tw) * table[h1, w0] + th * tw * table[h1, w1])
        pos.append(grid.reshape(gh // m, m, gw // m, m, D).transpose(0, 2, 1, 3, 4).reshape(-1, D))
        hp, wp = np.meshgrid(np.arange(gh), np.arange(gw), indexing="ij")
        blk = (gh // m, m, gw // m, m)
        ids = np.stack([hp.reshape(blk).transpose(0, 2, 1, 3).ravel(), wp.reshape(blk).transpose(0, 2, 1, 3).ravel()], -1)
        f = (ids[..., None] * inv).reshape(len(ids), -1)
        f = np.concatenate([f, f], -1)
        cos.append(np.cos(f)), sin.append(np.sin(f))
    x = x + np.concatenate(pos)
    cos, sin = np.concatenate(cos)[:, None], np.concatenate(sin)[:, None]
    lens = [gh * gw for gh, gw in GRIDS]

    def rot(t):
        return np.concatenate([-t[..., d // 2:], t[..., :d // 2]], -1)

    act = gelu_tanh if cfg.hidden_act == "gelu_pytorch_tanh" else gelu_erf
    for i in range(cfg.depth):
        B = f"v{i}"
        h = _ln(x, W[f"{B}.norm1_w"], W[f"{B}.norm1_b"])
        q, k, v = (h @ W[f"{B}.qkv_w"] + W[f"{B}.qkv_b"]).reshape(-1, 3, H, d).transpose(1, 0, 2, 3)
        q, k = q * cos + rot(q) * sin, k * cos + rot(k) * sin
        o, s0 = [], 0
        for L in lens:
            sc = np.einsum("qhd,khd->hqk", q[s0:s0 + L], k[s0:s0 + L]) * d ** -0.5
            p = np.exp(sc - sc.max(-1, keepdims=True))
            o.append(np.einsum("hqk,khd->qhd", p / p.sum(-1, keepdims=True), v[s0:s0 + L]))
            s0 += L
        x = x + np.concatenate(o).reshape(-1, D) @ W[f"{B}.proj_w"] + W[f"{B}.proj_b"]
        h = _ln(x, W[f"{B}.norm2_w"], W[f"{B}.norm2_b"])
        x = x + act(h @ W[f"{B}.fc1_w"] + W[f"{B}.fc1_b"]) @ W[f"{B}.fc2_w"] + W[f"{B}.fc2_b"]
    h = _ln(x, W["merger.norm_w"], W["merger.norm_b"]).reshape(-1, cfg.merge_dim)
    return gelu_erf(h @ W["merger.fc1_w"] + W["merger.fc1_b"]) @ W["merger.fc2_w"] + W["merger.fc2_b"]


def _lens():
    return tuple(gh * gw for gh, gw in GRIDS)


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_tp1_program_matches_hf_forward(name):
    cfg = CONFIGS[name]
    prog = build_encoder(cfg, _lens())
    assert verify(prog) == []
    W = _weights(cfg, prog)
    ins = _inputs(cfg, np.random.default_rng(1))
    got = CpuExecutor({"v": prog}, W).run("v", ins)["image_embeds"]
    ref = _hf_forward(cfg, W, ins["pixels"])
    assert got.shape == (sum(_lens()) // cfg.spatial_merge_size ** 2, cfg.out_hidden)
    np.testing.assert_allclose(got, ref, rtol=2e-4, atol=2e-5)


def _run_ranks(progs, weights, ins):
    """Run per-rank programs in lockstep; an all_reduce sums the ranks' inputs."""
    envs = [{**w, **ins} for w in weights]
    for nodes in zip(*(p.nodes for p in progs)):
        if nodes[0].kernel == "all_reduce":
            tot = sum(env[n.reads[0]] for env, n in zip(envs, nodes))
            for env, n in zip(envs, nodes):
                env[n.writes[0]] = tot
            continue
        for env, n in zip(envs, nodes):
            res = registry.get(n.kernel).ref(n.attrs, [env[r] for r in n.reads], [])
            env.update(zip(n.writes, res))
    return [env["image_embeds"] for env in envs]


@pytest.mark.parametrize("name,tp", [("merge2_tanh", 2), ("merge2_tanh", 4), ("merge1_erf", 2)])
def test_sharded_ranks_equal_tp1(name, tp):
    cfg = CONFIGS[name]
    full = build_encoder(cfg, _lens())
    W = _weights(cfg, full, seed=2)
    ins = _inputs(cfg, np.random.default_rng(3))
    ref = CpuExecutor({"v": full}, W).run("v", ins)["image_embeds"]
    progs = [build_encoder(cfg, _lens(), vision_tp=tp) for _ in range(tp)]
    for p in progs:
        assert verify(p) == []
    shards = [shard_weights(cfg, W, tp, r) for r in range(tp)]
    for p, s in zip(progs, shards):
        for t in p.tensors.values():
            if t.kind == "weight":
                assert s[t.name].shape == t.shape, t.name
    for out in _run_ranks(progs, shards, ins):
        np.testing.assert_allclose(out, ref, rtol=1e-4, atol=1e-5)


def test_layout_entitlement_counts():
    cfg = VisionConfig.from_hf(_hf(depth=3, hidden=256, heads=8, inter=512, out=128, side=8))
    hw = get_hardware("trn2-lnc1")
    cores, per = 8, 64
    e = {}
    for vt in (1, 2, 8):
        p = build_layout(cfg, per, images=4, cores=cores, vision_tp=vt)
        kinds = [n.kernel for n in p.nodes]
        assert kinds.count("all_reduce") == (0 if vt == 1 else 2 * cfg.depth + 1)
        assert kinds.count("all_gather") == (0 if vt == cores else 1)
        assert p.meta["patches"] == per * images_per_replica(4, cores, vt)
        e[vt] = entitle(p, hw)
    # TP1 replicas: one image each, so the same W as one image at TP1. TP8 holds all 4 images and does 1/8 of
    # everything except the replicated patch embed.
    one = entitle(build_encoder(cfg, (per,)), hw)
    patch = 2.0 * per * cfg.patch_dim * cfg.hidden
    assert e[1].w_total == pytest.approx(one.w_total)
    assert e[8].w_total == pytest.approx(4 * (one.w_total - patch) / 8 + 4 * patch)
    # Weights per core shrink with vision TP (only patch embed, position grid and norms stay replicated).
    w_rep = cfg.patch_dim * cfg.hidden + cfg.num_position_embeddings * cfg.hidden
    assert e[8].q_mandatory < (e[1].q_mandatory - 2 * w_rep) / 8 + 2 * w_rep + 1e5
    assert images_per_replica(4, 8, 2) == 1 and images_per_replica(4, 8, 8) == 4 and images_per_replica(9, 8, 1) == 2


def test_config_fails_loud():
    with pytest.raises(NotImplementedError):
        VisionConfig.from_hf(_hf(deepstack_visual_indexes=[8, 16]))
    bad = _hf()
    del bad["vision_config"]["depth"]
    with pytest.raises(KeyError):
        VisionConfig.from_hf(bad)
    with pytest.raises(ValueError):
        CONFIGS["merge2_tanh"].shard(3)
    with pytest.raises(ValueError):
        build_encoder(CONFIGS["merge2_tanh"], (6,))
    with pytest.raises(ValueError):
        images_per_replica(1, 8, 3)


def test_pos_taps_and_rope_shapes():
    cfg = CONFIGS["merge2_tanh"]
    idx, w = pos_taps(cfg, 4, 6)
    assert idx.shape == w.shape == (24, 4)
    np.testing.assert_allclose(w.sum(1), 1.0, rtol=1e-6)
    assert idx.min() >= 0 and idx.max() < cfg.num_position_embeddings
    c, s = rope_cos_sin(cfg, 4, 6)
    assert c.shape == s.shape == (24, cfg.head_dim)
    np.testing.assert_allclose(c[0], 1.0)  # patch (0, 0) has no rotation


def test_entitle_cli_vision_phase(tmp_path, capsys):
    from usmith import cli

    camp = Path(__file__).resolve().parents[1] / "campaigns" / "qwen3-8b-latency"  # TP4: hardware and cores only
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps(_hf(hidden=64, heads=4, inter=96)))
    for vt in (4, 1):
        out = tmp_path / f"v{vt}.json"
        cli.main(["entitle", str(camp), "--phase", "vision", "--bucket", "16", "--images", "2", "--vision-tp",
                  str(vt), "--vision-config", str(cfg), "--hardware", "trn2-lnc1", "--json", str(out)])
        d = json.loads(out.read_text())
        assert d["program"] == f"vision.N{32 if vt == 4 else 16}.tp{vt}x{4 // vt}"
        assert (d["t_collectives_us"] > 0) and d["floor_ideal_us"] > 0
    assert "4 replica(s) x TP1" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.main(["entitle", str(camp), "--phase", "vision", "--bucket", "16"])


def test_brief_and_entitle_use_engine_vision_programs(monkeypatch, capsys):
    from usmith import cli
    from usmith.campaign import Campaign
    from usmith.loop import brief

    camp = Path(__file__).resolve().parents[1] / "campaigns" / "qwen3-8b-latency"  # TP4: hardware and cores only
    cfg = VisionConfig.from_hf(_hf(hidden=64, heads=4, inter=96))
    real = Campaign.programs
    monkeypatch.setattr(Campaign, "programs", lambda self, m=None: {
        **real(self, m), ("vision", 16): build_encoder(cfg, (16,), vision_tp=self.layout.tp)})
    out = brief.render(camp, direction="d", klass="kernel", nodes=["v0.qkv", "v0.attn"], base="abc", host="h",
                       cores="2-3", port=1, owns=["f"], phase="vision", hardware="trn2-lnc1")
    assert "vision bucket 16" in out and "v0.attn [vit_attention]" in out and "ctx {}" in out
    cli.main(["entitle", str(camp), "--phase", "vision", "--bucket", "16", "--hardware", "trn2-lnc1"])
    assert "vision.N16.tp4x1" in capsys.readouterr().out
    monkeypatch.setattr(Campaign, "programs", real)
    with pytest.raises(ValueError):
        brief.render(camp, direction="d", klass="kernel", nodes=["v0.qkv"], base="abc", host="h", cores="2-3",
                     port=1, owns=["f"], phase="vision")
