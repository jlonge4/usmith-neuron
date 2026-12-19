"""Image prompts through the Qwen4 text programs (``engines.qwen4_35b_a3b.model`` with ``enc_rows``) vs transformers.

transformers runs ``Qwen4MoeForConditionalGeneration`` on a prompt with two images, the image rows given as
``mm_encoder_outputs`` (random rows: the encoder is tested elsewhere), so its own ``get_rope_index``,
placeholder mask, ``masked_scatter`` and PLE ids are the oracle. The programs get what the engine sends:
M-RoPE positions from ``mrope.rope_index``, the image rows at two offsets of the encoder cache with
``mrope.image_slots`` pointing at them, ``ple_rows`` hashed from the placeholder ids, a two-chunk prefill
(the chunk boundary inside an image) and decode steps at ``position + delta``. Every logit row is compared
with transformers' full-sequence forward (text continues after the prompt, so its rope positions are the
decode ones). Negative controls: 1-D positions, or no splice, must fail.

Needs torch and transformers with qwen4_moe (the golden venv); skips without them.
"""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers.models.qwen4_moe", reason="needs transformers with Qwen4-MoE")

import numpy as np

from engines.qwen4_35b_a3b import mrope
from engines.qwen4_35b_a3b.hf_map import program_weights
from engines.qwen4_35b_a3b.model import Qwen4Config, build_decode, build_prefill
from engines.qwen4_35b_a3b.ngram import NGramHasher, gather_rows
from engines.qwen4_35b_a3b.tests.hf_util import randomize, tiny_config
from usmith.models.qwen3 import Layout
from usmith.runtime.executor import CpuExecutor

LAY = Layout(tp=1, page_size=4, num_pages=64, max_pages_per_seq=16)
IMG, VS, VE = 250, 251, 252           # image, vision_start, vision_end ids inside the tiny vocab
GRIDS = [(1, 4, 6), (1, 2, 4)]        # patch grids: 6 and 2 image tokens
ENC_ROWS, OFFSETS = 64, (5, 40)
TYPES = ["indexed_attention", "linear_attention"]


def mm_model(seed=0):
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeForConditionalGeneration,
    )
    text = tiny_config(TYPES, rope_parameters={"rope_type": "default", "rope_theta": 1e4,
                                               "partial_rotary_factor": 0.25, "mrope_section": [2, 1, 1],
                                               "mrope_interleaved": True})
    vis = {"depth": 1, "hidden_size": 32, "num_heads": 2, "intermediate_size": 48, "out_hidden_size": 64,
           "num_position_embeddings": 16}
    cfg = Qwen4MoeConfig(text_config=text.to_dict(), vision_config=vis, image_token_id=IMG,
                         vision_start_token_id=VS, vision_end_token_id=VE)
    torch.manual_seed(seed)
    return randomize(Qwen4MoeForConditionalGeneration(cfg).float().eval(), seed)


def lm_state(model) -> dict:
    out = {}
    for k, v in model.state_dict().items():
        if k.startswith("model.language_model."):
            out[k.removeprefix("model.language_model.")] = v.detach().float().numpy()
        elif k.startswith("lm_head."):
            out[k] = v.detach().float().numpy()
    return out


def prompt(rng):
    """text, image 0, text, image 1, text; then 6 text tokens the decode steps feed."""
    def img(g):
        return [VS] + [IMG] * (g[0] * g[1] * g[2] // 4) + [VE]
    ids = [*rng.integers(6, 250, 5), *img(GRIDS[0]), *rng.integers(6, 250, 3), *img(GRIDS[1]),
           *rng.integers(6, 250, 4)]
    return np.array(ids), rng.integers(6, 250, 6)


def hf_full(model, ids, rows):
    """transformers' logits [T, V] for the whole sequence (prompt + continuation)."""
    from transformers.modeling_outputs import BaseModelOutputWithPooling
    n0 = GRIDS[0][1] * GRIDS[0][2] // 4
    emb = BaseModelOutputWithPooling(pooler_output=(torch.as_tensor(rows[:n0]), torch.as_tensor(rows[n0:])))
    t = torch.as_tensor(ids, dtype=torch.long)[None]
    with torch.no_grad():
        return model(input_ids=t, mm_token_type_ids=(t == IMG).int(), image_grid_thw=torch.tensor(GRIDS),
                     mm_encoder_outputs={"image": emb}, use_cache=False).logits[0].float().numpy()


def close(got, ref, what, tol=2e-5):
    err = np.abs(got - ref).max() / max(np.abs(ref).max(), 1e-6)
    print(f"{what}: max err / max |ref| = {err:.2e}")
    assert err < tol, what
    return err


def run_engine(model, ids, cont, rows, *, mrope_on=True, splice=True):
    """Prefill the prompt in two chunks, then decode ``cont``; returns logits of every step (one per row)."""
    cfg = Qwen4Config.from_hf(model.config.text_config, hc_shard=False)
    assert cfg.mrope_section == (2, 1, 1)
    hasher = NGramHasher.from_hf(model.config.text_config)
    table = model.model.language_model.layers[1].ple.ple_embedding.ngram_embedding.weight.detach().numpy()
    n = len(ids)
    c1 = 9  # the first chunk ends inside image 0
    progs = {("prefill", c1): build_prefill(cfg, LAY, c1, enc_rows=ENC_ROWS),
             ("prefill", n - c1): build_prefill(cfg, LAY, n - c1, enc_rows=ENC_ROWS),
             ("decode", 1): build_decode(cfg, LAY, 1, enc_rows=ENC_ROWS)}
    ex = CpuExecutor(progs, program_weights(lm_state(model), cfg, 1, 0))
    for p in progs.values():
        for t in p.tensors.values():
            if t.kind == "state" and t.name not in ex.state:
                ex.state[t.name] = np.zeros(t.shape, np.float32)
    n0 = GRIDS[0][1] * GRIDS[0][2] // 4
    for off, r in zip(OFFSETS, (rows[:n0], rows[n0:])):
        ex.state["enc_cache"][off:off + len(r)] = r
    pos3, delta = mrope.rope_index(ids, GRIDS, IMG, 2)
    if not mrope_on:
        pos3 = np.broadcast_to(np.arange(n), (3, n))
    slots_img = mrope.image_slots(ids, OFFSETS, ENC_ROWS, IMG) if splice else np.full(n, ENC_ROWS, np.int32)
    bt = np.arange(LAY.max_pages_per_seq, dtype=np.int32)
    hist, out = None, []
    for s, e in ((0, c1), (c1, n)):
        pid, hist = hasher.ids(ids[s:e], hist)
        pos = np.arange(s, e, dtype=np.int32)
        res = ex.run(("prefill", e - s), {
            "tokens": ids[s:e].astype(np.int32), "positions": pos, "slots": pos, "block_table": bt,
            "ple_rows": gather_rows(table, pid), "rope_positions": pos3[:, s:e].astype(np.int32),
            "image_slots": slots_img[s:e]})
        out.append(res["logits"][0])
    for k in list(ex.state):  # the chunk path's per-sequence state (bs0) -> the decode row's (bs1, row 0)
        if ".bs0." in k and k.replace(".bs0.", ".bs1.") in ex.state:
            ex.state[k.replace(".bs0.", ".bs1.")][0] = ex.state[k]
    for k, tok in enumerate(cont):
        p = n + k
        pid, hist = hasher.ids(np.array([tok]), hist)
        rp = p + (delta if mrope_on else 0)
        res = ex.run(("decode", 1), {
            "tokens": np.array([tok], np.int32), "positions": np.array([p], np.int32),
            "slots": np.array([p], np.int32), "block_tables": bt[None], "seq_lens": np.array([p + 1], np.int32),
            "ple_rows": gather_rows(table, pid), "rope_positions": np.full((3, 1), rp, np.int32)})
        out.append(res["logits"][0])
    return out, c1, delta


def test_rope_index_matches_transformers():
    model = mm_model()
    ids, cont = prompt(np.random.default_rng(0))
    full = np.concatenate([ids, cont])
    t = torch.as_tensor(full, dtype=torch.long)[None]
    ref, ref_delta = model.model.get_rope_index(t, (t == IMG).int(), image_grid_thw=torch.tensor(GRIDS))
    got, delta = mrope.rope_index(full, GRIDS, IMG, 2)
    assert np.array_equal(got, ref[:, 0].numpy()) and delta == int(ref_delta)
    # the prompt alone: decode rows continue at position + delta
    p3, d = mrope.rope_index(ids, GRIDS, IMG, 2)
    assert np.array_equal(p3, got[:, :len(ids)])
    assert all((got[:, len(ids) + k] == len(ids) + k + d).all() for k in range(len(cont)))


def test_rope_rows_equal_transformers_rotary():
    """cos/sin rows gathered from the 1-D table at M-RoPE positions = the text rotary's interleaved output."""
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeTextRotaryEmbedding,
    )

    from engines.qwen3_6_35b_a3b.export import ROPE_THETA, ROTARY
    cfg = tiny_config(TYPES, head_dim=256, indexer_head_dim=128, rope_parameters={"rope_type": "default", "rope_theta": ROPE_THETA,
                                                             "partial_rotary_factor": ROTARY / 256})
    rot = Qwen4MoeTextRotaryEmbedding(cfg)
    ids = np.array([7] * 3 + [VS] + [IMG] * 196 + [VE] + [9] * 128)
    pos3, _ = mrope.rope_index(ids, [(1, 28, 28)], IMG, 2)
    cos_ref, sin_ref = rot(torch.zeros(1, dtype=torch.float32), torch.as_tensor(pos3)[:, None, :])
    inv = 1.0 / (ROPE_THETA ** (np.arange(0, ROTARY, 2, dtype=np.float64) / ROTARY))
    ang = np.arange(2048, dtype=np.float64)[:, None] * inv[None]
    cos = mrope.rope_rows(np.cos(ang).astype(np.float32), pos3)
    sin = mrope.rope_rows(np.sin(ang).astype(np.float32), pos3)
    # transformers computes the angle in fp32: equal to the fp64 table up to fp32 angle rounding
    dc = np.abs(cos - cos_ref[0, :, :ROTARY // 2].numpy()).max()
    ds = np.abs(sin - sin_ref[0, :, :ROTARY // 2].numpy()).max()
    print(f"M-RoPE rows vs transformers rotary: max |d cos| {dc:.2e}, max |d sin| {ds:.2e}")
    assert dc < 1e-4 and ds < 1e-4
    # text rows are the table rows exactly (the text-only path gathers the same values)
    txt = np.where((pos3[0] == pos3[1]) & (pos3[1] == pos3[2]))[0]
    assert np.array_equal(cos[txt], np.cos(ang).astype(np.float32)[pos3[0, txt]])


def test_image_prompt_prefill_and_decode_match_transformers():
    model = mm_model(seed=3)
    rng = np.random.default_rng(3)
    ids, cont = prompt(rng)
    n_img = sum(g[1] * g[2] // 4 for g in GRIDS)
    rows = rng.standard_normal((n_img, 64)).astype(np.float32)
    ref = hf_full(model, np.concatenate([ids, cont]), rows)
    out, c1, delta = run_engine(model, ids, cont, rows)
    assert delta < 0
    close(out[0], ref[c1 - 1], "chunk 1 (ends inside image 0)")
    close(out[1], ref[len(ids) - 1], "chunk 2 (prompt end)")
    for k in range(len(cont)):
        close(out[2 + k], ref[len(ids) + k], f"decode {k} at rope position + {delta}")


@pytest.mark.parametrize("change", ["no_mrope", "no_splice"])
def test_negative_controls(change):
    model = mm_model(seed=3)
    rng = np.random.default_rng(3)
    ids, cont = prompt(rng)
    n_img = sum(g[1] * g[2] // 4 for g in GRIDS)
    rows = rng.standard_normal((n_img, 64)).astype(np.float32)
    ref = hf_full(model, np.concatenate([ids, cont]), rows)
    out, _, _ = run_engine(model, ids, cont, rows, mrope_on=change != "no_mrope", splice=change != "no_splice")
    n = len(ids)
    err = max(np.abs(o - ref[n - 1 + k]).max() / np.abs(ref[n - 1 + k]).max() for k, o in enumerate(out[1:]))
    print(f"negative control {change}: {err:.2e}")
    assert err > 1e-2


def test_text_only_vision_programs_are_bit_identical():
    """With no image, the vision programs (splice, M-RoPE inputs) give the text programs' logits bit for bit."""
    model = mm_model(seed=5)
    cfg = Qwen4Config.from_hf(model.config.text_config, hc_shard=False)
    hasher = NGramHasher.from_hf(model.config.text_config)
    table = model.model.language_model.layers[1].ple.ple_embedding.ngram_embedding.weight.detach().numpy()
    ids = np.random.default_rng(5).integers(6, 250, 12).astype(np.int32)
    pos = np.arange(12, dtype=np.int32)
    bt = np.arange(LAY.max_pages_per_seq, dtype=np.int32)
    ins = {"tokens": ids, "positions": pos, "slots": pos, "block_table": bt,
           "ple_rows": gather_rows(table, hasher.ids(ids)[0])}
    w = program_weights(lm_state(model), cfg, 1, 0)
    a = CpuExecutor({("prefill", 12): build_prefill(cfg, LAY, 12)}, w).run(("prefill", 12), ins)["logits"]
    b = CpuExecutor({("prefill", 12): build_prefill(cfg, LAY, 12, enc_rows=ENC_ROWS)}, w).run(
        ("prefill", 12), {**ins, "rope_positions": np.broadcast_to(pos, (3, 12)).astype(np.int32),
                          "image_slots": np.full(12, ENC_ROWS, np.int32)})["logits"]
    assert np.array_equal(a, b)
