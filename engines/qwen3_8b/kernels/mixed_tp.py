"""Mixed step (continuous batching): one back-padded prefill chunk and B decode rows in one NEFF, at LNC1.

Rows 0..C are the chunk of one prompt (real rows first, starting at any position: attention_cte over the
cached prefix, see prefill_tp4 chunked mode); rows C..C+B are one decode token for each running request
(pad rows use the scratch page). Per layer:
  chunk rows:  prefill_tp4.chunk_attention (qkv_cte, K/V to cache, attention_cte with prior, o_proj)
  decode rows: attention_block_tkg as in the fused decode step (qkv, RoPE, paged attention, K/V, o_proj)
  all rows:    one all-reduce, one MLP (each MLP weight read once for all C + B rows), one all-reduce.
The head scores the chunk's last real row and the B decode rows (vocab-sharded, as head_tp) and returns
B + 1 tokens: [chunk next token, decode tokens...].

Inputs follow the engine's mixed step: tokens / positions / positions_f32 / kv_rows for all C + B rows,
block_tables [B, HKV, pages] for the decode rows, prior_rows / prior_len / last_row for the chunk.
"""

import os

import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl

from engines.qwen3_8b.kernels import prefill_tp4 as P
from engines.qwen3_8b.kernels import step as S

B = S.B  # decode rows: the build's USMITH_DECODE_B
# USMITH_MIXED_SBUF=1 (issue #37): both all-reduces on one SBUF tile over all R = C + B rows ([128, T * H],
# row r at partition r % 128, column block r // 128), read straight from the attention / MLP outputs (no
# private copy, no shared-HBM destination); the MLP all-reduce adds the residual in SBUF and stores h once.
MIXED_SBUF = os.environ.get("USMITH_MIXED_SBUF", "mlp")  # mlp (default, T040): MLP all-reduce + residual in SBUF; 0 off; 1 both; attn only (T039, slower)
SBUF_ATTN, SBUF_MLP = MIXED_SBUF in ("1", "attn"), MIXED_SBUF in ("1", "mlp")


def _copy_rows(src, r0, n, name, shape=None):
    """Private HBM copy of rows [r0, r0 + n) of a 1-D or 2-D HBM tensor (optionally reshaped)."""
    w = 1
    for d in src.shape[1:]:
        w *= d
    flat = src.reshape((src.shape[0], w))
    dst = nl.ndarray((n, w), dtype=src.dtype, buffer=nl.hbm, name=name)
    nisa.dma_copy(dst=dst, src=flat[r0 : r0 + n, 0:w])
    return dst.reshape(shape) if shape else dst


def _rows_to_sbuf(srcs, R, H, name):
    """Load row blocks (src [n, H] HBM tensors, in order, covering R rows) into one [128, T * H] SBUF tile.
    Rows past R are zero."""
    T = (R + 127) // 128
    sb = nl.ndarray((128, T * H), dtype=srcs[0].dtype, buffer=nl.sbuf, name=f"{name}_in")
    if R % 128:
        nisa.memset(dst=sb[0:128, (T - 1) * H : T * H], value=0.0)
    r = 0
    for src in srcs:
        n_src, s0 = src.shape[0], 0
        while s0 < n_src:  # split at 128-row boundaries
            t, p = r // 128, r % 128
            n = min(128 - p, n_src - s0)
            nisa.dma_copy(dst=sb[p : p + n, t * H : (t + 1) * H], src=src[s0 : s0 + n, 0:H])
            r, s0 = r + n, s0 + n
    return sb


def _ar_sbuf(srcs, R, H, group, name):
    """Sum the R rows of `srcs` across ranks in SBUF; returns the [128, T * H] SBUF sum."""
    sb = _rows_to_sbuf(srcs, R, H, name)
    out = nl.ndarray(sb.shape, dtype=sb.dtype, buffer=nl.sbuf, name=f"{name}_out")
    ncc.all_reduce(srcs=[sb], dsts=[out], replica_group=group, op=nl.add)
    return out


def _sbuf_to_rows(sb, R, H, dtype, name, add=None):
    """Store an [128, T * H] SBUF row tile as [R, H] private HBM, plus `add` ([R, H] HBM) if given."""
    dst = nl.ndarray((R, H), dtype=dtype, buffer=nl.hbm, name=name)
    for t in range((R + 127) // 128):
        n = min(128, R - t * 128)
        for c in range(0, H, 512):
            v = sb[0:n, t * H + c : t * H + c + 512]
            if add is not None:
                v = nl.add(nl.load(add[t * 128 : t * 128 + n, c : c + 512]), v)
                nl.store(dst[t * 128 : t * 128 + n, c : c + 512], value=v)
            else:
                nisa.dma_copy(dst=dst[t * 128 : t * 128 + n, c : c + 512], src=v)
    return dst


def _decode_attention(i, hd, pos_d, cos_d, sin_d, block_tables, mask, kv_rows_d, ln1, wqkv, q_norm, k_norm,
                      wo, kc, vc):
    """attention_block_tkg for the B decode rows, as in step.decoder_layer_tp4. Returns [B, H] partial o_proj."""
    GA, H, D, EPS = S.GA, S.H, S.D, S.EPS
    none = GA.QuantizationType.NONE
    S.reset_trace_state()
    S.set_dma_name_scope(f"L{i}_")
    sbm, _mlp_sbm = S._layer_sbms()
    sbm.set_name_prefix(f"dattn{i}_")
    with S._private_shared_hbm():
        a_rank, _k, _v = GA.attention_block_tkg(
            hd.reshape((B, 1, H)), None, True, EPS, ln1[i],
            wqkv[i], None, none, None, None,
            True, EPS, q_norm[i], k_norm[i],
            cos_d.reshape((D // 2, B, 1)), sin_d.reshape((D // 2, B, 1)), True,
            False, EPS, None, None,
            False, block_tables, kc, vc, mask, None,
            True, kv_rows_d,
            wo[i], None, none, None, None, False,
            False,
            pos_ids=pos_d, sbm=sbm,
        )
    S.set_dma_name_scope(None)
    return a_rank.reshape((B, H))


def _layer(i, h, cp, sp, kv_rows, prior, pos_d, cos_d, sin_d, block_tables, mask, kv_rows_d, ln1, wqkv, q_norm,
           k_norm, wo, ln2, w_gate, w_up, w_down, kc, vc, group):
    C, H, R = P.C, P.H, P.C + B
    hc = _copy_rows(h, 0, C, f"hc{i}", (1, C, H))
    hd = _copy_rows(h, C, B, f"hd{i}")
    oc = P.chunk_attention(i, hc, cp, sp, kv_rows, None, ln1, wqkv, q_norm, k_norm, wo, kc, vc, prior)
    od = _decode_attention(i, hd, pos_d, cos_d, sin_d, block_tables, mask, kv_rows_d, ln1, wqkv, q_norm, k_norm,
                           wo, kc, vc)
    if SBUF_ATTN:
        a_sb = _ar_sbuf([oc.reshape((C, H)), od], R, H, group, f"a_sb{i}")
        a_total = _sbuf_to_rows(a_sb, R, H, h.dtype, f"a_total{i}").reshape((1, R, H))
    else:
        o = nl.ndarray((R, H), dtype=h.dtype, buffer=nl.hbm, name=f"o_all{i}")
        nisa.dma_copy(dst=o[0:C, 0:H], src=oc.reshape((C, H)))
        nisa.dma_copy(dst=o[C:R, 0:H], src=od)
        a_total = P.all_reduce(o.reshape((1, R, H)), group, f"a_total{i}")
    sbm = P.SbufManager(0, 200 * 1024)
    sbm.set_name_prefix(f"mlp{i}_")
    with P._private_shared_hbm():
        mo, h1 = P.M.mlp(
            a_total, w_gate[i], w_up[i], w_down[i], ln2[i],
            fused_add_tensor=h.reshape((1, R, H)), store_fused_add_result=True,
            normalization_type=P.M.NormType.RMS_NORM, eps=P.EPS, sbm=sbm,
        )
    if SBUF_MLP:
        m_sb = _ar_sbuf([mo.reshape((R, H))], R, H, group, f"mo_sb{i}")
        return _sbuf_to_rows(m_sb, R, H, h.dtype, f"h{i}", add=h1.reshape((R, H)))
    mo_total = P.all_reduce(P.priv(mo, f"mo_priv{i}"), group, f"mo_total{i}")
    hn = nl.ndarray((R, H), dtype=h.dtype, buffer=nl.hbm, name=f"h{i}")
    r = 0
    while r < R:
        n = min(128, R - r)
        for ht in nl.affine_range(H // 512):
            c = ht * 512
            nl.store(hn[r : r + n, c : c + 512],
                     value=nl.add(nl.load(h1.reshape((R, H))[r : r + n, c : c + 512]),
                                  nl.load(mo_total.reshape((R, H))[r : r + n, c : c + 512])))
        r += n
    return hn


def forward(tokens, positions, positions_f32, kv_rows, block_tables, mask, prior_rows, prior_len, last_row,
            embed, cos_table, sin_table, norm, lm_head_shard, vocab_base,
            ln1, wqkv, q_norm, k_norm, wo, ln2, w_gate, w_up, w_down, k_caches, v_caches):
    """One mixed step through all layers; returns [B + 1] tokens. Caches are updated in place."""
    C, H, HKV, R = P.C, P.H, P.HKV, P.C + B
    group = ncc.ReplicaGroup([list(range(P.TP))])  # ty: ignore[too-many-positional-arguments]
    xc, cp, sp = P.embed_and_rope(_copy_rows(tokens, 0, C, "tok_c", (C,)), _copy_rows(positions, 0, C, "pos_c", (C,)),
                                  embed, cos_table, sin_table)
    with S._private_shared_hbm():
        xd, cos_d, sin_d = S.prep_body(_copy_rows(tokens, C, B, "tok_d", (B,)),
                                       _copy_rows(positions, C, B, "pos_d", (B,)), embed, cos_table, sin_table)
    pos_d = _copy_rows(positions_f32, C, B, "posf_d", (B, 1))
    kv_rows_d = _copy_rows(kv_rows, C * HKV, B * HKV, "kv_rows_d")
    h = nl.ndarray((R, H), dtype=embed.dtype, buffer=nl.hbm, name="h_in")
    nisa.dma_copy(dst=h[0:C, 0:H], src=xc.reshape((C, H)))
    nisa.dma_copy(dst=h[C:R, 0:H], src=xd.reshape((B, H)))
    prior = (prior_rows, prior_len)
    with P._prefill_trace_patches():
        for i in range(P.NL):
            P._LAYER[0] = f"L{i}_"
            try:
                h = _layer(i, h, cp, sp, kv_rows, prior, pos_d, cos_d, sin_d, block_tables, mask, kv_rows_d,
                           ln1, wqkv, q_norm, k_norm, wo, ln2, w_gate, w_up, w_down, k_caches[i], v_caches[i], group)
            finally:
                P._LAYER[0] = ""
    # head rows: the chunk's last real row, then the decode rows
    xh = nl.ndarray((B + 1, H), dtype=h.dtype, buffer=nl.hbm, name="head_rows")
    lr = nl.ndarray((1, 1), dtype=last_row.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=lr, src=last_row)
    row = nl.ndarray((1, H), dtype=h.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=row, src=h.ap(pattern=[[H, 1], [1, H]], offset=0, vector_offset=lr, indirect_dim=0))
    nisa.dma_copy(dst=xh[0:1, 0:H], src=row)
    nisa.dma_copy(dst=xh[1 : B + 1, 0:H], src=h[C:R, 0:H])
    return S.head_tp_body(xh, norm, lm_head_shard, vocab_base, group, n=B + 1)


ARGS = ("tokens", "positions", "positions_f32", "kv_rows", "block_tables", "mask", "prior_rows", "prior_len",
        "last_row", "embed", "cos_table", "sin_table", "norm", "lm_head_shard", "vocab_base",
        "ln1", "wqkv", "q_norm", "k_norm", "wo", "ln2", "w_gate", "w_up", "w_down")


def mixed_source(c: int, n_layers: int, tp: int, vocab: int, num_pages: int, max_pos: int, prior: int) -> str:
    """Source of the mixed kernel (each layer's KV cache is its own argument, as in prefill_source)."""
    caches = [f"{k}_{i}" for k in ("k_cache", "v_cache") for i in range(n_layers)]
    ks, vs = caches[:n_layers], caches[n_layers:]
    return "\n".join([
        "# AUTO-GENERATED by engines.qwen3_8b.kernels.mixed_tp.mixed_source; do not edit.",
        "import nki",
        "from engines.qwen3_8b.kernels import prefill_tp4 as P",
        "from engines.qwen3_8b.kernels import mixed_tp as X",
        "",
        f"P.configure({c}, {n_layers}, {tp}, {vocab}, {num_pages}, {max_pos}, {prior})",
        "",
        "",
        "@nki.jit",
        f"def mixed({', '.join((*ARGS, *caches))}):",
        f"    out = X.forward({', '.join(ARGS)}, [{', '.join(ks)}], [{', '.join(vs)}])",
        f"    return (out, {', '.join(caches)})",
        "",
    ])


def example_args(c: int, n_layers: int, tp: int, vocab: int, num_pages: int, max_pos: int, prior: int):
    """Zero arrays in the mixed kernel's argument order (per-rank shapes), for compiling."""
    import ml_dtypes
    import numpy as np
    P.configure(c, n_layers, tp, vocab, num_pages, max_pos, prior)
    H, D, HQ, HKV, F, TH, NL, R = P.H, P.D, P.HQ, P.HKV, P.F, P.TH, P.NL, P.C + B
    bf, z = ml_dtypes.bfloat16, np.zeros
    cache = z((num_pages, HKV, P.PAGE, D), bf)
    return (
        z(R, np.int32), z(R, np.int32), z(R, np.float32), z((R * HKV, 1), np.uint32),
        z((B, HKV, max_pos // P.PAGE), np.int32), z((1, B, HQ, 1), np.uint8),
        z((HKV * prior, 1), np.uint32), z((1,), np.float32), z((1, 1), np.uint32),
        z((vocab, H), bf), z((max_pos, D // 2), bf), z((max_pos, D // 2), bf), z((1, H), bf),
        z((H, vocab // tp), bf), z((B + 1, 1), np.float32),
        z((NL, 1, H), bf), z((NL, H, TH * D), bf), z((NL, 1, D), bf), z((NL, 1, D), bf),
        z((NL, HQ * D, H), bf), z((NL, 1, H), bf), z((NL, H, F), bf), z((NL, H, F), bf), z((NL, F, H), bf),
        *[cache.copy() for _ in range(2 * NL)],
    )
