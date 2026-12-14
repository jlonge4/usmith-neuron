"""The Qwen3-8B device step kernels (see engines/qwen3_8b/device.py). Neuron host only: imports nki."""

import importlib
import os
from contextlib import contextmanager

import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl
from nkilib.core.max.cascaded_max import cascaded_max
from nkilib.core.mlp import mlp as M
from nkilib.core.qkv import qkv as Q
from nkilib.core.utils.allocator import SbufManager
from nkilib.experimental.misc.gather import gather
from nkilib.experimental.transformer import attention_block_tkg as A

# The giga-kernel fork that provides attention_block_tkg. USMITH_GIGA picks another self-contained fork package
# (e.g. c1024_giga_kernel from upstream nki-library) for isolated A/B builds; the default is the image's c128.
GIGA = os.environ.get("USMITH_GIGA", "c128_giga_kernel")
_pkg = f"nkilib.models.gpt_oss.{GIGA}"
_ga_mod = importlib.import_module(f"{_pkg}.experimental.transformer.attention_block_tkg")
GA = _ga_mod
_dm = importlib.import_module(f"{_pkg}.core.utils.dma_names")
set_dma_name_scope = _dm.set_dma_name_scope
try:
    reset_trace_state = importlib.import_module(f"{_pkg}.experimental.trace_caches").reset_trace_state
except ImportError:  # forks without trace_caches: clear their trace-scoped module caches and FIFOs by name
    _att_mod = importlib.import_module(f"{_pkg}.core.attention.attention_tkg")

    def reset_trace_state():
        for mod in (_att_mod, _ga_mod):
            for name, val in vars(mod).items():
                if name.startswith("_") and name.upper() == name and isinstance(val, (dict, list)) and any(t in name for t in ("CACHE", "FIFO", "SCRATCH", "UPFRONT", "CAPTURE")):
                    val.clear()
        set_dma_name_scope(None)


@contextmanager
def _private_shared_hbm():
    """Allocate nkilib's internal ``nl.shared_hbm`` tensors in private ``nl.hbm`` while tracing a call.

    At LNC1 a ``shared_hbm`` tensor is one buffer for both cores of an HBM pair, so two TP ranks on one pair
    overwrite each other's attention and MLP intermediates (methodology/DEVICE.md). Inputs passed to the
    call must be private HBM too (nkilib checks the input buffer against ``nl.shared_hbm``).
    """
    shared = nl.shared_hbm
    nl.shared_hbm = nl.hbm
    try:
        yield
    finally:
        nl.shared_hbm = shared


from engines.qwen3_8b.device import (
    EPS,
    HKV,
    NUM_PAGES,
    PAGE,
    SBUF_KIB,
    TP4,
    B,
    D,
    H,
    V,
)


@nki.jit
def prep(tokens, positions, embed, cos_table, sin_table):
    """Embedding rows [B, H] and RoPE cos/sin for each row's position, transposed to [D/2, B]: the layers
    view them as [D/2, B, 1] (attention_block_tkg's layout), which a plain reshape of [B, D/2] is not for B > 1."""
    return prep_body(tokens, positions, embed, cos_table, sin_table)


def prep_body(tokens, positions, embed, cos_table, sin_table):
    out = [gather(embed, 0, tokens)]
    for table in (cos_table, sin_table):
        rows = gather(table, 0, positions)  # [B, D/2]
        t = nl.ndarray((D // 2, B), dtype=table.dtype, buffer=nl.shared_hbm)
        for b in range(B):
            nisa.dma_copy(dst=t.ap(pattern=[[B, D // 2], [1, 1]], offset=b),
                          src=rows.ap(pattern=[[1, D // 2], [1, 1]], offset=b * (D // 2)))
        out.append(t)
    return tuple(out)


@nki.jit
def attn(x, pos_ids, cos, sin, block_tables, mask, ln1, wqkv, q_norm, k_norm, wo, k_cache, v_cache):
    none = A.QuantizationType.NONE
    a, k_new, v_new = A.attention_block_tkg(
        x.reshape((B, 1, H)), None, True, EPS, ln1,
        wqkv, None, none, None, None,
        True, EPS, q_norm, k_norm,
        cos.reshape((D // 2, B, 1)), sin.reshape((D // 2, B, 1)), True,
        False, EPS, None, None,
        False, block_tables, k_cache, v_cache, mask, None,
        False, None,
        wo, None, none, None, None, False,
        False,
        pos_ids=pos_ids,
    )
    return a, k_new, v_new


def kv_write(new, rows, cache, transposed):
    """cache[rows[g], :] = new head g (B=1). K arrives [D, B, HKV, 1], V [B, HKV, 1, D]."""
    t = nl.ndarray((HKV, D), dtype=cache.dtype, buffer=nl.sbuf)
    pattern = [[1, HKV], [HKV, D]] if transposed else [[D, HKV], [1, D]]
    nisa.dma_copy(dst=t, src=new.ap(pattern=pattern, offset=0))
    flat = cache.reshape((NUM_PAGES * HKV * PAGE, D))
    nisa.dma_copy(dst=flat.ap(pattern=[[D, HKV], [1, D]], offset=0, vector_offset=rows, indirect_dim=0), src=t)


@nki.jit
def mlp(a, x, ln2, w_gate, w_up, w_down, k_new, v_new, kv_rows, k_cache, v_cache):
    mo, h2 = M.mlp(
        a, w_gate, w_up, w_down, ln2,
        fused_add_tensor=x.reshape((B, 1, H)), store_fused_add_result=True,
        normalization_type=M.NormType.RMS_NORM, eps=EPS,
    )
    h = nl.ndarray((B, H), dtype=x.dtype, buffer=nl.shared_hbm)
    nl.store(h, value=nl.add(nl.load(mo.reshape((B, H))), nl.load(h2.reshape((B, H)))))
    rows = nl.ndarray((HKV, 1), dtype=kv_rows.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=rows, src=kv_rows.ap(pattern=[[1, HKV], [1, 1]], offset=0))
    kv_write(k_new, rows, k_cache, transposed=True)
    kv_write(v_new, rows, v_cache, transposed=False)
    return h, k_cache, v_cache


@nki.jit
def head(x, norm, lm_head):
    # Every TP rank runs the head; at LNC1 the two ranks of an HBM pair would share nkilib's shared_hbm
    # logits and max buffers and read each other's partial writes, so keep them in private HBM.
    xp = nl.ndarray((B, H), dtype=x.dtype, buffer=nl.hbm, name="head_x")
    nl.store(xp, value=nl.load(x.reshape((B, H))))
    with _private_shared_hbm():
        logits = Q.qkv(xp.reshape((B, 1, H)), lm_head, fused_norm_type=Q.NormType.RMS_NORM,
                       gamma_norm_weights=norm, norm_eps=EPS)
        _vals, idx = cascaded_max(logits.reshape((B, V)))
    out = nl.ndarray(idx.shape, dtype=idx.dtype, buffer=nl.shared_hbm)
    nl.store(out, value=nl.load(idx))
    return out


HEAD_BIG = float(1 << 24)  # above any vocab index; float32 holds every index below it exactly


@nki.jit
def head_tp(x, norm, lm_head_shard, vocab_base):
    """Vocab-sharded head. Each rank scores only its V/TP columns of lm_head (155 MB at TP8 instead of
    the full 1.24 GB), then the ranks all-gather (max, global index) and every rank picks the global
    argmax. Ties: within a shard cascaded_max's rule (not always the lowest index), across ranks the lowest
    index; on exactly equal bf16 logits this can pick a different (equally valid) token than the old head.
    vocab_base is [B, 1] float32 filled with rank * V/TP."""
    return head_tp_body(x, norm, lm_head_shard, vocab_base, ncc.ReplicaGroup([list(range(TP4))]))


def head_tp_body(x, norm, lm_head_shard, vocab_base, group, n=None):
    """n rows (default B); vocab_base is [n, 1]."""
    vr, tp, B = lm_head_shard.shape[1], TP4, (globals()["B"] if n is None else n)
    xp = nl.ndarray((B, H), dtype=x.dtype, buffer=nl.hbm, name="head_x")
    nl.store(xp, value=nl.load(x.reshape((B, H))))
    with _private_shared_hbm():
        logits = Q.qkv(xp.reshape((B, 1, H)), lm_head_shard, fused_norm_type=Q.NormType.RMS_NORM,
                       gamma_norm_weights=norm, norm_eps=EPS)
        vals, idx = cascaded_max(logits.reshape((B, vr)))
    v = nl.copy(nl.load(vals.reshape((B, 1))), dtype=nl.float32)
    gi = nl.add(nl.copy(nl.load(idx.reshape((B, 1))), dtype=nl.float32), nl.load(vocab_base))
    pk = nl.ndarray((B, 2), dtype=nl.float32, buffer=nl.hbm, name="head_pk")
    nisa.dma_copy(dst=pk.ap(pattern=[[2, B], [1, 1]], offset=0), src=v)
    nisa.dma_copy(dst=pk.ap(pattern=[[2, B], [1, 1]], offset=1), src=gi)
    g = nl.ndarray((tp * B, 2), dtype=nl.float32, buffer=nl.shared_hbm, name="head_g")
    ncc.all_gather(srcs=[pk], dsts=[g], replica_group=group, collective_dim=0)
    gv = nl.ndarray((B, tp), dtype=nl.float32, buffer=nl.sbuf, name="head_gv")
    gx = nl.ndarray((B, tp), dtype=nl.float32, buffer=nl.sbuf, name="head_gx")
    nisa.dma_copy(dst=gv, src=g.ap(pattern=[[2, B], [2 * B, tp]], offset=0))  # gv[b, r] = rank r's max
    nisa.dma_copy(dst=gx, src=g.ap(pattern=[[2, B], [2 * B, tp]], offset=1))  # gx[b, r] = its index
    mx = nl.max(gv, axis=1, keepdims=True)
    eq = nl.ndarray((B, tp), dtype=nl.float32, buffer=nl.sbuf, name="head_eq")
    nisa.tensor_scalar(dst=eq, data=gv, op0=nl.equal, operand0=mx)  # 1 where rank r holds the max
    d = nl.ndarray((B, tp), dtype=nl.float32, buffer=nl.sbuf, name="head_d")
    nisa.tensor_scalar(dst=d, data=gx, op0=nl.subtract, operand0=HEAD_BIG)
    c = nl.ndarray((B, tp), dtype=nl.float32, buffer=nl.sbuf, name="head_c")
    nisa.tensor_tensor(dst=c, data1=d, data2=eq, op=nl.multiply)
    nisa.tensor_scalar(dst=c, data=c, op0=nl.add, operand0=HEAD_BIG)  # index where max, BIG elsewhere
    best = nl.min(c, axis=1, keepdims=True)
    out = nl.ndarray((B, 1), dtype=nl.uint32, buffer=nl.shared_hbm)
    nl.store(out, value=nl.copy(best, dtype=nl.uint32))
    return out


def decoder_layer(i, h, pos_ids, cos, sin, block_tables, mask, kv_rows,
                  ln1, wqkv, q_norm, k_norm, wo, ln2, w_gate, w_up, w_down, k_cache, v_cache):
    """Layer i of the all-layers kernel (inlined; see device.layers_source). Weights are slices of the
    stacked [L, ...] tensors; k_cache/v_cache are this layer's own tensors (indirect DMA into a slice
    of a stacked cache goes out of bounds on device). The new K/V token is written in-kernel.

    A DMA name scope and SBUF name prefixes keep the inlined sub-kernels' op names unique (the pattern
    of nkilib's gpt_oss giga kernel, whose attention_block_tkg fork names its DMAs). Attention and MLP
    each get an explicit-address SBUF manager over the same SBUF_KIB, used one after the other; the
    rest of SBUF is left to the compiler.
    """
    none = GA.QuantizationType.NONE
    # The fork memoizes block-table index tiles across layers (_ABT_CACHE and friends). Those tiles
    # live in SBUF, which the next layer's explicit-address managers overwrite, so a memo hit in
    # layer >= 1 reads garbage indices (out-of-bounds indirect DMA on device). Rebuild them per layer.
    reset_trace_state()
    set_dma_name_scope(f"L{i}_")
    sbm = SbufManager(0, SBUF_KIB * 1024)
    sbm.set_name_prefix(f"attn{i}_")
    a, _k, _v = GA.attention_block_tkg(  # _k, _v: the updated caches (aliases of the inputs)
        h.reshape((B, 1, H)), None, True, EPS, ln1[i],
        wqkv[i], None, none, None, None,
        True, EPS, q_norm[i], k_norm[i],
        cos.reshape((D // 2, B, 1)), sin.reshape((D // 2, B, 1)), True,
        False, EPS, None, None,
        False, block_tables, k_cache, v_cache, mask, None,
        True, kv_rows,  # per-(batch, head) row of the new token in the cache viewed as [nb*kv*blk, d]
        wo[i], None, none, None, None, False,
        False,
        pos_ids=pos_ids, sbm=sbm,
    )
    mlp_sbm = SbufManager(0, SBUF_KIB * 1024)
    mlp_sbm.set_name_prefix(f"mlp{i}_")
    mo, h2 = M.mlp(
        a.reshape((B, 1, H)), w_gate[i], w_up[i], w_down[i], ln2[i],
        fused_add_tensor=h.reshape((B, 1, H)), store_fused_add_result=True,
        normalization_type=M.NormType.RMS_NORM, eps=EPS, sbm=mlp_sbm,
    )
    hn = nl.ndarray((B, H), dtype=h.dtype, buffer=nl.hbm, name=f"h_L{i}")
    nl.store(hn, value=nl.add(nl.load(mo.reshape((B, H))), nl.load(h2.reshape((B, H)))))
    set_dma_name_scope(None)
    return hn


# SBUF layout of the TP layer (USMITH_SBUF_MODE, read at import so compile subprocesses inherit it):
#   shared: attention and MLP managers both span [0, SBUF_KIB), so MLP weight loads wait for attention's SBUF
#   split:  attention [0, USMITH_SBUF_ATTN_KIB), MLP the rest; the two never alias, so loads can overlap
#   auto:   both managers let the compiler place every buffer
#   attn_auto / attn_high / attn_above: MLP keeps [0, SBUF_KIB); attention compiler-placed, at the top, or above it
SBUF_MODE = os.environ.get("USMITH_SBUF_MODE", "shared")
SBUF_ATTN_KIB = int(os.environ.get("USMITH_SBUF_ATTN_KIB", "72"))


def _layer_sbms():
    top = SBUF_KIB * 1024
    if SBUF_MODE == "split":
        return SbufManager(0, SBUF_ATTN_KIB * 1024), SbufManager(SBUF_ATTN_KIB * 1024, top)
    if SBUF_MODE == "auto":
        return SbufManager(0, top, use_auto_alloc=True), SbufManager(0, top, use_auto_alloc=True)
    if SBUF_MODE == "attn_auto":  # nkilib mlp needs a manual SBM with all 200 KiB; attention lets the compiler place
        return SbufManager(0, top, use_auto_alloc=True), SbufManager(0, top)
    if SBUF_MODE == "attn_high":  # attention in the top USMITH_SBUF_ATTN_KIB, MLP's stack grows from 0
        return SbufManager(top - SBUF_ATTN_KIB * 1024, top), SbufManager(0, top)
    if SBUF_MODE == "attn_above":  # attention above MLP's 200 KiB (needs SBUF past SBUF_KIB)
        return SbufManager(top, top + SBUF_ATTN_KIB * 1024), SbufManager(0, top)
    return SbufManager(0, top), SbufManager(0, top)


AR_SBUF = os.environ.get("USMITH_AR_SBUF", "1") == "1"  # all-reduce on SBUF tiles; USMITH_AR_SBUF=0 uses HBM buffers


def _tp_all_reduce(x_local, replica_group, name):
    """Reduce x_local (private HBM) across TP ranks; return sum in private HBM.

    At LNC=1 (NKI_LNC1_SHARED_HBM=1 required at compile time):
    src must be private HBM, dst is shared_hbm.  We then copy back to
    private HBM so downstream code can operate on it uniformly.
    """
    if AR_SBUF:
        return _tp_all_reduce_sbuf(x_local, replica_group, name)
    shared = nl.ndarray((B, H), dtype=x_local.dtype, buffer=nl.shared_hbm)
    ncc.all_reduce(srcs=[x_local], dsts=[shared], replica_group=replica_group, op=nl.add)
    out = nl.ndarray((B, H), dtype=x_local.dtype, buffer=nl.hbm, name=name)
    nisa.dma_copy(dst=out, src=shared)
    return out


SKIP_HP = os.environ.get("USMITH_SKIP_HP", "1") == "1"  # no private copy of h when h is already private (0: always copy)
RESID_SBUF = AR_SBUF and os.environ.get("USMITH_RESID_SBUF", "1") == "1"  # MLP residual add reads the SBUF sum (0: via HBM)


def _tp_all_reduce_sbuf(x_local, replica_group, name, keep_sbuf=False):
    """Same sum with the collective on SBUF: load [B, H] once, reduce in SBUF, store once to private HBM
    (or, with keep_sbuf, return the SBUF tile for the caller to consume)."""
    src = nl.ndarray((B, H), dtype=x_local.dtype, buffer=nl.sbuf, name=f"{name}_sb_in")
    nisa.dma_copy(dst=src, src=x_local)
    dst = nl.ndarray((B, H), dtype=x_local.dtype, buffer=nl.sbuf, name=f"{name}_sb_out")
    ncc.all_reduce(srcs=[src], dsts=[dst], replica_group=replica_group, op=nl.add)
    if keep_sbuf:
        return dst
    out = nl.ndarray((B, H), dtype=x_local.dtype, buffer=nl.hbm, name=name)
    nisa.dma_copy(dst=out, src=dst)
    return out


ATTN_OUT_SBUF = AR_SBUF and os.environ.get("USMITH_ATTN_OUT_SBUF", "1") == "1"  # attention output stays in SBUF for the all-reduce
MLP_OUT_SBUF = RESID_SBUF and os.environ.get("USMITH_MLP_OUT_SBUF", "1") == "1"  # MLP output stays in SBUF for the all-reduce


def _mlp_sbuf_all_reduce_residual(mo_sb, h1, replica_group, i):
    """mo_sb: this rank's MLP partial sum in SBUF [B, H] (nkilib mlp_tkg store_output_in_sbuf with
    down-projection column tiling). Sum it across ranks in SBUF, add the residual h1 (HBM) and store h_L{i}:
    no HBM store and reload of the partial sum before the collective."""
    assert tuple(mo_sb.shape) == (B, H), mo_sb.shape
    s = nl.ndarray((B, H), dtype=mo_sb.dtype, buffer=nl.sbuf, name=f"mo_L{i}_sb_out")
    ncc.all_reduce(srcs=[mo_sb], dsts=[s], replica_group=replica_group, op=nl.add)
    hn = nl.ndarray((B, H), dtype=mo_sb.dtype, buffer=nl.hbm, name=f"h_L{i}")
    nl.store(hn, value=nl.add(nl.load(h1.reshape((B, H))), s))
    return hn


def decoder_layer_tp4(i, h, pos_ids, cos, sin, block_tables, mask, kv_rows,
                      ln1, wqkv, q_norm, k_norm, wo, ln2, w_gate, w_up, w_down,
                      k_cache, v_cache, replica_group, h_private=False):
    """TP4 decoder layer for the all-layers mega kernel. h_private: h is already private HBM (the caller says so;
    layers >= 1 always are), so with USMITH_SKIP_HP=1 the private copy is skipped.

    Weight layout per rank (see device.py shard_weights):
      wqkv  [H, (HQ_PER_RANK + 2*HKV_PER_RANK)*D] = [4096, 1536]
      wo    [HQ_PER_RANK*D, H]                     = [1024, 4096]
      w_gate / w_up  [H, F//4]                     = [4096, 3072]
      w_down  [F//4, H]                             = [3072, 4096]
      k_cache / v_cache  [NUM_PAGES, 2, PAGE, D]

    Collectives: all_reduce after o_proj and after down_proj.
    Compile with NKI_LNC1_SHARED_HBM=1 for real cross-rank communication.
    """
    # Use GA.attention_block_tkg (giga kernel fork) with no DMA name scope.
    # reset_trace_state clears memoised block-table tiles that would otherwise
    # be re-used across layers in SBUF and return garbage.
    # We deliberately leave the scope as None (no set_dma_name_scope call) so
    # GA's dma_name() returns None for every DMA op.  With no user-supplied
    # names there are no duplicate-name errors.  For TP4 multi-rank simulate,
    # the four threads share the dma_names module globals; calling
    # set_dma_name_scope from multiple threads concurrently would produce false
    # duplicate errors, so we avoid it here.
    none = GA.QuantizationType.NONE
    reset_trace_state()
    set_dma_name_scope(f"L{i}_")
    if SKIP_HP and (h_private or i > 0):
        hp = h.reshape((B, H))
    else:
        hp = nl.ndarray((B, H), dtype=h.dtype, buffer=nl.hbm, name=f"hp_L{i}")  # private copy (see above)
        nl.store(hp, value=nl.load(h.reshape((B, H))))
    sbm, mlp_sbm = _layer_sbms()
    sbm.set_name_prefix(f"attn{i}_")
    with _private_shared_hbm():
        a_rank, _k, _v = GA.attention_block_tkg(
            hp.reshape((B, 1, H)), None, True, EPS, ln1[i],
            wqkv[i], None, none, None, None,
            True, EPS, q_norm[i], k_norm[i],
            cos.reshape((D // 2, B, 1)), sin.reshape((D // 2, B, 1)), True,
            False, EPS, None, None,
            False, block_tables, k_cache, v_cache, mask, None,
            True, kv_rows,
            wo[i], None, none, None, None, False,
            ATTN_OUT_SBUF,
            pos_ids=pos_ids, sbm=sbm,
        )
    set_dma_name_scope(None)
    if ATTN_OUT_SBUF:  # a_rank is SBUF [B, H]: reduce it in place, store the sum once
        assert tuple(a_rank.shape) == (B, H), a_rank.shape
        a_sb = nl.ndarray((B, H), dtype=a_rank.dtype, buffer=nl.sbuf, name=f"a_L{i}_sb_out")
        ncc.all_reduce(srcs=[a_rank], dsts=[a_sb], replica_group=replica_group, op=nl.add)
        a_total = nl.ndarray((B, H), dtype=a_rank.dtype, buffer=nl.hbm, name=f"a_L{i}")
        nisa.dma_copy(dst=a_total, src=a_sb)
    elif AR_SBUF:  # the SBUF all-reduce loads the private-HBM attention output directly
        a_total = _tp_all_reduce(a_rank.reshape((B, H)), replica_group, f"a_L{i}")
    else:
        a_priv = nl.ndarray((B, H), dtype=h.dtype, buffer=nl.hbm, name=f"a_priv_L{i}")
        nl.store(a_priv, value=nl.load(a_rank.reshape((B, H))))
        a_total = _tp_all_reduce(a_priv, replica_group, f"a_L{i}")

    # MLP on h1 = h + a_total via the fused add (as in decoder_layer); mo is this rank's partial sum.
    mlp_sbm.set_name_prefix(f"mlp{i}_")  # nkilib mlp needs a manual SBM; prefix keeps names unique
    with _private_shared_hbm():
        mo, h1 = M.mlp(
            a_total.reshape((B, 1, H)), w_gate[i], w_up[i], w_down[i], ln2[i],
            fused_add_tensor=hp.reshape((B, 1, H)), store_fused_add_result=True,
            normalization_type=M.NormType.RMS_NORM, eps=EPS, sbm=mlp_sbm, store_output_in_sbuf=MLP_OUT_SBUF,
        )
    if MLP_OUT_SBUF:
        return _mlp_sbuf_all_reduce_residual(mo, h1, replica_group, i)
    if AR_SBUF:
        mo_total = (_tp_all_reduce_sbuf(mo.reshape((B, H)), replica_group, f"mo_L{i}", keep_sbuf=True) if RESID_SBUF
                    else _tp_all_reduce(mo.reshape((B, H)), replica_group, f"mo_L{i}"))
    else:
        mo_priv = nl.ndarray((B, H), dtype=h.dtype, buffer=nl.hbm, name=f"mo_priv_L{i}")
        nl.store(mo_priv, value=nl.load(mo.reshape((B, H))))
        mo_total = _tp_all_reduce(mo_priv, replica_group, f"mo_L{i}")

    # MLP residual: hn = h1 + mo_total.
    hn = nl.ndarray((B, H), dtype=h.dtype, buffer=nl.hbm, name=f"h_L{i}")
    nl.store(hn, value=nl.add(nl.load(h1.reshape((B, H))), mo_total if RESID_SBUF else nl.load(mo_total)))
    return hn


def store_out(h):
    out = nl.ndarray((B, H), dtype=h.dtype, buffer=nl.shared_hbm)
    nl.store(out, value=nl.load(h))
    return out
