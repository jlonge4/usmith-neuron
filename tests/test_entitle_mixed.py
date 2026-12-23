"""Mixed-step entitlement: one program with B decode rows and a C-token chunk reads every weight once.

The ideal floor of the mixed step is the prefill floor plus the decode rows' own KV, embedding rows and
compute; it is never the sum of a prefill floor and a decode floor (GitHub issue 36).
"""
import pytest

from usmith import roofline as rl
from usmith.campaign import load
from usmith.entitle import entitle
from usmith.graph.ir import Program
from usmith.hw import TRN2_LNC1
from usmith.kernels import (
    qwen36,  # noqa: F401  (registers moe_experts_tp)
    reference,  # noqa: F401  (registers linear / attention)
    registry,
)

CTX = {"kv_len": 2048, "prefix": 0}
D, F, HQ, HKV, HD, LAYERS = 512, 1024, 4, 1, 128, 2


def _dense(batch: int, chunk: int) -> Program:
    """A toy dense model with a decode path (``batch`` rows), a chunk path (``chunk`` tokens), or both."""
    p = Program(f"toy.B{batch}C{chunk}", "mixed" if batch and chunk else "decode" if batch else "prefill")
    for i in range(LAYERS):
        p.weight(f"l{i}.w_up", (D, F), "bf16")
        p.weight(f"l{i}.w_down", (F, D), "bf16")
        p.state(f"l{i}.k_cache", (4096, HKV, HD), "bf16")
        p.state(f"l{i}.v_cache", (4096, HKV, HD), "bf16")
    p.input("tables", (max(batch, 1), 64), "int32")
    p.input("lens", (max(batch, 1),), "int32")
    p.input("table", (64,), "int32")
    p.input("pos", (max(chunk, 1),), "int32")
    for tag, n in (("d", batch), ("c", chunk)):
        if not n:
            continue
        h = p.input(f"x_{tag}", (n, D), "bf16")
        q = p.input(f"q_{tag}", (n, HQ, HD), "bf16")
        for i in range(LAYERS):
            L = f"l{i}"
            if tag == "d":
                p.call("attn_decode", [q, f"{L}.k_cache", f"{L}.v_cache", "tables", "lens"],
                       name=f"{L}.{tag}attn", page_size=32)
            else:
                p.call("attn_prefill", [q, f"{L}.k_cache", f"{L}.v_cache", "table", "pos"],
                       name=f"{L}.{tag}attn", page_size=32)
            (u,) = p.call("linear", [h, f"{L}.w_up"], name=f"{L}.{tag}up")
            (h,) = p.call("linear", [u, f"{L}.w_down"], name=f"{L}.{tag}down")
    return p


def _weight_bytes(p: Program) -> float:
    return sum(t.nbytes() for t in p.tensors.values() if t.kind == "weight")


def test_dense_mixed_reads_weights_once():
    B, C = 8, 1024
    dec, pre, mix = (entitle(_dense(b, c), TRN2_LNC1, CTX) for b, c in ((B, 0), (0, C), (B, C)))
    wb = _weight_bytes(_dense(B, C))
    kv_dec = LAYERS * 2 * B * HKV * CTX["kv_len"] * HD * rl.DTYPE_BYTES["bf16"]
    # weight bytes once: the mixed Q is the prefill Q plus only the decode rows' KV reads
    assert dec.q_mandatory == pytest.approx(wb + kv_dec)
    assert mix.q_mandatory - kv_dec == pytest.approx(pre.q_mandatory)
    assert mix.w_total == pytest.approx(pre.w_total + dec.w_total)  # compute over all C + B rows
    assert pre.floor_ideal <= mix.floor_ideal <= pre.floor_ideal + dec.floor_ideal
    assert mix.floor_ideal < pre.floor_ideal + dec.floor_ideal - 0.5 * wb / TRN2_LNC1.hbm_bw.value


def _decode_only_bytes(ent) -> float:
    """Mandatory bytes of a decode program that no prefill shares: KV reads/writes and embedding rows."""
    return sum(t.total(1) for n in ent.nodes if n.kernel in ("attn_decode", "kv_write", "embed")
               for t in n.cost.transfers if t.mandatory)


@pytest.mark.parametrize("campaign,b,c", [
    ("campaigns/qwen3.6-35b-a3b", 8, 1024),
    ("campaigns/qwen3.6-35b-a3b", 8, 3072),
    ("campaigns/qwen4-35b-a3b", 8, 1024),
    ("campaigns/deepseek-v4.1-flash", 32, 1024),
])
def test_moe_mixed_floor_between_prefill_and_sum(campaign, b, c):
    camp = load(campaign)
    progs = camp.programs()
    dec = entitle(progs[("decode", b)], camp.hw, CTX)
    pre = entitle(progs[("prefill", c)], camp.hw, CTX)
    mix = entitle(progs[("mixed", (b, c))], camp.hw, CTX)
    assert pre.floor_ideal <= mix.floor_ideal
    # the decode rows' weight reads are shared: well below the prefill + decode sum, not by rounding
    assert mix.floor_ideal < pre.floor_ideal + dec.floor_ideal - 0.5 * dec.floor_ideal
    # a chunk of >= 1024 tokens already reads every expert: the decode rows add no weight bytes
    if "qwen3.6" in campaign:
        assert mix.q_mandatory == pytest.approx(pre.q_mandatory + _decode_only_bytes(dec), rel=1e-9)


# a toy kernel that reads a small weight plus KV it owns (like DeepSeek's sparse attention with fp32 sinks)
KV_BYTES = 64e6


def _wkv_cost(a, ins, outs):
    w = ins[1]
    wb = rl.DTYPE_BYTES[w[1]] * w[0][0]
    return rl.OpCost("wkv", 0.0, [rl.Transfer("sinks", wb, mandatory=True),
                                  rl.Transfer("kv", KV_BYTES, mandatory=True)], engine="ve")


if not registry.has("toy_wkv"):
    registry.register("toy_wkv", infer=lambda a, x, w: [x], ref=lambda a, ins, outs: [ins[0]], cost=_wkv_cost)


def test_mixed_pool_keeps_kv_of_a_node_with_a_small_weight():
    p = Program("toy.wkv", "mixed")
    p.weight("w", (4, D), "bf16")  # keeps the floor's dtype lookup on a bf16 weight
    p.weight("sinks", (16,), "fp32")
    for tag in ("d", "c"):
        x = p.input(f"x_{tag}", (8, D), "bf16")
        p.call("toy_wkv", [x, "sinks"], name=f"{tag}wkv")
    ent = entitle(p, TRN2_LNC1, CTX)
    assert ent.q_mandatory == pytest.approx(2 * KV_BYTES + 16 * 4)  # both nodes' KV, the sinks once


def _moe(batch: int, chunk: int, E: int = 64, k: int = 2, inter: int = 128) -> Program:
    p = Program(f"toy.moe.B{batch}C{chunk}", "mixed" if batch and chunk else "decode")
    p.weight("w_gu", (E, D, 2 * inter), "bf16")
    p.weight("w_d", (E, inter, D), "bf16")
    for tag, n in (("d", batch), ("c", chunk)):
        if n:
            x = p.input(f"x_{tag}", (n, D), "bf16")
            idx = p.input(f"idx_{tag}", (n, k), "int32")
            w = p.input(f"rw_{tag}", (n, k), "bf16")
            p.call("moe_experts_tp", [x, idx, w, "w_gu", "w_d"], name=f"{tag}experts", top_k=k,
                   expert_inter=inter, tp=1, num_experts=E)
    return p


def test_mixed_moe_pool_sums_when_no_path_reads_every_expert():
    per_expert = 2 * (D * 2 * 128 + 128 * D)
    mix = entitle(_moe(4, 8), TRN2_LNC1, CTX)  # 8 + 16 expert reads of 64
    assert mix.q_mandatory == pytest.approx(24 * per_expert)
    full = entitle(_moe(4, 40), TRN2_LNC1, CTX)  # 8 + 80 reads: capped at all 64 experts
    assert full.q_mandatory == pytest.approx(64 * per_expert)


def test_non_mixed_program_counts_a_shared_weight_per_use():
    p = Program("toy.shared", "decode")
    p.weight("w", (D, F), "bf16")
    h = p.input("x", (8, D), "bf16")
    p.call("linear", [h, "w"], name="a")
    p.call("linear", [h, "w"], name="b")
    ent = entitle(p, TRN2_LNC1, CTX)
    assert ent.q_mandatory == pytest.approx(2 * D * F * 2)  # unchanged from before pooling: two reads
