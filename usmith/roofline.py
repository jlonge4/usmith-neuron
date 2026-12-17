"""Roofline / hardware-entitlement arithmetic.

Implements the core model of the Hardware Entitlement curriculum
(https://groundedai.tech/blog/hardware-entitlement-roofline-curriculum/):

    T_best  = max(W/P, Q/BW)        (full overlap)
    T_worst = W/P + Q/BW            (no overlap)
    W/T    <= min(P, I * BW),  I = W/Q

W comes from shapes, Q from the code ("most errors are in Q"), so Q is kept as
an explicit table of transfers -- every crossing of the slow link, including
stores and reloads -- never as a sum of tensor sizes.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .hw import Hardware

# fp4: two values per byte (block scales are separate tensors, e.g. one e8m0 byte per 32 values).
DTYPE_BYTES = {"bf16": 2, "fp16": 2, "fp32": 4, "fp8": 1, "fp4": 0.5, "e8m0": 1, "int8": 1, "int32": 4,
               "int64": 8}


@dataclass(frozen=True)
class Transfer:
    """One row of the Q table: ``bytes_each * count`` crossing HBM<->SBUF.

    ``per_physical_core`` marks loads that every physical core of a logical
    core issues unconditionally (LNC=2): they are counted ``lnc`` times.
    """

    name: str
    bytes_each: float
    count: float = 1.0
    direction: str = "load"  # load | store
    per_physical_core: bool = False
    # mandatory = bytes no program structure can avoid (weights, KV cache,
    # embedding rows). Their sum is the ideal-fusion Q of a whole step.
    mandatory: bool = False

    def total(self, lnc: int = 1) -> float:
        mult = lnc if self.per_physical_core else 1
        return self.bytes_each * self.count * mult


@dataclass
class OpCost:
    """Work (W) and traffic (Q) for one op on one logical core."""

    name: str
    flops: float
    transfers: list = field(default_factory=list)
    dtype: str = "bf16"
    engine: str = "te"  # the engine the compute roof belongs to
    note: str = ""
    latency_key: str | None = None  # collectives: add hw.collective_alpha(key, world)
    world: int | None = None  # collectives: ranks in the group

    def q_bytes(self, lnc: int = 1) -> float:
        return sum(t.total(lnc) for t in self.transfers)

    def intensity(self, lnc: int = 1) -> float:
        q = self.q_bytes(lnc)
        return float("inf") if q == 0 else self.flops / q

    def t_compute(self, hw: Hardware) -> float:
        return 0.0 if self.flops == 0 else self.flops / hw.peak(self.dtype)

    def t_memory(self, hw: Hardware) -> float:
        if self.engine == "cc":  # collective: bytes cross the link, not HBM->SBUF
            if hw.link_bw is None:
                raise ValueError(f"{hw.name} has no link roof; add one to price collectives")
            roof = hw.collective_alpha(self.latency_key, self.world)
            alpha = roof.value if roof else 0.0
            return alpha + self.q_bytes(1) / hw.link_bw.value
        return self.q_bytes(hw.lnc) / hw.hbm_bw.value

    def t_best(self, hw: Hardware) -> float:
        return max(self.t_compute(hw), self.t_memory(hw))

    def t_worst(self, hw: Hardware) -> float:
        return self.t_compute(hw) + self.t_memory(hw)

    def bound(self, hw: Hardware) -> str:
        return "compute" if self.t_compute(hw) >= self.t_memory(hw) else "memory"

    def entitled_rate(self, hw: Hardware) -> float:
        """min(P, I*BW) in FLOP/s."""
        return min(hw.peak(self.dtype), self.intensity(hw.lnc) * hw.hbm_bw.value)

    def table(self, lnc: int = 1) -> str:
        rows = [f"{'transfer':32s} {'dir':5s} {'bytes':>14s} {'count':>8s} {'total MB':>10s}"]
        for t in self.transfers:
            rows.append(
                f"{t.name:32s} {t.direction:5s} {t.bytes_each:14.0f} {t.count:8.0f} {t.total(lnc)/1e6:10.3f}"
            )
        rows.append(f"{'Q':32s} {'':5s} {'':14s} {'':8s} {self.q_bytes(lnc)/1e6:10.3f}")
        return "\n".join(rows)



# ---------------------------------------------------------------- op models

def linear(B: int, D: int, F: int, dtype: str = "bf16", weight_dtype: str | None = None,
           weights_per_physical_core: bool = False, name: str = "linear") -> OpCost:
    """y = x W, x is BxD, W is DxF. W = 2BDF, Q = p(BD + DF + BF) (Day 2)."""
    p = DTYPE_BYTES[dtype]
    pw = DTYPE_BYTES[weight_dtype or dtype]
    return OpCost(
        name,
        2.0 * B * D * F,
        [
            Transfer("x", p * B * D),
            Transfer("W", pw * D * F, per_physical_core=weights_per_physical_core, mandatory=True),
            Transfer("y", p * B * F, direction="store"),
        ],
        dtype,
    )


def matmul(M: int, K: int, N: int, dtype: str = "bf16", r_a: float = 1, r_b: float = 1,
           name: str = "matmul") -> OpCost:
    """C = A.B; Q = p(r_A*MK + r_B*KN + MN) (Day 5). r_* = reloads of A/B."""
    p = DTYPE_BYTES[dtype]
    return OpCost(
        name,
        2.0 * M * K * N,
        [
            Transfer("A", p * M * K, r_a),
            Transfer("B", p * K * N, r_b),
            Transfer("C", p * M * N, direction="store"),
        ],
        dtype,
    )


def mlp(B: int, D: int, F: int, dtype: str = "bf16", gated: bool = False, k: int = 0,
        name: str = "mlp") -> OpCost:
    """Two-matmul MLP (up/act/down) or SwiGLU (gate+up/act/down).

    ``k`` = times a BxF intermediate crosses HBM (0 when fused; the curriculum's
    unfused up/GELU/down is k=4: write up, read for act, write act, read for down).
    For a gated MLP the gate and up outputs are two BxF intermediates; pass the
    total crossing count.
    """
    p = DTYPE_BYTES[dtype]
    n_up = 2 if gated else 1
    flops = 2.0 * B * D * F * n_up + 2.0 * B * F * D
    tr = [Transfer("x", p * B * D)]
    tr += [Transfer(f"W_{n}", p * D * F, mandatory=True) for n in (["gate", "up"] if gated else ["up"])]
    tr += [Transfer("W_down", p * F * D, mandatory=True), Transfer("y", p * B * D, direction="store")]
    if k:
        tr.append(Transfer("BxF intermediates", p * B * F, k))
    return OpCost(name, flops, tr, dtype)


def attention_decode(B: int, Hq: int, Hkv: int, d: int, L: int, dtype: str = "bf16",
                     kv_dtype: str | None = None, name: str = "attn_decode") -> OpCost:
    """One decode token per request against an L-token KV cache.

    W = 2 (QK^T) + 2 (PV) FLOPs per (head, key, dim) = 4*B*Hq*L*d.
    Q is dominated by reading K and V once: 2*B*Hkv*L*d*p_kv. I ~ Hq/Hkv/p_kv,
    i.e. ~1-4 for GQA in bf16 -- the curriculum's "KV-cache decode attention
    stays at I ~ 1": no tiling fixes it, only fewer KV bytes do.
    """
    p = DTYPE_BYTES[dtype]
    pk = DTYPE_BYTES[kv_dtype or dtype]
    return OpCost(
        name,
        4.0 * B * Hq * L * d,
        [
            Transfer("q", p * B * Hq * d),
            Transfer("K cache", pk * B * Hkv * L * d, mandatory=True),
            Transfer("V cache", pk * B * Hkv * L * d, mandatory=True),
            Transfer("o", p * B * Hq * d, direction="store"),
        ],
        dtype,
    )


def attention_prefill(C: int, prefix: int, Hq: int, Hkv: int, d: int, dtype: str = "bf16",
                      fused: bool = True, name: str = "attn_prefill") -> OpCost:
    """Causal attention for a C-token chunk after ``prefix`` cached tokens.

    Fused (flash-style): Q, K, V each cross once, scores stay on chip.
    Unfused: the CxL score matrix is written and read back (2 crossings) for
    softmax and again for PV -- the curriculum's Day 5 attention check.
    """
    p = DTYPE_BYTES[dtype]
    L = prefix + C
    # causal: each query i attends to prefix + i + 1 keys
    pairs = C * prefix + C * (C + 1) / 2
    flops = 4.0 * Hq * d * pairs
    tr = [
        Transfer("q", p * C * Hq * d),
        Transfer("K", p * L * Hkv * d, mandatory=True),
        Transfer("V", p * L * Hkv * d, mandatory=True),
        Transfer("o", p * C * Hq * d, direction="store"),
    ]
    if not fused:
        tr.append(Transfer("scores (write+read, x2 for softmax and PV)", p * Hq * pairs, 4))
    return OpCost(name, flops, tr, dtype)


def elementwise(n_elems: int, n_in: int = 1, n_out: int = 1, dtype: str = "bf16",
                flops_per_elem: float = 1.0, name: str = "elementwise", engine: str = "ve") -> OpCost:
    p = DTYPE_BYTES[dtype]
    tr = [Transfer(f"in{i}", p * n_elems) for i in range(n_in)]
    tr += [Transfer(f"out{i}", p * n_elems, direction="store") for i in range(n_out)]
    # Vector/Scalar-engine FLOPs are not on the TE roof; count W=0 against TE
    # and let the memory roof bind (curriculum: "entitle each step against its
    # own engine" -- add a VE roof to Hardware if a VE op binds).
    return OpCost(name, 0.0, tr, dtype, engine=engine, note=f"{flops_per_elem} op/elem on {engine}")


# ---------------------------------------------------------------- gap report

def gap_report(op: OpCost, hw: Hardware, t_measured: float) -> dict:
    """Day 7: entitle, measure, explain.

    Returns entitlement, gap and a first-cut diagnosis. The gap itself must be
    attributed on the profile timeline (curriculum section 5 checklist); this
    function only says where to look.
    """
    t_best = op.t_best(hw)
    t_worst = op.t_worst(hw)
    i = op.intensity(hw.lnc)
    ridge = hw.ridge(op.dtype)
    gap = t_measured - t_best
    frac = t_best / t_measured if t_measured > 0 else float("nan")
    if t_measured < t_best * 0.98:
        diagnosis = "measured beats entitlement: a roof (often clock/BW) or the Q table is wrong"
    elif t_measured > 2 * t_best:
        diagnosis = (
            "more than 2x under its roof: no-overlap alone cannot explain it -- look for TE idle, "
            "slower engine (VE/ACT) binding, fixed cost, extra DMA bytes, or busy-but-slow tiles"
        )
    elif op.bound(hw) == "memory":
        diagnosis = "memory-bound: fix Q (fusion, residency, fewer/lower-precision bytes) before execution"
    else:
        diagnosis = "compute-bound: fix execution (TE utilization, tile shapes, overlap)"
    out = {
        "op": op.name,
        "W_flops": op.flops,
        "Q_bytes": op.q_bytes(hw.lnc),
        "I": i,
        "ridge": ridge,
        "bound": op.bound(hw),
        "t_best_us": t_best * 1e6,
        "t_worst_us": t_worst * 1e6,
        "t_measured_us": t_measured * 1e6,
        "gap_us": gap * 1e6,
        "fraction_of_entitlement": frac,
        "diagnosis": diagnosis,
        "roofs": {
            "P": hw.te_peak[op.dtype].source if op.dtype in hw.te_peak else "n/a",
            "BW": hw.hbm_bw.source,
        },
    }
    if op.bound(hw) == "compute" and t_measured > 0:
        out["mfu"] = op.flops / t_measured / hw.peak(op.dtype)
    return out
