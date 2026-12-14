"""Level-3 serving entitlement: closed-form law for mixed prefill + decode steps.

Ported and generalized from neuron-sched-lab (usmith/law.py) to cover both dense
and sparse MoE models in one formula:

  E_active(B) = E * (1 - (1 - k / E) ** B)             expected distinct experts at batch B
  t(B) = alpha + beta * B + moe_expert_ms * E_active(B)
                                                       decode step with B rows (reduces to
                                                       linear alpha + beta * B for dense models)
  g(c, P, B) = chunk_fixed_ms + moe_expert_ms * (E_active(B + c) - E_active(B))
               + gamma * c + delta * c * P
                                                       extra time a c-token chunk adds to B decode rows
                                                       (chunk_fixed_ms MUST be 0 when moe_expert_ms > 0)
  C(I) = sum_{chunks} g(c_i, P_i)                      prefill time one request adds to the batch

At saturation (B slots busy, closed loop, O output tokens):
  TPOT  solves  TPOT * (1 - B * C / (O * TPOT + TTFT)) = t(B)
  tok/s = 1000 * B * O / (TTFT + O * TPOT)             (Little's law)
  ITL_max = t(B) + g(c, P)                             (worst decode gap carrying a chunk)
  B*(tau) solves  t(B) + B * C / O = tau               (exact linear closed form when dense)
  c*(L)   = (L - t(B) - chunk_fixed_ms) / (gamma + delta * P)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from pydantic import Field, model_validator

from .schemas import StrictModel

TRN2_PRICE_PER_HOUR = 2.235  # trn2.3xlarge EC2 Capacity Block rate


class ServingLaw(StrictModel):
    name: str = ""
    t1: float = Field(gt=0)                             # decode step at B=1 (ms)
    t_ref: float = Field(gt=0)                          # decode step at B=b_ref (ms)
    b_ref: int = Field(default=8, gt=1)
    mixed: float | None = Field(default=None, gt=0)     # mixed step: chunk + b_ref decode rows (ms)
    prefill_ref_ms: float | None = Field(default=None, gt=0)  # prefill-only step when mixed is None
    prefill_ref_tokens: int = Field(default=1024, gt=0)
    chunk: int = Field(default=256, gt=0)
    # Non-MoE fixed per-chunk overhead (ms). Must stay 0.0 when moe_expert_ms is set: the expert
    # stream is already charged through moe_expert_ms * E_active(B + c).
    chunk_fixed_ms: float = Field(default=0.0, ge=0.0)
    gamma_override: float | None = Field(default=None, ge=0.0)
    # Prior-context cost per chunk token per prior token. Default 0.0 (model-dependent: hybrid/GDN models
    # have far fewer attention layers than dense models; pass measured delta or fit from two prior lengths).
    delta: float = Field(default=0.0, ge=0.0)
    avg_prior_1024: float = Field(default=384.0, ge=0.0)
    # Optional sparse-MoE decode weight curve: E * (1 - (1 - k/E)^B) distinct active experts at batch B,
    # each costing moe_expert_ms (ms across all MoE layers on one rank). Dense models leave moe_expert_ms=0.
    moe_experts: int | None = Field(default=None, gt=0)
    moe_top_k: int | None = Field(default=None, gt=0)
    moe_expert_ms: float = Field(default=0.0, ge=0.0)

    @model_validator(mode="after")
    def _no_double_chunk_fixed_with_moe(self) -> ServingLaw:
        if self.chunk_fixed_ms > 0 and self.moe_expert_ms > 0:
            raise ValueError(
                "chunk_fixed_ms must be 0 when moe_expert_ms is set: "
                "the chunk expert stream is already charged through E_active(B + c)"
            )
        return self

    def expected_active_experts(self, b: float) -> float:
        """Expected distinct experts touched by a batch of ``b`` tokens: E * (1 - (1 - k/E)^b)."""
        if not self.moe_experts or not self.moe_top_k:
            return 0.0
        k = min(self.moe_top_k, self.moe_experts)
        return self.moe_experts * (1.0 - (1.0 - k / self.moe_experts) ** b)

    def _moe_decode_ms(self, b: float) -> float:
        return self.moe_expert_ms * self.expected_active_experts(b)

    @property
    def beta(self) -> float:
        d1 = self.t1 - self._moe_decode_ms(1)
        dr = self.t_ref - self._moe_decode_ms(self.b_ref)
        return (dr - d1) / (self.b_ref - 1)

    @property
    def alpha(self) -> float:
        return (self.t1 - self._moe_decode_ms(1)) - self.beta

    def t(self, b: float) -> float:
        return self.alpha + self.beta * b + self._moe_decode_ms(b)

    @property
    def gamma(self) -> float:
        if self.gamma_override is not None:
            return self.gamma_override
        if self.mixed is None:
            return 0.0
        # Incremental expert cost added by the chunk over the b_ref decode rows (no double-counting!)
        moe_extra = self._moe_decode_ms(self.b_ref + self.chunk) - self._moe_decode_ms(self.b_ref)
        extra = (self.mixed - self.t_ref - moe_extra - self.chunk_fixed_ms
                 - self.delta * self.chunk * self.avg_prior_1024)
        return max(0.0, extra / self.chunk)

    def g(self, c: float, prior: float, b: float = 0.0) -> float:
        """Extra time a ``c``-token chunk adds to a step that already has ``b`` decode rows.

        Each step pays ``moe_expert_ms * E_active(b + c)`` once across all tokens in the step,
        so the marginal expert cost of adding ``c`` chunk tokens is
        ``moe_expert_ms * (E_active(b + c) - E_active(b))``. Dense models have ``moe_expert_ms=0``.
        """
        moe_extra = self._moe_decode_ms(b + c) - self._moe_decode_ms(b)
        return moe_extra + self.chunk_fixed_ms + self.gamma * c + self.delta * c * prior

    def step_mixed_ms(self, b: float, c: float, prior: float) -> float:
        """Total time of a mixed step with ``b`` decode rows and a ``c``-token chunk at ``prior``."""
        return self.t(b) + self.g(c, prior, b=b)

    def C(self, isl: int, c: int | None = None, b: float = 0.0) -> float:
        """Total extra prefill time one request adds to a running batch of ``b`` decode rows."""
        if self.mixed is None:
            if self.prefill_ref_ms is None:
                raise ValueError("non-mixing law requires prefill_ref_ms")
            return self.prefill_ref_ms * isl / self.prefill_ref_tokens
        c = c or self.chunk
        return sum(self.g(min(c, isl - p), p, b=b) for p in range(0, isl, c))

    def ttft(self, isl: int, b: int = 8, c: int | None = None) -> float:
        """No queueing: prompt chunks in back-to-back steps plus one step of wait."""
        c = c or self.chunk
        if self.mixed is None:
            if self.prefill_ref_ms is None:
                raise ValueError("non-mixing law requires prefill_ref_ms")
            return self.prefill_ref_ms * isl / self.prefill_ref_tokens + self.t(b)
        return sum(self.step_mixed_ms(b, min(c, isl - p), p) for p in range(0, isl, c)) + self.t(b)

    def lane(self, isl: int, b: int = 8, c: int | None = None) -> float:
        return self.ttft(isl, b, c) - self.t(b)

    def tpot(self, b: int, isl: int, osl: int, ttft: float | None = None, c: int | None = None) -> float:
        tt = self.ttft(isl, b, c) if ttft is None else ttft
        C_val, tb = self.C(isl, c, b=b), self.t(b)
        x = tb
        for _ in range(100):
            denom = 1.0 - b * C_val / (osl * x + tt)
            if denom <= 1e-6:
                return float("inf")
            x = tb / denom
        return x

    def ttft_queued(self, b: int, isl: int, osl: int, c: int | None = None) -> float:
        """Own prefill plus M/D/1 wait for the prefill lane."""
        S, tt0 = self.lane(isl, b, c), self.ttft(isl, b, c)
        tt = tt0
        for _ in range(100):
            tp = self.tpot(b, isl, osl, ttft=tt, c=c)
            lam = b / (tt + osl * tp)
            rho = lam * S
            if rho >= 0.999:
                return float("inf")
            tt = tt0 + rho * S / (2.0 * (1.0 - rho))
        return tt

    def tok_s(self, b: int, isl: int, osl: int, c: int | None = None, queued: bool = True) -> float:
        tt = self.ttft_queued(b, isl, osl, c) if queued else self.ttft(isl, b, c)
        tp = self.tpot(b, isl, osl, ttft=tt, c=c)
        return 1e3 * b * osl / (tt + osl * tp)

    def itl_max(self, b: int, isl: int, c: int | None = None) -> float:
        c = c or self.chunk
        prior = min(max(0, isl - c), self.avg_prior_1024 * isl / 1024.0)
        return self.step_mixed_ms(b, c, prior)

    def V_K(self, isl: int, osl: int, c: int | None = None) -> tuple[float, float]:
        # At large B, E_active(B) -> E, so marginal expert cost of adding a chunk vanishes -> C_sat = C(b=inf)
        c_sat = self.C(isl, c, b=1e6) if (self.moe_experts and self.moe_expert_ms > 0) else self.C(isl, c)
        s = self.beta + c_sat / osl
        alpha_sat = self.alpha + (self.moe_expert_ms * self.moe_experts if self.moe_experts else 0.0)
        return 1e3 / s, alpha_sat / s

    def b_star(self, tau_ms: float, isl: int, osl: int, c: int | None = None) -> float:
        if not self.moe_experts or not self.moe_top_k or self.moe_expert_ms <= 0:
            return (tau_ms - self.alpha) / (self.beta + self.C(isl, c) / osl)
        # Solve t(B) + B * C(I, c, b=B) / O = tau_ms by monotone bisection
        def f(b: float) -> float:
            return self.t(b) + b * self.C(isl, c, b=b) / osl

        if f(0.0) >= tau_ms:
            return 0.0
        lo, hi = 0.0, 1.0
        while f(hi) < tau_ms and hi < 1e6:
            hi *= 2.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if f(mid) < tau_ms:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def c_star(self, max_gap_ms: float, b: int, isl: int) -> float:
        prior = self.avg_prior_1024 * isl / 1024.0
        denom = self.gamma + self.delta * prior
        if denom <= 0:
            return float("inf")
        # For MoE at typical chunks, E_active(b+c) ~ E; subtract marginal expert cost at saturation
        moe_sat = (self.moe_expert_ms * self.moe_experts - self._moe_decode_ms(b)) if self.moe_experts else 0.0
        return (max_gap_ms - self.t(b) - moe_sat - self.chunk_fixed_ms) / denom

    def cost_per_1k_turns(self, b: int, isl: int, osl: int,
                          price_per_hour: float = TRN2_PRICE_PER_HOUR,
                          c: int | None = None) -> tuple[float, dict[str, float]]:
        tt = self.ttft_queued(b, isl, osl, c)
        ms = (tt + osl * self.tpot(b, isl, osl, ttft=tt, c=c)) / b
        weight_ms = osl * (self.alpha + self._moe_decode_ms(b)) / b
        parts = {"weights": weight_ms, "per_user": osl * self.beta, "prefill": self.C(isl, c, b=b)}
        tot = sum(parts.values())
        return 1e3 * price_per_hour / 3.6e6 * ms, {k: v / tot for k, v in parts.items()}

    def predict(self, b: int, isl: int, osl: int, c: int | None = None) -> dict:
        tt_q = self.ttft_queued(b, isl, osl, c)
        tp = self.tpot(b, isl, osl, ttft=tt_q, c=c)
        V, K = self.V_K(isl, osl, c)
        return {
            "batch": b, "isl": isl, "osl": osl, "chunk": c or self.chunk,
            "tpot_ms": round(tp, 3),
            "interactivity_tok_s": round(1e3 / tp, 2) if tp > 0 else 0.0,
            "output_tok_s": round(self.tok_s(b, isl, osl, c), 2),
            "ttft_ms": round(tt_q, 2),
            "itl_max_ms": round(self.itl_max(b, isl, c), 2) if self.mixed is not None else None,
            "V_tok_s": round(V, 1),
            "K_rows": round(K, 2),
        }


def fit_chunk_split(mixed_c1_ms: float, c1: int, mixed_c2_ms: float, c2: int, t_decode_ms: float, *,
                    delta: float = 0.0, prior1: float = 0.0, prior2: float = 0.0,
                    b_ref: int = 8, moe_experts: int | None = None,
                    moe_top_k: int | None = None, moe_expert_ms: float = 0.0) -> tuple[float, float]:
    """Separate fixed per-chunk cost from per-token cost using two chunk sizes.

    When ``moe_expert_ms > 0`` (with ``moe_experts`` and ``moe_top_k``), the chunk's expert
    stream is already modeled by ``moe_expert_ms * (E_active(b_ref + c) - E_active(b_ref))``,
    so that term is subtracted at each chunk size and only ``gamma`` is fitted (returning
    ``fixed = 0.0``).
    """
    if c1 == c2:
        raise ValueError("c1 and c2 must differ to separate fixed and per-token chunk costs")
    g1 = mixed_c1_ms - t_decode_ms - delta * c1 * prior1
    g2 = mixed_c2_ms - t_decode_ms - delta * c2 * prior2
    if moe_expert_ms > 0:
        if moe_experts and moe_top_k:
            k = min(moe_top_k, moe_experts)
            def _e(n: float) -> float:
                return moe_experts * (1.0 - (1.0 - k / moe_experts) ** n)
            e_b = _e(b_ref)
            g1 -= moe_expert_ms * (_e(b_ref + c1) - e_b)
            g2 -= moe_expert_ms * (_e(b_ref + c2) - e_b)
        gamma = max(0.0, (c1 * g1 + c2 * g2) / (c1 * c1 + c2 * c2))
        return 0.0, gamma
    gamma = max(0.0, (g2 - g1) / (c2 - c1))
    fixed = max(0.0, g1 - gamma * c1)
    return fixed, gamma


def from_stats_files(stats_c1: str | Path, stats_cb: str | Path, *,
                     b_ref: int = 8, chunk: int = 256, chunk_fixed_ms: float = 0.0,
                     name: str = "") -> ServingLaw:
    """Fit a ServingLaw directly from two `GET /stats` JSON dumps (c=1 and c=b_ref)."""
    s1 = json.loads(Path(stats_c1).read_text())
    sb = json.loads(Path(stats_cb).read_text())
    t1 = float(s1["decode"]["exec_us_p50"]) / 1e3
    tb = float(sb["decode"]["exec_us_p50"]) / 1e3
    mixed = float(sb["mixed"]["exec_us_p50"]) / 1e3 if "mixed" in sb and sb["mixed"].get("steps") else None
    prefill = float(sb["prefill"]["exec_us_p50"]) / 1e3 if mixed is None and "prefill" in sb else None
    return ServingLaw(name=name or Path(stats_cb).stem, t1=t1, t_ref=tb, b_ref=b_ref,
                      mixed=mixed, prefill_ref_ms=prefill, chunk=chunk, chunk_fixed_ms=chunk_fixed_ms)


def from_entitle(campaign: str | Path, *, hardware: str | None = None, tp: int | None = None,
                 b_ref: int | None = None, chunk: int | None = None, kv_len: int = 1536,
                 chunk_fixed_ms: float = 0.0) -> ServingLaw:
    """Build a floor-based ServingLaw from CPU-only ``usmith entitle`` (model-agnostic).

    Reads decode B=1, decode B=b_ref, and prefill C=chunk strictly from ``campaign.programs()``.
    Raises KeyError listing declared buckets if a requested bucket is missing from campaign.yaml.
    """
    from .campaign import load
    from .entitle import entitle

    c = load(campaign, hardware=hardware, tp=tp)
    progs = c.programs()
    dec_buckets = sorted(c.decode_buckets())
    pre_buckets = sorted(c.prefill_buckets())
    if b_ref is None:
        larger = [b for b in dec_buckets if b > 1]
        if not larger:
            raise KeyError(
                f"{c.cfg['name']}: need a decode bucket > 1 in campaign.yaml for ServingLaw (have {dec_buckets})"
            )
        b_ref = larger[-1]
    if chunk is None:
        chunk = pre_buckets[0]
    for key, avail in ((("decode", 1), dec_buckets), (("decode", b_ref), dec_buckets), (("prefill", chunk), pre_buckets)):
        if key not in progs:
            raise KeyError(
                f"{c.cfg['name']}: bucket {key} is not declared in campaign.yaml (declared {key[0]} buckets: {avail})"
            )
    t1 = entitle(progs[("decode", 1)], c.hw, {"kv_len": kv_len}).floor_ideal * 1e3
    tb = entitle(progs[("decode", b_ref)], c.hw, {"kv_len": kv_len}).floor_ideal * 1e3
    tc = entitle(progs[("prefill", chunk)], c.hw, {"prefix": int(384 * chunk / 256)}).floor_ideal * 1e3
    # In a mixed step, weights are shared so marginal prefill cost is max(tc - t1, 1e-6) + chunk_fixed_ms
    mixed = tb + max(1e-6, tc - t1) + chunk_fixed_ms
    return ServingLaw(
        name=f"{c.cfg['name']} floor ({c.hw.name} TP{c.layout.tp})",
        t1=t1, t_ref=tb, b_ref=b_ref, mixed=mixed, chunk=chunk, chunk_fixed_ms=chunk_fixed_ms,
    )


# Reference builds validated against usmith-neuron's real Trainium2 benches (neuron-sched-lab).
_QWEN3_8B_DELTA = 0.00197 / 256  # T028/T029: 36/36 full-attention layers
PRESETS = {
    "qwen3-8b-pv": ServingLaw(name="T029 mixed + prefix variants", t1=1000 / 112.54, t_ref=11.845,
                              mixed=30.169, delta=_QWEN3_8B_DELTA),
    "qwen3-8b-dc": ServingLaw(name="T033 + decode context variants", t1=8.672, t_ref=10.25,
                              mixed=29.937, delta=_QWEN3_8B_DELTA),
    "qwen3-8b-b8": ServingLaw(name="T021 batching, no mixing", t1=1000 / 59.08, t_ref=16.938,
                              mixed=None, prefill_ref_ms=64.631, delta=_QWEN3_8B_DELTA),
    # Best config (decode:1/8@c2048, mixed:8 C=512 + @p1024, prefill:1024@p128/3584): measured 2026-12-14,
    # c=1 TPOT p50 8.1 ms, c=8 ITL p50 9.8 ms, usmith-serve /stats mixed exec p50 51.0 ms.
    "qwen3-8b-best": ServingLaw(name="best config: mixed C=512 + capped-prior variants", t1=8.1, t_ref=9.8,
                                mixed=51.0, chunk=512, delta=_QWEN3_8B_DELTA),
}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="usmith law", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=sorted(PRESETS))
    ap.add_argument("--campaign", help="derive floor-based law from usmith entitle")
    ap.add_argument("--hardware")
    ap.add_argument("--tp", type=int)
    ap.add_argument("--stats-c1", help="path to c=1 /stats JSON")
    ap.add_argument("--stats-cb", help="path to c=B /stats JSON")
    ap.add_argument("--t1", type=float)
    ap.add_argument("--t-ref", type=float)
    ap.add_argument("--b-ref", type=int, default=None)
    ap.add_argument("--mixed", type=float)
    ap.add_argument("--chunk", type=int, default=None)
    ap.add_argument("--mixed-c2", type=float, help="second mixed-step measurement to fit chunk_fixed_ms + gamma")
    ap.add_argument("--chunk2", type=int, help="chunk size for --mixed-c2")
    ap.add_argument("--chunk-fixed-ms", type=float, default=0.0)
    ap.add_argument("--delta", type=float, default=0.0, help="prior-context ms per chunk token per prior token")
    ap.add_argument("--moe-experts", type=int, default=None, help="total experts E for saturating MoE decode curve")
    ap.add_argument("--moe-top-k", type=int, default=None, help="active experts k per token")
    ap.add_argument("--moe-expert-ms", type=float, default=0.0, help="ms per distinct active expert across MoE layers")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--isl", type=int, default=1024)
    ap.add_argument("--osl", type=int, default=512)
    ap.add_argument("--target-tpot", type=float, help="solve B* for this TPOT target (ms)")
    ap.add_argument("--target-itl", type=float, help="solve c* for this worst-gap target (ms)")
    a = ap.parse_args(argv)
    if a.preset:
        law = PRESETS[a.preset]
    elif a.stats_c1 and a.stats_cb:
        law = from_stats_files(a.stats_c1, a.stats_cb, b_ref=a.b_ref or 8, chunk=a.chunk or 256,
                               chunk_fixed_ms=a.chunk_fixed_ms)
    elif a.campaign:
        law = from_entitle(a.campaign, hardware=a.hardware, tp=a.tp, b_ref=a.b_ref,
                           chunk=a.chunk, chunk_fixed_ms=a.chunk_fixed_ms)
    elif a.t1 and a.t_ref:
        c1 = a.chunk or 256
        b_ref = a.b_ref or 8
        fixed, gamma_ov = a.chunk_fixed_ms, None
        if a.mixed and a.mixed_c2 and a.chunk2:
            fixed, gamma_ov = fit_chunk_split(
                a.mixed, c1, a.mixed_c2, a.chunk2, a.t_ref, delta=a.delta, b_ref=b_ref,
                moe_experts=a.moe_experts, moe_top_k=a.moe_top_k, moe_expert_ms=a.moe_expert_ms,
            )
        law = ServingLaw(t1=a.t1, t_ref=a.t_ref, b_ref=b_ref, mixed=a.mixed,
                         chunk=c1, chunk_fixed_ms=fixed, gamma_override=gamma_ov, delta=a.delta,
                         moe_experts=a.moe_experts, moe_top_k=a.moe_top_k, moe_expert_ms=a.moe_expert_ms)
    else:
        law = PRESETS["qwen3-8b-dc"]
    chunk = a.chunk or law.chunk
    res = law.predict(a.batch, a.isl, a.osl, chunk)
    res["alpha_ms"] = round(law.alpha, 3)
    res["beta_ms_per_row"] = round(law.beta, 4)
    res["chunk_fixed_ms"] = round(law.chunk_fixed_ms, 3)
    res["gamma_ms_per_tok"] = round(law.gamma, 5)
    if a.target_tpot:
        res["b_star"] = round(law.b_star(a.target_tpot, a.isl, a.osl, chunk), 2)
    if a.target_itl:
        res["c_star"] = round(law.c_star(a.target_itl, a.batch, a.isl), 1)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    main()
