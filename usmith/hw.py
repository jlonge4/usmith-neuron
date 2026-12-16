"""Hardware roofs for entitlement analysis.

Every roof is labelled ``spec`` (derived from documentation) or ``measured``
(from a microbenchmark or profiler metadata on the target host). This follows
Day 4 of the Hardware Entitlement curriculum: an entitlement is only as good as
its roofs, and a measurement that beats a spec roof means a spec input is wrong.

Scope matters (curriculum, "Wrong LNC scope"): a roof belongs to one logical
NeuronCore at a given LNC setting. With LNC=2 two physical cores share an HBM
bank, so loads issued unconditionally by both cores are counted once per
physical core (see ``roofline.Transfer.per_physical_core``).

Campaigns replace spec roofs with measured ones by writing ``roofs.json`` in
the campaign directory (see ``Hardware.with_overrides``).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path


@dataclass(frozen=True)
class Roof:
    value: float
    source: str  # "spec" | "measured"
    note: str = ""

    def __post_init__(self):
        if self.source not in ("spec", "measured"):
            raise ValueError(f"roof source must be spec or measured, got {self.source!r}")
        if self.value <= 0:
            raise ValueError("roof value must be positive")


ROOF_ABOVE_SPEC = "WARNING: above the per-core spec share; re-measure with every core loaded at once."


@dataclass(frozen=True)
class Hardware:
    """Roofs for ONE logical NeuronCore."""

    name: str
    lnc: int
    te_peak: dict  # dtype -> Roof (FLOP/s)
    hbm_bw: Roof  # bytes/s, HBM -> SBUF, per logical core
    link_bw: Roof | None = None  # collective link, per logical core
    # per-collective fixed latency (s) at small message sizes, keyed by op.
    # Small decode collectives are latency-bound, not bandwidth-bound.
    collective_latency: dict = field(default_factory=dict)
    # Group size the plain-keyed latencies were measured at (None: not recorded, applied to any world).
    # A latency keyed "op@W" applies to world W only. A plain key measured at another group size is not
    # applied (the floor falls back to link bandwidth and entitle warns): latency grows with the ring.
    collective_group: int | None = None
    # Static DMA lint cutoffs for this chip/LNC (methodology/hw/<chip>.md):
    # short contiguous rows below min_dma_row_bytes hurt HBM efficiency on bulk transfers >= min_dma_bulk_bytes.
    min_dma_row_bytes: int = 512
    min_dma_bulk_bytes: int = 64 * 1024
    max_static_dmas: int = 128

    def collective_alpha(self, key: str | None, world: int | None) -> Roof | None:
        """The fixed latency of collective ``key`` over ``world`` ranks, or None when none applies."""
        if key is None:
            return None
        if world is not None and f"{key}@{world}" in self.collective_latency:
            return self.collective_latency[f"{key}@{world}"]
        if key in self.collective_latency and (world is None or self.collective_group in (None, world)):
            return self.collective_latency[key]
        return None

    def peak(self, dtype: str) -> float:
        try:
            return self.te_peak[dtype].value
        except KeyError as e:
            raise KeyError(f"{self.name} has no Tensor Engine roof for dtype {dtype!r}") from e

    def ridge(self, dtype: str) -> float:
        """I* = P / BW (FLOPs/byte). Ridges are per dtype."""
        return self.peak(dtype) / self.hbm_bw.value

    def with_overrides(self, path: str | Path) -> Hardware:
        """Apply measured roofs from a JSON file::

            {"hardware": "trn2-lnc1", "hbm_bw": 6.48e11, "te_peak": {"bf16": 1.5e14},
             "link_bw": 1.2e12, "collective_latency": {"all_reduce": 1.24e-5},
             "note": "copy kernel 512 MiB, trn2.3xlarge, 2026-12-09"}

        ``hardware`` names the target the roofs were measured on. A file measured on other hardware
        is not applied (returns ``self`` unchanged): a trn2 roof must not override a trn3 entry.
        """
        from .schemas import RoofConfig
        raw = json.loads(Path(path).read_text())
        if "hardware" not in raw:
            raw = {**raw, "hardware": self.name}
        cfg = RoofConfig.model_validate(raw)
        if cfg.hardware != self.name:
            return self
        note = cfg.note or f"measured ({Path(path).name})"
        hw = self
        if cfg.hbm_bw is not None:
            bw = cfg.hbm_bw
            n = note
            if self.hbm_bw.source == "spec" and bw > 1.2 * self.hbm_bw.value:
                # A per-core roof above the per-core share of the chip spec was measured with idle neighbours:
                # every core of a TP deployment loads HBM at once, so the floor would be too optimistic.
                n = f"{ROOF_ABOVE_SPEC} {note}"
            hw = replace(hw, hbm_bw=Roof(bw, "measured", n))
        if cfg.te_peak:
            te = dict(hw.te_peak)
            for dt, v in cfg.te_peak.items():
                te[dt] = Roof(v, "measured", note)
            hw = replace(hw, te_peak=te)
        if cfg.link_bw is not None:
            hw = replace(hw, link_bw=Roof(cfg.link_bw, "measured", note))
        if cfg.collective_latency:
            lat = dict(hw.collective_latency)
            for op in cfg.collective_latency:
                if "@" not in op:  # a campaign measurement of an op replaces the built-in per-group table
                    lat = {k: v for k, v in lat.items() if k.split("@")[0] != op}
            for op, v in cfg.collective_latency.items():
                lat[op] = Roof(v, "measured", note)
            hw = replace(hw, collective_latency=lat, collective_group=cfg.collective_group)
        return hw

    def describe(self) -> str:
        lines = [f"{self.name} (LNC={self.lnc}, per logical core)"]
        for dt, r in self.te_peak.items():
            lines.append(f"  P[{dt}] = {r.value/1e12:.2f} TFLOP/s ({r.source}) ridge={self.ridge(dt):.0f}")
        lines.append(f"  BW = {self.hbm_bw.value/1e9:.1f} GB/s ({self.hbm_bw.source})")
        if self.hbm_bw.note.startswith(ROOF_ABOVE_SPEC):
            lines.append(f"  {ROOF_ABOVE_SPEC}")
        if self.link_bw:
            lines.append(f"  link = {self.link_bw.value/1e9:.0f} GB/s ({self.link_bw.source})")
        return "\n".join(lines)



# Trainium2, one physical core (LNC=1). Curriculum Day 6: 128x128x2x2.4 GHz.
# BW 3 TB/s per device / 8 cores = 375 GB/s; flagged in the curriculum as the
# weakest number on the sheet -- measure it (Day 4) before trusting a ridge.
TRN2_LNC1 = Hardware(
    name="trn2-lnc1",
    lnc=1,
    te_peak={
        "bf16": Roof(78.6e12, "spec", "128*128*2*2.4e9; documented 79"),
        "fp8": Roof(158e12, "spec", "documented"),
        "fp32": Roof(20e12, "spec", "documented"),
    },
    hbm_bw=Roof(375e9, "spec", "3 TB/s per device / 8 physical cores (weakest number; measure)"),
    # No collective latency here: measure it on the host and put it in roofs.json
    # ("collective_latency"). Until then entitle warns that collective floors are bandwidth only.
    link_bw=Roof(0.64e12, "spec", "trn2-lnc2 within-node link 1.28 TB/s per LNC2 rank / 2 physical cores"),
    min_dma_row_bytes=512,
    min_dma_bulk_bytes=64 * 1024,
    max_static_dmas=128,
)

# Trainium2, LNC=2 (default). Profiler metadata from a trn2 host (as used by
# neuron-agentic-development's planner): 158 TFLOP/s bf16, 716 GB/s HBM per
# logical core. These are profiler-reported, hence "measured".
TRN2_LNC2 = Hardware(
    name="trn2-lnc2",
    lnc=2,
    te_peak={
        "bf16": Roof(158e12, "spec", "profiler metadata: 128*128*2*2.4e9*2 cores (not measured: Day 4)"),
        "fp8": Roof(316e12, "spec", "2x bf16"),
    },
    hbm_bw=Roof(716e9, "spec", "profiler metadata hbm_ddr_bandwidth for an LNC2 rank (not measured: Day 4)"),
    link_bw=Roof(1.28e12, "spec", "within-node link; not hardware-certified"),
    collective_latency={
        # nccom-test small-message latency, TP4 on one chip (neuron-agentic-development
        # parallelism-planner references/trn2_collectives_lnc2.json). Standalone
        # collectives -- in-kernel nki.collectives may do better: that is a campaign question.
        "all_reduce": Roof(8.0e-6, "measured", "nccom-test all_reduce g=4 on_chip, 256 B"),
        "all_gather": Roof(3.3e-6, "measured", "nccom-test all_gather g=4 on_chip, 256 B"),
        "reduce_scatter": Roof(8.5e-6, "measured", "nccom-test reduce_scatter g=4 on_chip, 256 B"),
        # Same source, larger groups (contiguous ranks across chips, 256 B, p50, nightly 2026-10-14/19).
        # Lower bounds: at 4-16 KB the measured time is up to 2x these (see methodology/hw/trn2.md).
        **{f"{op}@{g}": Roof(us * 1e-6, "measured", f"nccom-test {op} g={g} contiguous, 256 B")
           for op, row in (("all_reduce", (8.0, 8.7, 9.8, 10.4)), ("all_gather", (7.5, 6.5, 8.7, 12.5)),
                           ("reduce_scatter", (11.6, 11.7, 12.2, 14.6)), ("all_to_all", (7.4, 13.6, 19.05, 33.57)))
           for g, us in zip((8, 16, 32, 64), row)},
    },
    collective_group=4,
    min_dma_row_bytes=512,
    min_dma_bulk_bytes=64 * 1024,
    max_static_dmas=128,
)

# Trainium3, LNC=1. Published per-chip ceilings / 8 cores (equal shares):
# 671 TFLOP/s bf16 and 4.9 TB/s HBM per chip -> 83.875 TFLOP/s, 612.5 GB/s.
TRN3_LNC1 = Hardware(
    name="trn3-lnc1",
    lnc=1,
    te_peak={
        "bf16": Roof(83.875e12, "spec", "671 TFLOP/s per chip / 8"),
    },
    hbm_bw=Roof(612.5e9, "spec", "4.9 TB/s per chip / 8 (equal share; measure)"),
    link_bw=Roof(2.56e12 / 8, "spec", "NeuronLink 2.56 TB/s per chip / 8"),
    collective_latency={
        # nccom-test, TP8 on one chip (trn3_collectives_lnc1.json). No TP4 record: measure.
        "all_reduce": Roof(3.7e-6, "measured", "nccom-test all_reduce g=8 on_chip, 256 B"),
        "all_gather": Roof(3.7e-6, "spec", "assumed = all_reduce; no record"),
    },
    collective_group=8,
    min_dma_row_bytes=512,
    min_dma_bulk_bytes=64 * 1024,
    max_static_dmas=128,
)

HARDWARE = {hw.name: hw for hw in (TRN2_LNC1, TRN2_LNC2, TRN3_LNC1)}


def get_hardware(name: str, overrides: str | Path | None = None) -> Hardware:
    if name not in HARDWARE:
        raise KeyError(f"unknown hardware {name!r}; known: {sorted(HARDWARE)}")
    hw = HARDWARE[name]
    if overrides and Path(overrides).exists():
        hw = hw.with_overrides(overrides)
    return hw
