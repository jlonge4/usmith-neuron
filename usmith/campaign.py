"""Load a campaign: its config, hardware roofs, layout and the engine's programs."""
from __future__ import annotations

import importlib
from dataclasses import dataclass, fields, replace
from pathlib import Path

from .hw import Hardware, get_hardware
from .models.qwen3 import Layout
from .schemas import CampaignConfig


@dataclass
class Campaign:
    path: Path
    cfg: dict
    hw: Hardware
    layout: Layout
    config: CampaignConfig | None = None

    @property
    def engine_module(self):
        return importlib.import_module(self.cfg["engine"])

    def programs(self, model_cfg=None) -> dict:
        return self.engine_module.build_programs(self, model_cfg)

    def decode_buckets(self):
        return list(self.cfg["buckets"]["decode"])

    def prefill_buckets(self):
        return list(self.cfg["buckets"]["prefill"])

    def references(self) -> list[str]:
        return list(self.config.references) if self.config else list(self.cfg.get("references", []))


def load(path: str | Path, hardware: str | None = None, tp: int | None = None,
         moe_layout: str | None = None) -> Campaign:
    """``hardware``, ``tp`` and ``moe_layout`` override campaign.yaml for analysis on another
    target (for example the trn2 host a Phase 0 runs on). Roofs from the campaign's roofs file
    apply only when the file names that hardware (``Hardware.with_overrides``)."""
    p = Path(path)
    config = CampaignConfig.from_yaml(p / "campaign.yaml")
    cfg = config.model_dump()
    hw = get_hardware(hardware or config.hardware, p / config.roofs)
    layout_keys = {f.name for f in fields(Layout)}
    lay_data = {k: v for k, v in config.layout.model_dump().items() if k in layout_keys}
    lay = Layout(**lay_data)
    if tp:
        lay = replace(lay, tp=tp)
    if moe_layout and "moe_layout" in layout_keys:
        lay = replace(lay, moe_layout=moe_layout)
    return Campaign(p, cfg, hw, lay, config=config)
