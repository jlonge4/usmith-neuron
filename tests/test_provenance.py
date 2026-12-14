"""Measured vs projected provenance: tactics entries and STATUS.md numbers (synthetic inputs only)."""
from __future__ import annotations

import json

import pytest

from usmith.loop import audit, tactics
from usmith.schemas import TacticEntry


def _row(**kw):
    base = {"id": 1, "time": "2026-12-14T00:00:00+00:00", "direction": "d", "category": "kernel",
            "outcome": "inconclusive"}
    return TacticEntry.model_validate({**base, **kw})


def test_after_needs_provenance_on_add(tmp_path):
    with pytest.raises(ValueError, match="provenance"):
        tactics.add(tmp_path, direction="moe gather", category="kernel", outcome="inconclusive",
                    metric="layer us", before=137, after=30)
    tactics.add(tmp_path, direction="moe gather", category="kernel", outcome="inconclusive",
                metric="layer us", before=137, after=30, after_source="projected",
                projection_basis="9 experts x 768 KB at 70% of the 311 GB/s roof")
    md = (tmp_path / "TACTICS.md").read_text()
    assert "- layer us: 137 -> 30 (projected: 9 experts x 768 KB" in md


def test_schema_rules_for_measured_and_projected():
    with pytest.raises(ValueError, match="--evidence"):
        _row(before=2.0, after=1.0, after_source="measured")
    with pytest.raises(ValueError, match="--projected BASIS"):
        _row(before=2.0, after=1.0, after_source="projected")
    with pytest.raises(ValueError, match="only for a projected"):
        _row(before=2.0, after=1.0, after_source="measured", evidence=["r"], projection_basis="x")
    with pytest.raises(ValueError, match="give --after"):
        _row(after_source="measured", evidence=["r"])
    with pytest.raises(ValueError, match="kept change needs a measured"):
        _row(outcome="kept", before=2.0, after=1.0, after_source="projected", projection_basis="2 layers x 40",
             correctness_only="n/a")
    _row(before=2.0, after=1.0, after_source="measured", evidence=["bench/r1.jsonl"])
    _row(before=2.0, after=1.0, after_source="projected", projection_basis="2-layer build x 40 layers")


def test_cli_measured_and_projected_flags(tmp_path):
    common = ["add", str(tmp_path), "--direction", "x", "--category", "kernel", "--outcome", "inconclusive",
              "--metric", "step ms", "--before", "17", "--after", "13"]
    tactics.main([*common, "--projected", "MoE 137->30 us/layer x 40 layers"])
    tactics.main([*common, "--measured", "--evidence", "bench/step_r1.jsonl"])
    rows = list(tactics.read(tmp_path))
    assert [r["after_source"] for r in rows] == ["projected", "measured"]
    with pytest.raises(SystemExit):  # mutually exclusive
        tactics.main([*common, "--measured", "--projected", "x"])


def test_legacy_entries_warn_not_fail(tmp_path):
    legacy = {"id": 1, "time": "2026-12-01T00:00:00+00:00", "direction": "old", "category": "kernel",
              "outcome": "dropped", "before": 2.0, "after": 1.5}
    (tmp_path / "tactics.jsonl").write_text(json.dumps(legacy) + "\n")
    (tmp_path / "TACTICS.md").write_text("# TACTICS\n\n## T001 [kernel] old -- **dropped**\n")
    assert audit.check_tactics(tmp_path) == []
    assert any("unknown provenance" in w and "T001" in w for w in audit.tactics_warnings(tmp_path))


DENSE_STATUS = """# STATUS
Decode B=1: 8.04 ms measured, floor 6.18 ms (floor).
B=8 step 10.6 ms projected from the law; H100 6.0 ms external.
Untagged 17.3 ms step.
Measured on device: 406 us/layer, 800 us fixed, 51 GB/s MoE.
Mixed tags: 17.3 ms (projected) vs 18.17 ms.

| config | step (measured) | floor | baseline |
|---|---:|---:|---|
| B=1 | 8.04 ms | 6.18 ms | 7.1 ms external |
| B=8 | 10.6 ms | 9.4 ms | 12.0 ms |

```
bench output 12.3 ms (code blocks are ignored)
```
"""


def test_status_provenance_tags_numbers_tables_and_lead_ins():
    errs = audit.status_provenance_errors(DENSE_STATUS, "S.md")
    flagged = sorted((e.split(":")[1], e.split("'")[1]) for e in errs)
    # the "floor" header tags its column; the untagged baseline cell does not inherit anything
    assert flagged == [("11", "12.0 ms"), ("4", "17.3 ms"), ("6", "18.17 ms")]


MOE_STATUS = """# STATUS
| phase | TTFT (measured) | TPOT (measured) | tok/s (external) |
|---|---:|---:|---:|
| PR #68 B=1 | 228.9 ms | 18.17 ms | 50.5 tok/s |

* MoE decode: 137 us measured -> ~30 us projected per layer; 22 us floor.
* Prefill chunk C=1024: 0.97 ms predicted per layer vs 0.63 ms floor; ~29 ms target TTFT.
* Expert reads 197 MB per layer (bytes are not timings and need no tag).
"""


def test_status_provenance_moe_style_status_passes():
    assert audit.status_provenance_errors(MOE_STATUS, "S.md") == []


def test_check_status_provenance_reads_campaign(tmp_path):
    (tmp_path / "STATUS.md").write_text("# STATUS\nstep 9.4 ms\n")
    errs = audit.check_status_provenance(tmp_path)
    assert len(errs) == 1 and "9.4 ms" in errs[0]
    (tmp_path / "STATUS.md").write_text("# STATUS\nstep 9.4 ms (floor)\n")
    assert audit.check_status_provenance(tmp_path) == []
