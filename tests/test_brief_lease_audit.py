"""Coordinator tools: brief generation, core leases, campaign audit."""
from __future__ import annotations

from pathlib import Path

import pytest

from usmith.campaign import load
from usmith.entitle import entitle
from usmith.loop import audit, brief, lease, tactics

ROOT = Path(__file__).resolve().parents[1]
CAMP = ROOT / "campaigns" / "qwen3-8b-latency"


def _render(nodes=("l0.down",), **kw) -> str:
    return brief.render(CAMP, direction="d", klass="kernel", nodes=list(nodes), base="abc", host="h", cores="2-3",
                        port=1, owns=["f"], hardware="trn2-lnc1", **kw)


def test_brief_uses_campaign_tp_and_factory_floor():
    tp = load(CAMP).layout.tp
    text = _render()
    assert f"TP{tp} per-rank shapes" in text
    c = load(CAMP, "trn2-lnc1")
    e = entitle(c.programs()[("decode", 1)], c.hw, {"kv_len": 1536})
    floor = next(n for n in e.nodes if n.node == "l0.down").t_best * 1e6
    assert f"floor {floor:.1f} us on trn2-lnc1" in text
    assert "OVERRIDE" not in text


def test_brief_override_needs_reason_and_is_printed():
    with pytest.raises(ValueError, match="override-reason"):
        _render(tp=1)
    text = _render(tp=1, override_reason="only TP1 runs")
    assert "OVERRIDE: measured at TP1" in text and "only TP1 runs" in text


def test_brief_unknown_node():
    with pytest.raises(KeyError):
        _render(nodes=["l0.nope"])


def test_brief_prediction_from_attribution():
    attr = {"measured_us": 1000.0, "nodes": [{"node": "l0.down", "span_us": 300.0, "floor_us": 100.0,
                                              "hbm_read_MB": 25.0, "Q_MB": 25.0, "pct_of_roof": 30.0}]}
    text = _render(attribution=attr)
    assert "0.800 ms" in text


def test_lease_conflicts_include_pair_neighbour(tmp_path):
    f = tmp_path / "leases.json"
    assert lease.parse_cores("4-7") == {4, 5, 6, 7}
    lease.acquire("a", "2", 8050, path=f)
    with pytest.raises(RuntimeError, match="held by a"):
        lease.acquire("b", "3", 8060, path=f)  # core 3 shares HBM with core 2
    with pytest.raises(RuntimeError, match="port 8050"):
        lease.acquire("b", "0-1", 8050, path=f)
    lease.acquire("b", "0-1", 8060, path=f)
    lease.check("a", "2", path=f)
    with pytest.raises(RuntimeError, match="no lease"):
        lease.check("b", "2", path=f)
    lease.release("a", path=f)
    lease.acquire("b2", "2-3", 8050, path=f)
    assert set(lease.show(f)) == {"b", "b2"}


def test_lease_expires(tmp_path):
    f = tmp_path / "leases.json"
    lease.acquire("a", "2", hours=-1, path=f)
    lease.acquire("b", "2", path=f)


def test_audit_tactics_ids(tmp_path):
    tactics.add(tmp_path, direction="x", category="kernel", outcome="dropped")
    tactics.add(tmp_path, direction="y", category="kernel", outcome="dropped")
    assert audit.check_tactics(tmp_path) == []
    with (tmp_path / "tactics.jsonl").open("a") as fh:
        fh.write('{"id": 2, "direction": "dup"}\n')
    assert audit.check_tactics(tmp_path)


def test_audit_floor_mentions(tmp_path):
    doc = tmp_path / "S.md"
    doc.write_text("decode floor 23.8 ms here\nfloor ~23.4 ms there\n| floor | | 5.93 ms |\nno numbers\n")
    errs = audit.check_floors([doc], {"a": 23.83, "b": 5.93})
    assert len(errs) == 1 and ":2:" in errs[0]


def test_audit_campaign_floors_consistent():
    floors = audit.factory_floors_ms(CAMP, [("trn2-lnc1", 1), ("trn2-lnc1", 4), ("trn2-lnc1", 8)])
    docs = [ROOT / "README.md", CAMP / "STATUS.md", *ROOT.glob("engines/*/NOTES.md")]
    assert audit.check_floors(docs, floors) == []


def test_lease_memory_budget(tmp_path, monkeypatch):
    f = tmp_path / "leases.json"
    monkeypatch.setenv("USMITH_MEM_CAP_GB", "100")
    lease.acquire("export", "", mem_gb=50, path=f, shm_gb=20)
    with pytest.raises(RuntimeError, match="memory"):
        lease.acquire("build", "", mem_gb=40, path=f, shm_gb=20)  # 50 + 20 + 40 > 100
    lease.acquire("build", "", mem_gb=25, path=f, shm_gb=20)
    lease.release("export", path=f)
    lease.acquire("build2", "", mem_gb=40, path=f, shm_gb=20)


def test_stop_rule_after_three_unkept(tmp_path):
    tactics.add(tmp_path, direction="a", category="kernel", outcome="kept", before=2.0, after=1.0,
                predicted_ms=1.1, floor_ms=0.9, basis="one call, weights read once")
    for d in ("b", "c"):
        tactics.add(tmp_path, direction=d, category="kernel", outcome="dropped")
    assert tactics.stop_message(tmp_path) is None
    tactics.add(tmp_path, direction="d", category="kernel", outcome="inconclusive")
    msg = tactics.stop_message(tmp_path)
    assert tactics.unkept_streak(tmp_path) == 3 and msg is not None and "STOP RULE" in msg
    tactics.add(tmp_path, direction="e", category="kernel", outcome="kept", before=2.0, after=1.0,
                correctness_only="test entry")
    assert tactics.stop_message(tmp_path) is None


def _bench_json(path: Path, completed: int, total: int) -> None:
    import json
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"completed": completed, "total_output_tokens": total, "output_throughput": 1.0}))


def test_audit_bench_tokens_use_name_osl_then_campaign_osl(tmp_path):
    import shutil
    camp = tmp_path / "c"
    camp.mkdir()
    shutil.copy(CAMP / "campaign.yaml", camp / "campaign.yaml")
    osl = load(CAMP).cfg["benchmark"]["osl"]
    _bench_json(camp / "bench" / "ok.json", 8, 8 * osl)
    _bench_json(camp / "bench" / "x" / "run_osl64.json", 4, 256)
    assert audit.check_bench_tokens(camp) == []
    _bench_json(camp / "bench" / "short.json", 8, 8 * osl - 6)
    _bench_json(camp / "bench" / "x" / "short_osl64.json", 4, 250)
    errs = audit.check_bench_tokens(camp)
    assert len(errs) == 2
    assert any("short.json" in e and f"= {8 * osl}" in e for e in errs)
    assert any("short_osl64.json" in e and "= 256" in e for e in errs)


def test_audit_bench_tokens_ignore_non_bench_json(tmp_path):
    import json
    camp = tmp_path / "c"
    (camp / "bench").mkdir(parents=True)
    (camp / "bench" / "other.json").write_text(json.dumps({"rows": [1, 2]}))
    (camp / "bench" / "list.json").write_text("[1, 2]")
    assert audit.check_bench_tokens(camp) == []


def test_audit_bench_tokens_exemptions_are_frozen():
    # Only the pre-#22 8B files may be exempt. New results must count exactly: rerun, do not exempt.
    assert len(audit.TOKEN_COUNT_EXEMPT) == 8
    assert all(k.startswith("qwen3-8b-latency/bench/vllmbench/") for k in audit.TOKEN_COUNT_EXEMPT)
    assert all(v == "pre-#22 undercount" for v in audit.TOKEN_COUNT_EXEMPT.values())
    for k in audit.TOKEN_COUNT_EXEMPT:
        assert (ROOT / "campaigns" / k).exists(), k


@pytest.mark.parametrize("camp", sorted(p.name for p in (ROOT / "campaigns").iterdir() if (p / "bench").is_dir()))
def test_committed_bench_token_counts_are_exact(camp):
    assert audit.check_bench_tokens(ROOT / "campaigns" / camp) == []
