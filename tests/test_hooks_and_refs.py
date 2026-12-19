"""Tests for Claude Code mechanical hooks and the project-init reference hard gate."""
from __future__ import annotations

import json
from pathlib import Path

import yaml

from usmith.loop import hooks, lease, refs

ROOT = Path(__file__).resolve().parents[1]
CAMP = ROOT / "campaigns" / "qwen3-8b-latency"


def _make_mini_repo(tmp_path: Path) -> tuple[Path, Path]:
    (tmp_path / ".git").mkdir()
    camp = tmp_path / "campaigns" / "demo"
    camp.mkdir(parents=True)
    cfg = yaml.safe_load((CAMP / "campaign.yaml").read_text())
    cfg["name"] = "demo"
    cfg["engine"] = "engines.demo.engine"
    cfg["references"] = ["usmith/models/qwen3.py", "nkilib"]
    (camp / "campaign.yaml").write_text(yaml.safe_dump(cfg))
    (camp / "GOAL.md").write_text("# GOAL: demo\n")
    (camp / "STATUS.md").write_text("# STATUS: demo\nPhase 0\n")
    (tmp_path / "engines" / "demo" / "kernels").mkdir(parents=True)
    return tmp_path, camp


def test_project_init_reference_hard_gate_blocks_until_inspected(tmp_path):
    repo, camp = _make_mini_repo(tmp_path)
    target = repo / "engines" / "demo" / "kernels" / "mlp.py"

    # 1. Blocked before references are inspected
    code, msg = hooks.check_pre_edit({"tool_input": {"file_path": str(target)}}, repo_root=repo)
    assert code == 2 and "project-init reference gate" in msg and "nkilib" in msg

    # 2. Reading first reference unlocks only that reference
    hits = hooks.handle_post_inspect({"tool_input": {"file_path": str(repo / "usmith/models/qwen3.py")}},
                                     repo_root=repo)
    assert hits == ["demo:usmith/models/qwen3.py"]
    code, msg = hooks.check_pre_edit({"tool_input": {"file_path": str(target)}}, repo_root=repo)
    assert code == 2 and "nkilib" in msg and "qwen3.py" not in msg

    # 3. Inspecting second reference via Bash completes init_refs.json -> permanently unlocked
    hits2 = hooks.handle_post_inspect({"tool_input": {"command": "python -c 'import nkilib; print(nkilib.__file__)'"}},
                                      repo_root=repo)
    assert hits2 == ["demo:nkilib"]
    assert refs.pending(camp) == []
    code, msg = hooks.check_pre_edit({"tool_input": {"file_path": str(target)}}, repo_root=repo)
    assert code == 0 and msg == ""


def test_pre_edit_blocks_method_docs_but_not_hw_facts(tmp_path, monkeypatch):
    repo, _ = _make_mini_repo(tmp_path)
    monkeypatch.delenv("USMITH_ALLOW_METHOD_EDIT", raising=False)

    def code_for(rel):
        return hooks.check_pre_edit({"tool_input": {"file_path": str(repo / rel)}}, repo_root=repo)

    for rel in ("methodology/LOOP.md", "methodology/HARNESS.md", "methodology/sub/NEW.md"):
        code, msg = code_for(rel)
        assert code == 2 and "human-owned methodology" in msg, rel
    for rel in ("methodology/hw/trn2.md", "methodology/probe.py", "engines/x/NOTES.md", "README.md"):
        assert code_for(rel)[0] == 0, rel

    monkeypatch.setenv("USMITH_ALLOW_METHOD_EDIT", "1")
    assert code_for("methodology/LOOP.md")[0] == 0


def test_pre_edit_blocks_goal_campaign_yaml_and_site_packages(tmp_path, monkeypatch):
    repo, camp = _make_mini_repo(tmp_path)
    monkeypatch.delenv("USMITH_ALLOW_GOAL_EDIT", raising=False)

    for protected in (camp / "GOAL.md", camp / "campaign.yaml"):
        code, msg = hooks.check_pre_edit({"tool_input": {"file_path": str(protected)}}, repo_root=repo)
        assert code == 2 and "human-owned" in msg

    monkeypatch.setenv("USMITH_ALLOW_GOAL_EDIT", "1")
    code, _ = hooks.check_pre_edit({"tool_input": {"file_path": str(camp / "GOAL.md")}}, repo_root=repo)
    assert code == 0

    code, msg = hooks.check_pre_edit(
        {"tool_input": {"file_path": "/usr/lib/python3.12/site-packages/nkilib/mlp.py"}}, repo_root=repo
    )
    assert code == 2 and "site-packages" in msg


def test_pre_bash_blocks_unbracketed_pkill_and_enforces_lease(tmp_path, monkeypatch):
    repo, _ = _make_mini_repo(tmp_path)
    lf = tmp_path / "leases.json"

    code, msg = hooks.check_pre_bash({"tool_input": {"command": "pkill -f usmith-serve"}}, repo_root=repo)
    assert code == 2 and "bracket pattern" in msg

    code, _ = hooks.check_pre_bash({"tool_input": {"command": "pkill -f '[u]smith-serve'"}}, repo_root=repo)
    assert code == 0

    # Device command blocked when USMITH_REQUIRE_LEASE=1 and no lease exists
    monkeypatch.setenv("USMITH_REQUIRE_LEASE", "1")
    cmd = "NEURON_RT_VISIBLE_CORES=0-1 rust/usmith-serve/target/release/usmith-serve --executor nrt"
    code, msg = hooks.check_pre_bash({"tool_input": {"command": cmd}}, repo_root=repo, lease_file=lf)
    assert code == 2 and "lease" in msg

    # Acquiring lease on 0-1 unblocks it
    lease.acquire("agent1", "0-1", 8000, path=lf)
    code, _ = hooks.check_pre_bash({"tool_input": {"command": cmd}}, repo_root=repo, lease_file=lf)
    assert code == 0

    # Toy CPU run is never blocked even without a lease
    lf.unlink()
    code, _ = hooks.check_pre_bash(
        {"tool_input": {"command": "usmith-serve --toy --port 8000"}}, repo_root=repo, lease_file=lf
    )
    assert code == 0


def test_pre_bash_blocks_git_push_when_tactics_corrupt(tmp_path, monkeypatch):
    repo, camp = _make_mini_repo(tmp_path)
    monkeypatch.delenv("USMITH_SKIP_AUDIT", raising=False)
    # Duplicate tactic ID fails pre-push schema/tactics check
    (camp / "tactics.jsonl").write_text('{"id": 1, "direction": "a"}\n{"id": 1, "direction": "dup"}\n')
    code, msg = hooks.check_pre_bash({"tool_input": {"command": "git push origin main"}}, repo_root=repo)
    assert code == 2 and "audit failed" in msg

    # Branch deletes are allowed
    code, _ = hooks.check_pre_bash({"tool_input": {"command": "git push origin --delete old"}}, repo_root=repo)
    assert code == 0


def test_claude_settings_json_is_valid():
    cfg = json.loads((ROOT / ".claude" / "settings.json").read_text())
    assert "SessionStart" in cfg["hooks"]
    assert "PreToolUse" in cfg["hooks"]
    assert "PostToolUse" in cfg["hooks"]


def test_post_inspect_only_touches_active_campaign(tmp_path):
    repo, camp = _make_mini_repo(tmp_path)
    # Add an archived sibling campaign sharing the same references
    archived = repo / "campaigns" / "a_archived"
    archived.mkdir(parents=True)
    (archived / "campaign.yaml").write_text((camp / "campaign.yaml").read_text())
    (archived / "STATUS.md").write_text("# STATUS: archived\n\nPhase: Done\n")

    hits = hooks.handle_post_inspect({"tool_input": {"file_path": str(repo / "usmith/models/qwen3.py")}},
                                     repo_root=repo)
    assert hits == ["demo:usmith/models/qwen3.py"]
    assert (camp / refs.INIT_REFS_FILE).exists()
    assert not (archived / refs.INIT_REFS_FILE).exists()


def test_refs_matches_split_cd_shell_command():
    cmd = "cd /tmp/venv/site-packages/transformers/models/gemma3 && sed -n 1,50p modeling_gemma3.py"
    assert refs.matches_ref("transformers/models/gemma3/modeling_gemma3.py", cmd)


def test_post_inspect_ignores_pip_install_and_git_commands(tmp_path):
    repo, camp = _make_mini_repo(tmp_path)
    assert hooks.handle_post_inspect({"tool_input": {"command": "pip install nkilib"}}, repo_root=repo) == []
    assert hooks.handle_post_inspect({"tool_input": {"command": "git commit -m 'touch nkilib'"}}, repo_root=repo) == []
    assert not (camp / refs.INIT_REFS_FILE).exists()


def test_detect_campaign_explicit_selection_and_ambiguous_orient(tmp_path, monkeypatch):
    from usmith.loop import orient

    repo, c1 = _make_mini_repo(tmp_path)
    monkeypatch.delenv("USMITH_CAMPAIGN", raising=False)
    # Single active campaign resolves automatically
    picked = orient.detect_campaign(repo)
    assert picked is not None and picked.name == "demo"

    # Second active campaign makes detection ambiguous -> returns None instead of guessing
    c2 = repo / "campaigns" / "z_second"
    c2.mkdir(parents=True)
    (c2 / "campaign.yaml").write_text((c1 / "campaign.yaml").read_text().replace("demo", "z_second"))
    (c2 / "STATUS.md").write_text("# STATUS: z_second\n")
    assert orient.detect_campaign(repo) is None

    # Session-start hook lists both campaigns and tells the agent to set .usmith/active
    code, msg = hooks.handle_session_start({}, repo_root=repo)
    assert code == 0 and "demo" in msg and "z_second" in msg and ".usmith/active" in msg

    # .usmith/active disambiguates
    (repo / ".usmith").mkdir()
    (repo / ".usmith" / "active").write_text("demo\n")
    picked = orient.detect_campaign(repo)
    assert picked is not None and picked.name == "demo"

    # USMITH_CAMPAIGN env var overrides .usmith/active
    monkeypatch.setenv("USMITH_CAMPAIGN", "z_second")
    picked = orient.detect_campaign(repo)
    assert picked is not None and picked.name == "z_second"


def test_pre_push_audits_every_changed_active_campaign(tmp_path, monkeypatch):
    import subprocess

    monkeypatch.delenv("USMITH_CAMPAIGN", raising=False)
    repo = tmp_path / "gitrepo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "t@t"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True)

    cfg_base = yaml.safe_load((CAMP / "campaign.yaml").read_text())
    for name in ("a_clean", "z_broken"):
        c = repo / "campaigns" / name
        c.mkdir(parents=True)
        (c / "campaign.yaml").write_text(yaml.safe_dump({**cfg_base, "name": name}))
        (c / "STATUS.md").write_text(f"# STATUS: {name}\n")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "base"], cwd=repo, check=True)

    # Feature branch touches BOTH active campaigns (simulating a harness merge), with z_broken invalid
    subprocess.run(["git", "checkout", "-q", "-b", "feat"], cwd=repo, check=True)
    (repo / "campaigns" / "a_clean" / "STATUS.md").write_text("# STATUS: a_clean\nupdated\n")
    (repo / "campaigns" / "z_broken" / "tactics.jsonl").write_text(  # ids must run 1..N
        json.dumps({"id": 2, "direction": "x", "category": "kernel", "outcome": "kept"}) + "\n"
    )
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "touch both"], cwd=repo, check=True)

    # Even with no .usmith/active set, pre-push audits z_broken and blocks the push
    code, msg = hooks.check_pre_bash({"tool_input": {"command": "git push origin feat"}}, repo_root=repo)
    assert code == 2 and "z_broken" in msg


def test_post_inspect_records_matching_campaign_when_multiple_active(tmp_path, monkeypatch):
    from usmith.loop import orient

    monkeypatch.delenv("USMITH_CAMPAIGN", raising=False)
    repo, c1 = _make_mini_repo(tmp_path)  # demo: declares references ["usmith/models/qwen3.py", "nkilib"]
    c2 = repo / "campaigns" / "z_no_refs"
    c2.mkdir(parents=True)
    cfg2 = yaml.safe_load((c1 / "campaign.yaml").read_text())
    cfg2["name"] = "z_no_refs"
    cfg2["references"] = []
    (c2 / "campaign.yaml").write_text(yaml.safe_dump(cfg2))
    (c2 / "STATUS.md").write_text("# STATUS: z_no_refs\n")

    # Two active campaigns, none set explicitly -> detect_campaign is None
    assert orient.detect_campaign(repo) is None

    # Engine edit for demo is still blocked until its references are inspected
    eng = repo / "engines" / "demo" / "model.py"
    code, msg = hooks.check_pre_edit({"tool_input": {"file_path": str(eng)}}, repo_root=repo)
    assert code == 2 and "demo" in msg

    # Reading references auto-records into demo even when detect_campaign() is None, leaving z_no_refs untouched
    hits1 = hooks.handle_post_inspect({"tool_input": {"file_path": "/opt/nkilib/moe.py"}}, repo_root=repo)
    hits2 = hooks.handle_post_inspect({"tool_input": {"file_path": "usmith/models/qwen3.py"}}, repo_root=repo)
    assert hits1 == ["demo:nkilib"]
    assert hits2 == ["demo:usmith/models/qwen3.py"]
    assert not (c2 / refs.INIT_REFS_FILE).exists()

    # Engine edit is now unblocked
    code, _ = hooks.check_pre_edit({"tool_input": {"file_path": str(eng)}}, repo_root=repo)
    assert code == 0
