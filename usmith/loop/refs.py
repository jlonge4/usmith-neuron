"""Project-init reference-implementation tracking (`init_refs.json`).

Each campaign can declare ``references:`` in ``campaign.yaml`` (local paths or
library/module names such as ``nkilib``, ``vllm_neuron``, ``transformers``
modeling files, or ``usmith/kernels/reference.py``). Before an agent edits any
file under ``engines/<engine>/``, the project-init hook verifies every declared
reference has been inspected and recorded in ``<campaign>/init_refs.json``.

Once recorded, the gate stays satisfied for that campaign across all later
sessions and compactions.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
from pathlib import Path

from ..schemas import CampaignConfig, InitRefsReceipt

INIT_REFS_FILE = "init_refs.json"


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _norm(s: str) -> str:
    return s.replace("\\", "/").strip()


def matches_ref(ref: str, target: str) -> bool:
    """True if ``target`` (a read path or shell command) inspects ``ref``."""
    r = _norm(ref).lower()
    t = _norm(target).lower()
    if not r or not t:
        return False
    if r in t:
        return True
    # Also match module dot-form <-> slash-form (e.g. transformers.models.qwen3 <-> transformers/models/qwen3).
    if "." in r and "/" not in r and not r.endswith(".py") and r.replace(".", "/") in t:
        return True
    if "/" in r:
        stem = r.removesuffix(".py").replace("/", ".")
        if stem in t:
            return True
        # Also match split shell commands like `cd .../dir && sed -n ... file.py`
        parent, _, fname = r.rpartition("/")
        if parent and fname and parent in t and fname in t:
            return True
    return False


def declared(campaign: str | Path) -> list[str]:
    cfg_path = Path(campaign) / "campaign.yaml"
    if not cfg_path.exists():
        return []
    return list(CampaignConfig.from_yaml(cfg_path).references)


def status(campaign: str | Path) -> dict:
    camp = Path(campaign)
    refs = declared(camp)
    receipt = InitRefsReceipt.load(camp / INIT_REFS_FILE)
    pend = [r for r in refs if r not in receipt.reviewed]
    return {
        "campaign": str(camp),
        "declared": refs,
        "reviewed": dict(receipt.reviewed),
        "pending": pend,
        "ok": len(pend) == 0,
    }


def pending(campaign: str | Path) -> list[str]:
    return status(campaign)["pending"]


def mark(campaign: str | Path, refs: list[str], source: str = "manual") -> list[str]:
    camp = Path(campaign)
    receipt = InitRefsReceipt.load(camp / INIT_REFS_FILE)
    added = []
    ts = _now()
    for r in refs:
        if r not in receipt.reviewed:
            receipt.reviewed[r] = f"{ts} ({source})"
            added.append(r)
    if added:
        receipt.save(camp / INIT_REFS_FILE)
    return added


def record_inspection(campaign: str | Path, target: str) -> list[str]:
    """If ``target`` matches any pending reference for ``campaign``, record it."""
    pend = pending(campaign)
    hits = [r for r in pend if matches_ref(r, target)]
    if not hits:
        return []
    return mark(campaign, hits, source=target[:120])


def campaigns_for_engine_path(repo_root: str | Path, file_path: str | Path) -> list[Path]:
    """Return campaign dirs whose ``engine`` package matches ``engines/<pkg>/...``."""
    root = Path(repo_root).resolve()
    p = Path(file_path)
    try:
        rel = p.resolve().relative_to(root) if p.is_absolute() else p
    except ValueError:
        return []
    parts = rel.parts
    if len(parts) < 2 or parts[0] != "engines":
        return []
    pkg_prefix = f"engines.{parts[1]}"
    out = []
    cdir = root / "campaigns"
    if not cdir.exists():
        return []
    for cfg_path in sorted(cdir.glob("*/campaign.yaml")):
        try:
            cfg = CampaignConfig.from_yaml(cfg_path)
        except (OSError, ValueError, TypeError):
            continue
        if cfg.engine == pkg_prefix or cfg.engine.startswith(pkg_prefix + "."):
            out.append(cfg_path.parent)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="usmith refs", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    st = sub.add_parser("status")
    st.add_argument("campaign")
    mk = sub.add_parser("mark")
    mk.add_argument("campaign")
    mk.add_argument("refs", nargs="*", help="reference entries to mark reviewed (or --all)")
    mk.add_argument("--all", action="store_true")
    mk.add_argument("--source", default="manual")
    a = ap.parse_args(argv)
    if a.cmd == "status":
        s = status(a.campaign)
        print(json.dumps(s, indent=2))
        sys.exit(0 if s["ok"] else 1)
    targets = declared(a.campaign) if a.all else a.refs
    if not targets:
        print("specify reference names or --all", file=sys.stderr)
        sys.exit(1)
    added = mark(a.campaign, targets, source=a.source)
    print(json.dumps({"marked": added, "pending": pending(a.campaign)}, indent=2))
    return 0


if __name__ == "__main__":
    main()
