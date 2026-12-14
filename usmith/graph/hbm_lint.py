"""Static HBM-pair lint for LNC1 TP kernels.

At LNC1 two physical cores (an HBM pair) share one ``nl.shared_hbm`` buffer for
the same NEFF tensor. A tensor that both ranks write is therefore a race the
simulator cannot see (it runs each rank in its own process). That was the
Qwen3-8B TP4 nondeterminism (TACTICS T15, issue #1).

Rule: an engine kernel must allocate writable buffers as private ``nl.hbm``.
A call into a library kernel that allocates ``nl.shared_hbm`` internally must
run inside ``private_shared_hbm()`` (which maps the kind to ``nl.hbm`` for the
trace). A line may opt out with ``# hbm-lint: allowed`` for a collective that
genuinely needs the shared pair buffer.
"""
from __future__ import annotations

import ast
from pathlib import Path

PRIVATE_CONTEXT = ("_private_shared_hbm", "private_shared_hbm")


def _private_ranges(tree: ast.AST) -> list[tuple[int, int]]:
    spans = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.With):
            continue
        for item in node.items:
            call = item.context_expr
            fn = getattr(call, "func", call)
            name = getattr(fn, "id", None) or getattr(fn, "attr", None)
            if name in PRIVATE_CONTEXT:
                spans.append((node.lineno, node.end_lineno or node.lineno))
    return spans


def violations(source: str, filename: str = "<source>") -> list[str]:
    """Every ``nl.shared_hbm`` use outside a private context, one message per line."""
    tree = ast.parse(source, filename=filename)
    spans = _private_ranges(tree)
    allowed = {i for i, line in enumerate(source.splitlines(), 1) if "hbm-lint: allowed" in line}
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "shared_hbm":
            line = node.lineno
            if any(a <= line <= b for a, b in spans) or line in allowed:
                continue
            out.append(f"{filename}:{line}: writable nl.shared_hbm buffer outside private_shared_hbm(); "
                       f"two LNC1 ranks of an HBM pair would race (use nl.hbm, or annotate a collective)")
    return sorted(set(out))


def check_file(path: str | Path) -> list[str]:
    p = Path(path)
    return violations(p.read_text(), str(p))


def check_tree(paths) -> list[str]:
    out = []
    for p in paths:
        out.extend(check_file(p))
    return out
