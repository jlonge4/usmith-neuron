"""Static lint for NKI ISA calls the device compiler rejects but the NKI CPU simulator accepts.

Rule ``tt-divide``: ``nisa.tensor_tensor(..., op=nl.divide)`` is integer-only on device (neuronx-cc:
"tensor_tensor: op=divide is only supported on integer tiles ... Multiply by the reciprocal of the divisor
instead"), while ``nki.simulate`` computes it on float tiles. Use ``nisa.reciprocal`` and ``nl.multiply``.
Opt out on a line with ``# isa-lint: allowed`` (an integer tile).
"""
from __future__ import annotations

import ast
from pathlib import Path

ALLOW = "isa-lint: allowed"


def _attr(node: ast.AST | None) -> str | None:
    """``nl.divide`` / ``nki.language.divide`` / ``divide`` -> ``divide``."""
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Name):
        return node.id
    return None


def _op_arg(call: ast.Call, pos: int) -> ast.AST | None:
    for kw in call.keywords:
        if kw.arg == "op":
            return kw.value
    return call.args[pos] if len(call.args) > pos else None


def violations(source: str, filename: str = "<source>") -> list[str]:
    tree = ast.parse(source, filename=filename)
    lines = source.splitlines()
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or _attr(node.func) != "tensor_tensor":
            continue
        # tensor_tensor(dst, data1, data2, op)
        if _attr(_op_arg(node, 3)) != "divide":
            continue
        span = lines[node.lineno - 1:(node.end_lineno or node.lineno)]
        if any(ALLOW in ln for ln in span):
            continue
        out.append(f"{filename}:{node.lineno}: tensor_tensor op=divide is integer-only on device (the simulator "
                   f"accepts it on float tiles): use nisa.reciprocal + nl.multiply, or annotate `# {ALLOW}`")
    return out


def check_file(path: str | Path) -> list[str]:
    p = Path(path)
    return violations(p.read_text(), str(p))
