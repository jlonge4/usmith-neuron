"""Static lint for NKI ISA calls the device compiler rejects but the NKI CPU simulator accepts.

Rule ``tt-divide``: ``nisa.tensor_tensor(..., op=nl.divide)`` is integer-only on device (neuronx-cc:
"tensor_tensor: op=divide is only supported on integer tiles ... Multiply by the reciprocal of the divisor
instead"), while ``nki.simulate`` computes it on float tiles. Use ``nisa.reciprocal`` and ``nl.multiply``.
Opt out on a line with ``# isa-lint: allowed`` (an integer tile).

Rule ``ts-bf16-operand``: a tile ``operand0`` / ``operand1`` of ``nisa.tensor_scalar``,
``tensor_scalar_reduce`` or ``scalar_tensor_tensor`` must be float32 on device (neuronx-cc: "a tile operand0
of an arithmetic tensor_scalar must be float32, got bfloat16, because the engines compute it in float32");
the simulator accepts bf16. Detected for operands whose tile (a name or ``obj.attr``) is allocated in the
same file with ``nl.ndarray(..., dtype=<bf16>)``.

Rule ``mm-implicit-accumulate``: ``nisa.nc_matmul`` whose ``dst`` is a slice or access pattern of a PSUM tile
(``ps[0:P, a:b]``, ``ps.ap(...)``) must pass ``accumulate`` explicitly. With the default (None) the compiler infers
"first write to the tile overwrites, later writes accumulate", so matmuls into separate column ranges of one
tile add onto uninitialized PSUM on device; the simulator's PSUM starts at zero and hides it (dsv41 bf5609e:
the decode rollout lost all accuracy).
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


TS_OPS = {"tensor_scalar": 3, "tensor_scalar_reduce": 3, "scalar_tensor_tensor": None}


def _ndarray_dtypes(tree: ast.AST) -> list[tuple[int, int, str, bool]]:
    """(function start line, assignment line, name, is_bf16) for each ``X = nl.ndarray(..., dtype=...)``;
    ``self.X`` counts file-wide (function start 0)."""
    alias = {"bfloat16"}
    for node in ast.walk(tree):  # bf = nl.bfloat16
        if isinstance(node, ast.Assign) and _attr(node.value) in alias:
            alias |= {_attr(t) for t in node.targets if _attr(t)}
    out = []
    funcs = [f for f in ast.walk(tree) if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))]
    for f in funcs:
        for node in ast.walk(f):
            if not (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
                    and _attr(node.value.func) == "ndarray"):
                continue
            dt = next((kw.value for kw in node.value.keywords if kw.arg == "dtype"), None)
            for t in node.targets:
                if name := _attr(t):
                    out.append((0 if isinstance(t, ast.Attribute) else f.lineno, node.lineno, name, _attr(dt) in alias))
    return out


def _is_bf16(decls, func_line: int, line: int, name: str) -> bool:
    """The latest allocation of ``name`` before ``line`` in the same function (or a ``self.`` attribute)."""
    cand = [d for d in decls if d[2] == name and d[0] in (func_line, 0) and d[1] <= line]
    return bool(cand) and max(cand, key=lambda d: (d[0] == func_line, d[1]))[3]


def _root(node: ast.AST) -> str | None:
    while isinstance(node, ast.Subscript) or (isinstance(node, ast.Call) and _attr(node.func) == "ap"):
        if isinstance(node, ast.Subscript):
            node = node.value
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            node = node.func.value
        else:
            break
    return _attr(node)


def violations(source: str, filename: str = "<source>") -> list[str]:
    tree = ast.parse(source, filename=filename)
    lines = source.splitlines()
    out = []
    decls = _ndarray_dtypes(tree)
    owner = {}
    for f in ast.walk(tree):
        if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for n_ in ast.walk(f):
                owner[id(n_)] = f.lineno  # innermost function wins (walk visits outer first)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and (fn := _attr(node.func) or "") in TS_OPS:
            ops = [kw.value for kw in node.keywords if kw.arg in ("operand0", "operand1")]
            pos = TS_OPS[fn]
            if pos is not None and len(node.args) > pos:
                ops.append(node.args[pos])
            fl = owner.get(id(node), -1)
            bad = [r for r in map(_root, ops) if r and _is_bf16(decls, fl, node.lineno, r)]
            span = lines[node.lineno - 1:(node.end_lineno or node.lineno)]
            if bad and not any(ALLOW in ln for ln in span):
                out.append(f"{filename}:{node.lineno}: {_attr(node.func)} tile operand {bad[0]!r} is bf16: the device "
                           f"computes tensor_scalar operands in float32 and rejects it (the simulator accepts it); "
                           f"use a float32 tile, or annotate `# {ALLOW}`")
            continue
        if isinstance(node, ast.Call) and _attr(node.func) == "nc_matmul":
            dst = next((kw.value for kw in node.keywords if kw.arg == "dst"), node.args[0] if node.args else None)
            sliced = isinstance(dst, ast.Subscript) or (isinstance(dst, ast.Call) and _attr(dst.func) == "ap")
            span = lines[node.lineno - 1:(node.end_lineno or node.lineno)]
            if sliced and not any(kw.arg == "accumulate" for kw in node.keywords) and not any(ALLOW in ln for ln in span):
                out.append(f"{filename}:{node.lineno}: nc_matmul into a slice of a PSUM tile without an explicit "
                           f"accumulate: the compiler infers accumulate per tile, so a later write to other columns "
                           f"adds onto uninitialized PSUM on device (the simulator starts PSUM at zero); pass "
                           f"accumulate=..., or annotate `# {ALLOW}`")
            continue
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
