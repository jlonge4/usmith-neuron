"""Static DMA-count and short-row lint for NKI kernels (CPU-checkable).

Catches two recurring Trainium performance cliffs before burning device time:
1. Excessive DMA count inside a kernel/layer (e.g. 1,536 small DMAs at ~2 us
   fixed cost each, or DeltaNet's per-head loops at B=8). Pass ``--campaign``
   and/or ``--dim bsz=8 --dim hv=4`` to bind runtime loop parameters.
2. Short contiguous DMA rows (< 512 B) on **bulk transfers** (>= 64 KiB total
   bytes moved by the site). Small scalar/index loads (2–4 B) are ignored so
   routing/index metadata never causes false positives.

Opt out on a line with ``# dma-lint: allowed``. Prefer a budget, which keeps the check:
``# dma-lint: budget=N`` on a DMA line accepts that site while its static count is <= N: it leaves
the per-function total and waives the repeated-small-transfer case (many calls, each below the bulk
cutoff), but a single call that is itself a bulk transfer with short rows still fails. On a ``def``
line it replaces the per-function limit with N. A budget whose loop bounds are unresolved still warns, so bind them with ``--dim``.

Runtime loop bounds can live next to the kernels: a ``lint_dims.json`` (``{"NAME": int}``) in a
linted file's directory or any parent up to the repository root is merged in (nearest file wins
per name; ``--dim`` and ``--campaign`` win over files). Put it in an engine (or its kernels)
directory, never at the repository root, where it would bind same-named variables in every engine.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from ..hw import TRN2_LNC1, Hardware, get_hardware
from . import hbm_lint, isa_lint

DMA_FUNCS = {"dma_copy", "dma_transpose", "load", "store"}
RANGE_FUNCS = {"range", "affine_range", "sequential_range", "static_range"}
DTYPE_BYTES = {
    "bfloat16": 2, "bf16": 2, "float16": 2, "fp16": 2,
    "float32": 4, "fp32": 4, "int32": 4, "uint32": 4,
    "float8_e4m3": 1, "float8_e5m2": 1, "fp8": 1, "int8": 1, "uint8": 1,
}


def _thresholds(hw: Hardware | None, max_dmas: int | None, min_row_bytes: int | None,
                min_bulk_bytes: int | None) -> tuple[int, int, int]:
    profile = hw or TRN2_LNC1
    return (
        profile.max_static_dmas if max_dmas is None else max_dmas,
        profile.min_dma_row_bytes if min_row_bytes is None else min_row_bytes,
        profile.min_dma_bulk_bytes if min_bulk_bytes is None else min_bulk_bytes,
    )

BUDGET_RE = re.compile(r"dma-lint:\s*budget\s*=\s*(\d+)")


def _annotations(source: str) -> tuple[set[int], dict[int, int]]:
    """(lines with ``dma-lint: allowed``, {line: budget} for ``dma-lint: budget=N``)."""
    allowed: set[int] = set()
    budgets: dict[int, int] = {}
    for i, line in enumerate(source.splitlines(), 1):
        if "dma-lint: allowed" in line:
            allowed.add(i)
        m = BUDGET_RE.search(line)
        if m:
            budgets[i] = int(m.group(1))
    return allowed, budgets


@dataclass
class DmaSite:
    func: str
    line: int
    op: str
    count: int
    row_bytes: int | None = None
    total_bytes: int | None = None


@dataclass
class DmaReport:
    filename: str
    sites: list[DmaSite] = field(default_factory=list)
    counts_by_func: dict[str, int] = field(default_factory=dict)
    violations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _eval_int(node: ast.AST | None, env: dict[str, int]) -> int | None:
    if node is None:
        return None
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.Name) and node.id in env:
        return env[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        v = _eval_int(node.operand, env)
        return -v if v is not None else None
    if isinstance(node, ast.BinOp):
        a, b = _eval_int(node.left, env), _eval_int(node.right, env)
        if a is None or b is None:
            return None
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        if isinstance(node.op, ast.FloorDiv) and b != 0:
            return a // b
    return None


def _collect_consts(stmts: list[ast.stmt], base: dict[str, int] | None = None) -> dict[str, int]:
    env = dict(base or {})
    for s in stmts:
        if isinstance(s, ast.Assign) and len(s.targets) == 1:
            t = s.targets[0]
            if isinstance(t, ast.Name):
                v = _eval_int(s.value, env)
                if v is not None:
                    env[t.id] = v
            elif isinstance(t, ast.Tuple) and isinstance(s.value, ast.Tuple) and len(t.elts) == len(s.value.elts):
                for te, ve in zip(t.elts, s.value.elts):
                    if isinstance(te, ast.Name):
                        v = _eval_int(ve, env)
                        if v is not None:
                            env[te.id] = v
    return env


def _call_name(call: ast.Call) -> str | None:
    fn = call.func
    if isinstance(fn, ast.Attribute):
        return fn.attr
    if isinstance(fn, ast.Name):
        return fn.id
    return None


def _unbound_names(nodes: Sequence[ast.AST], env: dict[str, int]) -> tuple[str, ...]:
    """Identifier names inside range arguments that are not yet bound in ``env``."""
    names: list[str] = []
    for root in nodes:
        for sub in ast.walk(root):
            if isinstance(sub, ast.Call):
                # Do not treat the callee name itself (e.g. `len`, `max`) as a dimension variable
                continue
            if isinstance(sub, ast.Name) and sub.id not in env and sub.id not in names:
                names.append(sub.id)
    # Exclude names that only appear as call targets or attribute bases (e.g. `nl` in `nl.x`)
    skip: set[str] = set()
    for root in nodes:
        for sub in ast.walk(root):
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name):
                skip.add(sub.func.id)
            elif isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name):
                skip.add(sub.value.id)
    return tuple(n for n in names if n not in skip)


def _range_count(iter_node: ast.AST, env: dict[str, int]) -> tuple[int, str | None, tuple[str, ...]]:
    """Return ``(trip_count, unresolved_expr, unbound_vars)``. ``unresolved_expr`` is None when statically known."""
    if not isinstance(iter_node, ast.Call) or _call_name(iter_node) not in RANGE_FUNCS:
        return 1, ast.unparse(iter_node), _unbound_names([iter_node], env)
    args = iter_node.args
    if len(args) == 1:
        hi = _eval_int(args[0], env)
        return (max(1, hi), None, ()) if hi is not None else (1, ast.unparse(args[0]), _unbound_names(args, env))
    if len(args) >= 2:
        lo, hi = _eval_int(args[0], env), _eval_int(args[1], env)
        step = _eval_int(args[2], env) if len(args) >= 3 else 1
        if lo is not None and hi is not None and step and step > 0:
            return max(1, (hi - lo + step - 1) // step), None, ()
        return 1, ast.unparse(iter_node), _unbound_names(args, env)
    return 1, ast.unparse(iter_node), ()


def _dtype_bytes(node: ast.AST | None) -> int | None:
    if node is None:
        return None
    name = node.attr if isinstance(node, ast.Attribute) else (node.id if isinstance(node, ast.Name) else None)
    if name in DTYPE_BYTES:
        return DTYPE_BYTES[name]
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return DTYPE_BYTES.get(node.value)
    return None


def _collect_tile_info(stmts: list[ast.stmt], env: dict[str, int]) -> dict[str, tuple[int, int]]:
    """Map local variable names allocated via ``nl.ndarray(shape, dtype=...)`` to (row_bytes, total_bytes)."""
    info: dict[str, tuple[int, int]] = {}
    for node in ast.walk(ast.Module(body=stmts, type_ignores=[])):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            continue
        val = node.value
        if not isinstance(val, ast.Call) or _call_name(val) not in ("ndarray", "zeros", "empty"):
            continue
        shape_node = val.args[0] if val.args else next((k.value for k in val.keywords if k.arg == "shape"), None)
        dtype_node = val.args[1] if len(val.args) > 1 else next((k.value for k in val.keywords if k.arg == "dtype"), None)
        if not isinstance(shape_node, (ast.Tuple, ast.List)) or not shape_node.elts:
            continue
        raw_dims = [_eval_int(e, env) for e in shape_node.elts]
        if any(d is None or d <= 0 for d in raw_dims):
            continue
        dims = [d for d in raw_dims if d is not None]
        bpe = _dtype_bytes(dtype_node) or 2
        row_b = dims[-1] * bpe
        tot_b = math.prod(dims) * bpe
        info[node.targets[0].id] = (row_b, tot_b)
    return info


def _infer_call_transfer(call: ast.Call, tile_info: dict[str, tuple[int, int]],
                         env: dict[str, int]) -> tuple[int | None, int | None]:
    """Estimate (row_bytes, single_call_bytes) of a DMA call from its dst/src operand shapes."""
    candidates: list[ast.AST] = list(call.args[:2])
    for kw in call.keywords:
        if kw.arg in ("dst", "src"):
            candidates.append(kw.value)
    best_row: int | None = None
    best_tot: int | None = None
    for expr in candidates:
        if isinstance(expr, ast.Name) and expr.id in tile_info:
            rb, tb = tile_info[expr.id]
            if best_row is None or rb < best_row:
                best_row, best_tot = rb, tb
        elif isinstance(expr, ast.Subscript) and isinstance(expr.value, ast.Name) and expr.value.id in tile_info:
            rb, tb = tile_info[expr.value.id]
            sl = expr.slice
            last = sl.elts[-1] if isinstance(sl, ast.Tuple) and sl.elts else sl
            if isinstance(last, ast.Slice):
                lo = _eval_int(last.lower, env) or 0
                hi = _eval_int(last.upper, env)
                if hi is not None and hi > lo:
                    # Shrink trailing row bytes proportionally
                    bpe = 2
                    rb = (hi - lo) * bpe
            if best_row is None or rb < best_row:
                best_row, best_tot = rb, tb
    return best_row, best_tot


def _walk_func(node: ast.FunctionDef | ast.AsyncFunctionDef, filename: str,
               mod_env: dict[str, int], allowed: set[int], rep: DmaReport,
               max_dmas: int, min_row_bytes: int, min_bulk_bytes: int,
               budgets: dict[int, int] | None = None) -> None:
    budgets = budgets or {}
    fn_env = _collect_consts(node.body, mod_env)
    tile_info = _collect_tile_info(node.body, fn_env)
    fn_total = 0

    def walk_block(stmts: list[ast.stmt], mult: int,
                   unresolved: tuple[tuple[int, str, tuple[str, ...]], ...] = ()) -> None:
        nonlocal fn_total
        for s in stmts:
            if isinstance(s, ast.For):
                n_iter, unk, uv = _range_count(s.iter, fn_env)
                next_unk = (*unresolved, (s.lineno, unk, uv)) if (unk and s.lineno not in allowed) else unresolved
                walk_block(s.body, mult * n_iter, next_unk)
                walk_block(s.orelse, mult, unresolved)
            elif isinstance(s, (ast.If, ast.With)):
                walk_block(s.body, mult, unresolved)
                if isinstance(s, ast.If):
                    walk_block(s.orelse, mult, unresolved)
            else:
                for sub in ast.walk(s):
                    if not isinstance(sub, ast.Call):
                        continue
                    op = _call_name(sub)
                    if op not in DMA_FUNCS or sub.lineno in allowed or node.lineno in allowed:
                        continue
                    rb, single_tb = _infer_call_transfer(sub, tile_info, fn_env)
                    tot_b = (single_tb * mult) if single_tb is not None else None
                    rep.sites.append(DmaSite(node.name, sub.lineno, op, mult, rb, tot_b))
                    budget = budgets.get(sub.lineno)
                    if budget is None:
                        fn_total += mult
                    elif not unresolved and mult > budget:
                        rep.violations.append(
                            f"{filename}:{sub.lineno}: {node.name}: {op} runs ~{mult} times per call "
                            f"(> its `dma-lint: budget={budget}`)"
                        )
                    for loop_line, expr, uv in unresolved:
                        if uv:
                            bind_hint = "bind with " + " ".join(f"`--dim {v}=<N>`" for v in uv) + " or "
                        else:
                            bind_hint = ""
                        msg = (
                            f"{filename}:{loop_line}: {node.name}: DMA inside loop with unresolved bound "
                            f"`{expr}` (count unknown; {bind_hint}annotate `# dma-lint: allowed`)"
                        )
                        if msg not in rep.warnings:
                            rep.warnings.append(msg)
                    if rb is not None and rb < min_row_bytes and tot_b is not None and tot_b >= min_bulk_bytes:
                        repeated_small = mult > 1 and single_tb is not None and single_tb < min_bulk_bytes
                        if budget is not None and repeated_small:
                            continue  # the budget bounds the call count; a bulk call with short rows still fails
                        if repeated_small:
                            # many small calls, not one bulk transfer: the cost is the per-DMA fixed cost
                            what = (f"repeated small transfer (~{mult} calls x {single_tb} B = "
                                    f"{tot_b // 1024} KiB)")
                            fix = "batch the calls into one DMA, or annotate `# dma-lint: budget=N`"
                        else:
                            what = f"bulk transfer ({tot_b // 1024} KiB)"
                            fix = "coalesce rows or annotate `# dma-lint: allowed`"
                        rep.violations.append(
                            f"{filename}:{sub.lineno}: {node.name}: {op} {what} "
                            f"uses ~{rb} B contiguous rows (< {min_row_bytes} B threshold; {fix})"
                        )

    walk_block(node.body, 1)
    if fn_total:
        rep.counts_by_func[node.name] = fn_total
    fn_limit = budgets.get(node.lineno, max_dmas)
    if fn_total > fn_limit and node.lineno not in allowed:
        what = f"`dma-lint: budget={fn_limit}`" if node.lineno in budgets else f"{fn_limit} limit"
        rep.violations.append(
            f"{filename}:{node.lineno}: {node.name}: ~{fn_total} static DMAs (> {what}; "
            "high per-DMA fixed cost; batch/coalesce or annotate `# dma-lint: allowed`)"
        )


def dims_from_campaign(campaign: str | Path) -> dict[str, int]:
    """Derive runtime loop-bound defaults (batch, chunk) from campaign.yaml."""
    from ..schemas import CampaignConfig

    cfg = CampaignConfig.from_yaml(Path(campaign) / "campaign.yaml")
    max_b = max(cfg.buckets.decode)
    max_c = max(cfg.buckets.prefill)
    return {"B": max_b, "bsz": max_b, "batch": max_b, "C": max_c, "chunk": max_c}


DIMS_FILE = "lint_dims.json"


def dims_from_files(path: str | Path) -> dict[str, int]:
    """Merge ``lint_dims.json`` files from ``path``'s directory up to the repository root (the first
    directory holding ``.git``) or the filesystem root; the nearest file wins per name. Raises on a
    file that is not a JSON object of integers (a bound that cannot be read must not pass silently)."""
    p = Path(path).resolve()
    d = p if p.is_dir() else p.parent
    found: list[Path] = []
    while True:
        f = d / DIMS_FILE
        if f.is_file():
            found.append(f)
        if (d / ".git").exists() or d.parent == d:
            break
        d = d.parent
    dims: dict[str, int] = {}
    for f in reversed(found):  # farthest first, so nearer files override
        data = json.loads(f.read_text())
        if not isinstance(data, dict) or not all(
                isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool) for k, v in data.items()):
            raise ValueError(f"{f}: expected a JSON object of NAME: int loop bounds")
        dims.update(data)
    return dims


def analyze(source: str, filename: str = "<source>", *, hw: Hardware | None = None,
            max_dmas: int | None = None, min_row_bytes: int | None = None,
            min_bulk_bytes: int | None = None, dims: dict[str, int] | None = None) -> DmaReport:
    lim_dmas, lim_row, lim_bulk = _thresholds(hw, max_dmas, min_row_bytes, min_bulk_bytes)
    tree = ast.parse(source, filename=filename)
    allowed, budgets = _annotations(source)
    mod_env = _collect_consts(tree.body, dims)
    rep = DmaReport(filename=filename)

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _walk_func(node, filename, mod_env, allowed, rep, lim_dmas, lim_row, lim_bulk, budgets)
    return rep


def violations(source: str, filename: str = "<source>", *, hw: Hardware | None = None,
               max_dmas: int | None = None, min_row_bytes: int | None = None,
               min_bulk_bytes: int | None = None, dims: dict[str, int] | None = None) -> list[str]:
    return analyze(source, filename, hw=hw, max_dmas=max_dmas, min_row_bytes=min_row_bytes,
                   min_bulk_bytes=min_bulk_bytes, dims=dims).violations


def check_file(path: str | Path, *, hw: Hardware | None = None, max_dmas: int | None = None,
               min_row_bytes: int | None = None, min_bulk_bytes: int | None = None,
               dims: dict[str, int] | None = None) -> list[str]:
    p = Path(path)
    return violations(p.read_text(), str(p), hw=hw, max_dmas=max_dmas, min_row_bytes=min_row_bytes,
                      min_bulk_bytes=min_bulk_bytes, dims=dims)


def inspect_paths(paths: list[str | Path], *, hw: Hardware | None = None, max_dmas: int | None = None,
                  min_row_bytes: int | None = None, min_bulk_bytes: int | None = None,
                  dims: dict[str, int] | None = None, check_hbm: bool = True,
                  check_dma: bool = True) -> tuple[list[str], list[str]]:
    """Return ``(violations, warnings)`` across all Python files under ``paths``."""
    files: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            files.extend(sorted(p.rglob("*.py")))
        elif p.exists():
            files.append(p)
    errs: list[str] = []
    warns: list[str] = []
    for f in files:
        if check_hbm:
            errs.extend(hbm_lint.check_file(f))
        errs.extend(isa_lint.check_file(f))
        if check_dma:
            fdims = {**dims_from_files(f), **(dims or {})}
            rep = analyze(f.read_text(), str(f), hw=hw, max_dmas=max_dmas, min_row_bytes=min_row_bytes,
                          min_bulk_bytes=min_bulk_bytes, dims=fdims or None)
            errs.extend(rep.violations)
            warns.extend(rep.warnings)
    return errs, warns


def check_paths(paths: list[str | Path], *, hw: Hardware | None = None, max_dmas: int | None = None,
                min_row_bytes: int | None = None, min_bulk_bytes: int | None = None,
                dims: dict[str, int] | None = None, check_hbm: bool = True, check_dma: bool = True) -> list[str]:
    errs, _ = inspect_paths(paths, hw=hw, max_dmas=max_dmas, min_row_bytes=min_row_bytes,
                            min_bulk_bytes=min_bulk_bytes, dims=dims, check_hbm=check_hbm, check_dma=check_dma)
    return errs


def main(argv=None):
    ap = argparse.ArgumentParser(prog="usmith lint", description="Static LNC1 HBM-pair and DMA kernel lints.")
    ap.add_argument("paths", nargs="+", help="kernel files or directories to lint")
    ap.add_argument("--campaign", help="resolve hardware profile and runtime batch/chunk bounds from campaign.yaml")
    ap.add_argument("--hardware", help="usmith.hw profile supplying DMA cutoffs (default: campaign hardware or trn2-lnc1)")
    ap.add_argument("--dim", action="append", default=[], metavar="NAME=INT",
                    help="bind runtime loop variable(s), e.g. --dim bsz=8 --dim hv=4 "
                         f"(also read from {DIMS_FILE} files next to the kernels; --dim wins)")
    ap.add_argument("--max-dmas", type=int, default=None, help="override Hardware.max_static_dmas")
    ap.add_argument("--min-row-bytes", type=int, default=None, help="override Hardware.min_dma_row_bytes")
    ap.add_argument("--min-bulk-kb", type=int, default=None, help="override Hardware.min_dma_bulk_bytes (KiB)")
    ap.add_argument("--no-hbm", action="store_true")
    ap.add_argument("--no-dma", action="store_true")
    a = ap.parse_args(argv)
    dims: dict[str, int] = {}
    hw: Hardware | None = None
    if a.campaign:
        from ..schemas import CampaignConfig

        cfg = CampaignConfig.from_yaml(Path(a.campaign) / "campaign.yaml")
        hw = get_hardware(a.hardware or cfg.hardware)
        dims = dims_from_campaign(a.campaign)
    elif a.hardware:
        hw = get_hardware(a.hardware)
    for item in a.dim:
        k, sep, v = item.partition("=")
        if not sep:
            ap.error(f"--dim expects NAME=INT, got {item!r}")
        dims[k.strip()] = int(v)
    errs, warns = inspect_paths(
        a.paths, hw=hw, max_dmas=a.max_dmas, min_row_bytes=a.min_row_bytes,
        min_bulk_bytes=(a.min_bulk_kb * 1024) if a.min_bulk_kb is not None else None,
        dims=dims or None, check_hbm=not a.no_hbm, check_dma=not a.no_dma,
    )
    for w in warns:
        print("WARN", w)
    for e in errs:
        print("FAIL", e)
    if not errs and not warns:
        print("lint: ok")
    elif not errs:
        print(f"lint: ok ({len(warns)} unresolved-loop warning(s))")
    sys.exit(1 if errs else 0)


if __name__ == "__main__":
    main()
