"""Name scope for kernel instructions and tiles: a kernel called inside the step kernel runs under the node's
tag, so two calls of one kernel do not collide on op names (NKI requires unique names per kernel)."""
from __future__ import annotations

import contextlib

_PREFIX = [""]


def nm(s: str) -> str:
    return _PREFIX[0] + s


@contextlib.contextmanager
def scope(tag: str):
    old = _PREFIX[0]
    _PREFIX[0] = f"{tag}::" if tag else ""
    try:
        yield
    finally:
        _PREFIX[0] = old


def into(out, shape, dtype):
    """The kernel's result tensor: the caller's ``out`` (viewed as ``shape``) when it has ``dtype`` and the same
    element count, so the step writes the program tensor directly (no HBM -> HBM copy after the kernel);
    otherwise a new NEFF-argument tensor, which the caller copies (and casts) into place."""
    import nki.language as nl
    if out is not None and out.dtype == dtype:
        if _numel(out.shape) != _numel(shape):
            raise ValueError(f"out {tuple(out.shape)} does not hold the kernel result {tuple(shape)}")
        return out if tuple(out.shape) == tuple(shape) else out.reshape(tuple(shape))
    return nl.ndarray(tuple(shape), dtype=dtype, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)


def _numel(s):
    r = 1
    for x in s:
        r *= int(x)
    return r
