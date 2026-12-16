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
