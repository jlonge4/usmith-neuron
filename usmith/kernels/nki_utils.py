"""Shared NKI helpers for engine kernels."""
from __future__ import annotations

from contextlib import contextmanager


@contextmanager
def private_shared_hbm():
    """Map ``nl.shared_hbm`` to private ``nl.hbm`` while tracing an nkilib call.

    At LNC1 a ``shared_hbm`` tensor is one buffer for both cores of an HBM pair.
    Two TP ranks on one pair overwrite each other's intermediates, which the
    simulator cannot see (each rank runs in its own process). Library kernels
    that allocate ``nl.shared_hbm`` internally must run inside this context; the
    tensors handed to them must be private HBM too (nkilib checks the buffer).
    """
    import nki.language as nl

    shared = nl.shared_hbm
    nl.shared_hbm = nl.hbm
    try:
        yield
    finally:
        nl.shared_hbm = shared
