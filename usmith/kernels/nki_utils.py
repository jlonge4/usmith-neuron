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


@contextmanager
def sbuf_name_scope(prefix: str, manager_cls=None):
    """Prefix every SBUF allocation name made by nkilib while tracing one library call.

    nkilib kernels (``moe_tkg``) build their own ``SbufManager`` and name buffers with fixed
    strings, so calling the same kernel twice in one step program fails with "duplicate op name".
    Inside this context each new manager starts with ``prefix`` and a kernel's own
    ``set_name_prefix(p)`` becomes ``prefix + p``, so names from two calls never collide.
    ``manager_cls`` defaults to ``nkilib.core.utils.allocator.SbufManager``.
    """
    if manager_cls is None:
        from nkilib.core.utils.allocator import (
            SbufManager as manager_cls,  # ty: ignore[unresolved-import]
        )
    orig_init, orig_set = manager_cls.__init__, manager_cls.set_name_prefix

    def init(self, *a, **k):
        orig_init(self, *a, **k)
        self.prefix = prefix

    def set_prefix(self, p):
        self.prefix = prefix + p

    manager_cls.__init__, manager_cls.set_name_prefix = init, set_prefix
    try:
        yield
    finally:
        manager_cls.__init__, manager_cls.set_name_prefix = orig_init, orig_set
