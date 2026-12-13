"""sbuf_name_scope: two calls of one library kernel get distinct SBUF names."""
from usmith.kernels.nki_utils import sbuf_name_scope


class FakeManager:
    """The parts of nkilib's SbufManager the scope touches."""

    def __init__(self):
        self.prefix = ""

    def set_name_prefix(self, p):
        self.prefix = p

    def name(self, n):
        return self.prefix + n


def library_kernel():
    sbm = FakeManager()
    first = sbm.name("input_sb")
    sbm.set_name_prefix("T0_")
    return first, sbm.name("expert_affinity_sb")


def test_two_calls_get_distinct_names():
    with sbuf_name_scope("L0_moe_", FakeManager):
        a = library_kernel()
    with sbuf_name_scope("L3_moe_", FakeManager):
        b = library_kernel()
    assert a == ("L0_moe_input_sb", "L0_moe_T0_expert_affinity_sb")
    assert b == ("L3_moe_input_sb", "L3_moe_T0_expert_affinity_sb")
    assert not set(a) & set(b)


def test_scope_restores_the_class():
    init, setp = FakeManager.__init__, FakeManager.set_name_prefix
    try:
        with sbuf_name_scope("x_", FakeManager):
            raise RuntimeError
    except RuntimeError:
        pass
    assert FakeManager.__init__ is init and FakeManager.set_name_prefix is setp
    assert library_kernel() == ("input_sb", "T0_expert_affinity_sb")
