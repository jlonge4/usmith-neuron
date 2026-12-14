"""The toy per-sequence-state worker the Rust engine's state tests run against (usmith.runtime.toy_state)."""
import io
import json

import numpy as np
import pytest

from usmith.runtime.toy_state import ToyGdn, serve


def test_state_carries_across_chunks_and_decode_rows():
    m = ToyGdn(3, seed=1)
    toks = [3, 9, 4, 12, 7]
    whole = m.run_seq(1, 0, toks)
    m.run_seq(2, 0, toks[:2])
    assert m.run_seq(2, 2, toks[2:]) == whole  # two chunks = one pass
    np.testing.assert_array_equal(m.rec_state[1], m.rec_state[2])
    np.testing.assert_array_equal(m.conv_state[1], m.conv_state[2])
    assert m.count.tolist() == [0, 5, 5]


def test_checks_catch_a_stale_or_foreign_slot():
    m = ToyGdn(3)
    m.run_seq(1, 0, [1, 2, 3])
    with pytest.raises(ValueError, match="holds 3 tokens"):
        m.run_seq(1, 0, [5])  # a new prompt on a slot that was not zeroed
    with pytest.raises(ValueError, match="holds 0 tokens"):
        m.run_seq(2, 3, [5])  # a decode row on a slot that is not its own
    with pytest.raises(ValueError, match="scratch"):
        m.run_seq(0, 0, [5])
    m.reset([1])
    assert m.count[1] == 0 and not m.rec_state[1].any() and not m.conv_state[1].any()
    m.run_seq(1, 0, [5])
    with pytest.raises(ValueError, match="one state slot"):
        m.step("decode", 2, {"tokens": [1, 2], "positions": [1, 1], "state_slots": [1, 1]})
    off = ToyGdn(2, zero_on_reset=False)
    off.run_seq(1, 0, [1])
    off.reset([1])
    assert off.count[1] == 1


def test_mixed_step_and_protocol():
    m = ToyGdn(4, seed=2)
    ref = ToyGdn(4, seed=2)
    want_d = ref.run_seq(2, 0, [8, 1])
    want_c = ref.run_seq(1, 0, [5, 6, 7])
    lines = [
        {"op": "reset_state", "slots": [2]},
        {"phase": "prefill", "bucket": 4, "inputs": {"tokens": [8, 0, 0, 0], "positions": [0, 1, 2, 3],
                                                     "seq_lens": [1], "state_slot": [2]}},
        {"op": "reset_state", "slots": [1]},
        # chunk (4 rows, 3 real) then 2 decode rows: slot 2 at position 1, one padded row
        {"phase": "mixed", "bucket": 2, "inputs": {"tokens": [5, 6, 7, 0, 1, 0], "positions": [0, 1, 2, 3, 1, 0],
                                                   "seq_lens": [3], "state_slot": [1], "state_slots": [2, 0]}},
        {"op": "reset_state", "slots": [0]},
    ]
    out = io.StringIO()
    serve(m, 4, io.StringIO("\n".join(json.dumps(x) for x in lines) + "\n"), out)
    rs = [json.loads(x) for x in out.getvalue().splitlines()]
    assert rs[0]["state_slots"] == 4 and rs[0]["prefill_back_pad"] and rs[0]["mixed_chunk"] == 4
    assert rs[1] == {"ok": True} and rs[3] == {"ok": True}
    assert rs[4]["next_tokens"][0] == want_c and rs[4]["next_tokens"][1] == want_d
    assert len(rs[4]["next_tokens"]) == 3
    assert "error" in rs[5]
