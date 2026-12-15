"""The mixed-step Gated DeltaNet reference against transformers' Qwen3_5GatedDeltaNet at Qwen3.8-27B's real shapes.

Runs at Qwen3.8-27B and Qwen3.6-35B-A3B shapes (same layer, different head counts). Ground truth is the transformers layer run on whole sequences with no cache, so nothing here trusts a cache API.
Each check sums the 8 TP8 rank partials (the all-reduce) and compares with the full layer at the positions the
reference produced:
  * a prompt prefilled as two chunks, the first padded into its bucket, continuing conv and recurrent state;
  * decode rows with different histories, batched into one call;
  * one mixed call (decode rows + a chunk) equal to the same work done as separate calls.
Random weights (the math, not the checkpoint, is under test), fp32. CPU, about a minute.
"""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers.models.qwen3_5", reason="needs transformers with Qwen3.5 (>= 5.2)")

from transformers.models.qwen3_5.configuration_qwen3_5 import (
    Qwen3_5TextConfig,
)
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5GatedDeltaNet,
)

from engines.qwen3_6_35b_a3b.mixed_gdn_ref import (
    QWEN36_35B_A3B,
    QWEN38_27B,
    mixed_step,
    shard_hf_layer,
    zero_states,
)

TP = 8
D = QWEN38_27B  # rebound per model by the `dims` fixture
TOL = {"rtol": 2e-4, "atol": 2e-5}


@pytest.fixture(scope="module", params=[QWEN38_27B, QWEN36_35B_A3B], ids=["qwen3.8-27b", "qwen3.6-35b-a3b"])
def dims(request):
    global D
    D = request.param
    return D


@pytest.fixture(scope="module")
def layer(dims):
    torch.manual_seed(0)
    cfg = Qwen3_5TextConfig(
        hidden_size=D.hidden, linear_num_key_heads=D.k_heads, linear_num_value_heads=D.v_heads,
        linear_key_head_dim=D.dk, linear_value_head_dim=D.dv, linear_conv_kernel_dim=D.conv_k,
        rms_norm_eps=D.eps, num_hidden_layers=4, layer_types=["linear_attention"] * 3 + ["full_attention"],
        hidden_act="silu")
    m = Qwen3_5GatedDeltaNet(cfg, layer_idx=0).float().eval()
    with torch.no_grad():  # move the parameters init leaves at constants off them, so every term is exercised
        m.norm.weight.uniform_(0.5, 1.5)
        m.dt_bias.uniform_(-1.0, 1.0)
    return m


@pytest.fixture(scope="module")
def ranks(layer):
    return [shard_hf_layer(layer, D, TP, r) for r in range(TP)]


def full(layer, x):
    with torch.no_grad():
        return layer(x[None])[0]


def prefill(ranks, x, bucket=None):
    """Prefill x [n, D] as one chunk from zero state on every rank; returns (summed y, per-rank states)."""
    n = x.shape[0]
    pad = torch.zeros((bucket or n) - n, D.hidden)
    ys, states = 0, []
    for w in ranks:
        conv, rec = zero_states(D, TP)
        o = mixed_step(D, TP, w, torch.zeros(0, D.hidden), *zero_states(D, TP, 0),
                       torch.cat([x, pad]), conv, rec, chunk_len=n)
        ys = ys + o.y_chunk[:n]
        states.append((o.conv_chunk, o.rec_chunk))
    return ys, states


def test_two_chunks_continue_state(layer, ranks):
    torch.manual_seed(1)
    x = torch.randn(200 + 256, D.hidden)
    ref = full(layer, x)
    y1, states = prefill(ranks, x[:200], bucket=256)  # first chunk padded into a 256 bucket
    y2 = 0
    for w, (conv, rec) in zip(ranks, states):
        o = mixed_step(D, TP, w, torch.zeros(0, D.hidden), *zero_states(D, TP, 0), x[200:], conv, rec)
        y2 = y2 + o.y_chunk
    torch.testing.assert_close(y1, ref[:200], **TOL)
    torch.testing.assert_close(y2, ref[200:], **TOL)


def test_padded_rows_are_inert(layer, ranks):
    torch.manual_seed(2)
    x = torch.randn(37, D.hidden)
    w = ranks[3]
    a = mixed_step(D, TP, w, torch.zeros(0, D.hidden), *zero_states(D, TP, 0), x, *zero_states(D, TP))
    garbage = torch.randn(64 - 37, D.hidden) * 100
    b = mixed_step(D, TP, w, torch.zeros(0, D.hidden), *zero_states(D, TP, 0),
                   torch.cat([x, garbage]), *zero_states(D, TP), chunk_len=37)
    torch.testing.assert_close(b.y_chunk[:37], a.y_chunk)
    assert torch.count_nonzero(b.y_chunk[37:]) == 0
    torch.testing.assert_close(b.conv_chunk, a.conv_chunk)
    torch.testing.assert_close(b.rec_chunk, a.rec_chunk)


def test_batched_decode_rows(layer, ranks):
    torch.manual_seed(3)
    lens = [1, 5, 130, 300]  # histories of different lengths, including one shorter than the conv window
    seqs = [torch.randn(n + 1, D.hidden) for n in lens]
    refs = torch.stack([full(layer, s)[-1] for s in seqs])
    hist = [prefill(ranks, s[:-1])[1] for s in seqs]  # per sequence, per rank: (conv, rec)
    y = 0
    for r, w in enumerate(ranks):
        conv = torch.stack([h[r][0] for h in hist])
        rec = torch.stack([h[r][1] for h in hist])
        o = mixed_step(D, TP, w, torch.stack([s[-1] for s in seqs]), conv, rec,
                       torch.zeros(0, D.hidden), *zero_states(D, TP))
        y = y + o.y_dec
    torch.testing.assert_close(y, refs, **TOL)


def test_mixed_call_equals_separate_calls(layer, ranks):
    torch.manual_seed(4)
    lens = [3, 90]
    seqs = [torch.randn(n + 1, D.hidden) for n in lens]
    prompt = torch.randn(64 + 128, D.hidden)  # a prompt whose second chunk rides in the mixed step
    hist = [prefill(ranks, s[:-1])[1] for s in seqs]
    _, pstate = prefill(ranks, prompt[:64])
    x_dec = torch.stack([s[-1] for s in seqs])
    y_dec, y_chunk = 0, 0
    for r, w in enumerate(ranks):
        conv = torch.stack([h[r][0] for h in hist])
        rec = torch.stack([h[r][1] for h in hist])
        mixed = mixed_step(D, TP, w, x_dec, conv, rec, prompt[64:], *pstate[r])
        dec = mixed_step(D, TP, w, x_dec, conv, rec, torch.zeros(0, D.hidden), *zero_states(D, TP))
        chk = mixed_step(D, TP, w, torch.zeros(0, D.hidden), *zero_states(D, TP, 0), prompt[64:], *pstate[r])
        torch.testing.assert_close(mixed.y_dec, dec.y_dec, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(mixed.y_chunk, chk.y_chunk, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(mixed.rec_dec, dec.rec_dec, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(mixed.rec_chunk, chk.rec_chunk, rtol=1e-5, atol=1e-6)
        y_dec, y_chunk = y_dec + mixed.y_dec, y_chunk + mixed.y_chunk
    torch.testing.assert_close(y_dec, torch.stack([full(layer, s)[-1] for s in seqs]), **TOL)
    torch.testing.assert_close(y_chunk, full(layer, prompt)[64:], **TOL)
