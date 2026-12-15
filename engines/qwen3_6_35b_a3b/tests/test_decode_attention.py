"""Decode attention (``attention_decode_tkg_body``: one nkilib ``attention_tkg`` call for all rows) against
a torch golden, at the real per-rank shapes: 2 query heads, one KV head of 256, paged caches of 32-row
pages, prior_max 4096 (128 pages per row).

Rows get their own page lists and prior lengths (0, 1, page edges, a partial last page, 4095), so a row
that reads another row's pages, a wrong page id, or a mask off by one fails. The new K/V rows go to the
slot of each row's position. The 256-step rollout feeds the kernel its own caches (methodology/DEVICE.md).
"""
import warnings

import numpy as np
import pytest

nki = pytest.importorskip("nki", reason="needs NKI")
pytest.importorskip("nkilib", reason="needs nkilib")
torch = pytest.importorskip("torch")

import ml_dtypes
import nki.language as nl

from engines.qwen3_6_35b_a3b.kernels.mixed_attention import attention_decode_tkg_body
from engines.qwen3_6_35b_a3b.ref_common import (
    apply_partial_rope,
    rmsnorm_1p,
    rope_cos_sin,
)
from usmith.kernels.nki_utils import private_shared_hbm
from usmith.kernels.rollout import assert_no_drift, rollout

warnings.filterwarnings("ignore")
HQ, HD, ROT, PAGE, PRIOR, EPS, THETA = 2, 256, 64, 32, 4096, 1e-6, 1e7
OUT_TOL = 1e-2


@nki.jit
def decode_attn(qgate, k, v, slots, prior_idx, prior_len, q_w, k_w, cos, sin, k_cache, v_cache,
                bsz: int, hq: int, d: int, prior_max: int, layers: int = 1):
    """``layers`` > 1 traces the body that many times in one program (same inputs, the step's 10 layers)."""
    y = nl.ndarray((bsz, hq * d), dtype=qgate.dtype, buffer=nl.shared_hbm)  # hbm-lint: allowed (NEFF entry argument)
    with private_shared_hbm():
        for i in range(layers):
            attention_decode_tkg_body(qgate, k, v, slots, prior_idx, prior_len, q_w, k_w, cos, sin,
                                      k_cache, v_cache, y, bsz, hq, d, prior_max, f"t{i}")
    return y, k_cache, v_cache


def bf(a):
    if hasattr(a, "detach"):
        a = a.detach().float().numpy()
    return np.asarray(a, dtype=np.float32).astype(ml_dtypes.bfloat16)


def rbf(t):
    return t.to(torch.bfloat16).float()


def rel_l2(got, ref):
    got, ref = np.asarray(got, np.float64), np.asarray(ref, np.float64)
    return float(np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1e-30))


def page_lists(bsz, n_pages, seed):
    """Disjoint page ids per row (page 0 is scratch), shuffled so a row's pages are not contiguous."""
    perm = np.random.default_rng(seed).permutation(np.arange(1, n_pages))
    per = PRIOR // PAGE
    assert perm.size >= bsz * per
    return perm[:bsz * per].reshape(bsz, per).astype(np.int64)


def prior_rows(pages, lens):
    """The engine's prior rows: row j of the prefix at page(j) * PAGE + j % PAGE, scratch page 0 past it."""
    j = np.arange(PRIOR)
    real = j[None, :] < np.asarray(lens)[:, None]
    return np.where(real, pages[:, j // PAGE] * PAGE + j % PAGE, j % PAGE).astype(np.int32)


def golden(qgate, k, v, q_w, k_w, kc, vc, pages, lens):
    """Pre-o_proj gated attention for each decode row at position lens[b]; returns y and the new caches.
    q/k are rounded to bf16 after norm + rope and the cache holds bf16, as in the kernel."""
    bsz = qgate.shape[0]
    pos = torch.tensor(lens, dtype=torch.long)
    qg = qgate.float().reshape(bsz, HQ, 2, HD)
    q, gate = qg[:, :, 0], qg[:, :, 1]
    q = rbf(apply_partial_rope(rmsnorm_1p(q, q_w, EPS), pos, ROT, THETA))
    kk = rbf(apply_partial_rope(rmsnorm_1p(k.float()[:, None], k_w, EPS), pos, ROT, THETA))[:, 0]
    kc, vc = kc.clone(), vc.clone()
    slots = torch.tensor(pages[np.arange(bsz), np.asarray(lens) // PAGE] * PAGE + np.asarray(lens) % PAGE)
    kc[slots], vc[slots] = kk, rbf(v.float())
    y = torch.zeros(bsz, HQ * HD)
    for b in range(bsz):
        n = lens[b] + 1
        j = torch.arange(n)
        idx = torch.tensor(pages[b])[j // PAGE] * PAGE + j % PAGE
        s = torch.einsum("hd,md->hm", q[b], kc[idx]) * HD ** -0.5
        o = torch.softmax(s, -1) @ vc[idx]
        y[b] = (o * torch.sigmoid(gate[b])).reshape(-1)
    return y, kc, vc


def inputs(bsz, lens, gen):
    qgate = rbf(torch.randn(bsz, HQ * 2 * HD, generator=gen))
    k = rbf(torch.randn(bsz, HD, generator=gen))
    v = rbf(torch.randn(bsz, HD, generator=gen) * 0.5)
    c, s = rope_cos_sin(torch.tensor(lens), ROT, THETA)
    return qgate, k, v, c[:, :ROT // 2].contiguous(), s[:, :ROT // 2].contiguous()


def run_kernel(x, q_w, k_w, kc, vc, pages, lens, layers=1):
    qgate, k, v, cos, sin = x
    bsz = qgate.shape[0]
    ln = np.asarray(lens)
    slots = (pages[np.arange(bsz), ln // PAGE] * PAGE + ln % PAGE).astype(np.int32)
    y, kc2, vc2 = nki.simulate(decode_attn)(
        bf(qgate), bf(k), bf(v), slots, prior_rows(pages, lens), ln.astype(np.int32),
        bf(q_w), bf(k_w), cos.numpy(), sin.numpy(), bf(kc), bf(vc), bsz, HQ, HD, PRIOR, layers)
    f = lambda a: torch.from_numpy(np.asarray(a, dtype=np.float32))
    return f(y), f(kc2), f(vc2)


def setup(bsz, n_pages, seed):
    gen = torch.Generator().manual_seed(seed)
    q_w, k_w = rbf(torch.rand(HD, generator=gen) * 0.2), rbf(torch.rand(HD, generator=gen) * 0.2)
    rows = n_pages * PAGE
    kc = rbf(torch.randn(rows, HD, generator=gen))  # cache K rows are RMS-normalized: magnitude ~1
    vc = rbf(torch.randn(rows, HD, generator=gen) * 0.5)
    return gen, q_w, k_w, kc, vc, page_lists(bsz, n_pages, seed)


@pytest.mark.parametrize("lens,layers", [([1], 1), ([4095], 1), ([0, 1, 31, 32, 33, 1000, 2049, 4095], 1),
                                         ([5, 700], 2)],
                         ids=["b1_len1", "b1_len4095", "b8_mixed", "b2_two_layers"])
def test_decode_attention_tkg(lens, layers):
    """``b2_two_layers`` traces the body twice in one program: nkilib's fixed op names must not collide."""
    bsz = len(lens)
    gen, q_w, k_w, kc, vc, pages = setup(bsz, bsz * PRIOR // PAGE + 1, 7)
    x = inputs(bsz, lens, gen)
    y, kc2, vc2 = run_kernel(x, q_w, k_w, kc, vc, pages, lens, layers)
    y_ref, kc_ref, vc_ref = golden(*x[:3], q_w, k_w, kc, vc, pages, lens)
    for b in range(bsz):
        e = rel_l2(y[b], y_ref[b])
        assert e < OUT_TOL, f"row {b} (prior {lens[b]}): rel L2 {e:.2e}"
    assert rel_l2(kc2, kc_ref) < OUT_TOL and rel_l2(vc2, vc_ref) < 1e-6  # only the new rows change
    untouched = np.ones(kc.shape[0], bool)
    ln = np.asarray(lens)
    untouched[pages[np.arange(bsz), ln // PAGE] * PAGE + ln % PAGE] = False
    np.testing.assert_array_equal(kc2.numpy()[untouched], kc.numpy()[untouched])


def test_decode_attention_rollout_256_steps():
    """256 decode steps, each reading the caches the kernel wrote on the steps before: one row crosses
    pages up to 4095 tokens of prior, one starts at 1 token."""
    lens0 = [3839, 1]
    bsz, steps = len(lens0), 256
    gen, q_w, k_w, kc, vc, pages = setup(bsz, bsz * PRIOR // PAGE + 1, 11)
    xs = [(inputs(bsz, [n + t for n in lens0], gen), [n + t for n in lens0]) for t in range(steps)]

    def kernel_step(state, xt):
        x, lens = xt
        y, kc2, vc2 = run_kernel(x, q_w, k_w, *state, pages, lens)
        return y, (kc2, vc2)

    def ref_step(state, xt):
        x, lens = xt
        y, kc2, vc2 = golden(*x[:3], q_w, k_w, *state, pages, lens)
        return y, (kc2, vc2)

    errs = rollout(kernel_step, ref_step, (kc, vc), xs)
    print(errs.summary())
    assert_no_drift(errs, max_rel=5e-2)
