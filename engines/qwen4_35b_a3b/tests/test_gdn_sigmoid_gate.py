"""Qwen4's DeltaNet output gate (sigmoid instead of silu) in the reused Qwen3.6 kernels, ``nki.simulate``.

``gdn_decode_body`` (stacked ``gdn_tkg_heads`` with the state read from and written to slots, the decode
step's path; and the ``gdn_tkg`` path) and ``gdn_chunk_body`` take ``gate="sigmoid"``. Real TP8 per-rank
shapes (2 key / 4 value heads of 128, 1024 conv channels); golden ``mixed_gdn_ref.mixed_step`` with
``GdnDims(gate="sigmoid")`` (matched to transformers' Qwen4 model in test_programs.py through the same
math). The silu kernel against the sigmoid golden is the negative control.
"""
import warnings
from dataclasses import replace

import numpy as np
import pytest

nki = pytest.importorskip("nki", reason="needs NKI")
pytest.importorskip("nkilib", reason="needs nkilib")
torch = pytest.importorskip("torch")

import ml_dtypes
import nki.language as nl
from nkilib.experimental.gdn.gdn_cte_utils import build_mask_pack

from engines.qwen3_6_35b_a3b.kernels.mixed_gdn import gdn_chunk_body, gdn_decode_body
from engines.qwen3_6_35b_a3b.mixed_gdn_ref import (
    QWEN36_35B_A3B,
    GdnRankWeights,
    mixed_step,
)
from usmith.kernels.nki_utils import private_shared_hbm

warnings.filterwarnings("ignore")
TP = 8
DIMS = replace(QWEN36_35B_A3B, gate="sigmoid")
HK, HV, C = DIMS.per_rank(TP)
D, DK, DV = DIMS.hidden, DIMS.dk, DIMS.dv
SLOTS = 9


def bf(a):
    if hasattr(a, "detach"):
        a = a.detach().float().numpy()
    return np.asarray(a, dtype=np.float32).astype(ml_dtypes.bfloat16)


def f32(x):
    return x.float().numpy() if hasattr(x, "float") and hasattr(x, "detach") else np.asarray(x, np.float32)


def rel(got, want):
    return float(np.abs(f32(got) - want).max() / max(np.abs(want).max(), 1e-12))


def make_kernel(gate, slots):
    @nki.jit
    def k(qkv_c, z_c, b_c, a_c, qkv_d, z_d, b_d, a_d, conv_w, dt_bias, a_log, norm_w,
          conv_c, rec_c, conv_d, rec_d, state_slots, mask_pack, chunk_len, chunk: int, bsz: int):
        y_c = nl.ndarray((chunk, HV * DV), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        y_d = nl.ndarray((bsz, HV * DV), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        rec_out = nl.ndarray(rec_d.shape, dtype=nl.float32, buffer=nl.shared_hbm)
        with private_shared_hbm():
            yd, _cd, rd = gdn_decode_body(qkv_d, z_d, b_d, a_d, conv_w, dt_bias, a_log, norm_w, conv_d, rec_d,
                                          bsz, HK, HV, DK, DV, "d", state_slots=state_slots if slots else None,
                                          gate=gate)
            yc, _cc, _rc = gdn_chunk_body(qkv_c, z_c, b_c, a_c, conv_w, dt_bias, a_log, norm_w, conv_c, rec_c,
                                          mask_pack, chunk_len, chunk, HK, HV, DK, DV, "c", gate=gate)
        for dst, src, rows in ((y_d, yd, bsz), (y_c, yc, chunk)):
            for r0 in range(0, rows, 128):
                tt = min(128, rows - r0)
                t = nl.ndarray((tt, HV * DV), dtype=nl.bfloat16, buffer=nl.sbuf)
                nki.isa.dma_copy(dst=t, src=src[r0:r0 + tt, 0:HV * DV])
                nki.isa.dma_copy(dst=dst[r0:r0 + tt, 0:HV * DV], src=t)
        src = rec_d if slots else rd  # slots: updated in place in the slot tensor
        total = 1
        for s in rec_d.shape:
            total *= s
        flat_s, flat_d = src.reshape((total // DV, DV)), rec_out.reshape((total // DV, DV))
        for r0 in range(0, total // DV, 128):
            st = nl.ndarray((128, DV), dtype=nl.float32, buffer=nl.sbuf)
            nki.isa.dma_copy(dst=st, src=flat_s[r0:r0 + 128, 0:DV])
            nki.isa.dma_copy(dst=flat_d[r0:r0 + 128, 0:DV], src=st)
        return y_c, y_d, rec_out
    return k


def weights(seed=1):
    torch.manual_seed(seed)
    w_out = torch.zeros(D, HV * DV)
    w_out[torch.arange(HV * DV), torch.arange(HV * DV)] = 1.0  # the golden's y[:, :512] is the pre-out_proj mixer
    return GdnRankWeights(
        w_qkv=torch.randn(C, D) * 0.02, w_z=torch.randn(HV * DV, D) * 0.05,
        w_b=torch.randn(HV, D) * 0.02, w_a=torch.randn(HV, D) * 0.02,
        conv_w=torch.randn(C, DIMS.conv_k) * 0.1, dt_bias=torch.randn(HV),
        a_log=torch.randn(HV), norm_w=torch.rand(DV) + 0.5, w_out=w_out)


def run(gate, slots, bsz=8, chunk=128):
    w = weights()
    torch.manual_seed(2)
    x_dec, x_chunk = torch.randn(bsz, D), torch.randn(chunk, D)
    conv_d = torch.randn(bsz, C, 3) * 0.5
    rec_d = torch.randn(bsz, HV, DK, DV) * 0.05
    conv_c, rec_c = torch.randn(C, 3) * 0.5, torch.randn(HV, DK, DV) * 0.05
    ref = mixed_step(DIMS, TP, w, x_dec, conv_d, rec_d, x_chunk, conv_c, rec_c)
    qkv = lambda x: x @ w.w_qkv.T
    proj = [(qkv(x), x @ w.w_z.T, x @ w.w_b.T, x @ w.w_a.T) for x in (x_chunk, x_dec)]
    order = np.arange(1, bsz + 1)  # row b -> slot b + 1 (slot 0 is scratch)
    if slots:
        rec_in = np.zeros((SLOTS, HV, DK, DV), np.float32)
        rec_in[order] = rec_d.numpy()
    else:
        rec_in = rec_d.numpy().reshape(bsz * HV, DK, DV)
    (qc, zc, bc, ac), (qd, zd, bd, ad) = proj
    y_c, y_d, rec_out = nki.simulate(make_kernel(gate, slots))(
        bf(qc), bf(zc), bc.float().numpy(), ac.float().numpy(), bf(qd), bf(zd), bd.float().numpy(),
        ad.float().numpy(), bf(w.conv_w), w.dt_bias.numpy(), w.a_log.numpy(), bf(w.norm_w),
        bf(conv_c), rec_c.numpy()[None], bf(conv_d), rec_in, order.astype(np.int32),
        build_mask_pack().astype(np.float32), np.array([[chunk]], np.int32), chunk, bsz)
    rec_k = np.asarray(rec_out)
    rec_k = rec_k[order] if slots else rec_k.reshape(bsz, HV, DK, DV)
    return (rel(y_d, ref.y_dec[:, :HV * DV].numpy()), rel(y_c, ref.y_chunk[:, :HV * DV].numpy()),
            rel(rec_k, ref.rec_dec.numpy()))


@pytest.mark.parametrize("slots", [True, False], ids=["slot_state", "gdn_tkg"])
def test_sigmoid_gate_matches_golden(slots):
    e_d, e_c, e_s = run("sigmoid", slots)
    print(f"sigmoid gate ({'slots' if slots else 'gdn_tkg'}): y_dec {e_d:.2e}, y_chunk {e_c:.2e}, rec_dec {e_s:.2e}")
    assert e_d < 2e-2 and e_c < 2e-2 and e_s < 2e-2


def test_silu_kernel_fails_the_sigmoid_golden():
    e_d, e_c, _ = run("silu", True)
    print(f"negative control (silu kernel vs sigmoid golden): y_dec {e_d:.2e}, y_chunk {e_c:.2e}")
    assert e_d > 0.1 and e_c > 0.1
