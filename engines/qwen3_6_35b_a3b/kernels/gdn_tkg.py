# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
GDN TKG Kernel

Single-token gated delta-rule decode kernel with the surrounding per-head torch
ops fused in, so the Qwen3.5 GDN decode layer only calls this kernel + conv1d.

Takes RAW inputs and folds the small per-head ops directly into the kernel:

        +-------------------+   +-------------------+   +-----------------------+   +-------------------+
        | q,k,v,b,a,z (HBM) |-->|  l2norm(q,k)      |-->|  gated delta-rule     |-->| RMSNormGated(o,z) |--> out
        | RAW, GQA-expanded |   |  beta=sigmoid(b)  |   |  (recurrent, per-head)|   |                   |
        +-------------------+   |  g gate           |   +-----------------------+   +-------------------+
                                +-------------------+

Folded ops:
    1. beta = sigmoid(b)                          [b RAW, pre-sigmoid]
    2. g    = -exp(A_log) * softplus(a + dt_bias) [a RAW, per-v-head A_log/dt_bias]
    3. l2norm(q), l2norm(k) over K (eps=1e-6), composed with the 1/sqrt(K) Q-scale
    4. RMSNormGated output: (o*rsqrt(mean_V(o^2)+eps))*norm_weight[V]*silu(z)

The kernel still applies exp(g) and Q*(1/sqrt(K)) internally (do NOT pre-apply
upstream). GQA (repeat_interleave) is kept in Python: q/k arrive already
GQA-expanded to num_v_heads, matching the flat [BH, .] contract.

Math: single-token recurrent gated delta rule (unchanged core).
    S1    = S_in * exp(g)                  [K, V]
    kv    = k^T @ S1                       [1, V]
    delta = (v - kv) * beta                [1, V]
    S_out = S1 + outer(k, delta)           [K, V]
    out   = (q/sqrt(K))^T @ S_out          [1, V]
"""

# Vendored from nkilib.experimental.gdn.gdn_tkg (usmith campaign qwen3.6-35b-a3b). Change: the per-head
# loop is gone. Upstream ran ~16 dependent small ops per head on [1, V] tiles (32 heads at B = 8: ~138 us
# per layer on device, profile 2026-12-14); here all heads share each instruction (heads on the free
# axis, K or V on partitions), with one matmul and one fused state update per head. One core (LNC1).


import math

import nki
import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.core.utils.logging import get_logger

logger = get_logger("gdn_tkg")


@nki.jit
def gdn_tkg(
    q: nl.NkiTensor,
    k: nl.NkiTensor,
    v: nl.NkiTensor,
    b: nl.NkiTensor,
    a: nl.NkiTensor,
    A_log: nl.NkiTensor,
    dt_bias: nl.NkiTensor,
    z: nl.NkiTensor,
    norm_weight: nl.NkiTensor,
    state_in: nl.NkiTensor,
    gate: str = "silu",
) -> tuple[nl.NkiTensor, nl.NkiTensor]:
    """
    Fused single-token gated delta-rule decode step.

    Folds l2norm(q,k), beta=sigmoid(b), g=-exp(A_log)*softplus(a+dt_bias), and
    RMSNormGated(out, z) around the recurrent delta-rule core, then advances the
    per-head recurrent state by one token.

    Dimensions:
        BH: Flattened batch * num_v_heads (heads GQA-expanded, cycling fastest per batch)
        B: Batch size = BH // num_v_heads
        num_v_heads: Number of value heads
        K: Key/state head dimension (<= 128)
        V: Value head dimension (<= 128)

    Args:
        q (nl.NkiTensor): [BH, K] @ HBM, RAW query (GQA-expanded, not l2-normed).
        k (nl.NkiTensor): [BH, K] @ HBM, RAW key (GQA-expanded, not l2-normed).
        v (nl.NkiTensor): [BH, V] @ HBM, value.
        b (nl.NkiTensor): [BH] @ HBM, RAW beta pre-sigmoid.
        a (nl.NkiTensor): [BH] @ HBM, RAW gate input (pre-softplus).
        A_log (nl.NkiTensor): [num_v_heads] @ HBM, per-v-head log decay coefficient.
        dt_bias (nl.NkiTensor): [num_v_heads] @ HBM, per-v-head softplus bias.
        z (nl.NkiTensor): [BH, V] @ HBM, RMSNormGated gate input.
        norm_weight (nl.NkiTensor): [V] @ HBM, RMSNormGated weight (gamma).
        state_in (nl.NkiTensor): [BH, K, V] @ HBM, incoming recurrent state.

    Returns:
        out (nl.NkiTensor): [BH, V] @ HBM, RMSNormGated decode output (bf16).
        state_out (nl.NkiTensor): [BH, K, V] @ HBM, updated recurrent state (fp32).

    Notes:
        - Per-head independent recurrence (no cross-head reduction). This copy
          batches all BH heads on one core (LNC1 only, BH <= 128, K == V); the
          upstream kernel sharded the BH axis across the SPMD grid.
        - Do NOT pre-apply exp(g) or the 1/sqrt(K) Q-scale upstream; the kernel
          applies both internally.

    Pseudocode:
        beta = sigmoid(b)                             # [b RAW, pre-sigmoid]
        g    = -exp(A_log) * softplus(a + dt_bias)    # [a RAW, per-v-head A_log/dt_bias]
        q    = l2norm(q) * (1 / sqrt(K))              # l2norm over K (eps=1e-6), Q-scale composed
        k    = l2norm(k)                              # l2norm over K (eps=1e-6)
        # single-token recurrent gated delta rule (per head)
        S1    = S_in * exp(g)                          # [K, V]
        kv    = k^T @ S1                               # [1, V]
        delta = (v - kv) * beta                        # [1, V]
        S_out = S1 + outer(k, delta)                   # [K, V]
        out   = q^T @ S_out                            # [1, V]
        # RMSNormGated output
        out   = (out * rsqrt(mean_V(out^2) + eps)) * norm_weight[V] * silu(z)
    """
    BH, K = q.shape
    _, V = v.shape
    num_v_heads = A_log.shape[0]
    B = BH // num_v_heads
    kernel_assert(
        state_in.shape == (BH, K, V),
        f"state_in must be [BH, K, V], got {state_in.shape=}, {BH=}, {K=}, {V=}",
    )
    kernel_assert(K <= 128 and V <= 128, f"K and V must each be <= 128, got {K=}, {V=}")
    kernel_assert(
        dt_bias.shape[0] == num_v_heads,
        f"dt_bias must be [num_v_heads], got {dt_bias.shape[0]=}, {num_v_heads=}",
    )
    kernel_assert(B * num_v_heads == BH, f"BH must equal B * num_v_heads, got {B=}, {num_v_heads=}, {BH=}")

    out = nl.ndarray((BH, V), dtype=nl.bfloat16, buffer=nl.shared_hbm)  # hbm-lint: allowed (called only inside private_shared_hbm: mixed_gdn._gdn_tkg)
    state_out = nl.ndarray((BH, K, V), dtype=nl.float32, buffer=nl.shared_hbm)  # hbm-lint: allowed (called only inside private_shared_hbm: mixed_gdn._gdn_tkg)

    # State in one transposed DMA: S_all[k, h * V + v] = state_in[h, k, v].
    S_all = nl.ndarray((K, BH * V), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=S_all, src=state_in.ap(pattern=[[V, K], [K * V, BH], [1, V]], offset=0))
    gdn_tkg_heads(S_all, q, k, v, b, a, A_log, dt_bias, z, norm_weight, out, gate=gate)
    nisa.dma_copy(dst=state_out.ap(pattern=[[V, K], [K * V, BH], [1, V]], offset=0), src=S_all)
    return out, state_out


def gdn_tkg_heads(S_all, q, k, v, b, a, A_log, dt_bias, z, norm_weight, out, gate: str = "silu"):
    """gdn_tkg's compute as a traced body (no state DMAs): ``S_all`` [K, BH * V] fp32 SBUF holds the
    incoming state as S_all[k, h * V + v] = S[h, k, v] and is updated in place; the gated-norm output
    [BH, V] is written to ``out`` (HBM). ``gate`` is the output-norm activation of z: "silu" (Qwen3.5/3.6)
    or "sigmoid" (Qwen4). A step kernel loads each row's slot straight into ``S_all``
    and stores it back (mixed_gdn.gdn_decode_body), with no HBM copies of the state in between.

    All heads at once (one core). The upstream kernel ran a Python-unrolled loop of ~16 dependent
    small ops per head on [1, V] tiles (32 heads at B = 8, ~138 us per layer on device, profile
    2026-12-14). Here every head goes through the same instructions with V (or K) on partitions and
    heads on the free axis. Per head there is one matmul (S^T [k | q]) and one fused state update;
    everything else is a few batched ops.
        kv  = exp(g) * (S^T k)          qS = exp(g) * (S^T q)        (S = incoming state)
        delta = (v - kv) * beta         out = qS + (q . k) * delta   (= q^T S_out)
        S_out = exp(g) * S + k delta^T  (one matmul per 512 columns: k rows x block-diagonal delta)
    """
    BH, K = q.shape
    _, V = v.shape
    num_v_heads = A_log.shape[0]
    B = BH // num_v_heads
    kernel_assert(nl.num_programs(0) == 1, "gdn_tkg (batched heads) runs on one core (LNC1)")
    kernel_assert(K == V and BH <= 128, f"batched gdn_tkg needs K == V and BH <= 128, got {K=}, {V=}, {BH=}")
    kernel_assert(tuple(S_all.shape) == (K, BH * V), f"S_all must be [K, BH * V], got {S_all.shape=}")
    H, P = BH, K
    f32, bf16 = nl.float32, nl.bfloat16
    HVn = num_v_heads
    scale = 1.0 / math.sqrt(K)

    # q, k, v, z as contiguous rows, then [P, H] columns by tensor-engine transposes.
    rows = nl.ndarray((H, 4 * K), dtype=q.dtype, buffer=nl.sbuf)
    for j, src in enumerate((q, k, v, z)):
        nisa.dma_copy(dst=rows[0:H, j * K:(j + 1) * K], src=src)  # dma-lint: allowed (4 contiguous loads)
    cols_ps = nl.ndarray((P, 4 * H), dtype=q.dtype, buffer=nl.psum)
    for j in range(4):
        nisa.nc_transpose(dst=cols_ps[0:P, j * H:(j + 1) * H], data=rows[0:H, j * K:(j + 1) * K])
    cols = nl.ndarray((P, 4 * H), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=cols, src=cols_ps)
    qT, kT, vT, zT = (cols[0:P, j * H:(j + 1) * H] for j in range(4))

    # Gates on every partition (partition-broadcast loads): g = -exp(A_log) * softplus(a + dt_bias),
    # exp(g), beta = sigmoid(b). Heads cycle v-head fastest, so A_log / dt_bias tile B times.
    a3 = nl.ndarray((P, B, HVn), dtype=f32, buffer=nl.sbuf)
    b3 = nl.ndarray((P, B, HVn), dtype=f32, buffer=nl.sbuf)
    al3 = nl.ndarray((P, B, HVn), dtype=f32, buffer=nl.sbuf)
    dt3 = nl.ndarray((P, B, HVn), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=a3, src=a.ap(pattern=[[0, P], [HVn, B], [1, HVn]], offset=0))
    nisa.dma_copy(dst=b3, src=b.ap(pattern=[[0, P], [HVn, B], [1, HVn]], offset=0))
    nisa.dma_copy(dst=al3, src=A_log.ap(pattern=[[0, P], [0, B], [1, HVn]], offset=0))
    nisa.dma_copy(dst=dt3, src=dt_bias.ap(pattern=[[0, P], [0, B], [1, HVn]], offset=0))
    sp3 = nl.ndarray((P, B, HVn), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=sp3, data1=a3, data2=dt3, op=nl.add)
    nisa.activation(dst=sp3, data=sp3, op=nl.softplus)
    ea3 = nl.ndarray((P, B, HVn), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=ea3, data=al3, op=nl.exp)
    g3 = nl.ndarray((P, B, HVn), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=g3, data=sp3, op0=nl.multiply, operand0=-1.0, op1=nl.multiply, operand1=ea3)
    eg3 = nl.ndarray((P, B, HVn), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=eg3, data=g3, op=nl.exp)
    beta3 = nl.ndarray((P, B, HVn), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=beta3, data=b3, op=nl.sigmoid)
    eg, beta = eg3.flatten_dims(1, 2), beta3.flatten_dims(1, 2)

    # l2norm(q), l2norm(k) over K, and q . k: sums over the partition axis by one ones-matmul whose
    # result lands broadcast on every partition.
    ones = nl.ndarray((P, P), dtype=f32, buffer=nl.sbuf)
    nisa.memset(ones, 1.0)
    sq = nl.ndarray((P, 3 * H), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=sq[0:P, 0:H], data1=qT, data2=qT, op=nl.multiply)
    nisa.tensor_tensor(dst=sq[0:P, H:2 * H], data1=kT, data2=kT, op=nl.multiply)
    nisa.tensor_tensor(dst=sq[0:P, 2 * H:3 * H], data1=qT, data2=kT, op=nl.multiply)
    ss = nl.ndarray((P, 3 * H), dtype=f32, buffer=nl.psum)
    nisa.nc_matmul(ss, ones, sq)
    rqk = nl.ndarray((P, 2 * H), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=rqk, data=ss[0:P, 0:2 * H], op=nl.rsqrt, bias=1e-6)
    rq, rk = rqk[0:P, 0:H], rqk[0:P, H:2 * H]
    qn = nl.ndarray((P, H), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=qn, data=qT, op0=nl.multiply, operand0=scale, op1=nl.multiply, operand1=rq)
    kn = nl.ndarray((P, H), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=kn, data1=kT, data2=rk, op=nl.multiply)
    qk = nl.ndarray((P, H), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=qk, data=ss[0:P, 2 * H:3 * H], op0=nl.multiply, operand0=scale,
                              op1=nl.multiply, operand1=rq)
    nisa.tensor_tensor(dst=qk, data1=qk, data2=rk, op=nl.multiply)

    # Moving operand per head: [k_h | q_h] (bf16, interleaved columns).
    KQ = nl.ndarray((P, H, 2), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=KQ[0:P, 0:H, 0:1], src=kn.reshape_dim(1, (H, 1)))
    nisa.tensor_copy(dst=KQ[0:P, 0:H, 1:2], src=qn.reshape_dim(1, (H, 1)))
    KQ2 = KQ.flatten_dims(1, 2)

    # bf16 copy of the incoming state (stationary operand), in 512-column pieces over two engines.
    S_bf = nl.ndarray((K, H * V), dtype=bf16, buffer=nl.sbuf)
    CW = 4 * V
    for c0 in range(0, H * V, CW):
        cw = min(CW, H * V - c0)
        eng = nisa.scalar_engine if (c0 // CW) % 2 == 0 else nisa.gpsimd_engine
        nisa.tensor_copy(dst=S_bf[0:K, c0:c0 + cw], src=S_all[0:K, c0:c0 + cw], engine=eng)

    # [S_h^T k_h | S_h^T q_h] for every head: V on partitions, two columns per head.
    kvq_ps = nl.ndarray((V, 2 * H), dtype=f32, buffer=nl.psum)
    for h in range(H):
        nisa.nc_matmul(kvq_ps[0:V, 2 * h:2 * h + 2], S_bf[0:K, h * V:(h + 1) * V], KQ2[0:P, 2 * h:2 * h + 2])
    kvq = nl.ndarray((V, H, 2), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=kvq.flatten_dims(1, 2), src=kvq_ps)
    kv = nl.ndarray((V, H), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=kv.reshape_dim(1, (H, 1)), data1=kvq[0:V, 0:H, 0:1], data2=eg.reshape_dim(1, (H, 1)),
                       op=nl.multiply)
    o = nl.ndarray((V, H), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=o.reshape_dim(1, (H, 1)), data1=kvq[0:V, 0:H, 1:2], data2=eg.reshape_dim(1, (H, 1)),
                       op=nl.multiply)

    # delta = (v - kv) * beta; out = qS + (q . k) * delta
    dl = nl.ndarray((V, H), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=dl, data1=vT, data2=kv, op=nl.subtract)
    nisa.tensor_tensor(dst=dl, data1=dl, data2=beta, op=nl.multiply)
    t2 = nl.ndarray((V, H), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=t2, data1=qk, data2=dl, op=nl.multiply)
    nisa.tensor_tensor(dst=o, data1=o, data2=t2, op=nl.add)

    # RMSNormGated over V (the partition axis): out * rsqrt(mean_V(out^2) + eps) * norm_weight * silu(z)
    o2 = nl.ndarray((V, H), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=o2, data1=o, data2=o, op=nl.multiply)
    ms = nl.ndarray((V, H), dtype=f32, buffer=nl.psum)
    nisa.nc_matmul(ms, ones, o2)
    rs = nl.ndarray((V, H), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=rs, data=ms, op=nl.rsqrt, scale=1.0 / V, bias=1e-6)
    nw = nl.ndarray((V, 1), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=nw, src=norm_weight.ap(pattern=[[1, V], [1, 1]], offset=0))
    y = nl.ndarray((V, H), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=y, data=o, op0=nl.multiply, operand0=nw, op1=nl.multiply, operand1=rs)
    sz = nl.ndarray((V, H), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=sz, data=zT, op=nl.sigmoid if gate == "sigmoid" else nl.silu)
    yb = nl.ndarray((V, H), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=yb, data1=y, data2=sz, op=nl.multiply)

    # delta^T and k^T (heads on partitions) for the outer products; y^T for the store.
    dkb = nl.ndarray((P, 2 * H), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=dkb[0:P, 0:H], src=dl)
    nisa.tensor_copy(dst=dkb[0:P, H:2 * H], src=kn)
    tp = nl.ndarray((H, 3 * P), dtype=bf16, buffer=nl.psum)
    nisa.nc_transpose(dst=tp[0:H, 0:P], data=dkb[0:P, 0:H])
    nisa.nc_transpose(dst=tp[0:H, P:2 * P], data=dkb[0:P, H:2 * H])
    nisa.nc_transpose(dst=tp[0:H, 2 * P:3 * P], data=yb)
    rT = nl.ndarray((H, 3 * P), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=rT, src=tp)
    nisa.dma_copy(dst=out, src=rT[0:H, 2 * P:3 * P])

    # Block-diagonal delta: Dbd[p, h * V + v] = delta_h[v] if p == h else 0.
    io = nl.ndarray((H, H), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(io, [[1, H]], offset=0, channel_multiplier=-1)  # j - p
    iof = nl.ndarray((H, H), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=iof, src=io)
    ident = nl.ndarray((H, H, 1), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_scalar(ident.flatten_dims(1, 2), iof, op0=nl.equal, operand0=0.0)
    Dbd = nl.ndarray((H, H, V), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=Dbd, data1=rT.ap(pattern=[[3 * P, H], [0, H], [1, V]], offset=0),
                       data2=ident.ap(pattern=[[H, H], [1, H], [0, V]], offset=0), op=nl.multiply)
    Dbd2 = Dbd.flatten_dims(1, 2)
    kmat = rT[0:H, P:2 * P]

    # S_out = exp(g) * S + k delta^T, 4 heads (512 columns) per matmul and PSUM bank.
    for c0 in range(0, H * V, CW):
        cw = min(CW, H * V - c0)
        op_ps = nl.ndarray((K, cw), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(op_ps, kmat, Dbd2[0:H, c0:c0 + cw])
        for hh in range(cw // V):
            h = c0 // V + hh
            nisa.scalar_tensor_tensor(dst=S_all[0:K, h * V:(h + 1) * V], data=S_all[0:K, h * V:(h + 1) * V],
                                      op0=nl.multiply, operand0=eg[0:P, h:h + 1], op1=nl.add,
                                      operand1=op_ps[0:K, hh * V:(hh + 1) * V])

