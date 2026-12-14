# µSmith for Trainium (usmith-neuron)

A factory for **serving engines built for one model on one AWS Trainium target**, after
[µSmith: An Agentic Factory for the Fastest Specialized LLM Serving Engines](https://arxiv.org/abs/2612.02898)
(Ding, Su, et al., NVIDIA / University of Toronto, 2026).

vllm-neuron and sglang-neuron are general: the same engine serves many models. µSmith instead has
coding agents build one engine for **one model, one hardware target and one workload**, then optimize
it across every layer of the stack. This repo applies that method to Neuron. Each decision starts from
**hardware entitlement**: compute how fast a step could run from the bytes it must move and the work it
must do, measure how fast it runs, and attribute the difference. The method follows the
[Hardware Entitlement to Roofline curriculum](https://groundedai.tech/blog/hardware-entitlement-roofline-curriculum/)
and uses the [Neuron agentic development skills](https://github.com/aws-neuron/neuron-agentic-development).

First target: **Qwen/Qwen3-8B**, bf16, single-user decode latency, against tuned vllm-neuron and
sglang-neuron (`campaigns/qwen3-8b-latency/GOAL.md`).

## Models

Each engine keeps its own results, raw bench links and known issues in its README.

| model | target | engine README |
|---|---|---|
| Qwen/Qwen3-8B | trn2.3xlarge, TP8, LNC1, bf16 | [`engines/qwen3_8b/README.md`](engines/qwen3_8b/README.md) |
| Qwen/Qwen3.6-35B-A3B (MoE + Gated DeltaNet) | trn2.3xlarge, TP8, LNC1, bf16 | [`engines/qwen3_6_35b_a3b/README.md`](engines/qwen3_6_35b_a3b/README.md) |

## How a decode step runs on device

```
host (Rust, usmith-serve)                       device (one NeuronCore)
  tokens, positions, slots, block table  --->  prep    embedding gather, RoPE cos/sin gather
  + derived: positions as f32,                  layers  36 x [rmsnorm, QKV, QK-norm, RoPE, paged GQA
    per-KV-head block table, KV rows                     attention, KV slot write, o_proj, residual,
                                                         rmsnorm, SwiGLU MLP, residual]
  next token (4 bytes)                   <---  head    rmsnorm, lm_head, argmax
```

* The kernels come from the NKI Library (nkilib) in the Neuron container. The all-layers kernel uses
  the attention block from nkilib's gpt_oss "giga kernel", which names its DMA instructions per layer
  and writes the KV cache in-kernel. That is what lets 36 copies of the layer live in one NEFF
  (recipe and failed attempts: `TACTICS.md`, entries 4 to 6).
* The manifest describes a step as an ordered list of NEFF calls. Each call binds NEFF tensor names to
  resident tensors (weights, KV cache), step inputs, or activations that stay in device memory between
  calls (`rust/usmith-serve/src/executor/staged.rs`). Weights and the KV cache are loaded once and stay
  on device; per step the host writes a few small inputs and reads back the next token.

## Quickstart

CPU only (no Trainium needed):

```bash
pip install -e ".[test,hf]"
python -m pytest -q tests                                   # factory tests
usmith programs campaigns/qwen3-8b-latency                  # verify every bucket program
usmith entitle  campaigns/qwen3-8b-latency --phase decode --bucket 1 --kv-len 2048

# Rust engine on CPU: reference kernels through the Python step worker (toy model)
(cd rust/usmith-serve && USMITH_PYTHON=$(which python) cargo test -- --include-ignored)
(cd rust/usmith-serve && cargo run --release -- --repo ../.. --campaign campaigns/qwen3-8b-latency --toy --port 8000) &
usmith bench --url http://127.0.0.1:8000 --label toy --cores 1 --concurrency 1 --isl 64 --osl 16 --vocab 512 --duration 10
```

On a trn2 host with the Neuron SDK container (NKI 0.8, nkilib, libnrt):

```bash
export NEURON_LOGICAL_NC_CONFIG=1
# compile prep / layers / head and export weights + manifest (~16 GB; put it on local disk or /dev/shm)
python -m engines.qwen3_8b.device build --model-path /path/to/Qwen3-8B -o /dev/shm/qwen3
(cd rust/usmith-serve && cargo build --release --features neuron)
NEURON_RT_VISIBLE_CORES=0 rust/usmith-serve/target/release/usmith-serve \
    --executor nrt --manifest /dev/shm/qwen3/manifest.json --port 8000
curl -s 127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
    -d '{"prompt": "The capital of France is", "max_tokens": 24, "temperature": 0}'
usmith bench --url http://127.0.0.1:8000 --label usmith --cores 1 --concurrency 1 --isl 1024 --osl 512 --duration 300
python scripts/logit_gate.py --campaign campaigns/qwen3-8b-latency --url http://127.0.0.1:8000
```

TP4 (4 NeuronCores):

```bash
export NEURON_LOGICAL_NC_CONFIG=1 NKI_LNC1_SHARED_HBM=1
python -m engines.qwen3_8b.device build-tp4 --model-path /path/to/Qwen3-8B -o /dev/shm/qwen3_tp4
for c in 256 1024 2048; do d=/dev/shm/qwen3_tp4/neff/prefill_$c; mkdir -p $d  # USMITH_TP4_CONTEXT=4096 adds 3584 4096
  NKI_ARTIFACTS_DIR=$d python -m engines.qwen3_8b.device compile-prefill-tp4 $c $d; done
python -m engines.qwen3_8b.device add-prefill-tp4 /dev/shm/qwen3_tp4/manifest.json
NEURON_RT_ROOT_COMM_ID=127.0.0.1:62182 NEURON_RT_VISIBLE_CORES=0-3 rust/usmith-serve/target/release/usmith-serve \
    --executor nrt --manifest /dev/shm/qwen3_tp4/manifest.json --port 8000
```

The server binds 127.0.0.1 only and has no authentication. To reach it from another machine, use an
SSH tunnel: `ssh -L 8000:127.0.0.1:8000 <host>`.

To run a campaign with Claude Code, start it at the repo root on a Trainium host:
"Run campaign qwen3-8b-latency". `CLAUDE.md` and the campaign's `GOAL.md` define the loop and the
success criteria.

## The method, mapped from the paper to Neuron

| µSmith (GPU) | here (Trainium) | state |
|---|---|---|
| Agent loop: GOAL, STATUS, LOOP, TACTICS; keep a change only if faster and every gate passes | `campaigns/<c>/`, `methodology/LOOP.md`, `usmith tactic`, `usmith gates` | in use |
| Entitlement (implicit in the paper) | `usmith entitle`: ideal floor vs as-written floor vs measured, per kernel, step, deployment | in use |
| Static graph IR, verifier, memory planner | `usmith/graph/`: derived data edges, explicit schedule edges (NKI `with_schedule`), verifier, planner | CPU only |
| Kernels written from source | NKI kernels; on device today, nkilib kernels composed in `engines/qwen3_8b/kernels/step.py` | in use |
| One CUDA graph per step | one NEFF per step (embedding, all layers, head) | in use |
| Communication inside compute kernels | in-kernel collectives for TP | not yet |
| Benchmark and Pareto frontier vs tuned baselines | `usmith bench`, `usmith pareto` | engine only, no baselines yet |

## Layout

```
usmith/              the factory, shared by every engine
  hw.py, roofline.py, entitle.py   roofs, W/Q tables, entitlement and gap reports
  graph/             step-graph IR, verifier, memory planner, NKI lowering
  kernels/           kernel registry and NumPy reference kernels (the correctness oracle)
  models/qwen3.py    reference step programs, HF weight mapping, safetensors reader
  runtime/           CPU reference engine, step worker for the Rust engine, export (manifests, weights)
  bench/, loop/      benchmark client and Pareto comparison; TACTICS log and gates
rust/usmith-serve/   the serving engine: HTTP server, scheduler, KV pages, step loop
  src/executor/      pyref (CPU reference via Python), nrt (libnrt on NeuronCores), staged (step plans)
  examples/          device probes: single NEFF runner, TP all-reduce probe
engines/qwen3_8b/    the Qwen3-8B engine (agents own it): device.py builds and exports the device step
campaigns/           qwen3-8b-latency (active), qwen3-8b-frontier
methodology/         LOOP, ENTITLEMENT, KERNELS, RUNTIME, SKILLS
scripts/             logit and GSM8K gates, baseline launchers, device probes (scripts/probe)
```
