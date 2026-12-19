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

Engines so far: **Qwen/Qwen3-8B** (dense), **Qwen/Qwen3.6-35B-A3B** (MoE + Gated DeltaNet) and
**Qwen4-35B-A3B** (Qwen3.6 plus hyper-connections, per-layer n-gram embeddings and vision), bf16, on
one trn2.3xlarge, each measured against upstream vllm-neuron on the same box; and
**deepseek-ai/DeepSeek-V4.1-Flash** (384-expert MoE, compressed sparse attention, hyper-connections,
engram) on a trn2.48xlarge at TP64 (goals: each campaign's `GOAL.md`).

## Models

Each engine keeps its own results, raw bench links and known issues in its README.

| model | target | engine README |
|---|---|---|
| Qwen/Qwen3-8B | trn2.3xlarge, TP8, LNC1, bf16 | [`engines/qwen3_8b/README.md`](engines/qwen3_8b/README.md) |
| Qwen/Qwen3.6-35B-A3B (MoE + Gated DeltaNet) | trn2.3xlarge, TP8, LNC1, bf16 | [`engines/qwen3_6_35b_a3b/README.md`](engines/qwen3_6_35b_a3b/README.md) |
| Qwen4-35B-A3B (MoE + Gated DeltaNet, hyper-connections, n-gram embeddings, vision) | trn2.3xlarge, TP8, LNC1, bf16 | [`engines/qwen4_35b_a3b/README.md`](engines/qwen4_35b_a3b/README.md) |
| deepseek-ai/DeepSeek-V4.1-Flash (MoE, compressed sparse attention, hyper-connections, engram) | trn2.48xlarge, TP64, LNC2, bf16 linears + e4m3 experts | [`engines/deepseek_v4_1_flash/README.md`](engines/deepseek_v4_1_flash/README.md) |

## How the agents work

```mermaid
flowchart TD
    subgraph SETUP ["Start of a campaign"]
        direction LR
        G["Goal, set by a human"] --> R["Read reference engines"] --> E["Best possible step time"]
    end
    subgraph CPU ["CPU machine"]
        direction LR
        K["Change one kernel"] --> S["Simulate vs HF golden"] --> P["Predict step time"]
    end
    subgraph DEV ["trn2.3xlarge"]
        direction LR
        M["Measure and profile"] --> T["Log result in TACTICS"]
    end
    SETUP --> CPU --> DEV
    DEV -- "gap left: next change" --> CPU
    DEV -- "goal met" --> B["Serve and benchmark"]
    DEV -. "new check or tool" .-> HN["Harness improves:<br/>the next model starts with it"]
```

Every change is logged in the campaign's `tactics.jsonl` with its prediction, floor and outcome (kept,
dropped or reverted; `usmith tactic show` renders it); hooks and `usmith audit` enforce the rules in `methodology/`.

## Enablement time

Agent time to bring up each engine, from commit and bench timestamps (lower bounds). The CPU agent runs
on a small CPU-only instance (NKI simulator, `neuronx-cc` on CPU, HF goldens); the device agent on a
trn2.3xlarge.

| model | CPU agent | device agent | calendar |
|---|---|---|---|
| Qwen3-8B | none (started on device) | ~13.7 h | 2026-12-09 to 2026-12-12 |
| Qwen3.6-35B-A3B | ~5.4 h | ~6.8 h | 2026-12-12 to 2026-12-14 |
| Qwen4-35B-A3B | ~1.4 h | ~3.0 h | 2026-12-14 to 2026-12-15 |
| DeepSeek-V4.1-Flash | ~5.1 h | ~6.5 h (trn2.48xlarge) | 2026-12-16 |

## The harness improves with each model

Each campaign turns its slow spots and mistakes into tools, checks or rules in `usmith/` and
`methodology/`, so the next model starts with them. Qwen3.6-35B-A3B (MoE + Gated DeltaNet, a harder model
than Qwen3-8B) took about half the device-agent time (6.8 h against 13.7 h). It ran a CPU phase first (simulator and goldens), and
the device phase reused the 8B tools. Qwen4-35B-A3B (Qwen3.6 plus hyper-connections and per-layer n-gram embeddings)
went from first commit to a serving bench in about 4.4 h of agent time (1.4 h CPU, 3.0 h device).

| campaign | added to the harness |
|---|---|
| Qwen3-8B | `usmith entitle` on the host you run on; `usmith attribute` and `usmith timeline` to map a device profile to step nodes; `usmith brief`, `lease` (HBM core pairs, ports, host memory) and `audit`; the stop rule after 3 directions in a row not kept; the rule that a process owns both cores of an HBM pair |
| Qwen3.6-35B-A3B | a 256-step drift check for stateful kernels; a prediction against the floor for every kept change; `usmith lint` (LNC1 HBM pairs, DMA count and row size); Pydantic schemas for campaign files; hooks that block edits to the goal and the method; `usmith orient`; the project-init reference gate; the serving law and scheduler simulator (`usmith law`, `usmith sweep`) |
| Serving fix (issue #22) | `usmith audit` fails any committed bench JSON whose output token count is not requests x OSL |
| Qwen4-35B-A3B | first campaign to start through the reference gate; the step test now fails on a buffer name created twice in one trace, which the device compiler rejects and the simulator accepts; the logits gate judges the device against an fp32 golden (no worse than bf16 transformers) |

## How a decode step runs on device (Qwen3-8B)

Qwen3.6-35B-A3B's step (Gated DeltaNet and MoE layers, prefill chunks and decode rows in one NEFF) is
described in [its engine README](engines/qwen3_6_35b_a3b/README.md).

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
  (recipe and failed attempts: `usmith tactic show campaigns/qwen3-8b-latency 4 5 6`).
* The manifest describes a step as an ordered list of NEFF calls. Each call binds NEFF tensor names to
  resident tensors (weights, KV cache), step inputs, or activations that stay in device memory between
  calls (`rust/usmith-serve/src/executor/staged.rs`). Weights and the KV cache are loaded once and stay
  on device; per step the host writes a few small inputs and reads back the next token.

## Quickstart

The commands below are for Qwen3-8B; Qwen3.6-35B-A3B's kernels, tests and campaign are linked from its
engine README.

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

To run a campaign with Claude Code, start it at the repo root (on a Trainium host for device work, or on
any CPU host for simulator and compile work): "Run campaign <name>". With more than one active campaign,
name it in `.usmith/active` or `USMITH_CAMPAIGN`. `CLAUDE.md`, the campaign's `GOAL.md` and
`methodology/HARNESS.md` define the loop, the success criteria and the rules for changing the harness.

## The method, mapped from the paper to Neuron

| µSmith (GPU) | here (Trainium) | state |
|---|---|---|
| Agent loop: GOAL, STATUS, LOOP, TACTICS; keep a change only if faster and every gate passes | `campaigns/<c>/`, `methodology/LOOP.md`, `usmith tactic`, `usmith gates` | in use |
| Entitlement (implicit in the paper) | `usmith entitle`: ideal floor vs as-written floor vs measured, per kernel, step, deployment | in use |
| Static graph IR, verifier, memory planner | `usmith/graph/`: derived data edges, explicit schedule edges (NKI `with_schedule`), verifier, planner | CPU only |
| Kernels written from source | NKI kernels: nkilib kernels composed for Qwen3-8B (`engines/qwen3_8b/kernels/step.py`); kernels written for Qwen3.6-35B-A3B's MoE and Gated DeltaNet layers (`engines/qwen3_6_35b_a3b/kernels/`) | in use |
| One CUDA graph per step | one NEFF per step (embedding, all layers, head) | in use |
| Communication inside compute kernels | in-kernel collectives for TP | not yet |
| Benchmark and Pareto frontier vs tuned baselines | `usmith bench`, `usmith pareto`, `vllm bench serve` against vllm-neuron on the same box | in use (results in each engine README) |

## Layout

```
usmith/              the factory, shared by every engine
  hw.py, roofline.py, entitle.py   roofs, W/Q tables, entitlement and gap reports
  graph/             step-graph IR, verifier, memory planner, NKI lowering
  kernels/           kernel registry and NumPy reference kernels (the correctness oracle)
  models/            reference step programs and HF weight mapping (qwen3.py; other models live in engines/)
  runtime/           CPU reference engine, step worker for the Rust engine, export (export.py; an engine may define export_campaign)
  bench/, loop/      benchmark client and Pareto comparison; TACTICS log and gates
rust/usmith-serve/   the serving engine: HTTP server, scheduler, KV pages, step loop
  src/executor/      pyref (CPU reference via Python), nrt (libnrt on NeuronCores), staged (step plans)
  examples/          device probes: single NEFF runner, TP all-reduce probe
engines/             one engine per model (agents own them); each has a README with results
  qwen3_8b/          Qwen3-8B: device.py builds and exports the device step
  qwen3_6_35b_a3b/   Qwen3.6-35B-A3B: NKI kernels, simulator tests, export and build
  qwen4_35b_a3b/     Qwen4-35B-A3B: text and vision kernels, logits gate, export and build
  deepseek_v4_1_flash/  DeepSeek-V4.1-Flash: TP64 NKI kernels, step build, export, device rollout check
campaigns/           qwen3-8b-latency, qwen3.6-35b-a3b, qwen4-35b-a3b, qwen4-35b-a3b-vision,
                     deepseek-v4.1-flash
methodology/         LOOP, BRIEF, DEVICE, ENTITLEMENT, KERNELS, RUNTIME, SKILLS, HARNESS; hw/<chip>.md
scripts/             logit and GSM8K gates, baseline launchers, device probes (scripts/probe)
```
