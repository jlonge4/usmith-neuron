"""Step executors: run one program (one bucket) per serving step.

``CpuExecutor`` runs programs with the NumPy reference kernels. It is the
correctness oracle: the Python step worker serves it to the Rust engine
(``rust/usmith-serve``, executor ``pyref``), and the gates compare the device
engine against it. State (the KV cache) is shared across all bucket programs by
tensor name. The device executor lives in Rust (``nrt``).
"""
from __future__ import annotations

import numpy as np

from ..graph.ir import Program
from ..graph.verify import verify
from ..kernels import registry

_NP = {"bf16": np.float32, "fp16": np.float32, "fp32": np.float32, "fp8": np.float32, "fp4": np.float32,
       "e8m0": np.float32, "int8": np.int8,
       "int32": np.int32, "int64": np.int64}


class StepExecutor:
    programs: dict

    def run(self, key, inputs: dict) -> dict:  # pragma: no cover - interface
        raise NotImplementedError


class CpuExecutor(StepExecutor):
    def __init__(self, programs: dict, weights: dict):
        self.programs = programs
        for p in programs.values():
            verify(p)
        self.weights = weights
        self.state = {}
        any_prog = next(iter(programs.values()))
        for t in any_prog.tensors.values():
            if t.kind == "state":
                self.state[t.name] = np.zeros(t.shape, _NP[t.dtype])
            if t.kind == "weight" and t.name not in weights:
                raise KeyError(f"missing weight {t.name}")

    def run(self, key, inputs: dict) -> dict:
        prog: Program = self.programs[key]
        env = {}
        for name, t in prog.tensors.items():
            if t.kind == "weight":
                env[name] = self.weights[name]
            elif t.kind == "state":
                env[name] = self.state[name]
            elif t.kind == "input":
                a = np.asarray(inputs[name])
                if a.shape != t.shape:
                    raise ValueError(f"input {name}: expected {t.shape}, got {a.shape}")
                env[name] = a
        for n in prog.nodes:
            spec = registry.get(n.kernel)
            ins = [env[r] for r in n.reads]
            outs = [env.get(w) for w in n.writes]
            res = spec.ref(n.attrs, ins, outs)
            for w, r in zip(n.writes, res):
                env[w] = r
                if prog.tensors[w].kind == "state":
                    self.state[w] = r
        return {name: env[name] for name, t in prog.tensors.items() if t.kind == "output"}
