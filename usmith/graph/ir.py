"""Explicit, static graphs of kernels -- the agents' search space.

A ``Program`` is one rank's share of one serving step (prefill or decode, for
one bucket). It says, before anything runs, which kernels the step launches and
what each may wait for. Nodes call registered kernels on named tensors; edges
order them.

Edges
-----
``data``     derived automatically from each call's declared reads/writes
             (RAW, WAR, WAW). Agents never track hazards by hand. On Neuron
             these are tile dependencies the NKI compiler turns into semaphore
             waits inside the step kernel.
``runtime``  explicit "consumer waits for producer to finish", with no data
             between them. Lowers to ``kernel.with_schedule(...,
             kind=nisa.dependency.runtime)`` (a hardware semaphore wait).
``schedule`` explicit ordering hint with NO synchronization: the consumer may
             start in the same cycle and overlap the producer on another
             engine. Lowers to ``kind=nisa.dependency.schedule``. Only legal
             when no data flows between the two (the verifier enforces it).

``data`` and ``runtime`` edges are *completion* edges: they prove the producer
finished. ``schedule`` edges prove nothing, so the memory planner ignores them.

What the agents write is what runs: nothing here rewrites a program except the
explicit ``fuse`` edit an agent asks for.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

from ..kernels import registry

TENSOR_KINDS = ("weight", "input", "output", "temp", "state")
EDGE_KINDS = ("data", "runtime", "schedule")
COMPLETION = ("data", "runtime")


@dataclass
class Tensor:
    name: str
    shape: tuple
    dtype: str
    kind: str

    def nbytes(self) -> int:
        from ..roofline import DTYPE_BYTES
        n = 1
        for s in self.shape:
            n *= int(s)
        return int(-(-n * DTYPE_BYTES[self.dtype] // 1))  # fp4 packs two per byte: round up


@dataclass
class Node:
    name: str
    kernel: str
    reads: list
    writes: list
    attrs: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Edge:
    src: str
    dst: str
    kind: str
    why: str = ""


class Program:
    def __init__(self, name: str, phase: str = "decode", meta: dict | None = None):
        self.name = name
        self.phase = phase
        self.meta = dict(meta or {})
        self.tensors: dict[str, Tensor] = {}
        self.nodes: list[Node] = []
        self.extra_edges: list[Edge] = []
        self._counter = 0

    # ----------------------------------------------------------- tensors
    def add_tensor(self, name, shape, dtype, kind) -> str:
        if kind not in TENSOR_KINDS:
            raise ValueError(f"tensor kind must be one of {TENSOR_KINDS}")
        if name in self.tensors:
            raise KeyError(f"tensor {name!r} already exists")
        self.tensors[name] = Tensor(name, tuple(int(s) for s in shape), dtype, kind)
        return name

    def input(self, name, shape, dtype):
        return self.add_tensor(name, shape, dtype, "input")

    def weight(self, name, shape, dtype):
        return self.add_tensor(name, shape, dtype, "weight")

    def state(self, name, shape, dtype):
        return self.add_tensor(name, shape, dtype, "state")

    # ----------------------------------------------------------- calls
    def _fresh(self, base):
        self._counter += 1
        return f"{base}.{self._counter}"

    def call(self, kernel: str, reads: list, *, name: str | None = None, outs: list | None = None,
             out_kinds: list | None = None, **attrs) -> list:
        """Append a kernel call.

        Output tensors are created from the kernel's ``infer``. ``outs`` names
        them (default: fresh temp names); ``out_kinds`` can mark some as
        ``output``. For in-place kernels (e.g. kv_write) ``outs`` must name the
        existing state tensors being written.
        """
        spec = registry.get(kernel)
        for r in reads:
            if r not in self.tensors:
                raise KeyError(f"{kernel}: unknown input tensor {r!r}")
        in_specs = [(self.tensors[r].shape, self.tensors[r].dtype) for r in reads]
        out_specs = spec.infer(attrs, *in_specs)
        node_name = name or self._fresh(kernel)
        if outs is None:
            outs = [f"{node_name}:{i}" for i in range(len(out_specs))]
        if len(outs) != len(out_specs):
            raise ValueError(f"{kernel} produces {len(out_specs)} outputs, got names {outs}")
        kinds = out_kinds or ["temp"] * len(outs)
        for o, (shape, dt), k in zip(outs, out_specs, kinds):
            if o in self.tensors:
                if not spec.inplace_writes and self.tensors[o].kind != "output":
                    raise ValueError(f"{kernel} writes existing tensor {o!r} but is not an in-place kernel")
            else:
                self.add_tensor(o, shape, dt, k)
        if any(n.name == node_name for n in self.nodes):
            raise KeyError(f"node {node_name!r} already exists")
        self.nodes.append(Node(node_name, kernel, list(reads), list(outs), dict(attrs)))
        return outs

    def runtime_edge(self, consumer: str, producer: str, why: str = ""):
        self.extra_edges.append(Edge(producer, consumer, "runtime", why))

    def schedule_edge(self, consumer: str, producer: str, why: str = ""):
        self.extra_edges.append(Edge(producer, consumer, "schedule", why))

    # ----------------------------------------------------------- queries
    def node(self, name) -> Node:
        for n in self.nodes:
            if n.name == name:
                return n
        raise KeyError(name)

    def index(self) -> dict:
        return {n.name: i for i, n in enumerate(self.nodes)}

    def edges(self) -> list[Edge]:
        """Data edges derived from reads/writes in program order, plus explicit edges."""
        last_writer: dict[str, str] = {}
        readers_since: dict[str, list] = {}
        out: list[Edge] = []
        seen = set()

        def add(s, d, why):
            if s != d and (s, d, "data") not in seen:
                seen.add((s, d, "data"))
                out.append(Edge(s, d, "data", why))

        for n in self.nodes:
            for r in n.reads:
                if r in last_writer:
                    add(last_writer[r], n.name, f"RAW {r}")
            for w in n.writes:
                if w in last_writer:
                    add(last_writer[w], n.name, f"WAW {w}")
                for rd in readers_since.get(w, []):
                    add(rd, n.name, f"WAR {w}")
            for r in n.reads:
                readers_since.setdefault(r, []).append(n.name)
            for w in n.writes:
                last_writer[w] = n.name
                readers_since[w] = []
        return out + list(self.extra_edges)

    def preds(self, kinds=EDGE_KINDS) -> dict:
        p = {n.name: [] for n in self.nodes}
        for e in self.edges():
            if e.kind in kinds:
                p[e.dst].append(e.src)
        return p

    def completion_ancestors(self) -> dict:
        """node -> set of nodes proven finished before it starts."""
        preds = self.preds(COMPLETION)
        anc: dict[str, set] = {}
        for n in self.nodes:  # program order is topological (verifier checks)
            s = set()
            for p in preds[n.name]:
                s.add(p)
                s |= anc[p]
            anc[n.name] = s
        return anc

    def critical_path(self, node_time: dict) -> tuple[float, list]:
        """Longest path over completion edges, given per-node times (s).

        Schedule edges impose no wait, so they are not on the path. Nodes with
        no completion path between them are treated as able to overlap -- an
        optimistic model; the measured step time is the ground truth.
        """
        preds = self.preds(COMPLETION)
        finish, best_pred = {}, {}
        for n in self.nodes:
            start, bp = 0.0, None
            for p in preds[n.name]:
                if finish[p] > start:
                    start, bp = finish[p], p
            finish[n.name] = start + node_time.get(n.name, 0.0)
            best_pred[n.name] = bp
        if not finish:
            return 0.0, []
        end = max(finish, key=lambda k: finish[k])
        path = [end]
        while best_pred[path[-1]] is not None:
            path.append(best_pred[path[-1]])
        return finish[end], path[::-1]

    def readers(self) -> dict:
        r: dict[str, list] = {t: [] for t in self.tensors}
        for n in self.nodes:
            for t in n.reads:
                r.setdefault(t, []).append(n.name)
        return r

    def writers(self) -> dict:
        w: dict[str, list] = {t: [] for t in self.tensors}
        for n in self.nodes:
            for t in n.writes:
                w.setdefault(t, []).append(n.name)
        return w

    # ----------------------------------------------------------- edits
    def copy(self) -> Program:
        return copy.deepcopy(self)

    def fuse(self, node_names: list, kernel: str, name: str | None = None, **attrs) -> Program:
        """Replace consecutive nodes with one call to a fused kernel.

        The fused kernel's reads are the group's external inputs (in first-use
        order) and its writes are the group's writes that are read outside the
        group or are outputs/state; temps used only inside the group disappear
        (they stay on chip -- that is the point). The fused kernel's ``infer``
        must agree with those tensors or the verifier will reject the program.
        Explicit edges touching fused nodes are re-pointed to the new node.
        """
        prog = self.copy()
        idx = prog.index()
        pos = sorted(idx[n] for n in node_names)
        if pos != list(range(pos[0], pos[0] + len(pos))):
            raise ValueError("fuse: nodes must be consecutive in program order")
        group = [prog.nodes[i] for i in pos]
        gset = {n.name for n in group}
        produced, ext_in = set(), []
        for n in group:
            for r in n.reads:
                if r not in produced and r not in ext_in:
                    ext_in.append(r)
            produced.update(n.writes)
        readers = prog.readers()
        keep = []
        for n in group:
            for w in n.writes:
                t = prog.tensors[w]
                used_outside = any(r not in gset for r in readers[w])
                if (used_outside or t.kind in ("output", "state")) and w not in keep:
                    keep.append(w)
        dropped = [w for w in produced if w not in keep and prog.tensors[w].kind == "temp"]
        new_name = name or f"fused[{'+'.join(n.name for n in group)}]"
        spec = registry.get(kernel)
        out_specs = spec.infer(attrs, *[(prog.tensors[r].shape, prog.tensors[r].dtype) for r in ext_in])
        if len(out_specs) != len(keep):
            raise ValueError(f"fuse: {kernel} infers {len(out_specs)} outputs but the group exports {keep}")
        for w, (shape, dt) in zip(keep, out_specs):
            t = prog.tensors[w]
            if tuple(shape) != t.shape or dt != t.dtype:
                raise ValueError(f"fuse: {kernel} output {w} is {shape}/{dt}, group produced {t.shape}/{t.dtype}")
        fused = Node(new_name, kernel, ext_in, keep, attrs)
        prog.nodes[pos[0]: pos[-1] + 1] = [fused]
        for d in dropped:
            del prog.tensors[d]
        prog.extra_edges = [
            Edge(new_name if e.src in gset else e.src, new_name if e.dst in gset else e.dst, e.kind, e.why)
            for e in prog.extra_edges
            if not (e.src in gset and e.dst in gset)
        ]
        return prog

    # ----------------------------------------------------------- display
    def summary(self) -> str:
        from collections import Counter
        c = Counter(n.kernel for n in self.nodes)
        kinds = Counter(e.kind for e in self.edges())
        w = sum(t.nbytes() for t in self.tensors.values() if t.kind == "weight")
        return (
            f"{self.name} [{self.phase}] nodes={len(self.nodes)} "
            f"edges={dict(kinds)} weights={w/1e9:.3f} GB kernels={dict(c)}"
        )
