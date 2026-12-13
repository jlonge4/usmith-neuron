"""A toy recurrent model with per-sequence state, served over the step worker protocol.

The Rust engine's per-sequence state handling (``rust/usmith-serve``: state slots, zeroing on
admission, abort) is tested against this worker through the ``pyref`` executor
(``rust/usmith-serve/tests/state.rs``). It stands in for the Gated DeltaNet layers of Qwen3.6:

* every sequence's state lives in slot-indexed arrays, the same form as the resident ``seq_state``
  tensors (``conv_state [S, C, K-1]``, ``rec_state [S, Hv, dk, dv]``); slot 0 is scratch;
* one Gated DeltaNet layer (causal conv, L2-normalised q/k, gated delta rule) feeds the logits, so a
  wrong or stale state changes the tokens;
* the worker also checks the engine: each slot counts the tokens it absorbed, and a real row must
  run on a slot that holds exactly ``position`` tokens. A slot that was not zeroed when a new request
  took it, or a row given another request's slot, fails the step with an error (the reply's
  ``error``), as does a step with two real rows on one slot.

Protocol (one JSON object per line), as ``usmith.runtime.stepworker`` plus:

* the header has ``"state_slots": S`` and ``"prefill_back_pad": true`` (and ``"mixed_chunk"`` with
  ``--mixed-chunk``);
* ``{"op": "reset_state", "slots": [...]}`` zeroes those slots and replies ``{"ok": true}``;
* steps carry ``state_slots`` (decode rows, 0 = padded row) and ``state_slot`` (the chunk).

    python -m usmith.runtime.toy_state --slots 5 [--seed 0] [--mixed-chunk 4] [--no-zero]

``--no-zero`` makes ``reset_state`` a no-op: the control that shows the checks catch a missing reset.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

LAYOUT = {"page_size": 4, "num_pages": 64, "max_pages_per_seq": 16}
DECODE_BUCKETS = [1, 2, 4]
PREFILL_BUCKETS = [4, 8]


def _silu(x):
    return x / (1.0 + np.exp(-x))


def _softplus(x):
    return np.log1p(np.exp(x))


def _l2(x):
    return x / np.sqrt((x * x).sum(-1, keepdims=True) + 1e-6)


class ToyGdn:
    """One Gated DeltaNet layer plus embedding/unembedding, with slot-indexed state (fp32)."""

    def __init__(self, slots: int, seed: int = 0, vocab: int = 64, hidden: int = 16, hk: int = 1, hv: int = 2,
                 dk: int = 8, dv: int = 8, conv_k: int = 4, zero_on_reset: bool = True):
        if slots < 2:
            raise ValueError("need >= 2 state slots (slot 0 is scratch)")
        rng = np.random.default_rng(seed)
        self.vocab, self.hk, self.hv, self.dk, self.dv = vocab, hk, hv, dk, dv
        c = 2 * hk * dk + hv * dv
        n = lambda *s, sc=1.0: (sc * rng.standard_normal(s)).astype(np.float32)
        self.emb = n(vocab, hidden)
        self.wqkv = n(hidden, c, sc=hidden ** -0.5)
        self.conv_w = n(c, conv_k, sc=0.5)
        self.wb, self.wa = n(hidden, hv, sc=hidden ** -0.5), n(hidden, hv, sc=hidden ** -0.5)
        self.a_log, self.dt_bias = n(hv, sc=0.3), n(hv, sc=0.3)
        self.wout = n(hv * dv, vocab, sc=3.0)
        self.conv_state = np.zeros((slots, c, conv_k - 1), np.float32)
        self.rec_state = np.zeros((slots, hv, dk, dv), np.float32)
        self.count = np.zeros(slots, np.int64)
        self.zero_on_reset = zero_on_reset

    @property
    def slots(self) -> int:
        return self.count.shape[0]

    def reset(self, slots) -> None:
        for s in slots:
            if not 0 < s < self.slots:
                raise ValueError(f"reset of state slot {s} (valid: 1..{self.slots - 1})")
            if self.zero_on_reset:
                self.conv_state[s] = 0
                self.rec_state[s] = 0
                self.count[s] = 0

    def _token(self, slot: int, tok: int) -> np.ndarray:
        hk, hv, dk, dv = self.hk, self.hv, self.dk, self.dv
        x = self.emb[tok]
        qkv = x @ self.wqkv
        hist = np.concatenate([self.conv_state[slot], qkv[:, None]], axis=1)  # [C, K]
        y = _silu((hist * self.conv_w).sum(1))
        self.conv_state[slot] = hist[:, 1:]
        q = _l2(y[:hk * dk].reshape(hk, dk)) / np.sqrt(dk)
        k = _l2(y[hk * dk:2 * hk * dk].reshape(hk, dk))
        v = y[2 * hk * dk:].reshape(hv, dv)
        beta = 1.0 / (1.0 + np.exp(-(x @ self.wb)))
        g = -np.exp(self.a_log) * _softplus(x @ self.wa + self.dt_bias)
        o = np.empty((hv, dv), np.float32)
        for h in range(hv):
            kh = h // (hv // hk)
            s = self.rec_state[slot, h] * np.exp(g[h])
            s = s + np.outer(k[kh], beta[h] * (v[h] - s.T @ k[kh]))
            self.rec_state[slot, h] = s
            o[h] = s.T @ q[kh]
        self.count[slot] += 1
        return o.reshape(-1) @ self.wout

    def run_seq(self, slot: int, pos: int, toks, check: bool = True) -> int:
        """Absorb ``toks`` (positions ``pos``..) into ``slot``; the next token after the last one."""
        if check:
            if slot == 0:
                raise ValueError("a real row on the scratch state slot 0")
            if self.count[slot] != pos:
                raise ValueError(f"state slot {slot} holds {self.count[slot]} tokens, row starts at position {pos}")
        logits = None
        for t in toks:
            logits = self._token(slot, int(t))
        return int(np.argmax(logits))

    def step(self, phase: str, bucket: int, inp: dict) -> list:
        ss = [int(s) for s in inp.get("state_slots", [])]
        s1 = [int(s) for s in inp.get("state_slot", [])]
        real = [s for s in ss + s1 if s != 0]
        if len(real) != len(set(real)):
            raise ValueError(f"two rows of one step on one state slot: {ss} {s1}")
        toks, pos = inp["tokens"], inp["positions"]
        out = []
        c = {"decode": 0, "prefill": bucket, "mixed": len(toks) - bucket}[phase]
        if phase != "decode":
            if len(s1) != 1:
                raise ValueError("chunk without one state_slot")
            start, end = int(pos[0]), int(inp["seq_lens"][0])
            if not 0 < end - start <= c:
                raise ValueError(f"chunk [{start}, {end}) does not fit {c} rows")
            out.append(self.run_seq(s1[0], start, toks[:end - start]))  # back-padded: pad rows ignored
        if phase != "prefill":
            if len(ss) != bucket:
                raise ValueError(f"{len(ss)} state_slots for {bucket} decode rows")
            for j in range(bucket):
                # a padded row (slot 0) runs on the scratch slot, unchecked, as a kernel would
                out.append(self.run_seq(ss[j], int(pos[c + j]), [toks[c + j]], check=ss[j] != 0))
        return out


def serve(model: ToyGdn, mixed_chunk: int | None, inp=sys.stdin, out=sys.stdout) -> None:
    header = {"layout": LAYOUT, "decode_buckets": DECODE_BUCKETS, "prefill_buckets": PREFILL_BUCKETS,
              "vocab": model.vocab, "eos_id": None, "prefill_back_pad": True, "state_slots": model.slots}
    if mixed_chunk:
        header["mixed_chunk"] = mixed_chunk
    out.write(json.dumps(header) + "\n")
    out.flush()
    for line in inp:
        if not line.strip():
            continue
        try:
            req = json.loads(line)
            if req.get("op") == "reset_state":
                model.reset([int(s) for s in req["slots"]])
                reply = {"ok": True}
            else:
                reply = {"next_tokens": model.step(req["phase"], int(req["bucket"]), req["inputs"])}
        except Exception as e:  # noqa: BLE001  any failure goes back to the engine; the worker stays up
            reply = {"error": f"{type(e).__name__}: {e}"}
        out.write(json.dumps(reply) + "\n")
        out.flush()


def main(argv=None):
    ap = argparse.ArgumentParser(prog="usmith.runtime.toy_state")
    ap.add_argument("--slots", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mixed-chunk", type=int)
    ap.add_argument("--no-zero", action="store_true", help="reset_state does nothing (control)")
    a = ap.parse_args(argv)
    serve(ToyGdn(a.slots, a.seed, zero_on_reset=not a.no_zero), a.mixed_chunk)


if __name__ == "__main__":
    main()
