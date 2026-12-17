"""DeepSeek-V4.1 step worker for the Rust engine's ``pyref`` executor (GOAL item 3).

The engine (``rust/usmith-serve``) schedules requests and sends each step's inputs. This worker runs the
usmith step programs of a small random 4-layer model (``harness.CFG_A`` or ``CFG_B``: every attention
kind, an engram layer) on the CPU executor, world=1. Protocol: ``usmith.runtime.toy_state``. It turns the
engine's inputs into the state-slot program inputs the way ``executor/slot_rows.rs`` does for the device:

* ``slots``: the state slot of each row (decode ``state_slots``, the chunk's ``state_slot`` on every row);
* ``nvalid``: decode, rows up to the last real one; a chunk, ``seq_lens[0] - positions[0]`` (back-padded);
* ``engram_ids``: the golden hash of each real row's sequence so far (per-slot token history, cleared by
  ``reset_state``); the worker also fails a row whose position is not its slot's next position;
* mixed steps: the chunk rows first (``_chunk``), then the ``bucket`` decode rows (``_dec``); the reply is
  ``[chunk token, decode tokens...]``.

``--pad-garbage SEED`` fills padded rows (tokens, positions, engram ids) with random values: outputs must
not change.

    python -m engines.deepseek_v4_1_flash.tests.pyref_worker [--cfg A] [--mixed] [--pad-garbage SEED]
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from engines.deepseek_v4_1_flash.golden import loader as L
from engines.deepseek_v4_1_flash.tests import harness as H


class Worker:
    def __init__(self, cfg_name: str, seed: int = 0, pad_seed: int | None = None):
        model, _, cfg = L.build_golden(H.CONFIGS[cfg_name], seed)
        self.cfg, self.model = cfg, model
        self.py = H.Pyref(cfg, model, H.env_opts())
        self.n_e, self.cols = len(cfg.engram_layers), cfg.n_hash_cols
        self.hist: dict[int, list[int]] = {}
        self.pad = np.random.default_rng(pad_seed) if pad_seed is not None else None

    def header(self, mixed: bool) -> dict:
        lay = H.LAYOUT
        return {"layout": {"page_size": lay.page_size, "num_pages": lay.num_pages,
                           "max_pages_per_seq": lay.max_pages_per_seq},
                "decode_buckets": [1, H.BATCH], "prefill_buckets": [H.CHUNK], "vocab": self.cfg.vocab,
                "eos_id": None, "state_slots": H.SLOTS, "prefill_back_pad": True,
                "mixed_chunk": H.CHUNK if mixed else None}

    def reset(self, slots):
        for s in slots:
            if not 0 < s < H.SLOTS:
                raise ValueError(f"reset of state slot {s}")
            self.hist.pop(s, None)

    def _rows(self, toks, pos, slots, real, sfx):
        n = len(toks)
        toks, pos = np.asarray(toks, np.int32).copy(), np.asarray(pos, np.int32).copy()
        eid = np.zeros((n, self.n_e, self.cols), np.int32)
        for k in range(n):
            if not real[k]:
                if self.pad is not None:
                    toks[k] = self.pad.integers(0, self.cfg.vocab)
                    eid[k] = self.pad.integers(0, min(self.cfg.engram_rows), eid[k].shape)
                    if sfx != "_chunk":  # chunk pad rows keep the engine's positions (they continue the chunk)
                        pos[k] = self.pad.integers(0, 50)
                continue
            h = self.hist.setdefault(int(slots[k]), [])
            if len(h) != pos[k]:
                raise ValueError(f"row {k}{sfx}: slot {slots[k]} at position {pos[k]} holds {len(h)} tokens")
            h.append(int(toks[k]))
            if self.n_e:
                eid[k] = L.engram_ids(self.model, h)[pos[k]]  # ty: ignore[not-subscriptable]
        nvalid = max((k + 1 for k in range(n) if real[k]), default=0)
        return {f"tokens{sfx}": toks, f"positions{sfx}": pos, f"slots{sfx}": np.asarray(slots, np.int32),
                f"nvalid{sfx}": np.array([nvalid], np.int32), f"engram_ids{sfx}": eid,
                f"engram_row0{sfx}": np.zeros(self.n_e, np.int32)}

    def step(self, phase: str, bucket: int, i: dict) -> list[int]:
        tok, pos = i["tokens"], i["positions"]
        if phase == "decode":
            ss = i["state_slots"]
            d = self._rows(tok, pos, ss, [s != 0 for s in ss], "")
            key = ("decode", bucket)
            return [int(x) for x in self.py.ex.run(key, self.py._strip(key, d))["next_tokens"][:bucket]]
        n = i["seq_lens"][0] - pos[0]
        s = i["state_slot"][0]
        if phase == "prefill":
            d = self._rows(tok, pos, [s] * len(tok), [k < n for k in range(len(tok))], "")
            key = ("prefill", bucket)
            return [int(self.py.ex.run(key, self.py._strip(key, d))["next_tokens"][0])]
        c = len(tok) - bucket
        ss = i["state_slots"]
        d = {**self._rows(tok[:c], pos[:c], [s] * c, [k < n for k in range(c)], "_chunk"),
             **self._rows(tok[c:], pos[c:], ss, [x != 0 for x in ss], "_dec")}
        key = ("mixed", (bucket, c))
        out = self.py.ex.run(key, self.py._strip(key, d))
        return [int(out["next_tokens_chunk"][0])] + [int(x) for x in out["next_tokens_dec"][:bucket]]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="A", choices=sorted(H.CONFIGS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mixed", action="store_true")
    ap.add_argument("--pad-garbage", type=int, default=None)
    a = ap.parse_args(argv)
    w = Worker(a.cfg, a.seed, a.pad_garbage)
    out = sys.stdout
    out.write(json.dumps(w.header(a.mixed)) + "\n")
    out.flush()
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            req = json.loads(line)
            if req.get("op") == "reset_state":
                w.reset(req["slots"])
                reply = {"ok": True}
            else:
                reply = {"next_tokens": w.step(req["phase"], int(req["bucket"]), req["inputs"])}
        except Exception as e:  # noqa: BLE001  the engine gets the error; the worker stays up
            reply = {"error": f"{type(e).__name__}: {e}"}
        out.write(json.dumps(reply) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
