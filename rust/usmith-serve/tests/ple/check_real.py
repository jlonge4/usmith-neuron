"""Check `usmith-serve`'s PLE table and hash on a real checkpoint against safetensors and HF.

Runs the `ple_check` example on the checkpoint, then reads the same rows straight from the
`shard_{i}` tensors with safetensors and the n-gram ids from HF's Qwen4MoeTextNGramEmbedding (built
without its table). Needs torch, safetensors and transformers 5.27.1.

    cargo build --release --example ple_check
    python rust/usmith-serve/tests/ple/check_real.py <hf-dir> target/release/examples/ple_check [--prefault]
"""

import argparse
import json
import random
import re
import subprocess
import sys
from pathlib import Path

import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_vectors
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig


def shards(model_dir, layer_idx):
    """[(first row, rows, file, tensor name)] in shard order."""
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    pat = re.compile(
        rf"(^|\.)layers\.{layer_idx}\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight$"
    )
    found = sorted((int(m.group(2)), name) for name in index if (m := pat.search(name)))
    out, first = [], 0
    for _, name in found:
        with safe_open(str(model_dir / index[name]), "pt") as f:
            rows = f.get_slice(name).get_shape()[0]
        out.append((first, rows, model_dir / index[name], name))
        first += rows
    return out


def read_row(parts, row):
    for first, rows, path, name in parts:
        if first <= row < first + rows:
            with safe_open(str(path), "pt") as f:
                t = f.get_slice(name)[row - first : row - first + 1]
            return t[0].view(torch.int16).to(torch.int32).bitwise_and(0xFFFF).tolist()
    raise IndexError(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("ple_check", type=Path)
    ap.add_argument("--prefault", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ple-layer-index", type=int, default=0)
    a = ap.parse_args()

    cfg = Qwen4MoeConfig(
        **json.loads((a.model_dir / "config.json").read_text())
    ).text_config
    layer_idx = cfg.ple_layer_ids[a.ple_layer_index] - 1
    parts = shards(a.model_dir, layer_idx)
    total = parts[-1][0] + parts[-1][1]
    rng = random.Random(a.seed)
    rows = {0, total - 1}
    for first, n, _, _ in parts[:3] + parts[-2:]:
        rows |= {first, first + n - 1}
    rows |= {rng.randrange(total) for _ in range(20)}
    eos = (
        cfg.eos_token_id[0] if isinstance(cfg.eos_token_id, list) else cfg.eos_token_id
    )
    tokens = (
        [rng.randrange(cfg.vocab_size) for _ in range(5)]
        + [eos]
        + [rng.randrange(cfg.vocab_size) for _ in range(2)]
    )

    cmd = [
        str(a.ple_check),
        str(a.model_dir),
        "--rows",
        ",".join(map(str, sorted(rows))),
    ]
    cmd += [
        "--tokens",
        ",".join(map(str, tokens)),
        "--ple-layer-index",
        str(a.ple_layer_index),
    ]
    cmd += ["--prefault"] if a.prefault else []
    got = json.loads(
        subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    )

    assert got["table_rows"] == total, (got["table_rows"], total)
    assert got["shards"] == len(parts)
    bad = [r for r in sorted(rows) if got["rows"][str(r)] != read_row(parts, r)]
    assert not bad, f"rows differ from safetensors: {bad}"

    mod = gen_vectors.build(cfg, a.ple_layer_index, layer_idx=layer_idx, table=False)
    ids, _ = gen_vectors.ids_of(mod, tokens)
    assert got["token_ids"] == ids, (got["token_ids"], ids)
    assert got["multipliers"] == mod.layer_multipliers.tolist()
    assert got["head_offsets"] == mod.ngram_heads_offsets.tolist()
    print(
        json.dumps(
            {
                "ok": True,
                "rows_checked": len(rows),
                "table_rows": total,
                "shards": len(parts),
                **{k: got[k] for k in ("open_s", "prefault_s", "rss_kb", "gather_us")},
            }
        )
    )


if __name__ == "__main__":
    main()
