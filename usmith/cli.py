"""usmith command line.

  usmith programs CAMPAIGN                       verify + summarize every bucket program
  usmith entitle  CAMPAIGN --phase decode --bucket 1 --kv-len 2048 [--measured-us X] [--node-times f.json]
  usmith entitle  CAMPAIGN --phase mixed --bucket 8 --chunk 1024 --kv-len 2048 [--prefix 0]
  usmith entitle  CAMPAIGN --phase vision --bucket PATCHES --images N --vision-tp T --vision-config config.json
  usmith lower    CAMPAIGN --phase decode --bucket 1 -o step_decode_b1.py
  usmith export   CAMPAIGN [--toy | --model-path DIR] -o build/ [--neff-dir build/]   (serving: rust/usmith-serve)
  usmith tactic   add|show|search ...            the optimization log
  usmith brief    CAMPAIGN --direction ... --nodes ...   subagent brief header from campaign.yaml + entitle
  usmith lease    acquire|check|release|show     NeuronCore/port leases on a shared host
  usmith memguard status|drop|watch|wait         pod memory guard: evict file page cache before the cap
  usmith audit    CAMPAIGN [--config hw:tp] [--vision-config F --vision P:I:T]  TACTICS ids, floors in docs vs factory, unmerged work
  usmith gates    CAMPAIGN [--milestone]         correctness gates
  usmith bench    ...                            fixed-concurrency benchmark (any OpenAI server)
  usmith pareto   results.jsonl ... --engine usmith --baselines vllm-neuron sglang-neuron
  usmith orient   [CAMPAIGN]                     compact boot/post-compaction briefing (status + all tactics)
  usmith refs     status|mark CAMPAIGN ...       project-init reference-library inspection gate
  usmith lint     PATHS...                       static HBM-pair, DMA-count/row-size and device-only ISA kernel lints
  usmith cclint   --ops MOD:FN --phase P --bucket B   list every collective (src/dst memory, dtype), flag unpostable forms
  usmith hook     session-start|pre-edit|...     Claude Code mechanical hook entrypoint
  usmith law      ...                            Level-3 closed-form serving law (dense & MoE)
  usmith sweep    ...                            CPU discrete-event scheduler sweep
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _moe_layout(v: str) -> str:
    import re
    if not re.fullmatch(r"tp|ep|ep[1-9][0-9]*", v):
        raise argparse.ArgumentTypeError(f"moe layout must be tp, ep or epN, got {v!r}")
    return v


def _campaign(path, hardware=None, tp=None, moe_layout=None):
    from .campaign import load
    return load(path, hardware, tp, moe_layout)


def cmd_programs(a):
    from .graph.memplan import plan
    from .graph.verify import verify
    c = _campaign(a.campaign)
    for k, p in c.programs().items():
        warns = verify(p)
        print(f"{k}: {p.summary()}  {plan(p).report()}" + (f"  warnings={len(warns)}" if warns else ""))


def _vision_program(a, c):
    """Image-encoder program for one layout: ``--bucket`` patches per image, ``--images`` images spread over
    the campaign's TP cores as ``cores / vision_tp`` replicas (``usmith.models.vision``)."""
    from .models.vision import VisionConfig, build_layout, images_per_replica
    if not a.vision_config:
        progs = c.programs()
        if ("vision", a.bucket) in progs and a.images == 1 and a.vision_tp in (None, c.layout.tp):
            return progs[("vision", a.bucket)]  # the engine's own vision program
        sys.exit("--phase vision needs --vision-config (an HF config.json with vision_config), or an engine "
                 "that builds ('vision', bucket) for one image at the campaign TP")
    cfg = VisionConfig.from_hf(a.vision_config)
    cores = c.layout.tp
    vt = a.vision_tp or cores
    p = build_layout(cfg, a.bucket, a.images, cores, vt, c.layout.dtype)
    wbytes = sum(t.nbytes() for t in p.tensors.values() if t.kind == "weight")
    k = images_per_replica(a.images, cores, vt)
    print(f"vision layout: {cores} cores = {cores // vt} replica(s) x TP{vt}; {a.images} image(s) of {a.bucket} "
          f"patches, {k} per replica ({k * a.bucket} patches); encoder weights {wbytes / 1e6:.1f} MB per core")
    return p


def _program_key(a):
    if a.phase == "mixed" and not a.chunk:
        sys.exit("--phase mixed needs --chunk (prefill chunk tokens); --bucket is the decode rows")
    return ("mixed", (a.bucket, a.chunk)) if a.phase == "mixed" else (a.phase, a.bucket)


def _ctx(a):
    if a.phase == "mixed":  # decode rows attend to kv_len tokens, the chunk follows prefix cached tokens
        return {"kv_len": a.kv_len, "prefix": a.prefix}
    return {"kv_len": a.kv_len} if a.phase == "decode" else {"prefix": a.prefix} if a.phase == "prefill" else {}


def cmd_entitle(a):
    from .entitle import entitle, gap
    c = _campaign(a.campaign, a.hardware, a.tp, getattr(a, "moe_layout", None))
    p = _vision_program(a, c) if a.phase == "vision" else c.programs()[_program_key(a)]
    e = entitle(p, c.hw, _ctx(a))
    print(c.hw.describe())
    print(e.report())
    print(f"  => decode ceiling {1/e.floor_ideal:.1f} tok/s per request" if a.phase == "decode" else "")
    if a.target_ms:
        from .entitle import feasibility
        print(json.dumps(feasibility(e.floor_ideal, a.target_ms * 1e-3), indent=2))
    if a.measured_us or a.node_times:
        nt = None
        if a.node_times:
            with open(a.node_times) as f:
                nt = {k: v * 1e-6 for k, v in json.load(f).items()}  # file holds microseconds
        m = a.measured_us * 1e-6 if a.measured_us else sum((nt or {}).values())
        print(json.dumps(gap(e, m, nt), indent=2)[:6000])
    if a.json:
        d = e.to_dict()
        if not a.json_nodes:
            d.pop("nodes", None)  # per-node rows: large, and `usmith entitle` rebuilds them
        with open(a.json, "w") as f:
            json.dump(d, f, indent=2)


def cmd_attribute(a):
    import importlib

    from .entitle import attribute, entitle
    from .profile.neuron import _num, by_source_file, group_rows, read_instructions
    c = _campaign(a.campaign, a.hardware, a.tp, getattr(a, "moe_layout", None))
    if a.phase == "vision":
        e = entitle(_vision_program(a, c), c.hw, {})
    else:
        e = entitle(c.programs()[_program_key(a)], c.hw, _ctx(a))
    mod, _, attr = a.map.partition(":")
    mapping = getattr(importlib.import_module(mod), attr)
    rows = read_instructions(a.profile_dir)
    # a dict maps source file -> node; a callable builds a classifier from all rows (e.g. time-ordered rules)
    classify = mapping(rows) if callable(mapping) else by_source_file(mapping)
    total = sum(_num(r.get("hbm_read_bytes")) for r in rows)
    span = (max(float(r["end_ts"]) for r in rows) - min(float(r["start_ts"]) for r in rows)) * 1e-9
    out = attribute(e, group_rows(rows, classify), c.hw, a.measured_us * 1e-6 if a.measured_us else span,
                    total)
    print(json.dumps(out, indent=2))


def cmd_lower(a):
    from .graph.lower_nki import lower
    c = _campaign(a.campaign)
    p = c.programs()[(a.phase, a.bucket)]
    src = lower(p, c.engine_module.NKI_KERNELS, func_name=f"step_{a.phase}_{a.bucket}")
    Path(a.out).write_text(src)
    print(f"wrote {a.out} ({len(p.nodes)} kernel calls)")


def _is_qwen36(c, model_path) -> bool:
    """Qwen3.6 (Qwen3.5-MoE architecture): by the checkpoint's model_type, else the campaign's engine."""
    if model_path and (Path(model_path) / "config.json").exists():
        cfg = json.loads((Path(model_path) / "config.json").read_text())
        return str(cfg.get("model_type", "")).startswith("qwen3_5_moe")
    return c.cfg.get("engine") == "engines.qwen3_6_35b_a3b.engine"


def cmd_export(a):
    """Write the manifest + per-rank weights the Rust engine's nrt executor loads."""
    from .models.qwen3 import Qwen3Config, load_hf_checkpoint
    from .runtime.export import export

    c = _campaign(a.campaign)
    if _is_qwen36(c, a.model_path):
        from .runtime.export_qwen36 import export_campaign
        if not a.model_path:
            raise SystemExit("Qwen3.6 export needs --model-path (an HF snapshot directory)")
        m = export_campaign(c, a.model_path, a.out, state_slots=a.state_slots)
        print(f"wrote {a.out}/manifest.json: tp={m['tp']} programs={sorted(m['programs'])} "
              f"resident={len(m['resident'])} tensors, state_slots={m['state_slots']}")
        return
    if a.toy:
        from .runtime.toy import toy_setup
        mcfg, w = toy_setup(c)
        ranks = [w]
    else:
        mcfg = Qwen3Config.from_hf(a.model_path)
        ranks = [load_hf_checkpoint(a.model_path, mcfg, c.layout, rank=r) for r in range(c.layout.tp)]
    tokenizer = str(Path(a.model_path) / "tokenizer.json") if a.model_path else None
    m = export(c, c.programs(mcfg), ranks, a.out, neff_dir=a.neff_dir, vocab=mcfg.vocab, tokenizer=tokenizer)
    print(f"wrote {a.out}/manifest.json: tp={m['tp']} programs={sorted(m['programs'])} "
          f"resident={len(m['resident'])} tensors")


DISPATCH_COMMANDS = {
    "tactic": "usmith.loop.tactics",
    "gates": "usmith.loop.gates",
    "bench": "usmith.bench.client",
    "pareto": "usmith.bench.pareto",
    "brief": "usmith.loop.brief",
    "lease": "usmith.loop.lease",
    "memguard": "usmith.loop.memguard",
    "audit": "usmith.loop.audit",
    "timeline": "usmith.profile.timeline",
    "orient": "usmith.loop.orient",
    "refs": "usmith.loop.refs",
    "lint": "usmith.graph.dma_lint",
    "cclint": "usmith.graph.cc_lint",
    "hook": "usmith.loop.hooks",
    "law": "usmith.serving_law",
    "sweep": "usmith.sched_sim",
}
BUILTIN_COMMANDS = ("programs", "entitle", "attribute", "lower", "export")
INTERNAL_COMMANDS = ("hook",)
USER_COMMANDS = tuple(sorted((set(DISPATCH_COMMANDS) | set(BUILTIN_COMMANDS)) - set(INTERNAL_COMMANDS)))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in DISPATCH_COMMANDS:
        import importlib
        return importlib.import_module(DISPATCH_COMMANDS[argv[0]]).main(argv[1:])
    ap = argparse.ArgumentParser(prog="usmith", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("programs")
    p.add_argument("campaign")
    p.set_defaults(fn=cmd_programs)
    e = sub.add_parser("entitle")
    e.add_argument("campaign")
    e.add_argument("--phase", choices=["decode", "prefill", "mixed", "vision"], default="decode")
    e.add_argument("--bucket", type=int, required=True,
                   help="decode batch (also mixed decode rows), prefill chunk, or vision patches per image")
    e.add_argument("--chunk", type=int, help="mixed: prefill chunk tokens")
    e.add_argument("--kv-len", type=int, default=2048)
    e.add_argument("--prefix", type=int, default=0)
    e.add_argument("--measured-us", type=float)
    e.add_argument("--node-times", help="JSON {node: microseconds} from the profile")
    e.add_argument("--json")
    e.add_argument("--json-nodes", action="store_true", help="also write the per-node rows to --json")
    e.add_argument("--target-ms", type=float, help="goal step time: report whether it is at or above the floor")
    e.add_argument("--hardware", help="usmith.hw name, overriding campaign.yaml (e.g. trn2-lnc1)")
    e.add_argument("--tp", type=int, help="TP degree, overriding the campaign layout")
    e.add_argument("--moe-layout", type=_moe_layout, help="MoE layout (tp | ep | epN hybrid), overriding the campaign layout")
    e.add_argument("--vision-config", help="vision: HF config.json (or its vision_config) of the image encoder")
    e.add_argument("--images", type=int, default=1, help="vision: images encoded in one step")
    e.add_argument("--vision-tp", type=int,
                   help="vision: TP degree inside one encoder replica (default: all cores; 1 = replicated per core)")
    e.set_defaults(fn=cmd_entitle)
    at = sub.add_parser("attribute", help="profile rows -> per-node span, bytes and %% of roof vs floors")
    at.add_argument("campaign")
    at.add_argument("--profile-dir", required=True, help="neuron-explorer parquet directory")
    at.add_argument("--map", required=True,
                    help="module:dict of source file -> node (e.g. engines.<engine>.profile_map:LAYER0), or "
                         "module:callable taking the profile rows and returning classify(row) -> node")
    at.add_argument("--phase", choices=["decode", "prefill", "mixed", "vision"], default="decode")
    at.add_argument("--bucket", type=int, default=1,
                    help="decode batch (also mixed decode rows), prefill chunk, or vision patches per image")
    at.add_argument("--chunk", type=int, help="mixed: prefill chunk tokens")
    at.add_argument("--vision-config", help="vision: HF config.json (or its vision_config) of the image encoder")
    at.add_argument("--images", type=int, default=1, help="vision: images encoded in one step")
    at.add_argument("--vision-tp", type=int, help="vision: TP degree inside one encoder replica (default: all cores)")
    at.add_argument("--kv-len", type=int, default=2048)
    at.add_argument("--prefix", type=int, default=0)
    at.add_argument("--measured-us", type=float, help="default: the profile's span")
    at.add_argument("--hardware")
    at.add_argument("--tp", type=int)
    at.add_argument("--moe-layout", type=_moe_layout, help="MoE layout (tp | ep | epN hybrid), overriding the campaign layout")
    at.set_defaults(fn=cmd_attribute)
    lo = sub.add_parser("lower")
    lo.add_argument("campaign")
    lo.add_argument("--phase", choices=["decode", "prefill"], default="decode")
    lo.add_argument("--bucket", type=int, required=True)
    lo.add_argument("-o", "--out", required=True)
    lo.set_defaults(fn=cmd_lower)
    x = sub.add_parser("export", help="manifest + per-rank weights for the Rust engine (nrt executor)")
    x.add_argument("campaign")
    x.add_argument("--toy", action="store_true")
    x.add_argument("--model-path")
    x.add_argument("--neff-dir", help="where step_<phase>_<bucket>.neff live (default: the output dir)")
    x.add_argument("-o", "--out", required=True, help="output directory")
    x.add_argument("--state-slots", type=int,
                   help="per-sequence state slots for models with DeltaNet layers (default: largest decode bucket + 1)")
    x.set_defaults(fn=cmd_export)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
