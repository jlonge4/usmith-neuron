# TACTICS

Optimization log. Append with `usmith tactic add`; never edit past entries.

## T001 [kernel] vision encoder: bf16 row-parallel partials and 128-row-tile bf16 all-reduces -- **reverted**
- when: 2026-12-15T20:45:56+00:00, commit `46f1ad7`
- image 2 gate p90 rel L2 (bf16 HF 4.73e-2): 0.0473 -> 0.0762 (+61.1%)
- correctness only (no step-time change): numerics of the encoder collectives; gate failed on all 3 images
- lesson: bf16 all-reduce of per-rank partials and a bf16 residual lose too much over 27 blocks; all 3 images failed the gate (12.70 ms)

## T002 [kernel] vision encoder: q-scale 72^-0.5 folded into bf16 q weights -- **reverted**
- when: 2026-12-15T20:45:56+00:00, commit `ccc8ef2`
- image 2 p90 rel L2, numpy emulation: 0.0368 -> 0.0446 (+21.2%)
- correctness only (no step-time change): numerics only
- lesson: re-rounding scaled q weights to bf16 adds error; scale q in SBUF instead

## T003 [kernel] vision encoder: fp32 partials, whole-message fp32 all-reduce, fp32 residual stream, fp32 RoPE outside nkilib qkv, fp32 cos/sin inputs -- **kept**
- when: 2026-12-15T20:45:57+00:00, commit `4e03c0b`
- image 2 gate p90 rel L2 (bf16 HF 4.73e-2): 0.0762 -> 0.0428 (-43.8%)
- correctness only (no step-time change): numerics fix to pass the image-embedding gate; speed work follows
- lesson: gate passes on all 3 images, ranks identical; costs 14.22 ms vs 12.70 ms for the bf16 build; nkilib qkv fused RoPE rotates in bf16
