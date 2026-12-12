# TACTICS

Optimization log. Append with `usmith tactic add`; never edit past entries.

## T001 [deployment] MoE layout: TP8 (every expert split) vs EP8 (32 whole experts/rank + all-to-all) -- **kept**
- when: 2026-12-12T15:24:23+00:00
- ideal floor, decode B=1 (us); B8 and C512 in the lesson: 3251.1 -> 3247.6 (-0.1%)
- entitlement: usmith entitle --hardware trn2-lnc1 --tp 8 --moe-layout {tp,ep}; entitl*/decode_B{1,8}_*.json, prefill_C512_*.json
- lesson: TP chosen (campaign.yaml moe_layout: tp). Floors TP vs EP: B1 3247.6 vs 3251.1 us; B8 9395.3 vs 9423.9 us; C512 28763.3 vs 30598.3 us. Expert weight bytes are equal (n*k slices of 1/8 width equals whole experts), both layouts take one all-reduce per layer, and EP adds two all-to-alls per layer (1.8 ms at C512) plus an unpriced all-to-all latency (~0.6 ms at B1). Execution risk not priced by the floor: TP's expert GEMM is 64 columns wide, so keep EP as the fallback if a 1-layer device profile shows the TE under-filling.
- evidence: `campaigns/qwen3.6-35b-a3b/entitle/decode_B1_tp.txt`, `campaigns/qwen3.6-35b-a3b/entitle/decode_B1_ep.txt`, `campaigns/qwen3.6-35b-a3b/entitle/decode_B8_tp.txt`, `campaigns/qwen3.6-35b-a3b/entitle/decode_B8_ep.txt`, `campaigns/qwen3.6-35b-a3b/entitle/prefill_C512_tp.txt`, `campaigns/qwen3.6-35b-a3b/entitle/prefill_C512_ep.txt`
