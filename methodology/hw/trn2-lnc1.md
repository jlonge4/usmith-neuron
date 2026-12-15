# Trainium2 at LNC1: measured collective latency

In-kernel `nki.collectives` latency on `trn2.3xlarge`, LNC1, TP8 (all 8 NeuronCores, one replica group), Neuron SDK 2.34. General trn2 facts are in `trn2.md`.

## Method

`engines/qwen4_35b_a3b/cc_latency.py` builds NEFFs that run a chain of N dependent collectives on SBUF tiles, with the shapes of the Qwen4 hyper-connection mixer:

* all_gather: [rows, 256] bf16 per rank to [rows, 2048].
* all_reduce: [rows, 260] fp32.

`nrt_time_tp NEFF 8 50 1 0` times each NEFF: 50 runs, repeated 3 times. Per-op latency = (mean of the 3 medians at N=64 minus the same at N=1) / 63. This removes the fixed cost of one NEFF execution, which is about 420 us for a NEFF with one collective.

## Results (2026-12-15)

| op | rows | N=1 medians (us) | N=64 medians (us) | per op |
|---|---|---|---|---|
| all_gather | 1 | 422.9, 455.4, 410.5 | 737.3, 726.2, 723.1 | 4.75 us |
| all_gather | 8 | 418.5, 421.5, 431.5 | 747.4, 748.7, 750.7 | 5.16 us |
| all_gather | 128 | 424.5, 420.9, 421.2 | 1012.2, 1024.4, 1022.7 | 9.49 us |
| all_reduce | 1 | 425.7, 419.8, 422.2 | 1018.9, 1021.8, 1012.5 | 9.45 us |
| all_reduce | 8 | 422.3, 415.7, 420.2 | 1036.4, 1039.9, 1033.1 | 9.80 us |
| all_reduce | 128 | 431.8, 423.8, 431.0 | 1270.3, 1275.4, 1279.1 | 13.43 us |

Notes:

* The chain has no other work, so these are idle-link numbers. `trn2.md` records 21-33 us for an 8 KB all-reduce when weight DMAs run at the same time.
* At decode sizes (1-8 rows), all_reduce costs about twice what all_gather costs.
* At LNC1 TP8 the latency is above the trn2-lnc2 TP4 nccom-test records in `usmith/hw.py` (all_reduce 8.0 us, all_gather 3.3 us).
* Campaign `roofs.json` uses the 1-row values (all_reduce 9.45e-6 s, all_gather 4.75e-6 s) as the decode latency floor.
