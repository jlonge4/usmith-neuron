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

## Collective bandwidth at MB sizes (2026-12-15)

`engines/qwen4_35b_a3b/vit_cc.py` builds the same kind of chain (bf16 SBUF tiles, two ping-pong buffers) at
the vision encoder's message sizes. Per-op time = (median at N=16 minus median at N=1) / 15, `nrt_time_tp
NEFF 8 50 1 0`, 3 repeats. The ring model fits time = alpha + 2 (p-1)/p S / bw for all_reduce and
alpha + (p-1)/p S / bw for all_gather, with p = 8, S the full message, alpha from the table above.

| op | message | per op | S / time | ring-model link bw |
|---|---|---|---|---|
| all_reduce [128, 1152] | 295 KB | 18.5 us | 16 GB/s | 57 GB/s |
| all_reduce [128, 7056] | 1.8 MB | 49.7 us | 36 GB/s | 78 GB/s |
| all_gather to [128, 7056] | 1.8 MB gathered | 23.1 us | 78 GB/s | 86 GB/s |
| all_gather to [128, 14112] | 3.6 MB gathered | 39.7 us | 91 GB/s | 90 GB/s |
| all_gather to [128, 28224] | 7.2 MB gathered | failed at run time (`NRT_STATUS` 2) | | |

Notes:

* The measured link is 80 to 90 GB/s per rank, about 1/7 of the 640 GB/s spec value in `usmith/hw.py`.
* An 8-rank all_reduce of a 1.8 MB message costs about twice an all_gather of the same gathered size, as the
  ring model predicts.
* The 7.2 MB all_gather NEFF compiled but failed at run time with `NRT_STATUS` 2. Its gather target is
  56 KB per partition, which fits in SBUF, so the cause is not known yet.

## Host memory: file page cache counts against the pod cap (2026-12-15)

The trn2.3xlarge device hosts run in a pod with a memory cap of about 118 GiB. Two hosts were killed
on 2026-12-15 during logits-gate runs: one reported `WorkloadInterrupted-143-TerminationByKubelet`,
and an earlier one `MemoryCapExceeded`. A watcher on the next host logged the cgroup v2 counter
(`/sys/fs/cgroup/memory.current`) during the same job:

- each `nrt_run_tp` run re-reads the 70 GB weight export, and the counter climbed to 96 to 102 GiB
  with only a few GiB of process memory; almost all of it was file page cache;
- evicting the export's files from the page cache (`posix_fadvise(..., POSIX_FADV_DONTNEED)`) brought
  it back to 55 to 67 GiB, and to about 6.5 GiB when the whole work directory was evicted;
- the cgroup's own `memory.max` reads `max` inside the container, so the cap is not visible there,
  and `free -g` "available" counts page cache as free, so a guard on it does not see the risk.

Rule: on device hosts, run `usmith memguard watch <work dirs> --high-gib 80` for the whole session, and
gate heavy steps (goldens, compiles, `nrt_run_tp`) with `usmith memguard wait`.
