//! Time a multi-rank NEFF without checking output values.
//!
//! Loads a NEFF once per rank with `nrt_load_collectives`, fills every
//! rank's inputs with zeros, executes all ranks concurrently k times, and
//! reports median/min wall-clock time.  Pass `n_ops` (number of in-kernel
//! operations the NEFF runs) to get per-operation latency. `NRT_TIME_FILL=name=v,...` fills the
//! named int32 inputs with v after zeroing (e.g. `chunk_len=1024`: a prefill's real rows, which a
//! zero input turns into an out-of-range last-row read).
//!
//!   NEURON_RT_ROOT_COMM_ID=127.0.0.1:62182 NEURON_RT_VISIBLE_CORES=0-3 \
//!   cargo run --release --features neuron --example nrt_time_tp \
//!     -- NEFF [tp] [k] [n_ops] [start_core]
//!
//! Where the launch time goes (one NEFF per rank, so per-step host cost shows up per call):
//! * `NRT_TIME_MODE=spawn` (default: a scoped thread per rank per run), `pool` (persistent rank threads,
//!   as the server's RankPool), `nrta` (every rank queued with `nrta_execute_schedule` from one thread,
//!   then polled; the server's `USMITH_NRTA=1`);
//! * `NRT_TIME_INDEP=1`: load the NEFF on each core as its own 1-rank model (`nrt_load`, no collectives;
//!   needs a NEFF without collectives), to separate host submission cost from the collective sync;
//! * `NRT_TIME_TRACE=1`: per run, each rank's call start and return relative to the run start (spawn and
//!   pool modes; nrta: the schedule call's return and the completion seen by the poll). Prints the
//!   spread of starts and returns and the median per-rank time inside nrt_execute.

use std::collections::HashMap;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use usmith_serve::executor::nrt::{LoadedNeff, close, init, is_completed};
use usmith_serve::executor::pool::{Job, RankPool};

struct SendPtr(*const LoadedNeff);
unsafe impl Send for SendPtr {}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let path = args
        .get(1)
        .context("usage: nrt_time_tp NEFF [tp] [k] [n_ops] [start_core]")?;
    let tp: usize = args.get(2).map(|s| s.parse()).transpose()?.unwrap_or(4);
    let k: usize = args.get(3).map(|s| s.parse()).transpose()?.unwrap_or(20);
    let n_ops: usize = args.get(4).map(|s| s.parse()).transpose()?.unwrap_or(1);
    let start: i32 = args.get(5).map(|s| s.parse()).transpose()?.unwrap_or(0);
    let neff = std::fs::read(path)?;
    init()?;
    let res = run(&neff, tp, k, n_ops, start);
    close();
    res
}

fn run(neff: &[u8], tp: usize, k: usize, n_ops: usize, start: i32) -> Result<()> {
    let none = HashMap::new();
    let indep = std::env::var("NRT_TIME_INDEP").is_ok_and(|v| v == "1");
    let ranks: Vec<LoadedNeff> = (0..tp)
        .map(|r| {
            if indep {
                LoadedNeff::load(neff, start + r as i32, 0, 1, &none)
            } else {
                LoadedNeff::load(neff, start + r as i32, r, tp, &none)
            }
        })
        .collect::<Result<_>>()?;

    for t in &ranks[0].tensors {
        println!(
            "{:6} {:40} {:>10} B  shape {:?}",
            if t.is_input { "input" } else { "output" },
            t.name,
            t.size,
            t.shape,
        );
    }

    // Zero-fill all owned input tensors.
    for ln in &ranks {
        for t in ln.tensors.iter().filter(|t| t.is_input) {
            if let Some(d) = ln.owned.get(&t.name) {
                d.zero(d.size())?;
            }
        }
    }
    let fill = std::env::var("NRT_TIME_FILL").unwrap_or_default();
    for kv in fill.split(',').filter(|s| !s.is_empty()) {
        let (name, v) = kv.split_once('=').context("NRT_TIME_FILL entries are name=value")?;
        let v: i32 = v.parse().context("NRT_TIME_FILL value is an int32")?;
        let mut hit = false;
        for ln in &ranks {
            for (n, d) in ln
                .owned
                .iter()
                .filter(|(n, _)| n.trim_end_matches(".must_alias_input") == name)
            {
                let bytes: Vec<u8> = (0..d.size() / 4).flat_map(|_| v.to_le_bytes()).collect();
                d.write(&bytes, 0).with_context(|| format!("fill {n}"))?;
                hit = true;
            }
        }
        if !hit {
            bail!("NRT_TIME_FILL: no input {name}");
        }
    }

    let mode = std::env::var("NRT_TIME_MODE").unwrap_or_else(|_| "spawn".into());
    let trace = std::env::var("NRT_TIME_TRACE").is_ok_and(|v| v == "1");
    let pool = (mode == "pool").then(|| RankPool::new(tp));
    let mut times = Vec::with_capacity(k);
    // per run: (start, end) of each rank in us after the run's t0
    let mut spans: Vec<Vec<(f64, f64)>> = Vec::with_capacity(k);
    for _ in 0..k {
        let t0 = Instant::now();
        let us = move |t: Instant| t.duration_since(t0).as_secs_f64() * 1e6;
        let per: Vec<Result<(f64, f64)>> = match mode.as_str() {
            "nrta" => {
                let mut rets = vec![-1i32; tp];
                let mut seqs = Vec::with_capacity(tp);
                let mut sched = Vec::with_capacity(tp);
                for (r, ln) in ranks.iter().enumerate() {
                    let a = us(Instant::now());
                    // SAFETY: rets lives until every sequence is polled complete below
                    seqs.push(unsafe { ln.schedule(&mut rets[r]) }?);
                    sched.push((a, us(Instant::now())));
                }
                let mut out = Vec::with_capacity(tp);
                for (r, &s) in seqs.iter().enumerate() {
                    while !is_completed(s)? {
                        std::hint::spin_loop();
                    }
                    if rets[r] != 0 {
                        bail!("rank {r}: NRT_STATUS {}", rets[r]);
                    }
                    out.push(Ok((sched[r].0, us(Instant::now()))));
                }
                out
            }
            "pool" | "spawn" => {
                let ptrs: Vec<SendPtr> = ranks.iter().map(|r| SendPtr(r as *const LoadedNeff)).collect();
                let slots: Vec<std::sync::Arc<std::sync::Mutex<(f64, f64)>>> =
                    (0..tp).map(|_| Default::default()).collect();
                let job = |p: SendPtr, slot: std::sync::Arc<std::sync::Mutex<(f64, f64)>>| {
                    move || {
                        let p = p;
                        let a = us(Instant::now());
                        let r = unsafe { &*p.0 }.execute();
                        *slot.lock().unwrap() = (a, us(Instant::now()));
                        r
                    }
                };
                let res: Vec<Result<()>> = if let Some(pool) = &pool {
                    let jobs: Vec<Job> = ptrs
                        .into_iter()
                        .zip(slots.iter().cloned())
                        .map(|(p, sl)| Box::new(job(p, sl)) as Job)
                        .collect();
                    pool.run(jobs)
                } else {
                    std::thread::scope(|s| {
                        let hs: Vec<_> = ptrs
                            .into_iter()
                            .zip(slots.iter().cloned())
                            .map(|(p, sl)| s.spawn(job(p, sl)))
                            .collect();
                        hs.into_iter()
                            .map(|h| h.join().unwrap_or_else(|_| bail!("rank thread panicked")))
                            .collect()
                    })
                };
                res.into_iter()
                    .zip(slots)
                    .map(|(r, sl)| r.map(|_| *sl.lock().unwrap()))
                    .collect()
            }
            m => bail!("NRT_TIME_MODE {m}: spawn, pool or nrta"),
        };
        times.push(us(Instant::now()));
        let mut run_spans = Vec::with_capacity(tp);
        for (r, res) in per.into_iter().enumerate() {
            run_spans.push(res.with_context(|| format!("rank {r}"))?);
        }
        spans.push(run_spans);
    }
    if trace {
        let med = |mut v: Vec<f64>| {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            v[v.len() / 2]
        };
        let spread = |f: &dyn Fn(&(f64, f64)) -> f64| {
            med(spans
                .iter()
                .map(|s| {
                    let v: Vec<f64> = s.iter().map(f).collect();
                    v.iter().cloned().fold(f64::MIN, f64::max) - v.iter().cloned().fold(f64::MAX, f64::min)
                })
                .collect())
        };
        let first = |f: &dyn Fn(&(f64, f64)) -> f64| {
            med(spans.iter().map(|s| s.iter().map(f).fold(f64::MAX, f64::min)).collect())
        };
        println!(
            "trace ({mode}, medians over runs): first start {:.1} us, start spread {:.1} us, first return {:.1} us, \
             return spread {:.1} us, time inside the call {:.1} us",
            first(&|x| x.0),
            spread(&|x| x.0),
            first(&|x| x.1),
            spread(&|x| x.1),
            med(spans.iter().flat_map(|s| s.iter().map(|x| x.1 - x.0)).collect()),
        );
        let mid = &spans[k / 2];
        let row: Vec<String> = mid.iter().map(|(a, b)| format!("{a:.0}-{b:.0}")).collect();
        println!("run {}: rank start-return us: {}", k / 2, row.join(" "));
    }

    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = times[k / 2];
    let min = times[0];
    println!("NEFF (tp={tp}): {k} runs, median {med:.1} us, min {min:.1} us",);
    if n_ops > 1 {
        println!(
            "per op ({n_ops}): median {:.2} us, min {:.2} us",
            med / n_ops as f64,
            min / n_ops as f64,
        );
    }
    Ok(())
}
