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

use std::collections::HashMap;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use usmith_serve::executor::nrt::{LoadedNeff, close, init};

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
    let ranks: Vec<LoadedNeff> = (0..tp)
        .map(|r| LoadedNeff::load(neff, start + r as i32, r, tp, &none))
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

    let mut times = Vec::with_capacity(k);
    for _ in 0..k {
        let ptrs: Vec<SendPtr> = ranks.iter().map(|r| SendPtr(r as *const LoadedNeff)).collect();
        let t0 = Instant::now();
        let results: Vec<Result<()>> = std::thread::scope(|s| {
            let hs: Vec<_> = ptrs
                .into_iter()
                .map(|p| {
                    s.spawn(move || {
                        let p = p;
                        unsafe { &*p.0 }.execute()
                    })
                })
                .collect();
            hs.into_iter()
                .map(|h| h.join().unwrap_or_else(|_| bail!("rank thread panicked")))
                .collect()
        });
        times.push(t0.elapsed().as_secs_f64() * 1e6);
        for (r, res) in results.into_iter().enumerate() {
            res.with_context(|| format!("rank {r}"))?;
        }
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
