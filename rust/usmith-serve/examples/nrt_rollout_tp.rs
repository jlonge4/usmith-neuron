//! Run a multi-rank step NEFF for many steps with its weights and states loaded once (a decode rollout).
//!
//! Load: every input from `<dir>/rank<r>/<name>.bin`, else `<dir>/<name>.bin` (as `nrt_run_tp`); in-place
//! (`.must_alias_input`) inputs become resident device tensors, so the states carry over between steps.
//! Step k: the inputs found in `<dir>/steps/<k>/` (`<name>.bin`, or `rank<r>/<name>.bin`) are rewritten,
//! every rank executes, and rank 0's outputs go to `<out>/step<k>/<name>.bin`. NKI names a returned
//! tensor `output_<i>`; `<dir>/outputs.json` (`{"output_0": "logits", ...}`, written by
//! `device_check stage`) gives the program names the files are written under. `NRT_ROLLOUT_DUMP` (comma
//! list of NEFF or program names) limits the dump; default every output. Prints each step's wall time and
//! the median.
//!
//! With LNC2 the 64 ranks are the logical cores 0-63:
//!
//!   NEURON_RT_ROOT_COMM_ID=127.0.0.1:62182 NEURON_RT_VISIBLE_CORES=0-63 NEURON_LOGICAL_NC_CONFIG=2 \
//!   cargo run --release --features neuron --example nrt_rollout_tp -- NEFF DIR OUT [tp=64] [steps] [start=0]

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use usmith_serve::executor::nrt::{DevTensor, LoadedNeff, MUST_ALIAS_SUFFIX, close, init};

struct SendPtr(*const LoadedNeff);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

fn find(dir: &Path, r: usize, name: &str) -> Option<std::path::PathBuf> {
    let per = dir.join(format!("rank{r}")).join(format!("{name}.bin"));
    if per.exists() {
        return Some(per);
    }
    let all = dir.join(format!("{name}.bin"));
    all.exists().then_some(all)
}

fn read_exact(p: &Path, size: usize) -> Result<Vec<u8>> {
    let b = std::fs::read(p).with_context(|| format!("reading {}", p.display()))?;
    if b.len() != size {
        bail!("{}: {} bytes, NEFF expects {size}", p.display(), b.len());
    }
    Ok(b)
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let usage = "usage: nrt_rollout_tp NEFF DIR OUT [tp] [steps] [start]";
    let neff = std::fs::read(a.get(1).context(usage)?)?;
    let dir = Path::new(a.get(2).context(usage)?);
    let out = Path::new(a.get(3).context(usage)?);
    let tp: usize = a.get(4).map(|s| s.parse()).transpose()?.unwrap_or(64);
    let steps: Option<usize> = a.get(5).map(|s| s.parse()).transpose()?;
    let start: i32 = a.get(6).map(|s| s.parse()).transpose()?.unwrap_or(0);
    init()?;
    let res = run(&neff, dir, out, tp, steps, start);
    close();
    res
}

fn run(neff: &[u8], dir: &Path, out: &Path, tp: usize, steps: Option<usize>, start: i32) -> Result<()> {
    let n_steps = match steps {
        Some(n) => n,
        None => (0..)
            .take_while(|k| dir.join("steps").join(k.to_string()).is_dir())
            .count(),
    };
    if n_steps == 0 {
        bail!("no step inputs under {}/steps/0", dir.display());
    }
    let step0 = dir.join("steps").join("0");
    let mut ranks = Vec::with_capacity(tp);
    let mut residents: Vec<HashMap<String, DevTensor>> = Vec::with_capacity(tp);
    for r in 0..tp {
        let core = start + r as i32;
        let probe = LoadedNeff::load(neff, core, r, tp, &HashMap::new())?;
        let infos = probe.tensors.clone();
        drop(probe);
        let mut resident: HashMap<String, DevTensor> = HashMap::new();
        for t in infos.iter().filter(|t| t.is_input) {
            if let Some(base) = t.name.strip_suffix(MUST_ALIAS_SUFFIX) {
                let d = DevTensor::alloc(core, t.size, base)?;
                let p = find(dir, r, base).with_context(|| format!("no state file for {base}"))?;
                d.write(&read_exact(&p, t.size)?, 0)?;
                resident.insert(base.to_string(), d);
            }
        }
        let ln = LoadedNeff::load(neff, core, r, tp, &resident)?;
        for t in ln
            .tensors
            .iter()
            .filter(|t| t.is_input && ln.owned.contains_key(&t.name))
        {
            if find(&step0, r, &t.name).is_some() {
                continue; // a step input: written every step
            }
            let p = find(dir, r, &t.name).with_context(|| format!("rank {r}: no file for input {}", t.name))?;
            ln.owned[&t.name].write(&read_exact(&p, t.size)?, 0)?;
        }
        if r == 0 {
            for t in &ln.tensors {
                println!(
                    "{:6} {:40} {:>12} B {:?}",
                    if t.is_input { "input" } else { "output" },
                    t.name,
                    t.size,
                    t.shape
                );
            }
        }
        ranks.push(ln);
        residents.push(resident);
    }
    let names: HashMap<String, String> = match std::fs::read_to_string(dir.join("outputs.json")) {
        Ok(s) => serde_json::from_str(&s).context("parsing outputs.json")?,
        Err(_) => HashMap::new(),
    };
    let dump: Option<Vec<String>> = std::env::var("NRT_ROLLOUT_DUMP")
        .ok()
        .map(|v| v.split(',').filter(|s| !s.is_empty()).map(String::from).collect());
    let name_of = |n: &str| names.get(n).cloned().unwrap_or_else(|| n.to_string());
    let dumped: Vec<_> = ranks[0]
        .tensors
        .iter()
        .filter(|t| !t.is_input && ranks[0].owned.contains_key(&t.name))
        .filter(|t| {
            dump.as_ref()
                .is_none_or(|d| d.iter().any(|x| *x == t.name || *x == name_of(&t.name)))
        })
        .map(|t| (t.name.clone(), name_of(&t.name), t.size))
        .collect();
    if dumped.is_empty() {
        bail!("no NEFF output matches NRT_ROLLOUT_DUMP {dump:?}");
    }
    for (n, as_name, size) in &dumped {
        println!("dump {n} -> {as_name}.bin ({size} B)");
    }
    let mut times = Vec::with_capacity(n_steps);
    for k in 0..n_steps {
        let sd = dir.join("steps").join(k.to_string());
        for (r, ln) in ranks.iter().enumerate() {
            for t in ln
                .tensors
                .iter()
                .filter(|t| t.is_input && ln.owned.contains_key(&t.name))
            {
                if let Some(p) = find(&sd, r, &t.name) {
                    ln.owned[&t.name].write(&read_exact(&p, t.size)?, 0)?;
                }
            }
        }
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
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        for (r, res) in results.into_iter().enumerate() {
            res.with_context(|| format!("step {k}: rank {r} execute failed"))?;
        }
        times.push(ms);
        let od = out.join(format!("step{k}"));
        std::fs::create_dir_all(&od)?;
        for (n, as_name, size) in &dumped {
            let mut buf = vec![0u8; *size];
            ranks[0].owned[n].read(&mut buf, 0)?;
            std::fs::write(od.join(format!("{as_name}.bin")), &buf)?;
        }
        println!("step {k}: {ms:.3} ms");
    }
    let mut s = times.clone();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "rollout: {n_steps} steps, median {:.3} ms, min {:.3} ms (wall time of the execute calls, all ranks)",
        s[s.len() / 2],
        s[0]
    );
    std::fs::write(out.join("times_ms.json"), serde_json::to_string(&times)?)?;
    Ok(())
}
