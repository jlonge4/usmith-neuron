//! Run a NEFF once on `tp` ranks with per-rank inputs and dump every output and aliased input.
//!
//! Inputs: `<dir>/rank<r>/<name>.bin`, else `<dir>/<name>.bin` (same for all ranks).
//! Writes `<out>/rank<r>/<name>.bin` for outputs and aliased (in-place) inputs after one run.
//!
//!   NEURON_RT_ROOT_COMM_ID=127.0.0.1:62182 NEURON_RT_VISIBLE_CORES=0-3 NEURON_LOGICAL_NC_CONFIG=1 \
//!   cargo run --release --features neuron --example nrt_run_tp -- NEFF DIR OUT [tp=4] [start=0]

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, bail};
use usmith_serve::executor::nrt::{DevTensor, LoadedNeff, MUST_ALIAS_SUFFIX, close, init};

struct SendPtr(*const LoadedNeff);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

fn read_input(dir: &Path, r: usize, name: &str, size: usize) -> Result<Vec<u8>> {
    let per = dir.join(format!("rank{r}")).join(format!("{name}.bin"));
    let p = if per.exists() {
        per
    } else {
        dir.join(format!("{name}.bin"))
    };
    let b = std::fs::read(&p).with_context(|| format!("reading {}", p.display()))?;
    if b.len() != size {
        bail!("{}: {} bytes, NEFF expects {size}", p.display(), b.len());
    }
    Ok(b)
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let usage = "usage: nrt_run_tp NEFF DIR OUT [tp] [start]";
    let neff = std::fs::read(a.get(1).context(usage)?)?;
    let dir = Path::new(a.get(2).context(usage)?);
    let out = Path::new(a.get(3).context(usage)?);
    let tp: usize = a.get(4).map(|s| s.parse()).transpose()?.unwrap_or(4);
    let start: i32 = a.get(5).map(|s| s.parse()).transpose()?.unwrap_or(0);
    init()?;
    let res = run(&neff, dir, out, tp, start);
    close();
    res
}

fn run(neff: &[u8], dir: &Path, out: &Path, tp: usize, start: i32) -> Result<()> {
    let mut ranks = Vec::with_capacity(tp);
    let mut residents = Vec::with_capacity(tp);
    for r in 0..tp {
        let core = start + r as i32;
        let probe = LoadedNeff::load(neff, core, r, tp, &HashMap::new())?;
        let infos = probe.tensors.clone();
        drop(probe);
        let mut resident: HashMap<String, DevTensor> = HashMap::new();
        for t in infos.iter().filter(|t| t.is_input) {
            if let Some(base) = t.name.strip_suffix(MUST_ALIAS_SUFFIX) {
                let d = DevTensor::alloc(core, t.size, base)?;
                d.write(&read_input(dir, r, base, t.size)?, 0)?;
                resident.insert(base.to_string(), d);
            }
        }
        let ln = LoadedNeff::load(neff, core, r, tp, &resident)?;
        for t in ln
            .tensors
            .iter()
            .filter(|t| t.is_input && ln.owned.contains_key(&t.name))
        {
            ln.owned[&t.name].write(&read_input(dir, r, &t.name, t.size)?, 0)?;
        }
        if r == 0 {
            for t in &ln.tensors {
                println!(
                    "{:6} {:32} {:>10} B {:?}",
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
    let ptrs: Vec<SendPtr> = ranks.iter().map(|r| SendPtr(r as *const LoadedNeff)).collect();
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
    for (r, res) in results.into_iter().enumerate() {
        res.with_context(|| format!("rank {r} execute failed"))?;
    }
    for (r, ln) in ranks.iter().enumerate() {
        let d = out.join(format!("rank{r}"));
        std::fs::create_dir_all(&d)?;
        for t in ln.tensors.iter().filter(|t| !t.is_input) {
            let Some(dt) = ln.owned.get(&t.name) else { continue }; // aliased outputs: dumped from residents
            let mut buf = vec![0u8; t.size];
            dt.read(&mut buf, 0)?;
            std::fs::write(d.join(format!("{}.bin", t.name)), &buf)?;
        }
        for (name, t) in &residents[r] {
            let mut buf = vec![0u8; t.size()];
            t.read(&mut buf, 0)?;
            std::fs::write(d.join(format!("{name}.bin")), &buf)?;
        }
    }
    println!("ok: outputs in {}", out.display());
    Ok(())
}
