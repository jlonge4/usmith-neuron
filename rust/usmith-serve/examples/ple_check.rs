//! Load a checkpoint's PLE table as `usmith-serve` does and print rows and ids as JSON, for
//! `tests/ple/check_real.py` to compare against safetensors and HF.
//!
//!   cargo run --release --example ple_check -- <hf-dir> [--prefault] [--rows 0,17,...] [--tokens 1,2,3]

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use serde_json::json;
use usmith_serve::ple::Ple;

/// Resident set size in kB (Linux), else None.
fn rss_kb() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = s.lines().find(|l| l.starts_with("VmRSS:"))?;
    line.split_whitespace().nth(1)?.parse().ok()
}

fn list<T: std::str::FromStr>(s: &str) -> Result<Vec<T>> {
    s.split(',')
        .filter(|x| !x.is_empty())
        .map(|x| x.trim().parse().ok().with_context(|| format!("bad number {x}")))
        .collect()
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let dir = PathBuf::from(args.next().context("usage: ple_check <hf-dir> [options]")?);
    let (mut prefault, mut rows, mut tokens, mut index) = (false, Vec::<u64>::new(), Vec::<i32>::new(), 0usize);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--prefault" => prefault = true,
            "--rows" => rows = list(&args.next().context("--rows")?)?,
            "--tokens" => tokens = list(&args.next().context("--tokens")?)?,
            "--ple-layer-index" => index = args.next().context("--ple-layer-index")?.parse()?,
            _ => anyhow::bail!("unknown argument {a}"),
        }
    }
    let rss0 = rss_kb();
    let t = Instant::now();
    let ple = Ple::load(&dir, index)?;
    let open_s = t.elapsed().as_secs_f64();
    let rss_open = rss_kb();
    let t = Instant::now();
    let touched = prefault.then(|| ple.table.prefault());
    let prefault_s = t.elapsed().as_secs_f64();
    let rss_prefault = rss_kb();
    let row_vals: serde_json::Map<String, serde_json::Value> = rows
        .iter()
        .map(|&id| {
            let b = ple.table.row_bytes(id);
            let v: Vec<u16> = b.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect();
            (id.to_string(), json!(v))
        })
        .collect();
    let mut ids = vec![0i64; ple.hash.heads()];
    let token_ids: Vec<Vec<i64>> = (0..tokens.len())
        .map(|p| {
            ple.hash.ids(&tokens, p, &mut ids);
            ids.clone()
        })
        .collect();
    // time the step gather for a decode-sized batch of the given tokens
    let t = Instant::now();
    let reps = 100;
    for _ in 0..reps {
        let r: Vec<Option<(&[i32], usize)>> = (0..tokens.len()).map(|p| Some((&tokens[..], p))).collect();
        std::hint::black_box(ple.gather(&r));
    }
    let gather_us = t.elapsed().as_secs_f64() * 1e6 / reps as f64;
    println!(
        "{}",
        json!({
            "layer_idx": ple.layer_idx,
            "table_rows": ple.table.rows,
            "head_dim": ple.table.head_dim,
            "shards": ple.table.shard_count(),
            "multipliers": ple.hash.multipliers,
            "head_vocab_sizes": ple.hash.head_vocab_sizes,
            "head_offsets": ple.hash.head_offsets,
            "open_s": open_s,
            "prefault_s": prefault_s,
            "prefault_bytes": touched,
            "rss_kb": {"start": rss0, "open": rss_open, "prefault": rss_prefault},
            "gather_us": {"rows": tokens.len(), "us": gather_us},
            "rows": row_vals,
            "token_ids": token_ids,
        })
    );
    Ok(())
}
