//! DeepSeek-V4.1 (GOAL item 3): the Rust engine end to end on CPU through the `pyref` executor.
//!
//! The worker is `engines.deepseek_v4_1_flash.tests.pyref_worker`: the usmith step programs of a small
//! random 4-layer model with every attention kind (sliding window, compressed KV, indexer, candidate
//! blocks) and an engram layer, on the CPU reference executor. Prompts longer than the 24-row chunk are
//! prefilled in two chunks; with `--mixed` the engine runs mixed steps (decode rows plus a chunk). The
//! worker fails any row whose position is not the next one of its state slot. Batched outputs must
//! equal each request run alone, and filling padded rows with garbage must not change them. Needs
//! Python with usmith, torch and the NKI-free deps:
//!
//!   USMITH_PYTHON=~/usmith/venv/bin/python cargo test --test dsv41_pyref -- --ignored

use std::path::PathBuf;

use usmith_serve::engine::Engine;
use usmith_serve::executor::pyref::PyRefExecutor;

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

fn python() -> String {
    std::env::var("USMITH_PYTHON").unwrap_or_else(|_| "python3".into())
}

fn engine(cfg: &str, mixed: bool, pad: Option<u64>) -> Engine {
    let mut args = vec!["--cfg".to_string(), cfg.to_string()];
    if mixed {
        args.push("--mixed".into());
    }
    if let Some(s) = pad {
        args.extend(["--pad-garbage".to_string(), s.to_string()]);
    }
    let (ex, info) = PyRefExecutor::spawn_module(
        &python(),
        &repo(),
        "engines.deepseek_v4_1_flash.tests.pyref_worker",
        &args,
    )
    .unwrap();
    assert_eq!(info.state_slots, Some(4));
    Engine::new(
        Box::new(ex),
        info.layout,
        info.decode_buckets,
        info.prefill_buckets,
        None,
        vec![],
    )
    .with_back_pad(info.prefill_back_pad)
    .with_mixed(info.mixed_chunk)
    .with_state_slots(info.state_slots)
}

/// Deterministic prompts below the toy vocab (256).
fn requests(lens: &[usize], max_tokens: &[usize]) -> Vec<(Vec<i32>, usize)> {
    let mut x: u64 = 4242;
    lens.iter()
        .zip(max_tokens)
        .map(|(&n, &m)| {
            let p = (0..n)
                .map(|_| {
                    x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    ((x >> 33) % 256) as i32
                })
                .collect();
            (p, m)
        })
        .collect()
}

fn run(e: &mut Engine, reqs: &[(Vec<i32>, usize)]) -> Vec<Vec<i32>> {
    for (p, m) in reqs {
        e.submit(p.clone(), *m, true, None).unwrap();
    }
    e.run_until_idle(10_000).unwrap();
    let mut c = e.completed.clone();
    c.sort_by_key(|x| x.0);
    c.into_iter().map(|x| x.1).collect()
}

/// Steps run per kind: prefill, decode, mixed.
fn kinds(e: &Engine) -> [usize; 3] {
    let log = e.log.lock().unwrap();
    let n = |k: &str| log.records.iter().filter(|r| r.kind == k).count();
    [n("prefill"), n("decode"), n("mixed")]
}

fn run_counted(e: &mut Engine, reqs: &[(Vec<i32>, usize)]) -> (Vec<Vec<i32>>, [usize; 3]) {
    let out = run(e, reqs);
    (out, kinds(e))
}

#[test]
#[ignore = "needs Python with usmith and torch (USMITH_PYTHON)"]
fn batched_and_mixed_equal_each_request_alone() {
    // 5 requests on 3 state slots: slots are reused; 30 and 40 tokens prefill in two chunks
    let reqs = requests(&[21, 30, 6, 14, 40], &[7, 5, 9, 6, 4]);
    for cfg in ["A", "B"] {
        let alone: Vec<Vec<i32>> = reqs
            .iter()
            .map(|r| run(&mut engine(cfg, false, None), std::slice::from_ref(r))[0].clone())
            .collect();
        for (mixed, pad) in [(false, None), (true, None), (true, Some(7))] {
            let (got, k) = run_counted(&mut engine(cfg, mixed, pad), &reqs);
            assert_eq!(got, alone, "cfg {cfg} mixed {mixed} pad {pad:?}");
            eprintln!("cfg {cfg} mixed {mixed} pad {pad:?}: steps (prefill, decode, mixed) {k:?}");
            assert!(k[1] > 0 && (k[2] > 0) == mixed);
        }
        eprintln!("cfg {cfg}: outputs {alone:?}");
    }
}
