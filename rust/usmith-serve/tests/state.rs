//! Per-sequence state (Gated DeltaNet conv + recurrent state) through the `pyref` executor.
//!
//! The worker is `usmith.runtime.toy_state`: one Gated DeltaNet layer whose state lives in
//! slot-indexed arrays like the manifest's `seq_state` tensors. It fails any step whose rows run on a
//! slot that does not hold exactly that sequence's tokens (a slot not zeroed on admission, or another
//! request's slot). Each test also compares batched outputs with each request run alone. Needs Python
//! with numpy:
//!
//!   USMITH_PYTHON=~/.venvs/usmith/bin/python cargo test -- --ignored

use std::collections::HashMap;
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

/// An engine on the toy state worker, configured from the worker's header as `main.rs` does.
fn engine(slots: usize, mixed: Option<usize>, zero: bool) -> Engine {
    let mut args = vec!["--slots".to_string(), slots.to_string()];
    if let Some(c) = mixed {
        args.extend(["--mixed-chunk".to_string(), c.to_string()]);
    }
    if !zero {
        args.push("--no-zero".into());
    }
    let (ex, info) = PyRefExecutor::spawn_module(&python(), &repo(), "usmith.runtime.toy_state", &args).unwrap();
    assert_eq!(info.state_slots, Some(slots));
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

/// Deterministic prompts with token ids < 64 (toy vocab).
fn requests(lens: &[usize], max_tokens: &[usize]) -> Vec<(Vec<i32>, usize)> {
    let mut x: u64 = 777;
    lens.iter()
        .zip(max_tokens)
        .map(|(&n, &m)| {
            let p = (0..n)
                .map(|_| {
                    x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    ((x >> 33) % 64) as i32
                })
                .collect();
            (p, m)
        })
        .collect()
}

/// Each request alone on a fresh worker.
fn alone(reqs: &[(Vec<i32>, usize)]) -> Vec<Vec<i32>> {
    reqs.iter()
        .map(|(p, m)| {
            let mut e = engine(2, None, true);
            e.submit(p.clone(), *m, true, None).unwrap();
            e.run_until_idle(10_000).unwrap();
            e.completed[0].1.clone()
        })
        .collect()
}

fn outputs(e: &Engine) -> Vec<Vec<i32>> {
    let mut c = e.completed.clone();
    c.sort_by_key(|x| x.0);
    c.into_iter().map(|x| x.1).collect()
}

#[test]
#[ignore = "needs Python with usmith (USMITH_PYTHON)"]
fn slots_are_zeroed_on_admission_and_reused() {
    // 3 slots = scratch + 2: five requests take turns on slots 1 and 2
    let reqs = requests(&[5, 13, 2, 9, 1], &[6, 3, 8, 4, 5]);
    let mut e = engine(3, None, true);
    for (p, m) in &reqs {
        e.submit(p.clone(), *m, true, None).unwrap();
    }
    e.run_until_idle(10_000).unwrap();
    assert_eq!(outputs(&e), alone(&reqs));
    assert_eq!(e.free_state_slots(), Some(2));
    assert_eq!(e.free_pages(), 63);
    // control: the same run with a worker that ignores reset_state fails on the first reused slot
    let mut bad = engine(3, None, false);
    for (p, m) in &reqs {
        bad.submit(p.clone(), *m, true, None).unwrap();
    }
    let err = bad.run_until_idle(10_000).unwrap_err().to_string();
    assert!(err.contains("holds"), "{err}");
}

#[test]
#[ignore = "needs Python with usmith (USMITH_PYTHON)"]
fn concurrent_requests_keep_separate_states() {
    // decode batches up to 4 rows; with a mixed program, chunks ride with the running decodes
    let reqs = requests(&[3, 11, 6, 17, 4], &[12, 4, 7, 3, 9]);
    let want = alone(&reqs);
    for mixed in [None, Some(4)] {
        let mut e = engine(5, mixed, true);
        for (p, m) in &reqs {
            e.submit(p.clone(), *m, true, None).unwrap();
        }
        e.run_until_idle(10_000).unwrap();
        assert_eq!(outputs(&e), want, "mixed={mixed:?}");
        let s = e.log.lock().unwrap().stats();
        // padded decode rows (or a mixed step's padded rows) run on the scratch slot
        let kind = if mixed.is_some() { "mixed" } else { "decode" };
        assert!(s[kind]["pad_fraction"].as_f64().unwrap() > 0.0);
        assert_eq!(e.free_state_slots(), Some(4));
    }
}

#[test]
#[ignore = "needs Python with usmith (USMITH_PYTHON)"]
fn abort_frees_the_slot() {
    let reqs = requests(&[4, 6, 10], &[40, 7, 5]);
    let mut e = engine(3, None, true);
    let a = e.submit(reqs[0].0.clone(), reqs[0].1, true, None).unwrap();
    let b = e.submit(reqs[1].0.clone(), reqs[1].1, true, None).unwrap();
    for _ in 0..5 {
        e.step().unwrap();
    }
    assert_eq!(e.free_state_slots(), Some(0)); // A and B both hold a slot
    assert!(e.abort(a));
    assert_eq!(e.free_state_slots(), Some(1));
    // C takes A's slot mid-run; it must start from a zero state
    let c = e.submit(reqs[2].0.clone(), reqs[2].1, true, None).unwrap();
    e.run_until_idle(10_000).unwrap();
    let out: HashMap<u64, Vec<i32>> = e.completed.iter().cloned().collect();
    assert!(!out.contains_key(&a));
    let want = alone(&reqs[1..]);
    assert_eq!(out[&b], want[0]);
    assert_eq!(out[&c], want[1]);
    assert_eq!(e.free_state_slots(), Some(2));
    assert_eq!(e.free_pages(), 63);
}
