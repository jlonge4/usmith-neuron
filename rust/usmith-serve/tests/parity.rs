//! Token-for-token parity of the Rust engine with the Python engine.
//!
//! Both run the same step programs on the same NumPy reference executor (the
//! Python step worker), toy model, same requests submitted before the first
//! step. Any scheduling, padding, slot or block-table difference changes the
//! tokens. Needs Python with usmith installed:
//!
//!   USMITH_PYTHON=~/.venvs/usmith/bin/python cargo test -- --ignored

use std::path::PathBuf;
use std::process::Command;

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

/// Deterministic prompts with token ids < 512 (toy vocab).
fn requests(lens: &[usize], max_tokens: &[usize]) -> Vec<(Vec<i32>, usize)> {
    let mut x: u64 = 12345;
    lens.iter()
        .zip(max_tokens)
        .map(|(&n, &m)| {
            let p = (0..n)
                .map(|_| {
                    x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    ((x >> 33) % 512) as i32
                })
                .collect();
            (p, m)
        })
        .collect()
}

fn python_reference(campaign: &str, reqs: &[(Vec<i32>, usize)]) -> Vec<Vec<i32>> {
    let dir = std::env::temp_dir().join(format!(
        "usmith-parity-{}-{}",
        std::process::id(),
        campaign.replace('/', "_")
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let f = dir.join("reqs.json");
    let body: Vec<_> = reqs
        .iter()
        .map(|(p, m)| serde_json::json!({"prompt": p, "max_tokens": m}))
        .collect();
    std::fs::write(&f, serde_json::to_string(&body).unwrap()).unwrap();
    let out = Command::new(python())
        .current_dir(repo())
        .args([
            "-m",
            "usmith.runtime.stepworker",
            campaign,
            "--toy",
            "--seed",
            "0",
            "--reference",
        ])
        .arg(&f)
        .output()
        .expect("running python reference");
    assert!(
        out.status.success(),
        "python reference failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    serde_json::from_value(v["outputs"].clone()).unwrap()
}

fn rust_engine(campaign: &str, reqs: &[(Vec<i32>, usize)]) -> (Vec<Vec<i32>>, serde_json::Value) {
    let args: Vec<String> = ["--toy", "--seed", "0"].iter().map(|s| s.to_string()).collect();
    let (ex, info) = PyRefExecutor::spawn(&python(), &repo(), campaign, &args).unwrap();
    let mut e = Engine::new(
        Box::new(ex),
        info.layout,
        info.decode_buckets,
        info.prefill_buckets,
        None,
        vec![],
    );
    for (p, m) in reqs {
        e.submit(p.clone(), *m, true, None).unwrap();
    }
    e.run_until_idle(100_000).unwrap();
    let mut done = e.completed.clone();
    done.sort_by_key(|c| c.0);
    let stats = e.log.lock().unwrap().stats();
    (done.into_iter().map(|c| c.1).collect(), stats)
}

fn check(campaign: &str, lens: &[usize], max_tokens: &[usize]) -> serde_json::Value {
    let reqs = requests(lens, max_tokens);
    let want = python_reference(campaign, &reqs);
    let (got, stats) = rust_engine(campaign, &reqs);
    assert_eq!(got, want, "rust engine tokens differ from python engine ({campaign})");
    for (g, &m) in got.iter().zip(max_tokens) {
        assert_eq!(g.len(), m);
    }
    stats
}

#[test]
#[ignore = "needs Python with usmith (USMITH_PYTHON)"]
fn parity_single_user_campaign() {
    // decode bucket [1]: requests run one at a time; 1100 tokens chunk as 1024 + 76.
    let s = check("campaigns/qwen3-8b-latency", &[5, 1100, 17], &[6, 3, 1]);
    assert_eq!(s["prefill"]["steps"], 4);
}

#[test]
#[ignore = "needs Python with usmith (USMITH_PYTHON)"]
fn parity_batched_campaign() {
    // decode buckets 1..64: five requests decode together, padded to buckets 8 then 4, 2, 1.
    let s = check("tests/fixtures/batched", &[5, 300, 17, 40, 3], &[8, 4, 1, 12, 6]);
    assert!(s["decode"]["pad_fraction"].as_f64().unwrap() > 0.0);
}
