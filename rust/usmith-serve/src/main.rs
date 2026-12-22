//! usmith-serve: serve a usmith engine.
//!
//!   # CPU, reference kernels via the Python step worker (toy model):
//!   usmith-serve --executor pyref --repo ../.. --campaign campaigns/qwen3-8b-latency --toy
//!
//!   # Neuron host (build with --features neuron), after `usmith lower` + compile + `usmith export`:
//!   usmith-serve --executor nrt --manifest build/manifest.json
//!
//! Qwen4 manifests also serve /v1/chat/completions; with an `mm` section and a vision encoder, chat
//! messages can carry image_url parts.
//!
//! Binds loopback only. To reach it from another machine use an SSH tunnel:
//!   ssh -L 8000:127.0.0.1:8000 <host>

use std::net::{IpAddr, SocketAddr};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, mpsc};

use anyhow::{Context, Result, bail};
use clap::{Parser, ValueEnum};

use usmith_serve::config::ModelInfo;
use usmith_serve::engine::{Cmd, Engine};
use usmith_serve::executor::Executor;
use usmith_serve::executor::pyref::PyRefExecutor;
use usmith_serve::ple::Ple;
use usmith_serve::server::{AppState, router};
use usmith_serve::tokenizer::{ByteTokenizer, HfTokenizer, Tokenizer};

#[derive(Clone, Copy, ValueEnum)]
enum Exec {
    Pyref,
    Nrt,
}

#[derive(Parser)]
#[command(about = "Serve a usmith engine (OpenAI-compatible completions)")]
struct Args {
    #[arg(long, value_enum, default_value = "pyref")]
    executor: Exec,
    // pyref
    #[arg(long, help = "usmith repo root (pyref)", default_value = ".")]
    repo: PathBuf,
    #[arg(long, help = "campaign dir, relative to --repo (pyref)")]
    campaign: Option<String>,
    #[arg(long, help = "toy random model (pyref)")]
    toy: bool,
    #[arg(long, default_value_t = 0)]
    seed: u64,
    #[arg(long, help = "HF snapshot dir (pyref, TP1 only)")]
    model_path: Option<String>,
    #[arg(long, env = "USMITH_PYTHON", default_value = "python3")]
    python: String,
    // nrt
    #[arg(long, help = "manifest.json from `usmith export` (nrt)")]
    manifest: Option<PathBuf>,
    #[arg(long, default_value_t = 0, help = "first NeuronCore (nrt)")]
    start_core: i32,
    // serving
    #[arg(long, help = "tokenizer.json (default: manifest's, else byte tokenizer)")]
    tokenizer: Option<String>,
    #[arg(long)]
    max_running: Option<usize>,
    #[arg(long, default_value = "127.0.0.1")]
    host: IpAddr,
    #[arg(long, default_value_t = 8000)]
    port: u16,
    #[arg(long, default_value = "usmith")]
    served_name: String,
}

fn build_executor(a: &Args) -> Result<(Box<dyn Executor>, ModelInfo, Option<String>)> {
    match a.executor {
        Exec::Pyref => {
            let campaign = a.campaign.as_deref().context("--campaign is required for pyref")?;
            let mut wargs = Vec::new();
            if a.toy {
                wargs.extend(["--toy".into(), "--seed".into(), a.seed.to_string()]);
            } else if let Some(m) = &a.model_path {
                wargs.extend(["--model-path".into(), m.clone()]);
            } else {
                bail!("pyref needs --toy or --model-path");
            }
            let (ex, info) = PyRefExecutor::spawn(&a.python, &a.repo, campaign, &wargs)?;
            let tok = a.model_path.as_ref().map(|m| format!("{m}/tokenizer.json"));
            Ok((Box::new(ex), info, tok))
        }
        Exec::Nrt => nrt_executor(a),
    }
}

#[cfg(feature = "neuron")]
fn nrt_executor(a: &Args) -> Result<(Box<dyn Executor>, ModelInfo, Option<String>)> {
    let m = a.manifest.as_ref().context("--manifest is required for nrt")?;
    let (ex, info, tok) = usmith_serve::executor::nrt::NrtExecutor::load(m, a.start_core)?;
    Ok((Box::new(ex), info, tok))
}

#[cfg(not(feature = "neuron"))]
fn nrt_executor(_: &Args) -> Result<(Box<dyn Executor>, ModelInfo, Option<String>)> {
    bail!("this binary was built without the `neuron` feature: cargo build --release --features neuron")
}

#[tokio::main]
async fn main() -> Result<()> {
    let a = Args::parse();
    if !a.host.is_loopback() {
        bail!(
            "refusing to bind {}: usmith-serve has no authentication and binds loopback only. \
             From another machine use: ssh -L {p}:127.0.0.1:{p} <host>",
            a.host,
            p = a.port
        );
    }
    let (ex, info, manifest_tok) = build_executor(&a)?;
    let tok_path = a.tokenizer.clone().or(manifest_tok);
    let tokenizer: Arc<dyn Tokenizer> = match tok_path {
        Some(p) if std::path::Path::new(&p).exists() => Arc::new(HfTokenizer::from_file(&p)?),
        _ => Arc::new(ByteTokenizer {
            vocab: info.vocab.context("model info has no vocab")?,
        }),
    };
    let ple = match &info.ple {
        Some(spec) => {
            let t = std::time::Instant::now();
            let p = Ple::load(&spec.model_path, spec.ple_layer_index)
                .with_context(|| format!("loading PLE from {}", spec.model_path.display()))?;
            let bytes = p.table.prefault();
            eprintln!(
                "usmith-serve: PLE layer {}: {} rows x {} bf16 in {} shards ({:.1} GB) mapped and read in {:.1} s",
                p.layer_idx,
                p.table.rows,
                p.table.head_dim,
                p.table.shard_count(),
                bytes as f64 / 1e9,
                t.elapsed().as_secs_f64()
            );
            Some(p)
        }
        None => None,
    };
    let engine = Engine::new(
        ex,
        info.layout.clone(),
        info.decode_buckets.clone(),
        info.prefill_buckets.clone(),
        a.max_running,
        info.eos_id.clone(),
    )
    .with_back_pad(info.prefill_back_pad)
    .with_mixed(info.mixed_chunk)
    .with_prefill_prior(info.prefill_prior.clone())
    .with_mixed_prior(info.mixed_prior)
    .with_mixed_programs(info.mixed_programs.clone())
    .with_state_slots(info.state_slots)
    .with_ple(ple)
    .with_mm(info.mm.as_ref());
    let log = engine.log.clone();
    let (tx, rx) = mpsc::channel::<Cmd>();
    let worker = std::thread::Builder::new()
        .name("usmith-engine".into())
        .spawn(move || engine.serve(rx))?;
    let tx = Arc::new(Mutex::new(tx));
    let state = AppState {
        tx: tx.clone(),
        layout: info.layout.clone(),
        log,
        tokenizer,
        model_name: a.served_name.clone(),
        chat: match info.chat_format.as_deref() {
            Some("qwen4") => true,
            None => false,
            Some(f) => bail!("unknown chat format {f:?} (qwen4)"),
        },
        mm: info.mm.clone().map(Arc::new),
    };
    let addr = SocketAddr::new(a.host, a.port);
    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .with_context(|| format!("binding {addr}"))?;
    eprintln!("usmith-serve: listening on http://{}", listener.local_addr()?);
    axum::serve(listener, router(state))
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    let _ = tx.lock().unwrap().send(Cmd::Shutdown);
    let _ = worker.join();
    Ok(())
}
