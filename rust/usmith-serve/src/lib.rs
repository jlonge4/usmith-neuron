//! usmith-serve: the Rust serving engine for usmith step programs.
//!
//! Python builds everything ahead of time (step programs, NKI kernels, one
//! NEFF per bucket, per-rank weights: `usmith export`). This crate is the
//! whole serve-time host: OpenAI-compatible server, continuous batching,
//! KV page allocation, and the step loop that submits one step per bucket.
//!
//! Executors:
//! * `pyref`: drives `python -m usmith.runtime.stepworker` (NumPy reference
//!   kernels). CPU only; the correctness oracle for this crate.
//! * `nrt` (feature `neuron`): loads the step NEFFs with libnrt and runs them
//!   on NeuronCores, weights and KV resident on device.

pub mod config;
pub mod engine;
pub mod engram;
pub mod executor;
pub mod mm;
pub mod mrope;
pub mod ple;
pub mod server;
pub mod tokenizer;
pub mod vision;
