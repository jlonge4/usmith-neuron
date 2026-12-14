//! Serving runtime: requests, KV pages, bucketed steps.
//!
//! Same default policy as `usmith/runtime/engine.py` (the parity test checks
//! it token for token):
//!
//! * KV pages from a free list; page 0 is a scratch page that padded rows write to.
//! * Prefill priority with chunking: while a request is waiting and pages
//!   allow, run one prefill chunk (one request per step, front-padded to a
//!   bucket so the last real token is the last row). Otherwise decode every
//!   running request in one step, padded to a decode bucket.
//! * Greedy sampling on device (the step program's argmax); EOS optional.
//!
//! Every step records host time and executor time, so a campaign can see how
//! much of a step is runtime overhead versus device work (`/stats`).

use std::collections::{HashMap, VecDeque};
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Result, bail};
use serde::Serialize;
use tokio::sync::mpsc::UnboundedSender;

use crate::config::Layout;
use crate::executor::{Executor, Phase, StepInputs};

/// What a request's stream receives.
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    Token(i32),
    Done,
    Error(String),
}

pub type Sink = UnboundedSender<Event>;

pub struct PageAllocator {
    free: VecDeque<i32>,
}

impl PageAllocator {
    pub fn new(num_pages: usize) -> Self {
        PageAllocator {
            free: (1..num_pages as i32).collect(),
        } // page 0 = scratch
    }
    pub fn alloc(&mut self, n: usize) -> Option<Vec<i32>> {
        if n > self.free.len() {
            return None;
        }
        Some(self.free.drain(..n).collect())
    }
    pub fn release(&mut self, pages: &[i32]) {
        self.free.extend(pages.iter().copied());
    }
    pub fn free_count(&self) -> usize {
        self.free.len()
    }
}

pub struct Request {
    pub rid: u64,
    pub prompt: Vec<i32>,
    pub max_tokens: usize,
    pub ignore_eos: bool,
    pub sink: Option<Sink>,
    pages: Vec<i32>,
    prefilled: usize,
    pub output: Vec<i32>,
}

impl Request {
    /// Tokens whose KV is in the cache.
    fn kv_len(&self) -> usize {
        self.prefilled + self.output.len().saturating_sub(1)
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct StepRecord {
    pub kind: &'static str,
    pub bucket: usize,
    pub real: usize,
    pub t_host_us: f64,
    pub t_exec_us: f64,
}

/// Step records shared with the server's `/stats`.
#[derive(Default)]
pub struct StepLog {
    pub records: Vec<StepRecord>,
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

impl StepLog {
    /// Same fields as the Python engine's `stats()`.
    pub fn stats(&self) -> serde_json::Value {
        let mut out = serde_json::Map::new();
        for kind in ["prefill", "decode", "mixed"] {
            let rs: Vec<&StepRecord> = self.records.iter().filter(|r| r.kind == kind).collect();
            if rs.is_empty() {
                continue;
            }
            let mut h: Vec<f64> = rs.iter().map(|r| r.t_host_us).collect();
            let mut e: Vec<f64> = rs.iter().map(|r| r.t_exec_us).collect();
            let (hs, es): (f64, f64) = (h.iter().sum(), e.iter().sum());
            let real: usize = rs.iter().map(|r| r.real).sum();
            let padded: usize = rs.iter().map(|r| r.bucket).sum();
            out.insert(
                kind.to_string(),
                serde_json::json!({
                    "steps": rs.len(),
                    "host_us_p50": median(&mut h),
                    "exec_us_p50": median(&mut e),
                    "host_fraction": hs / (hs + es),
                    "pad_fraction": 1.0 - real as f64 / padded as f64,
                }),
            );
        }
        serde_json::Value::Object(out)
    }
}

/// Validation shared by the server and `Engine::submit`.
pub fn validate(layout: &Layout, prompt: &[i32], max_tokens: usize) -> Result<()> {
    if prompt.is_empty() {
        bail!("empty prompt");
    }
    if prompt.len() + max_tokens > layout.max_model_len() {
        bail!("prompt+max_tokens exceeds max_model_len={}", layout.max_model_len());
    }
    Ok(())
}

/// Commands from the server to the engine thread.
pub enum Cmd {
    Submit {
        prompt: Vec<i32>,
        max_tokens: usize,
        ignore_eos: bool,
        sink: Sink,
    },
    Shutdown,
}

pub struct Engine {
    ex: Box<dyn Executor>,
    lay: Layout,
    decode_buckets: Vec<usize>,
    prefill_buckets: Vec<usize>,
    max_running: usize,
    eos_id: Vec<i32>,
    /// Prefill chunks are back-padded (real rows first) and carry `seq_lens = [start + n]`: the
    /// chunked prefill programs attend to the cached prefix (see `staged::DERIVED_INPUTS`).
    back_pad: bool,
    /// Chunk rows of the mixed program (`Phase::Mixed`, bucket = largest decode bucket), if any.
    mixed_chunk: Option<usize>,
    prefill_prior: HashMap<usize, usize>,
    mixed_prior: Option<usize>,
    pages: PageAllocator,
    waiting: VecDeque<Request>,
    running: Vec<Request>,
    next_rid: u64,
    /// Outputs of finished requests that had no sink (tests, batch runs).
    pub completed: Vec<(u64, Vec<i32>)>,
    pub log: Arc<Mutex<StepLog>>,
    // step input buffers, reused across steps
    b_tokens: Vec<i32>,
    b_positions: Vec<i32>,
    b_slots: Vec<i32>,
    b_tables: Vec<i32>,
    b_lens: Vec<i32>,
    b_ctable: Vec<i32>,
}

/// Index of the first bucket >= n (Python `bisect_left`).
fn bisect_left(buckets: &[usize], n: usize) -> usize {
    buckets.partition_point(|&b| b < n)
}

impl Engine {
    pub fn new(
        ex: Box<dyn Executor>,
        lay: Layout,
        mut decode_buckets: Vec<usize>,
        mut prefill_buckets: Vec<usize>,
        max_running: Option<usize>,
        eos_id: Vec<i32>,
    ) -> Self {
        decode_buckets.sort_unstable();
        prefill_buckets.sort_unstable();
        let largest = *decode_buckets.last().expect("no decode buckets");
        assert!(!prefill_buckets.is_empty(), "no prefill buckets");
        let max_running = max_running.unwrap_or(largest).min(largest);
        Engine {
            ex,
            pages: PageAllocator::new(lay.num_pages),
            lay,
            decode_buckets,
            prefill_buckets,
            max_running,
            eos_id,
            back_pad: false,
            mixed_chunk: None,
            prefill_prior: HashMap::new(),
            mixed_prior: None,
            waiting: VecDeque::new(),
            running: Vec::new(),
            next_rid: 0,
            completed: Vec::new(),
            log: Arc::new(Mutex::new(StepLog::default())),
            b_tokens: Vec::new(),
            b_positions: Vec::new(),
            b_slots: Vec::new(),
            b_tables: Vec::new(),
            b_lens: Vec::new(),
            b_ctable: Vec::new(),
        }
    }

    /// Back-pad prefill chunks (chunked prefill programs); see the `back_pad` field.
    pub fn with_back_pad(mut self, on: bool) -> Self {
        self.back_pad = on;
        self
    }

    /// Continuous batching: with a mixed program of `chunk` rows, a step with both waiting and running
    /// requests runs every running decode plus the next chunk of the oldest waiting prompt in one
    /// forward pass. Mixed programs take back-padded chunks, so this also turns on `back_pad`.
    /// Prefill bucket -> largest cached prefix it can attend to (`ModelInfo::prefill_prior`).
    pub fn with_prefill_prior(mut self, prior: HashMap<usize, usize>) -> Self {
        self.prefill_prior = prior;
        self
    }

    /// Largest cached prefix the mixed program can attend to (`ModelInfo::mixed_prior`). A chunk that starts
    /// beyond it runs as a prefill step instead.
    pub fn with_mixed_prior(mut self, prior: Option<usize>) -> Self {
        self.mixed_prior = prior;
        self
    }

    /// The bucket for a chunk of `remaining` prompt tokens that starts at `start`: the smallest bucket that
    /// holds the rest of the prompt and whose prefix buffer holds `start`; else the largest bucket whose
    /// buffer holds `start` (the chunk is cut to it). None when no bucket can attend to `start` tokens.
    fn pick_prefill_bucket(&self, remaining: usize, start: usize) -> Option<usize> {
        let fits = |b: usize| start == 0 || self.prefill_prior.get(&b).is_some_and(|&p| p >= start);
        let ok: Vec<usize> = self.prefill_buckets.iter().copied().filter(|&b| fits(b)).collect();
        ok.iter()
            .copied()
            .find(|&b| b >= remaining)
            .or_else(|| ok.last().copied())
    }

    pub fn with_mixed(mut self, chunk: Option<usize>) -> Self {
        self.mixed_chunk = chunk;
        if chunk.is_some() {
            self.back_pad = true;
        }
        self
    }

    // ------------------------------------------------------------ API
    pub fn submit(&mut self, prompt: Vec<i32>, max_tokens: usize, ignore_eos: bool, sink: Option<Sink>) -> Result<u64> {
        if let Err(e) = validate(&self.lay, &prompt, max_tokens) {
            if let Some(s) = &sink {
                let _ = s.send(Event::Error(e.to_string()));
            }
            return Err(e);
        }
        let rid = self.next_rid;
        self.next_rid += 1;
        self.waiting.push_back(Request {
            rid,
            prompt,
            max_tokens,
            ignore_eos,
            sink,
            pages: Vec::new(),
            prefilled: 0,
            output: Vec::new(),
        });
        Ok(rid)
    }

    pub fn idle(&self) -> bool {
        self.waiting.is_empty() && self.running.is_empty()
    }

    pub fn free_pages(&self) -> usize {
        self.pages.free_count()
    }

    // ------------------------------------------------------------ helpers
    fn slot(page_size: usize, pages: &[i32], pos: usize) -> i32 {
        pages[pos / page_size] * page_size as i32 + (pos % page_size) as i32
    }

    fn ensure_pages(pages: &mut PageAllocator, page_size: usize, r: &mut Request, upto_tokens: usize) -> bool {
        let need = upto_tokens.div_ceil(page_size) as isize - r.pages.len() as isize;
        if need <= 0 {
            return true;
        }
        match pages.alloc(need as usize) {
            Some(got) => {
                r.pages.extend(got);
                true
            }
            None => false,
        }
    }

    fn write_block_table(dst: &mut [i32], r: &Request) {
        dst.fill(0);
        dst[..r.pages.len()].copy_from_slice(&r.pages);
    }

    /// Append a token; returns true if the request is now finished.
    fn emit(eos_id: &[i32], r: &mut Request, tok: i32) -> bool {
        r.output.push(tok);
        if let Some(s) = &r.sink {
            let _ = s.send(Event::Token(tok));
        }
        r.output.len() >= r.max_tokens || (!r.ignore_eos && eos_id.contains(&tok))
    }

    fn finish(&mut self, mut r: Request) {
        self.pages.release(&std::mem::take(&mut r.pages));
        finished_hold(&mut self.completed, r);
    }

    // ------------------------------------------------------------ steps
    /// One scheduling step. `Ok(None)` means nothing could run.
    pub fn step(&mut self) -> Result<Option<StepRecord>> {
        let t0 = Instant::now();
        // Continuous batching: decodes and the next prefill chunk in one step, while a slot is free.
        if let Some(c) = self.mixed_chunk
            && !self.waiting.is_empty()
            && !self.running.is_empty()
            && self.running.len() < self.max_running
            && let Some(rec) = self.mixed_step(t0, c)?
        {
            return Ok(Some(rec));
        }
        if !self.waiting.is_empty()
            && self.running.len() < self.max_running
            && let Some(rec) = self.prefill_step(t0)?
        {
            return Ok(Some(rec));
        }
        if !self.running.is_empty() {
            return self.decode_step(t0);
        }
        Ok(None)
    }

    fn record(&self, rec: StepRecord) -> StepRecord {
        self.log.lock().unwrap().records.push(rec.clone());
        rec
    }

    fn prefill_step(&mut self, t0: Instant) -> Result<Option<StepRecord>> {
        let ps = self.lay.page_size;
        let mpp = self.lay.max_pages_per_seq;
        let (remaining, prefilled, plen) = {
            let r = self.waiting.front().unwrap();
            (r.prompt.len() - r.prefilled, r.prefilled, r.prompt.len())
        };
        let bucket = if self.prefill_prior.is_empty() {
            let i = bisect_left(&self.prefill_buckets, remaining).min(self.prefill_buckets.len() - 1);
            self.prefill_buckets[i]
        } else {
            match self.pick_prefill_bucket(remaining, prefilled) {
                Some(b) => b,
                None => {
                    // fail only this request: no program can attend to its cached prefix
                    let r = self.waiting.pop_front().unwrap();
                    self.pages.release(&r.pages);
                    if let Some(s) = &r.sink {
                        let _ = s.send(Event::Error(format!(
                            "no prefill bucket attends to a {prefilled}-token cached prefix (prompt {plen} tokens)"
                        )));
                    }
                    return Ok(None);
                }
            }
        };
        let r = self.waiting.front_mut().unwrap();
        let n = remaining.min(bucket);
        if !Self::ensure_pages(&mut self.pages, ps, r, r.prefilled + n + 1) {
            return Ok(None); // wait for pages to free up
        }
        let start = r.prefilled;
        // Front padding (prefix-0 programs read the last row): real rows at [pad, bucket), pad rows carry
        // the chunk's first position. Back padding (chunked programs): real rows at [0, n), pad rows
        // continue the positions (clamped to the context) and are never attended by real rows.
        let pad = if self.back_pad { 0 } else { bucket - n };
        let last_pos = (self.lay.max_model_len() - 1) as i32;
        self.b_tokens.clear();
        self.b_tokens.resize(bucket, 0);
        self.b_tokens[pad..pad + n].copy_from_slice(&r.prompt[start..start + n]);
        self.b_positions.clear();
        self.b_positions.resize(bucket, start as i32);
        if self.back_pad {
            for (k, p) in self.b_positions.iter_mut().enumerate() {
                *p = ((start + k) as i32).min(last_pos);
            }
        }
        self.b_slots.clear();
        self.b_slots.resize(bucket, 0); // padded rows -> scratch slot 0
        for k in 0..n {
            self.b_positions[pad + k] = (start + k) as i32;
            self.b_slots[pad + k] = Self::slot(ps, &r.pages, start + k);
        }
        self.b_lens.clear();
        self.b_lens.push((start + n) as i32);
        self.b_tables.resize(mpp, 0);
        Self::write_block_table(&mut self.b_tables[..mpp], r);
        let t1 = Instant::now();
        let out = self.ex.run(
            Phase::Prefill,
            bucket,
            &StepInputs {
                tokens: &self.b_tokens,
                positions: &self.b_positions,
                slots: &self.b_slots,
                block_tables: &self.b_tables[..mpp],
                seq_lens: self.back_pad.then_some(&self.b_lens[..]),
                chunk_table: None,
            },
        )?;
        let t2 = Instant::now();
        let r = self.waiting.front_mut().unwrap();
        r.prefilled += n;
        if r.prefilled == r.prompt.len() {
            let mut r = self.waiting.pop_front().unwrap();
            if Self::emit(&self.eos_id, &mut r, out[0]) {
                self.finish(r);
            } else {
                self.running.push(r);
            }
        }
        let host = (t1 - t0) + t2.elapsed();
        let rec = StepRecord {
            kind: "prefill",
            bucket,
            real: n,
            t_host_us: host.as_secs_f64() * 1e6,
            t_exec_us: (t2 - t1).as_secs_f64() * 1e6,
        };
        Ok(Some(self.record(rec)))
    }

    fn decode_step(&mut self, t0: Instant) -> Result<Option<StepRecord>> {
        let ps = self.lay.page_size;
        let mpp = self.lay.max_pages_per_seq;
        let mut batch: Vec<usize> = Vec::with_capacity(self.running.len());
        for (idx, r) in self.running.iter_mut().enumerate() {
            let need = r.kv_len() + 1;
            if Self::ensure_pages(&mut self.pages, ps, r, need) {
                batch.push(idx);
            }
        }
        if batch.is_empty() {
            return Ok(None);
        }
        let b = batch.len();
        let bucket = self.decode_buckets[bisect_left(&self.decode_buckets, b)];
        for v in [&mut self.b_tokens, &mut self.b_positions, &mut self.b_slots] {
            v.clear();
            v.resize(bucket, 0);
        }
        self.b_lens.clear();
        self.b_lens.resize(bucket, 1);
        self.b_tables.clear();
        self.b_tables.resize(bucket * mpp, 0);
        for (j, &idx) in batch.iter().enumerate() {
            let r = &self.running[idx];
            let p = r.kv_len();
            self.b_tokens[j] = *r.output.last().unwrap();
            self.b_positions[j] = p as i32;
            self.b_slots[j] = Self::slot(ps, &r.pages, p);
            Self::write_block_table(&mut self.b_tables[j * mpp..(j + 1) * mpp], r);
            self.b_lens[j] = p as i32 + 1;
        }
        let t1 = Instant::now();
        let nxt = self.ex.run(
            Phase::Decode,
            bucket,
            &StepInputs {
                tokens: &self.b_tokens,
                positions: &self.b_positions,
                slots: &self.b_slots,
                block_tables: &self.b_tables,
                seq_lens: Some(&self.b_lens),
                chunk_table: None,
            },
        )?;
        let t2 = Instant::now();
        // Emit in batch order; finished requests release their pages in that
        // order (same as Python), then leave `running` with order preserved.
        let mut finished = Vec::new();
        for (j, &idx) in batch.iter().enumerate() {
            if Self::emit(&self.eos_id, &mut self.running[idx], nxt[j]) {
                finished.push(idx);
            }
        }
        for &idx in &finished {
            let pages = std::mem::take(&mut self.running[idx].pages);
            self.pages.release(&pages);
        }
        for &idx in finished.iter().rev() {
            let r = self.running.remove(idx);
            finished_hold(&mut self.completed, r);
        }
        let host = (t1 - t0) + t2.elapsed();
        let rec = StepRecord {
            kind: "decode",
            bucket,
            real: b,
            t_host_us: host.as_secs_f64() * 1e6,
            t_exec_us: (t2 - t1).as_secs_f64() * 1e6,
        };
        Ok(Some(self.record(rec)))
    }

    /// One mixed step: every running request decodes one token (rows padded to the largest decode bucket)
    /// and the oldest waiting prompt runs its next chunk of up to `c` tokens (back-padded). A prompt whose
    /// last chunk ran joins `running` after the step, so it decodes from the next step on.
    fn mixed_step(&mut self, t0: Instant, c: usize) -> Result<Option<StepRecord>> {
        let ps = self.lay.page_size;
        let mpp = self.lay.max_pages_per_seq;
        let bmax = *self.decode_buckets.last().unwrap();
        if self
            .mixed_prior
            .is_some_and(|p| self.waiting.front().unwrap().prefilled > p)
        {
            return Ok(None); // the mixed program cannot attend to this chunk's prefix: prefill_step takes it
        }
        let mut batch: Vec<usize> = Vec::with_capacity(self.running.len());
        for (idx, r) in self.running.iter_mut().enumerate() {
            let need = r.kv_len() + 1;
            if Self::ensure_pages(&mut self.pages, ps, r, need) {
                batch.push(idx);
            }
        }
        let r = self.waiting.front_mut().unwrap();
        let start = r.prefilled;
        let n = (r.prompt.len() - start).min(c);
        if batch.is_empty() || batch.len() > bmax || !Self::ensure_pages(&mut self.pages, ps, r, start + n + 1) {
            return Ok(None);
        }
        let rows = c + bmax;
        let last_pos = (self.lay.max_model_len() - 1) as i32;
        for v in [&mut self.b_tokens, &mut self.b_positions, &mut self.b_slots] {
            v.clear();
            v.resize(rows, 0);
        }
        self.b_tokens[..n].copy_from_slice(&r.prompt[start..start + n]);
        for k in 0..c {
            self.b_positions[k] = ((start + k) as i32).min(last_pos);
            if k < n {
                self.b_slots[k] = Self::slot(ps, &r.pages, start + k);
            }
        }
        self.b_ctable.clear();
        self.b_ctable.resize(mpp, 0);
        Self::write_block_table(&mut self.b_ctable, r);
        self.b_lens.clear();
        self.b_lens.push((start + n) as i32);
        self.b_tables.clear();
        self.b_tables.resize(bmax * mpp, 0);
        for (j, &idx) in batch.iter().enumerate() {
            let d = &self.running[idx];
            let p = d.kv_len();
            self.b_tokens[c + j] = *d.output.last().unwrap();
            self.b_positions[c + j] = p as i32;
            self.b_slots[c + j] = Self::slot(ps, &d.pages, p);
            Self::write_block_table(&mut self.b_tables[j * mpp..(j + 1) * mpp], d);
        }
        let t1 = Instant::now();
        let out = self.ex.run(
            Phase::Mixed,
            bmax,
            &StepInputs {
                tokens: &self.b_tokens,
                positions: &self.b_positions,
                slots: &self.b_slots,
                block_tables: &self.b_tables,
                seq_lens: Some(&self.b_lens),
                chunk_table: Some(&self.b_ctable),
            },
        )?;
        let t2 = Instant::now();
        // decode rows first (indices into `running` stay valid), then the chunk's request joins
        let mut finished = Vec::new();
        for (j, &idx) in batch.iter().enumerate() {
            if Self::emit(&self.eos_id, &mut self.running[idx], out[1 + j]) {
                finished.push(idx);
            }
        }
        for &idx in &finished {
            let pages = std::mem::take(&mut self.running[idx].pages);
            self.pages.release(&pages);
        }
        for &idx in finished.iter().rev() {
            let r = self.running.remove(idx);
            finished_hold(&mut self.completed, r);
        }
        let r = self.waiting.front_mut().unwrap();
        r.prefilled += n;
        if r.prefilled == r.prompt.len() {
            let mut r = self.waiting.pop_front().unwrap();
            if Self::emit(&self.eos_id, &mut r, out[0]) {
                self.finish(r);
            } else {
                self.running.push(r);
            }
        }
        let host = (t1 - t0) + t2.elapsed();
        let rec = StepRecord {
            kind: "mixed",
            bucket: rows, // chunk + decode rows (pad_fraction counts both)
            real: batch.len() + n,
            t_host_us: host.as_secs_f64() * 1e6,
            t_exec_us: (t2 - t1).as_secs_f64() * 1e6,
        };
        Ok(Some(self.record(rec)))
    }

    /// Fail every queued and running request (executor error) and free their pages.
    fn fail_all(&mut self, msg: &str) {
        let all: Vec<Request> = self.waiting.drain(..).chain(self.running.drain(..)).collect();
        for r in all {
            self.pages.release(&r.pages);
            if let Some(s) = &r.sink {
                let _ = s.send(Event::Error(msg.to_string()));
            }
        }
    }

    // ------------------------------------------------------------ loops
    pub fn run_until_idle(&mut self, max_steps: usize) -> Result<()> {
        for _ in 0..max_steps {
            if self.idle() {
                return Ok(());
            }
            if self.step()?.is_none() && self.idle() {
                return Ok(());
            }
        }
        Ok(())
    }

    /// The engine thread: take commands, step while there is work.
    pub fn serve(mut self, rx: Receiver<Cmd>) {
        loop {
            // Drain pending commands without blocking; block briefly when idle.
            loop {
                let cmd = if self.idle() {
                    match rx.recv_timeout(Duration::from_millis(50)) {
                        Ok(c) => c,
                        Err(RecvTimeoutError::Timeout) => continue,
                        Err(RecvTimeoutError::Disconnected) => return,
                    }
                } else {
                    match rx.try_recv() {
                        Ok(c) => c,
                        Err(_) => break,
                    }
                };
                match cmd {
                    Cmd::Submit {
                        prompt,
                        max_tokens,
                        ignore_eos,
                        sink,
                    } => {
                        let _ = self.submit(prompt, max_tokens, ignore_eos, Some(sink));
                    }
                    Cmd::Shutdown => return,
                }
            }
            if let Err(e) = self.step() {
                eprintln!("usmith-serve: step failed, failing in-flight requests: {e:#}");
                self.fail_all(&format!("step failed: {e:#}"));
            }
        }
    }
}

/// Finish a request removed from `running` (pages already released).
fn finished_hold(completed: &mut Vec<(u64, Vec<i32>)>, mut r: Request) {
    match &r.sink {
        Some(s) => {
            let _ = s.send(Event::Done);
        }
        None => completed.push((r.rid, std::mem::take(&mut r.output))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex as StdMutex;

    /// (phase, bucket, tokens, positions, slots) of every step.
    type Calls = Arc<StdMutex<Vec<(Phase, usize, Vec<i32>, Vec<i32>, Vec<i32>)>>>;

    /// Records every step's inputs; next token = (last token * 7 + position + 1) % 97.
    struct Fake {
        log: Calls,
    }
    impl Executor for Fake {
        fn run(&mut self, phase: Phase, bucket: usize, i: &StepInputs) -> Result<Vec<i32>> {
            self.log
                .lock()
                .unwrap()
                .push((phase, bucket, i.tokens.to_vec(), i.positions.to_vec(), i.slots.to_vec()));
            let rows: Vec<usize> = match phase {
                // back-padded chunks: last real row = seq_len - start - 1
                Phase::Prefill => match i.seq_lens {
                    Some(l) => vec![(l[0] - i.positions[0] - 1) as usize],
                    None => vec![bucket - 1],
                },
                Phase::Decode => (0..bucket).collect(),
                // chunk's last real row, then the decode rows
                Phase::Mixed => {
                    let c = i.tokens.len() - bucket;
                    let last = (i.seq_lens.unwrap()[0] - i.positions[0] - 1) as usize;
                    std::iter::once(last).chain(c..c + bucket).collect()
                }
            };
            Ok(rows
                .iter()
                .map(|&k| (i.tokens[k] * 7 + i.positions[k] + 1) % 97)
                .collect())
        }
    }

    fn lay() -> Layout {
        Layout {
            page_size: 4,
            num_pages: 16,
            max_pages_per_seq: 8,
        }
    }

    fn engine(decode: Vec<usize>, prefill: Vec<usize>) -> (Engine, Calls) {
        let log = Arc::new(StdMutex::new(Vec::new()));
        (
            Engine::new(
                Box::new(Fake { log: log.clone() }),
                lay(),
                decode,
                prefill,
                None,
                vec![],
            ),
            log,
        )
    }

    #[test]
    fn prefill_front_pads_and_chunks() {
        let (mut e, log) = engine(vec![1], vec![4, 8]);
        e.submit((1..=11).collect(), 2, true, None).unwrap();
        e.run_until_idle(100).unwrap();
        let l = log.lock().unwrap();
        // 11 tokens: first chunk fills bucket 8, then 3 tokens front-padded into bucket 4.
        assert_eq!((l[0].0, l[0].1), (Phase::Prefill, 8));
        assert_eq!(l[0].2, (1..=8).collect::<Vec<_>>());
        assert_eq!((l[1].0, l[1].1), (Phase::Prefill, 4));
        assert_eq!(l[1].2, vec![0, 9, 10, 11]);
        assert_eq!(l[1].3, vec![8, 8, 9, 10]); // pad rows carry the chunk start position
        assert_eq!(l[1].4[0], 0); // pad row -> scratch slot 0
        assert_eq!(l[2].0, Phase::Decode);
        assert_eq!(l[2].3, vec![11]); // decode position = prompt length
        assert_eq!(e.completed[0].1.len(), 2);
        assert_eq!(e.free_pages(), 15); // everything released (page 0 is scratch)
    }

    #[test]
    fn prefill_back_pads_chunks_with_seq_lens() {
        let (e, log) = engine(vec![1], vec![4, 8]);
        let mut e = e.with_back_pad(true);
        e.submit((1..=11).collect(), 2, true, None).unwrap();
        e.run_until_idle(100).unwrap();
        let l = log.lock().unwrap();
        // 11 tokens: chunk [0, 8) in bucket 8, then [8, 11) back-padded into bucket 4.
        assert_eq!((l[0].0, l[0].1), (Phase::Prefill, 8));
        assert_eq!((l[1].0, l[1].1), (Phase::Prefill, 4));
        assert_eq!(l[1].2, vec![9, 10, 11, 0]);
        assert_eq!(l[1].3, vec![8, 9, 10, 11]); // pad row continues the positions
        assert_eq!(l[1].4[3], 0); // pad row -> scratch slot 0
        // next token comes from the last real row (token 11 at position 10), as front padding gives
        let (mut f, _) = engine(vec![1], vec![4, 8]);
        f.submit((1..=11).collect(), 2, true, None).unwrap();
        f.run_until_idle(100).unwrap();
        assert_eq!(e.completed[0].1, f.completed[0].1);
        assert_eq!(e.free_pages(), 15);
    }

    #[test]
    fn prefill_bucket_follows_the_chunk_start() {
        // bucket 16 holds only a 12-token prefix: a chunk starting at 16 must not take it
        let (e, log) = engine(vec![1], vec![4, 8, 16]);
        let mut e = e
            .with_back_pad(true)
            .with_prefill_prior(HashMap::from([(4, 28), (8, 20), (16, 12)]));
        e.submit((1..=30).collect(), 1, true, None).unwrap();
        e.run_until_idle(100).unwrap();
        let l = log.lock().unwrap();
        let pre: Vec<(usize, i32)> = l
            .iter()
            .filter(|c| c.0 == Phase::Prefill)
            .map(|c| (c.1, c.3[0]))
            .collect();
        assert_eq!(pre, vec![(16, 0), (8, 16), (4, 24), (4, 28)]);
        assert_eq!(e.completed.len(), 1);
    }

    #[test]
    fn a_chunk_past_the_mixed_buffer_runs_as_a_prefill_step() {
        let (e, log) = engine(vec![1, 2], vec![4, 8]);
        let mut e = e
            .with_mixed(Some(4))
            .with_prefill_prior(HashMap::from([(4, 28), (8, 24)]))
            .with_mixed_prior(Some(4));
        e.submit(vec![1, 2], 8, true, None).unwrap(); // A: decodes while B prefills
        e.submit((1..=14).collect(), 1, true, None).unwrap(); // B: chunks at 0 and 4 fit mixed, 8 does not
        e.run_until_idle(200).unwrap();
        let l = log.lock().unwrap();
        assert!(l.iter().filter(|c| c.0 == Phase::Mixed).all(|c| c.3[0] <= 4));
        assert!(l.iter().any(|c| c.0 == Phase::Prefill && c.1 == 8 && c.3[0] == 8));
        assert_eq!(e.completed.len(), 2);
        assert_eq!(e.free_pages(), 15);
    }

    #[test]
    fn a_prefix_no_bucket_holds_fails_only_that_request() {
        let (e, _) = engine(vec![1], vec![4]);
        let mut e = e.with_back_pad(true).with_prefill_prior(HashMap::from([(4, 0)]));
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        e.submit((1..=10).collect(), 1, true, Some(tx)).unwrap(); // needs a prefix after its first chunk
        e.submit(vec![1, 2, 3], 1, true, None).unwrap();
        e.run_until_idle(100).unwrap();
        let mut err = false;
        while let Ok(ev) = rx.try_recv() {
            err |= matches!(ev, Event::Error(_));
        }
        assert!(err);
        assert_eq!(e.completed.len(), 1); // the short request still finishes
        assert_eq!(e.free_pages(), 15);
    }

    #[test]
    fn mixed_steps_batch_decodes_with_chunks_and_admit_into_free_slots() {
        let (e, log) = engine(vec![1, 2], vec![4]);
        let mut e = e.with_mixed(Some(4));
        e.submit(vec![1, 2], 6, true, None).unwrap(); // A: one chunk, then decodes
        e.submit((1..=10).collect(), 2, true, None).unwrap(); // B: three chunks
        e.run_until_idle(100).unwrap();
        let l = log.lock().unwrap();
        use Phase::{Decode as D, Mixed as M, Prefill as P};
        let kinds: Vec<(Phase, usize)> = l.iter().map(|s| (s.0, s.1)).collect();
        // A prefills alone; B's chunks ride with A's decodes; then A and B decode together
        assert_eq!(&kinds[..5], &[(P, 4), (M, 2), (M, 2), (M, 2), (D, 2)]);
        let m = &l[1];
        assert_eq!(m.2.len(), 4 + 2); // chunk rows + decode rows
        assert_eq!(&m.2[..4], &[1, 2, 3, 4]); // B's first chunk
        assert_eq!(m.3[4], 2); // A decodes at position 2
        assert_eq!(&l[3].2[..2], &[9, 10]); // B's last chunk, back-padded
        // same tokens as running each request alone
        let (mut f, _) = engine(vec![1, 2], vec![4]);
        f.submit(vec![1, 2], 6, true, None).unwrap();
        f.run_until_idle(100).unwrap();
        f.submit((1..=10).collect(), 2, true, None).unwrap();
        f.run_until_idle(100).unwrap();
        let mut a = e.completed.clone();
        a.sort();
        let mut b = f.completed.clone();
        b.sort();
        assert_eq!(
            a.iter().map(|x| &x.1).collect::<Vec<_>>(),
            b.iter().map(|x| &x.1).collect::<Vec<_>>()
        );
        assert_eq!(e.free_pages(), 15);
    }

    #[test]
    fn decode_batches_and_pads_to_bucket() {
        let (mut e, log) = engine(vec![1, 2, 4], vec![4]);
        for p in [vec![1, 2], vec![3], vec![4, 5, 6]] {
            e.submit(p, 3, true, None).unwrap();
        }
        e.run_until_idle(100).unwrap();
        let l = log.lock().unwrap();
        let decodes: Vec<usize> = l.iter().filter(|s| s.0 == Phase::Decode).map(|s| s.1).collect();
        // all three prefill first (prefill priority), then decode 3 rows padded to bucket 4
        assert_eq!(&l.iter().take(3).map(|s| s.0).collect::<Vec<_>>(), &[Phase::Prefill; 3]);
        assert!(decodes.iter().all(|&b| b == 4));
        assert_eq!(decodes.len(), 2); // 3 tokens each: 1 from prefill + 2 decodes
        assert_eq!(e.completed.len(), 3);
        assert_eq!(e.free_pages(), 15);
    }

    #[test]
    fn max_running_caps_batch_and_validate_rejects() {
        let (mut e, _) = engine(vec![1], vec![4]);
        assert!(e.submit(vec![], 1, true, None).is_err());
        assert!(e.submit(vec![1; 30], 3, true, None).is_err()); // 33 > 4*8
        e.submit(vec![1], 1, true, None).unwrap();
        e.submit(vec![2], 2, true, None).unwrap();
        e.run_until_idle(100).unwrap();
        let lens: Vec<usize> = e.completed.iter().map(|c| c.1.len()).collect();
        assert_eq!(lens, vec![1, 2]);
        let s = e.log.lock().unwrap().stats();
        assert_eq!(s["prefill"]["steps"], 2);
        assert_eq!(s["decode"]["steps"], 1);
    }

    #[test]
    fn eos_stops_when_not_ignored() {
        let log = Arc::new(StdMutex::new(Vec::new()));
        // prompt [5]: prefill emits (5*7+0+1)%97 = 36; set EOS to 36.
        let mut e = Engine::new(Box::new(Fake { log }), lay(), vec![1], vec![4], None, vec![36]);
        e.submit(vec![5], 10, false, None).unwrap();
        e.run_until_idle(100).unwrap();
        assert_eq!(e.completed[0].1, vec![36]);
    }
}
