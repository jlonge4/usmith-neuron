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
//! * Per-sequence state (models with Gated DeltaNet layers, `ModelInfo::state_slots`): a request takes
//!   a state slot from a free list when its first prefill chunk is scheduled, the executor zeroes that
//!   slot's state (`Executor::reset_state`) before the chunk runs, and the slot is freed when the
//!   request finishes, fails or is aborted. Slot 0 is scratch for padded decode rows. Every step passes
//!   the slots of its sequences (`state_slots` for decode rows, `state_slot` for the chunk). Such models
//!   always back-pad prefill chunks: a front pad row would run through the recurrence before the prompt.
//!   No state is ever shared between requests (there is no cross-request prefix reuse in this engine;
//!   a recurrent state cannot be reused from another request's prefix). A request's later chunks attend
//!   to its own cached KV prefix and continue its own state slot.
//!
//! * PLE (Qwen4 per-layer n-gram embedding, [`Engine::with_ple`]): every step also carries
//!   `ple_rows`, each row's gathered n-gram table rows, hashed from the row's request tokens (its
//!   token and the tokens before it in prompt + output), zeros for padded rows.
//!
//! * Image prompts (models with `ModelInfo::mm`, [`Engine::with_mm`]): a request may carry an
//!   [`MmPrompt`] (its images and M-RoPE positions). Before its first prefill chunk runs, each image is
//!   looked up in the encoder cache by content hash ([`EncoderCache`], rows of the device tensor
//!   `enc_cache`); a miss runs the vision encoder (`Executor::encode`) into newly allocated rows (an
//!   `encode` step in `/stats`), evicting the least recently used unreferenced images when full. A request
//!   holds its images' rows until it leaves the engine. Every step of such a model carries `rope_pos`
//!   (M-RoPE positions of every row; text rows and decode rows: cache position + the request's delta on all
//!   three axes) and prefill and mixed steps carry `image_slots` (the cache row of each image position).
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

use crate::config::{Layout, MixedProgram, MmSpec};
use crate::executor::{Executor, Phase, StepInputs};
use crate::mm::MmPrompt;
use crate::ple::Ple;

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

/// Per-sequence state slots (`ModelInfo::state_slots`): slot 0 is scratch, slots 1.. are handed out
/// one per admitted request.
pub struct StateSlots {
    free: VecDeque<i32>,
}

impl StateSlots {
    pub fn new(num_slots: usize) -> Self {
        assert!(num_slots >= 2, "state_slots must be >= 2 (slot 0 is scratch)");
        StateSlots {
            free: (1..num_slots as i32).collect(),
        }
    }
    pub fn alloc(&mut self) -> Option<i32> {
        self.free.pop_front()
    }
    pub fn release(&mut self, slot: i32) {
        debug_assert!(
            slot > 0 && !self.free.contains(&slot),
            "double free of state slot {slot}"
        );
        self.free.push_back(slot);
    }
    pub fn free_count(&self) -> usize {
        self.free.len()
    }
}

/// Encoder-cache rows (`enc_cache` on device) keyed by image content hash. Entries stay after their last
/// request leaves, for reuse, and are evicted least recently used first when rows run out; entries still
/// referenced are never evicted.
pub struct EncoderCache {
    rows: usize,
    free: Vec<(usize, usize)>,
    entries: HashMap<u64, CacheEntry>,
    tick: u64,
    pub hits: u64,
    pub misses: u64,
}

struct CacheEntry {
    off: usize,
    len: usize,
    refs: usize,
    last: u64,
}

/// Where an image's rows are: already encoded, or allocated and still to be encoded.
#[derive(Debug, PartialEq, Eq)]
pub enum CacheSlot {
    Hit(usize),
    Miss(usize),
}

impl EncoderCache {
    pub fn new(rows: usize) -> Self {
        EncoderCache {
            rows,
            free: vec![(0, rows)],
            entries: HashMap::new(),
            tick: 0,
            hits: 0,
            misses: 0,
        }
    }

    /// Take a reference to image `hash` of `len` rows. None: no room even after evicting every unreferenced
    /// entry (the request waits).
    pub fn acquire(&mut self, hash: u64, len: usize) -> Option<CacheSlot> {
        self.tick += 1;
        if let Some(e) = self.entries.get_mut(&hash) {
            e.refs += 1;
            e.last = self.tick;
            self.hits += 1;
            return Some(CacheSlot::Hit(e.off));
        }
        loop {
            if let Some(i) = self.free.iter().position(|&(_, n)| n >= len) {
                let (off, n) = self.free[i];
                if n == len {
                    self.free.remove(i);
                } else {
                    self.free[i] = (off + len, n - len);
                }
                self.entries.insert(
                    hash,
                    CacheEntry {
                        off,
                        len,
                        refs: 1,
                        last: self.tick,
                    },
                );
                self.misses += 1;
                return Some(CacheSlot::Miss(off));
            }
            let victim = self
                .entries
                .iter()
                .filter(|(_, e)| e.refs == 0)
                .min_by_key(|(_, e)| e.last)
                .map(|(&h, _)| h)?;
            self.forget(victim);
        }
    }

    pub fn release(&mut self, hash: u64) {
        if let Some(e) = self.entries.get_mut(&hash) {
            e.refs = e.refs.saturating_sub(1);
        }
    }

    /// Drop an entry and free its rows (its encode failed, or eviction).
    pub fn forget(&mut self, hash: u64) {
        if let Some(e) = self.entries.remove(&hash) {
            self.free.push((e.off, e.len));
            self.free.sort_unstable();
            let mut merged: Vec<(usize, usize)> = Vec::with_capacity(self.free.len());
            for &(o, n) in &self.free {
                match merged.last_mut() {
                    Some(m) if m.0 + m.1 == o => m.1 += n,
                    _ => merged.push((o, n)),
                }
            }
            self.free = merged;
        }
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Images cached, and rows referenced by running or waiting requests.
    pub fn usage(&self) -> (usize, usize) {
        let held = self.entries.values().filter(|e| e.refs > 0).map(|e| e.len).sum();
        (self.entries.len(), held)
    }
}

pub struct Request {
    pub rid: u64,
    pub prompt: Vec<i32>,
    pub max_tokens: usize,
    pub ignore_eos: bool,
    pub sink: Option<Sink>,
    pages: Vec<i32>,
    /// Per-sequence state slot, held from the first prefill chunk until the request leaves the engine.
    state_slot: Option<i32>,
    prefilled: usize,
    pub output: Vec<i32>,
    /// Images and M-RoPE positions (image prompts).
    pub mm: Option<MmPrompt>,
    /// Encoder-cache row of every prompt position (`oob` where not an image token); set once the images
    /// are in the cache.
    img_slots: Option<Vec<i32>>,
    /// Encoder-cache entries this request references.
    img_held: Vec<u64>,
}

impl Request {
    /// M-RoPE position (T, H, W) of the token at `pos` of prompt + output.
    fn rope_at(&self, pos: usize) -> [i32; 3] {
        match &self.mm {
            Some(m) if pos < self.prompt.len() => {
                let n = self.prompt.len();
                [m.rope_pos[pos], m.rope_pos[n + pos], m.rope_pos[2 * n + pos]]
            }
            Some(m) => [pos as i32 + m.delta; 3],
            None => [pos as i32; 3],
        }
    }

    fn img_slot(&self, pos: usize, oob: i32) -> i32 {
        self.img_slots.as_ref().and_then(|s| s.get(pos).copied()).unwrap_or(oob)
    }

    /// The token at `pos` of prompt + output.
    fn token_at(&self, pos: usize) -> i32 {
        match pos.checked_sub(self.prompt.len()) {
            None => self.prompt[pos],
            Some(i) => self.output[i],
        }
    }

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
    /// Encoder-cache lookups (image prompts).
    pub enc_hits: u64,
    pub enc_misses: u64,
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
        if self.enc_hits + self.enc_misses > 0 {
            out.insert(
                "encoder_cache".into(),
                serde_json::json!({"hits": self.enc_hits, "misses": self.enc_misses}),
            );
        }
        for kind in ["prefill", "decode", "mixed", "encode"] {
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
        mm: Option<MmPrompt>,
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
    /// Mixed programs by decode rows (sorted by `b`; [`Engine::with_mixed_programs`]). Empty: the single
    /// program of `mixed_chunk` / `mixed_prior` at the largest decode bucket.
    mixed_programs: Vec<MixedProgram>,
    pages: PageAllocator,
    /// Per-sequence state slots, for models that declare per-sequence state.
    states: Option<StateSlots>,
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
    b_sslots: Vec<i32>,
    b_sslot: Vec<i32>,
    /// PLE table and hash (models with PLE), and the step's `ple_rows` buffer.
    ple: Option<Ple>,
    b_ple: Vec<u16>,
    /// Image prompts: the encoder cache and the model's image token.
    mm: Option<MmState>,
    b_rope: Vec<i32>,
    b_img: Vec<i32>,
}

struct MmState {
    cache: EncoderCache,
    image_token: i32,
    merge2: usize,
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
            states: None,
            lay,
            decode_buckets,
            prefill_buckets,
            max_running,
            eos_id,
            back_pad: false,
            mixed_chunk: None,
            prefill_prior: HashMap::new(),
            mixed_prior: None,
            mixed_programs: Vec::new(),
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
            b_sslots: Vec::new(),
            b_sslot: Vec::new(),
            ple: None,
            b_ple: Vec::new(),
            mm: None,
            b_rope: Vec::new(),
            b_img: Vec::new(),
        }
    }

    /// Image prompts (`ModelInfo::mm`): an encoder cache of `enc_cache_rows` rows; every step then carries
    /// `rope_pos`, and prefill and mixed steps `image_slots`.
    pub fn with_mm(mut self, spec: Option<&MmSpec>) -> Self {
        self.mm = spec.map(|s| MmState {
            cache: EncoderCache::new(s.enc_cache_rows),
            image_token: s.image_token_id,
            merge2: s.merge_size * s.merge_size,
        });
        self
    }

    pub fn encoder_cache(&self) -> Option<&EncoderCache> {
        self.mm.as_ref().map(|m| &m.cache)
    }

    /// PLE (`ModelInfo::ple`): every step carries `ple_rows` gathered from this table.
    pub fn with_ple(mut self, ple: Option<Ple>) -> Self {
        self.ple = ple;
        self
    }

    /// Per-sequence state with `n` state slots (`ModelInfo::state_slots`; None: no state). At most
    /// `n - 1` requests run at once (slot 0 is scratch), and prefill chunks are back-padded.
    pub fn with_state_slots(mut self, n: Option<usize>) -> Self {
        if let Some(n) = n {
            self.states = Some(StateSlots::new(n));
            self.max_running = self.max_running.min(n - 1);
            self.back_pad = true;
        }
        self
    }

    /// Back-pad prefill chunks (chunked prefill programs); see the `back_pad` field.
    pub fn with_back_pad(mut self, on: bool) -> Self {
        // state models always back-pad (see `with_state_slots`)
        self.back_pad = on || self.states.is_some();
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

    /// One mixed program per decode bucket that has one (`ModelInfo::mixed_programs`). A mixed step with
    /// `n` decode rows runs the smallest program with `b >= n` (rows padded to its `b`) whose prefix buffer
    /// holds the chunk start; with none, the step is a prefill step. Non-empty, this replaces the single
    /// program of [`Engine::with_mixed`] / [`Engine::with_mixed_prior`].
    pub fn with_mixed_programs(mut self, mut programs: Vec<MixedProgram>) -> Self {
        programs.sort_by_key(|p| p.b);
        if !programs.is_empty() {
            self.back_pad = true;
        }
        self.mixed_programs = programs;
        self
    }

    /// The mixed programs: per-b ones, else the single one at the largest decode bucket (if any).
    fn mixed(&self) -> Vec<MixedProgram> {
        if !self.mixed_programs.is_empty() {
            return self.mixed_programs.clone();
        }
        let b = *self.decode_buckets.last().unwrap();
        self.mixed_chunk
            .map(|chunk| MixedProgram {
                b,
                chunk,
                prior: self.mixed_prior,
            })
            .into_iter()
            .collect()
    }

    // ------------------------------------------------------------ API
    pub fn submit(&mut self, prompt: Vec<i32>, max_tokens: usize, ignore_eos: bool, sink: Option<Sink>) -> Result<u64> {
        self.submit_mm(prompt, None, max_tokens, ignore_eos, sink)
    }

    /// Submit a prompt with images (`mm`: its placeholder runs line up with `mm.images`).
    pub fn submit_mm(
        &mut self,
        prompt: Vec<i32>,
        mm: Option<MmPrompt>,
        max_tokens: usize,
        ignore_eos: bool,
        sink: Option<Sink>,
    ) -> Result<u64> {
        let check = validate(&self.lay, &prompt, max_tokens).and_then(|_| self.validate_mm(&prompt, mm.as_ref()));
        if let Err(e) = check {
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
            state_slot: None,
            prefilled: 0,
            output: Vec::new(),
            mm,
            img_slots: None,
            img_held: Vec::new(),
        });
        Ok(rid)
    }

    fn validate_mm(&self, prompt: &[i32], mm: Option<&MmPrompt>) -> Result<()> {
        let Some(m) = mm else { return Ok(()) };
        let Some(st) = &self.mm else {
            bail!("this model takes no images")
        };
        let runs = crate::mrope::image_runs(prompt, st.image_token);
        if runs.len() != m.images.len() || m.rope_pos.len() != 3 * prompt.len() {
            bail!(
                "{} image runs, {} images, {} rope positions for {} tokens",
                runs.len(),
                m.images.len(),
                m.rope_pos.len(),
                prompt.len()
            );
        }
        let mut need = 0;
        for (&(s, e), img) in runs.iter().zip(&m.images) {
            if e - s != img.tokens || img.enc.patches != img.tokens * st.merge2 {
                bail!(
                    "image at {s}: {} placeholder tokens for {} image tokens",
                    e - s,
                    img.tokens
                );
            }
            need += img.tokens;
        }
        if need > st.cache.rows() {
            bail!(
                "the prompt's images need {need} encoder-cache rows, the cache has {}",
                st.cache.rows()
            );
        }
        Ok(())
    }

    /// Put the front waiting request's images in the encoder cache (encoding the misses) and set its
    /// image slots. Ok(false): no room yet (the request waits), or an encode failed (the request is
    /// removed with an error on its stream).
    fn ensure_images(&mut self) -> Result<bool> {
        let r = self.waiting.front_mut().unwrap();
        if r.img_slots.is_some() || r.mm.is_none() {
            return Ok(true);
        }
        let st = self.mm.as_mut().expect("validated at submit");
        let images = r.mm.as_ref().unwrap().images.clone();
        let mut offs = Vec::with_capacity(images.len());
        for img in &images {
            match st.cache.acquire(img.hash, img.tokens) {
                None => {
                    for h in r.img_held.drain(..) {
                        st.cache.release(h);
                    }
                    return Ok(false);
                }
                Some(slot) => {
                    r.img_held.push(img.hash);
                    let off = match slot {
                        CacheSlot::Hit(o) => o,
                        CacheSlot::Miss(o) => {
                            let t0 = Instant::now();
                            if let Err(e) = self.ex.encode(&img.enc, o) {
                                // fail only this request; the others keep running
                                st.cache.forget(img.hash);
                                r.img_held.pop();
                                let mut r = self.waiting.pop_front().unwrap();
                                release(&mut self.pages, &mut self.states, &mut self.mm, &mut r);
                                eprintln!("usmith-serve: vision encoder failed for request {}: {e:#}", r.rid);
                                if let Some(s) = &r.sink {
                                    let _ = s.send(Event::Error(format!("vision encoder: {e:#}")));
                                }
                                return Ok(false);
                            }
                            let us = t0.elapsed().as_secs_f64() * 1e6;
                            self.log.lock().unwrap().records.push(StepRecord {
                                kind: "encode",
                                bucket: img.enc.patches,
                                real: img.enc.patches,
                                t_host_us: 0.0,
                                t_exec_us: us,
                            });
                            o
                        }
                    };
                    offs.push(off);
                }
            }
        }
        let oob = st.cache.rows() as i32;
        let mut slots = vec![oob; r.prompt.len()];
        for (&(s, e), off) in crate::mrope::image_runs(&r.prompt, st.image_token).iter().zip(offs) {
            for (k, sl) in slots[s..e].iter_mut().enumerate() {
                *sl = (off + k) as i32;
            }
        }
        r.img_slots = Some(slots);
        let mut log = self.log.lock().unwrap();
        log.enc_hits = st.cache.hits;
        log.enc_misses = st.cache.misses;
        Ok(true)
    }

    /// Image-capable models: set row `row` of the step's `rope_pos` (`rows` rows) and `image_slots`.
    fn mm_row(b_rope: &mut [i32], b_img: &mut [i32], rows: usize, row: usize, rope: [i32; 3], slot: i32) {
        for ax in 0..3 {
            b_rope[ax * rows + row] = rope[ax];
        }
        if !b_img.is_empty() {
            b_img[row] = slot;
        }
    }

    /// Reset the step's `rope_pos` (every row: its `positions` value on all axes) and, with `img`, its
    /// `image_slots` (all out of range).
    fn mm_clear(&mut self, img: bool) {
        let Some(st) = &self.mm else { return };
        let rows = self.b_tokens.len();
        self.b_rope.clear();
        for _ in 0..3 {
            self.b_rope.extend_from_slice(&self.b_positions[..rows]);
        }
        self.b_img.clear();
        if img {
            self.b_img.resize(rows, st.cache.rows() as i32);
        }
    }

    fn oob(&self) -> i32 {
        self.mm.as_ref().map_or(0, |m| m.cache.rows() as i32)
    }

    /// Remove a waiting or running request (client gone, or cancelled): its pages and state slot are
    /// freed and its stream gets an error. Returns false if no such request is in the engine.
    pub fn abort(&mut self, rid: u64) -> bool {
        let r = if let Some(i) = self.waiting.iter().position(|r| r.rid == rid) {
            self.waiting.remove(i)
        } else if let Some(i) = self.running.iter().position(|r| r.rid == rid) {
            Some(self.running.remove(i))
        } else {
            None
        };
        let Some(mut r) = r else { return false };
        release(&mut self.pages, &mut self.states, &mut self.mm, &mut r);
        if let Some(s) = &r.sink {
            let _ = s.send(Event::Error("aborted".into()));
        }
        true
    }

    /// Abort every request whose stream receiver is gone (the client disconnected).
    fn reap_closed(&mut self) {
        let gone: Vec<u64> = self
            .waiting
            .iter()
            .chain(self.running.iter())
            .filter(|r| r.sink.as_ref().is_some_and(|s| s.is_closed()))
            .map(|r| r.rid)
            .collect();
        for rid in gone {
            self.abort(rid);
        }
    }

    /// Free state slots (None: the model has no per-sequence state).
    pub fn free_state_slots(&self) -> Option<usize> {
        self.states.as_ref().map(StateSlots::free_count)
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
        release(&mut self.pages, &mut self.states, &mut self.mm, &mut r);
        finished_hold(&mut self.completed, r);
    }

    /// Give the front waiting request its state slot before its first chunk runs, zeroed on the
    /// device, so a new prompt never sees an earlier request's state. Returns the slot (0 for models
    /// without state), or None when no slot is free (the request waits).
    fn admit_state(&mut self) -> Result<Option<i32>> {
        let Some(states) = self.states.as_mut() else {
            return Ok(Some(0));
        };
        let r = self.waiting.front_mut().unwrap();
        if let Some(s) = r.state_slot {
            return Ok(Some(s));
        }
        if r.prefilled > 0 {
            bail!(
                "request {} has prefilled {} tokens but no state slot",
                r.rid,
                r.prefilled
            );
        }
        let Some(slot) = states.alloc() else { return Ok(None) };
        if let Err(e) = self.ex.reset_state(&[slot]) {
            states.release(slot);
            return Err(e);
        }
        r.state_slot = Some(slot);
        Ok(Some(slot))
    }

    // ------------------------------------------------------------ steps
    /// One scheduling step. `Ok(None)` means nothing could run.
    pub fn step(&mut self) -> Result<Option<StepRecord>> {
        self.reap_closed();
        let t0 = Instant::now();
        // Continuous batching: decodes and the next prefill chunk in one step, while a slot is free.
        if (self.mixed_chunk.is_some() || !self.mixed_programs.is_empty())
            && !self.waiting.is_empty()
            && !self.running.is_empty()
            && self.running.len() < self.max_running
            && let Some(rec) = self.mixed_step(t0)?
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
                    let mut r = self.waiting.pop_front().unwrap();
                    release(&mut self.pages, &mut self.states, &mut self.mm, &mut r);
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
        if !self.ensure_images()? {
            return Ok(None); // wait for encoder-cache rows
        }
        let Some(sslot) = self.admit_state()? else {
            return Ok(None);
        };
        let r = self.waiting.front_mut().unwrap();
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
        self.b_sslot.clear();
        self.b_sslot.push(sslot);
        if let Some(ple) = &self.ple {
            ple_clear(ple, &mut self.b_ple, bucket);
            for k in 0..n {
                ple_row(ple, &mut self.b_ple, pad + k, r, start + k);
            }
        }
        if self.mm.is_some() {
            self.mm_clear(true);
            let oob = self.oob();
            let r = self.waiting.front().unwrap();
            for k in 0..n {
                let p = start + k;
                Self::mm_row(
                    &mut self.b_rope,
                    &mut self.b_img,
                    bucket,
                    pad + k,
                    r.rope_at(p),
                    r.img_slot(p, oob),
                );
            }
        }
        let stateful = self.states.is_some();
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
                state_slots: None,
                state_slot: stateful.then_some(&self.b_sslot[..]),
                ple_rows: ple_rows(&self.ple, &self.b_ple),
                rope_pos: self.mm.is_some().then_some(&self.b_rope[..]),
                image_slots: self.mm.is_some().then_some(&self.b_img[..]),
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
        self.b_sslots.clear();
        self.b_sslots.resize(bucket, 0); // padded rows -> scratch state slot 0
        for (j, &idx) in batch.iter().enumerate() {
            let r = &self.running[idx];
            let p = r.kv_len();
            self.b_sslots[j] = r.state_slot.unwrap_or(0);
            self.b_tokens[j] = *r.output.last().unwrap();
            self.b_positions[j] = p as i32;
            self.b_slots[j] = Self::slot(ps, &r.pages, p);
            Self::write_block_table(&mut self.b_tables[j * mpp..(j + 1) * mpp], r);
            self.b_lens[j] = p as i32 + 1;
        }
        if let Some(ple) = &self.ple {
            ple_clear(ple, &mut self.b_ple, bucket);
            for (j, &idx) in batch.iter().enumerate() {
                let r = &self.running[idx];
                ple_row(ple, &mut self.b_ple, j, r, r.kv_len());
            }
        }
        if self.mm.is_some() {
            self.mm_clear(false);
            for (j, &idx) in batch.iter().enumerate() {
                let r = &self.running[idx];
                Self::mm_row(&mut self.b_rope, &mut self.b_img, bucket, j, r.rope_at(r.kv_len()), 0);
            }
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
                state_slots: self.states.is_some().then_some(&self.b_sslots[..]),
                state_slot: None,
                ple_rows: ple_rows(&self.ple, &self.b_ple),
                rope_pos: self.mm.is_some().then_some(&self.b_rope[..]),
                image_slots: None,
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
            release(&mut self.pages, &mut self.states, &mut self.mm, &mut self.running[idx]);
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

    /// One mixed step: every running request decodes one token (rows padded to the mixed program's `b`: the
    /// smallest `b` >= the running count) and the oldest waiting prompt runs its next chunk of up to that
    /// program's `chunk` tokens (back-padded). A prompt whose last chunk ran joins `running` after the step,
    /// so it decodes from the next step on.
    fn mixed_step(&mut self, t0: Instant) -> Result<Option<StepRecord>> {
        let ps = self.lay.page_size;
        let mpp = self.lay.max_pages_per_seq;
        let progs = self.mixed();
        let start = self.waiting.front().unwrap().prefilled;
        if !progs.iter().any(|p| p.admits(start)) {
            return Ok(None); // no mixed program can attend to this chunk's prefix: prefill_step takes it
        }
        let mut batch: Vec<usize> = Vec::with_capacity(self.running.len());
        for (idx, r) in self.running.iter_mut().enumerate() {
            let need = r.kv_len() + 1;
            if Self::ensure_pages(&mut self.pages, ps, r, need) {
                batch.push(idx);
            }
        }
        // the smallest program that holds every decode row and the chunk's prefix; none: prefill_step
        let Some(prog) = progs.iter().find(|p| p.b >= batch.len() && p.admits(start)) else {
            return Ok(None);
        };
        let (bmax, c) = (prog.b, prog.chunk);
        let r = self.waiting.front_mut().unwrap();
        let n = (r.prompt.len() - start).min(c);
        if batch.is_empty() || !Self::ensure_pages(&mut self.pages, ps, r, start + n + 1) {
            return Ok(None);
        }
        if !self.ensure_images()? {
            return Ok(None);
        }
        let Some(sslot) = self.admit_state()? else {
            return Ok(None);
        };
        let r = self.waiting.front().unwrap();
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
        self.b_sslot.clear();
        self.b_sslot.push(sslot);
        self.b_sslots.clear();
        self.b_sslots.resize(bmax, 0); // padded rows -> scratch state slot 0
        for (j, &idx) in batch.iter().enumerate() {
            let d = &self.running[idx];
            let p = d.kv_len();
            self.b_sslots[j] = d.state_slot.unwrap_or(0);
            self.b_tokens[c + j] = *d.output.last().unwrap();
            self.b_positions[c + j] = p as i32;
            self.b_slots[c + j] = Self::slot(ps, &d.pages, p);
            Self::write_block_table(&mut self.b_tables[j * mpp..(j + 1) * mpp], d);
        }
        if let Some(ple) = &self.ple {
            ple_clear(ple, &mut self.b_ple, rows);
            for k in 0..n {
                ple_row(ple, &mut self.b_ple, k, r, start + k);
            }
            for (j, &idx) in batch.iter().enumerate() {
                let d = &self.running[idx];
                ple_row(ple, &mut self.b_ple, c + j, d, d.kv_len());
            }
        }
        if self.mm.is_some() {
            self.mm_clear(true);
            let oob = self.oob();
            let r = self.waiting.front().unwrap();
            for k in 0..n {
                let p = start + k;
                Self::mm_row(
                    &mut self.b_rope,
                    &mut self.b_img,
                    rows,
                    k,
                    r.rope_at(p),
                    r.img_slot(p, oob),
                );
            }
            for (j, &idx) in batch.iter().enumerate() {
                let d = &self.running[idx];
                Self::mm_row(
                    &mut self.b_rope,
                    &mut self.b_img,
                    rows,
                    c + j,
                    d.rope_at(d.kv_len()),
                    oob,
                );
            }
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
                state_slots: self.states.is_some().then_some(&self.b_sslots[..]),
                state_slot: self.states.is_some().then_some(&self.b_sslot[..]),
                ple_rows: ple_rows(&self.ple, &self.b_ple),
                rope_pos: self.mm.is_some().then_some(&self.b_rope[..]),
                image_slots: self.mm.is_some().then_some(&self.b_img[..]),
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
            release(&mut self.pages, &mut self.states, &mut self.mm, &mut self.running[idx]);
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
        for mut r in all {
            release(&mut self.pages, &mut self.states, &mut self.mm, &mut r);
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
                        mm,
                    } => {
                        let _ = self.submit_mm(prompt, mm, max_tokens, ignore_eos, Some(sink));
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

/// Zero the step's `ple_rows` buffer for `rows` rows (padded rows stay zero).
fn ple_clear(ple: &Ple, buf: &mut Vec<u16>, rows: usize) {
    buf.clear();
    buf.resize(rows * ple.dim(), 0);
}

/// `ple_rows` row `row`: request `r`'s token at `pos`, hashed with the tokens before it.
fn ple_row(ple: &Ple, buf: &mut [u16], row: usize, r: &Request, pos: usize) {
    let d = ple.dim();
    ple.row_into(&mut buf[row * d..(row + 1) * d], r.token_at(pos), |s| {
        pos.checked_sub(s).map(|i| r.token_at(i))
    });
}

fn ple_rows<'a>(ple: &Option<Ple>, buf: &'a [u16]) -> Option<&'a [u16]> {
    ple.as_ref().map(|_| buf)
}

/// Return a request's KV pages and state slot to their free lists.
fn release(pages: &mut PageAllocator, states: &mut Option<StateSlots>, mm: &mut Option<MmState>, r: &mut Request) {
    pages.release(&std::mem::take(&mut r.pages));
    if let Some(st) = mm.as_mut() {
        for h in r.img_held.drain(..) {
            st.cache.release(h);
        }
    }
    if let (Some(st), Some(s)) = (states.as_mut(), r.state_slot.take()) {
        st.release(s);
    }
}

/// Finish a request removed from `running` (pages and state slot already released).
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
            let mut out: Vec<i32> = rows
                .iter()
                .map(|&k| (i.tokens[k] * 7 + i.positions[k] + 1) % 97)
                .collect();
            let n = crate::executor::staged::next_token_count(phase, bucket, out.len());
            out.truncate(n);
            Ok(out)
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

    /// Engine over `Fake` with 64 pages of 4 and the given mixed programs `(b, chunk)`.
    fn per_b_engine(decode: Vec<usize>, mixed: &[(usize, usize)]) -> (Engine, Calls) {
        let log = Arc::new(StdMutex::new(Vec::new()));
        let lay = Layout {
            page_size: 4,
            num_pages: 64,
            max_pages_per_seq: 8,
        };
        let progs = mixed
            .iter()
            .map(|&(b, chunk)| MixedProgram { b, chunk, prior: None })
            .collect();
        let e = Engine::new(Box::new(Fake { log: log.clone() }), lay, decode, vec![4], None, vec![])
            .with_mixed_programs(progs);
        (e, log)
    }

    /// Step until idle; (running count, mixed bucket) of every mixed step.
    fn mixed_steps(e: &mut Engine, log: &Calls) -> Vec<(usize, usize)> {
        let mut seen = Vec::new();
        for _ in 0..1000 {
            let n = e.running.len();
            if e.step().unwrap().is_none() {
                break;
            }
            let l = log.lock().unwrap();
            let last = l.last().unwrap();
            if last.0 == Phase::Mixed {
                seen.push((n, last.1));
            }
        }
        seen
    }

    /// Seven short prompts, submitted at once: each rides a mixed step next to the ones before it.
    fn seven() -> Vec<(Vec<i32>, usize)> {
        (0..7).map(|i| (vec![i + 1, i + 2], 9)).collect()
    }

    #[test]
    fn mixed_steps_use_the_smallest_mixed_program_that_holds_the_running_rows() {
        let (mut e, log) = per_b_engine(vec![1, 2, 4, 8], &[(4, 4), (8, 4)]);
        let reqs = seven();
        for (p, m) in &reqs {
            e.submit(p.clone(), *m, true, None).unwrap();
        }
        let seen = mixed_steps(&mut e, &log);
        assert_eq!(
            seen,
            (1..=6).map(|n| (n, if n <= 4 { 4 } else { 8 })).collect::<Vec<_>>()
        );
        assert!(seen.contains(&(3, 4)) && seen.contains(&(6, 8)));
        // decode rows padded to the program's b, not to the largest decode bucket
        for c in log.lock().unwrap().iter().filter(|c| c.0 == Phase::Mixed) {
            assert_eq!(c.2.len(), 4 + c.1);
        }
        // same tokens as each request alone
        let alone: Vec<Vec<i32>> = reqs
            .iter()
            .map(|(p, m)| {
                let (mut f, _) = per_b_engine(vec![1, 2, 4, 8], &[]);
                f.submit(p.clone(), *m, true, None).unwrap();
                f.run_until_idle(1000).unwrap();
                f.completed[0].1.clone()
            })
            .collect();
        let mut want = alone.clone();
        want.sort();
        assert_eq!(sorted_outputs(&e), want);
        assert_eq!(e.free_pages(), 63);
    }

    #[test]
    fn more_running_rows_than_any_mixed_program_runs_a_prefill_step() {
        let (mut e, log) = per_b_engine(vec![1, 2, 4, 8], &[(4, 4)]);
        for (p, m) in &seven() {
            e.submit(p.clone(), *m, true, None).unwrap();
        }
        let seen = mixed_steps(&mut e, &log);
        assert_eq!(seen, (1..=4).map(|n| (n, 4)).collect::<Vec<_>>());
        let l = log.lock().unwrap();
        // prompts 6 and 7 (5 and 6 running) prefill alone
        assert_eq!(l.iter().filter(|c| c.0 == Phase::Prefill).count(), 3);
        assert_eq!(e.completed.len(), 7);
    }

    #[test]
    fn one_per_b_program_at_the_largest_bucket_matches_the_single_mixed_program() {
        let run = |e: Engine, log: Calls| {
            let mut e = e;
            for (p, m) in &seven() {
                e.submit(p.clone(), *m, true, None).unwrap();
            }
            e.run_until_idle(1000).unwrap();
            (log.lock().unwrap().clone(), sorted_outputs(&e))
        };
        let (a, la) = per_b_engine(vec![1, 2, 4, 8], &[(8, 4)]);
        let (b, lb) = per_b_engine(vec![1, 2, 4, 8], &[]);
        assert_eq!(run(a, la), run(b.with_mixed(Some(4)), lb));
    }

    #[test]
    fn b16_per_b_mixed_runs_16_concurrent_requests_including_exact_bucket_fill() {
        // Reproduces T041 (issue #34): with max_running=16 and mixed:8 + mixed:16, the 9th prompt arrives
        // while 8 requests are running, so mixed:8 runs with batch.len()==8 and must read 9 next_tokens
        // (1 chunk + 8 decode rows). Previously NrtExecutor::run capped the read at `bucket` (8), panicking
        // at out[1 + 7] (index out of bounds: len 8, index 8).
        let log = Arc::new(StdMutex::new(Vec::new()));
        let lay = Layout {
            page_size: 4,
            num_pages: 256,
            max_pages_per_seq: 8,
        };
        let progs = vec![
            MixedProgram {
                b: 8,
                chunk: 4,
                prior: None,
            },
            MixedProgram {
                b: 16,
                chunk: 4,
                prior: None,
            },
        ];
        let mut e = Engine::new(
            Box::new(Fake { log: log.clone() }),
            lay,
            vec![1, 8, 16],
            vec![4],
            None,
            vec![],
        )
        .with_mixed_programs(progs);
        let reqs: Vec<(Vec<i32>, usize)> = (0..16).map(|i| (vec![i + 1, i + 2, i + 3], 20)).collect();
        for (p, m) in &reqs {
            e.submit(p.clone(), *m, true, None).unwrap();
        }
        let seen = mixed_steps(&mut e, &log);
        assert_eq!(
            seen,
            (1..=15).map(|n| (n, if n <= 8 { 8 } else { 16 })).collect::<Vec<_>>()
        );
        assert!(seen.contains(&(8, 8)) && seen.contains(&(9, 16)) && seen.contains(&(15, 16)));
        assert_eq!(e.completed.len(), 16);
        let alone: Vec<Vec<i32>> = reqs
            .iter()
            .map(|(p, m)| {
                let (mut f, _) = per_b_engine(vec![1, 8, 16], &[]);
                f.submit(p.clone(), *m, true, None).unwrap();
                f.run_until_idle(1000).unwrap();
                f.completed[0].1.clone()
            })
            .collect();
        assert_eq!(sorted_outputs(&e), alone);
        assert_eq!(e.free_pages(), 255);
    }

    #[test]
    fn max_running_16_matches_max_running_8_under_c8_concurrency() {
        // Under closed-loop c=8 (at most 8 requests in flight), running.len() <= 7 whenever waiting is
        // non-empty, so --max-running 8 and --max-running 16 must execute the exact same step sequence.
        let reqs: Vec<(Vec<i32>, usize)> = (0..24).map(|i| (vec![i + 1, i + 2, i + 3, i + 4, i + 5], 12)).collect();
        let run_c8 = |cap: usize| {
            let log = Arc::new(StdMutex::new(Vec::new()));
            let lay = Layout {
                page_size: 4,
                num_pages: 256,
                max_pages_per_seq: 8,
            };
            let progs = vec![
                MixedProgram {
                    b: 8,
                    chunk: 4,
                    prior: None,
                },
                MixedProgram {
                    b: 16,
                    chunk: 4,
                    prior: None,
                },
            ];
            let mut e = Engine::new(
                Box::new(Fake { log: log.clone() }),
                lay,
                vec![1, 8, 16],
                vec![4],
                Some(cap),
                vec![],
            )
            .with_mixed_programs(progs);
            let mut next = 0usize;
            for _ in 0..5000 {
                while next < reqs.len() && (e.running.len() + e.waiting.len()) < 8 {
                    let (p, m) = &reqs[next];
                    e.submit(p.clone(), *m, true, None).unwrap();
                    next += 1;
                }
                if e.step().unwrap().is_none() {
                    break;
                }
            }
            assert_eq!(e.completed.len(), reqs.len());
            (log.lock().unwrap().clone(), sorted_outputs(&e))
        };
        assert_eq!(run_c8(8), run_c8(16));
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

    // ------------------------------------------------------------ per-sequence state

    type Resets = Arc<StdMutex<Vec<i32>>>;
    /// (phase, state_slots, state_slot) of every step.
    type SlotCalls = Arc<StdMutex<Vec<(Phase, Vec<i32>, Vec<i32>)>>>;

    /// A recurrent model with a state oracle. Each state slot holds (tokens absorbed, running hash of
    /// them). A real row must run on a slot that holds exactly `position` tokens, so a slot that was
    /// not zeroed on admission, or a row given another request's slot, fails the step. Two real rows
    /// of one step on one slot fail too. The next token is the slot's hash after the row.
    struct StateFake {
        state: Vec<(i32, i64)>,
        resets: Resets,
        calls: SlotCalls,
        zero_on_reset: bool,
    }

    impl StateFake {
        fn absorb(&mut self, slot: i32, pos: i32, toks: &[i32]) -> Result<i32> {
            let st = &mut self.state[slot as usize];
            if st.0 != pos {
                bail!("state slot {slot} holds {} tokens, row starts at position {pos}", st.0);
            }
            for &t in toks {
                st.1 = (st.1 * 31 + t as i64 + 1) % 1_000_003;
                st.0 += 1;
            }
            Ok((st.1 % 97) as i32)
        }
    }

    impl Executor for StateFake {
        fn reset_state(&mut self, slots: &[i32]) -> Result<()> {
            for &s in slots {
                assert!(s > 0, "the engine reset the scratch slot");
                if self.zero_on_reset {
                    self.state[s as usize] = (0, 0);
                }
                self.resets.lock().unwrap().push(s);
            }
            Ok(())
        }

        fn run(&mut self, phase: Phase, bucket: usize, i: &StepInputs) -> Result<Vec<i32>> {
            let ss = i.state_slots.map(<[i32]>::to_vec).unwrap_or_default();
            let s1 = i.state_slot.map(<[i32]>::to_vec).unwrap_or_default();
            self.calls.lock().unwrap().push((phase, ss.clone(), s1.clone()));
            let mut used: Vec<i32> = ss.iter().chain(&s1).copied().filter(|&s| s != 0).collect();
            used.sort_unstable();
            if used.windows(2).any(|w| w[0] == w[1]) {
                bail!("two rows of one step on one state slot: {ss:?} {s1:?}");
            }
            let mut out = Vec::new();
            let c = match phase {
                Phase::Decode => 0,
                Phase::Prefill => bucket,
                Phase::Mixed => i.tokens.len() - bucket,
            };
            if phase != Phase::Decode {
                // back-padded chunk: rows [0, n) are real
                let (start, end) = (i.positions[0], i.seq_lens.expect("chunk without seq_lens")[0]);
                let n = (end - start) as usize;
                assert!(n >= 1 && n <= c, "chunk rows");
                assert_eq!(s1.len(), 1, "chunk without state_slot");
                assert_ne!(s1[0], 0, "chunk on the scratch slot");
                out.push(self.absorb(s1[0], start, &i.tokens[..n])?);
            }
            if phase != Phase::Prefill {
                assert_eq!(ss.len(), bucket, "one state slot per decode row");
                for j in 0..bucket {
                    out.push(if ss[j] == 0 {
                        0 // padded row
                    } else {
                        self.absorb(ss[j], i.positions[c + j], &i.tokens[c + j..c + j + 1])?
                    });
                }
            }
            Ok(out)
        }
    }

    fn state_engine(decode: Vec<usize>, prefill: Vec<usize>, slots: usize, zero: bool) -> (Engine, Resets, SlotCalls) {
        let (resets, calls) = (Arc::new(StdMutex::new(Vec::new())), Arc::new(StdMutex::new(Vec::new())));
        let ex = StateFake {
            state: vec![(0, 0); slots],
            resets: resets.clone(),
            calls: calls.clone(),
            zero_on_reset: zero,
        };
        let e = Engine::new(Box::new(ex), lay(), decode, prefill, None, vec![]).with_state_slots(Some(slots));
        (e, resets, calls)
    }

    /// Each request run alone on a fresh engine (the reference for batched runs).
    fn alone(reqs: &[(Vec<i32>, usize)], mixed: Option<usize>) -> Vec<Vec<i32>> {
        reqs.iter()
            .map(|(p, m)| {
                let (e, _, _) = state_engine(vec![1, 2, 4], vec![4, 8], 2, true);
                let mut e = e.with_mixed(mixed);
                e.submit(p.clone(), *m, true, None).unwrap();
                e.run_until_idle(1000).unwrap();
                e.completed[0].1.clone()
            })
            .collect()
    }

    fn sorted_outputs(e: &Engine) -> Vec<Vec<i32>> {
        let mut c = e.completed.clone();
        c.sort();
        c.into_iter().map(|x| x.1).collect()
    }

    #[test]
    fn state_slots_are_allocated_zeroed_on_admission_and_reused() {
        // 3 state slots = scratch + 2: at most 2 requests run at once although the decode bucket is 4
        let (mut e, resets, calls) = state_engine(vec![1, 2, 4], vec![4, 8], 3, true);
        let reqs: Vec<(Vec<i32>, usize)> = vec![
            ((1..=5).collect(), 4),
            (vec![7, 8], 6),
            ((3..=13).collect(), 2),
            (vec![9], 3),
        ];
        for (p, m) in &reqs {
            e.submit(p.clone(), *m, true, None).unwrap();
        }
        assert_eq!(e.free_state_slots(), Some(2));
        e.run_until_idle(1000).unwrap();
        assert_eq!(sorted_outputs(&e), alone(&reqs, None));
        let r = resets.lock().unwrap();
        assert_eq!(r.len(), 4); // one zeroing per admitted request
        assert!(r.iter().all(|&s| s == 1 || s == 2));
        let mut uniq = r.clone();
        uniq.sort_unstable();
        uniq.dedup();
        assert_eq!(uniq, vec![1, 2]); // the two slots are reused
        for (ph, ss, _) in calls.lock().unwrap().iter() {
            if *ph == Phase::Decode {
                assert!(ss.iter().filter(|&&s| s != 0).count() <= 2);
            }
        }
        assert_eq!(e.free_state_slots(), Some(2));
        assert_eq!(e.free_pages(), 15);
    }

    #[test]
    fn a_slot_that_is_not_zeroed_fails_the_oracle() {
        // control for the tests above: without zeroing, the second request inherits the first's state
        let (mut e, _, _) = state_engine(vec![1], vec![4], 2, false);
        e.submit(vec![1, 2, 3], 2, true, None).unwrap();
        e.submit(vec![4, 5], 2, true, None).unwrap();
        let err = e.run_until_idle(100).unwrap_err().to_string();
        assert!(err.contains("holds"), "{err}");
    }

    #[test]
    fn concurrent_requests_keep_separate_states_in_mixed_and_decode_steps() {
        let (e, _, calls) = state_engine(vec![1, 2, 4], vec![4, 8], 5, true);
        let mut e = e.with_mixed(Some(4));
        let reqs: Vec<(Vec<i32>, usize)> = vec![
            (vec![1, 2], 9),
            ((1..=10).collect(), 5),
            ((20..=26).collect(), 4),
            (vec![5, 6, 7], 3),
        ];
        for (p, m) in &reqs {
            e.submit(p.clone(), *m, true, None).unwrap();
        }
        e.run_until_idle(1000).unwrap();
        assert_eq!(sorted_outputs(&e), alone(&reqs, Some(4)));
        let c = calls.lock().unwrap();
        let mixed: Vec<_> = c.iter().filter(|x| x.0 == Phase::Mixed).collect();
        assert!(!mixed.is_empty());
        for (_, ss, s1) in mixed {
            assert_eq!(ss.len(), 4); // decode rows padded to the largest bucket, pads on slot 0
            assert!(!ss.contains(&s1[0]));
        }
        // padded decode rows ride on the scratch slot
        assert!(c.iter().any(|x| x.0 == Phase::Decode && x.1.contains(&0)));
        assert_eq!(e.free_state_slots(), Some(4));
    }

    #[test]
    fn abort_frees_the_slot_and_its_next_owner_starts_from_zero() {
        let (mut e, resets, _) = state_engine(vec![1, 2], vec![4], 3, true);
        let a = e.submit(vec![1, 2, 3], 25, true, None).unwrap();
        let b = e.submit(vec![4, 5], 6, true, None).unwrap();
        for _ in 0..4 {
            e.step().unwrap();
        }
        assert_eq!(e.free_state_slots(), Some(0));
        let pages = e.free_pages();
        assert!(e.abort(a));
        assert!(!e.abort(a));
        assert!(!e.abort(999));
        assert_eq!(e.free_state_slots(), Some(1));
        assert!(e.free_pages() > pages);
        let c = e.submit((10..=17).collect(), 3, true, None).unwrap();
        e.run_until_idle(1000).unwrap();
        let r = resets.lock().unwrap();
        assert_eq!(r[2], r[0]); // C took A's slot and it was zeroed again
        let out: HashMap<u64, Vec<i32>> = e.completed.iter().cloned().collect();
        assert!(!out.contains_key(&a));
        let want = alone(&[(vec![4, 5], 6), ((10..=17).collect(), 3)], None);
        assert_eq!((&out[&b], &out[&c]), (&want[0], &want[1]));
        assert_eq!(e.free_state_slots(), Some(2));
        assert_eq!(e.free_pages(), 15);
    }

    #[test]
    fn abort_during_chunked_prefill_and_closed_streams_free_slots() {
        let (mut e, _, _) = state_engine(vec![1], vec![4], 2, true);
        let a = e.submit((1..=12).collect(), 2, true, None).unwrap();
        e.step().unwrap(); // first of three chunks: A holds the only slot while still waiting
        assert_eq!(e.free_state_slots(), Some(0));
        assert!(e.abort(a));
        assert_eq!(e.free_state_slots(), Some(1));
        assert_eq!(e.free_pages(), 15);
        // a client that went away: the engine aborts its request at the next step
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        e.submit(vec![1, 2, 3], 20, true, Some(tx)).unwrap();
        e.step().unwrap();
        assert_eq!(e.free_state_slots(), Some(0));
        drop(rx);
        e.step().unwrap();
        assert!(e.idle());
        assert_eq!(e.free_state_slots(), Some(1));
        assert_eq!(e.free_pages(), 15);
    }

    #[test]
    fn state_models_back_pad_and_failures_free_slots() {
        let (e, _, calls) = state_engine(vec![1], vec![8], 2, true);
        let mut e = e.with_back_pad(false); // ignored: a front pad row would enter the recurrence
        e.submit(vec![1, 2, 3], 1, true, None).unwrap();
        e.run_until_idle(10).unwrap();
        assert_eq!(calls.lock().unwrap()[0].2, vec![1]);
        assert_eq!(e.completed.len(), 1);
        // a failing step fails every request in flight and frees its slot
        e.submit(vec![1; 3], 4, true, None).unwrap();
        e.step().unwrap();
        e.fail_all("boom");
        assert_eq!(e.free_state_slots(), Some(1));
        // models without state pass no state slots and never reset
        let (mut f, log) = engine(vec![1], vec![4]);
        assert_eq!(f.free_state_slots(), None);
        f.submit(vec![1, 2], 2, true, None).unwrap();
        f.run_until_idle(10).unwrap();
        assert_eq!(log.lock().unwrap().len(), 2);
    }
}
