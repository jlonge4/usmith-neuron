//! `nrt`: run one compiled step NEFF per bucket on NeuronCores through libnrt.
//!
//! FFI declarations follow `nrt/nrt.h` and `nrt/nrt_experimental.h` (Neuron
//! SDK 2.34, libnrt 2.36). Tensors bind to NEFF inputs/outputs by name.
//! NKI names fresh (non-aliased) outputs `output_<i>` by return position; the
//! manifest's `neff_name` maps each program output to that name.
//!
//! * Binding comes from the NEFF itself (`nrt_get_model_tensor_info`), not from
//!   the manifest: every NEFF tensor named like a resident tensor binds to it,
//!   every other one gets its own device buffer. A NEFF input that is neither a
//!   resident tensor nor a program input is a load error.
//! * In-place state (the KV cache): an NKI kernel that returns one of its
//!   arguments aliases it, and the NEFF then has an input
//!   `<name>.must_alias_input` and an output `<name>`. Both bind to the one
//!   resident tensor, so the step updates it on the device with no host copy.
//! * Weights and state are allocated once per rank and stay resident, shared by
//!   every bucket's NEFF.
//! * Per-sequence state (resident kind `seq_state`, e.g. Gated DeltaNet conv and
//!   recurrent state): `[state_slots, ...]` tensors, bound and updated in place like
//!   the KV cache. The step programs index them with the `state_slots` /
//!   `state_slot` inputs; [`Executor::reset_state`] zeroes one slot's row of every
//!   such tensor on every rank when the engine admits a request to it.
//! * PLE (manifest `ple`): a NEFF input named `ple_rows` gets the step's `StepInputs::ple_rows`
//!   (bf16 `[rows, ple_embed_dim]`, host-gathered n-gram table rows) every step, on every rank.
//!   A program that reads `ple_rows` with no manifest `ple` is a load error.
//! * State-slot programs (manifest `slot_rows`, DeepSeek-V4.1): the step inputs come from
//!   `super::slot_rows` (state slot per row, `nvalid`, engram n-gram ids, `_chunk` / `_dec` row sets of
//!   mixed steps) instead of the paged-KV view; a mixed program writes `next_tokens` (the chunk's token)
//!   and `next_tokens_dec`, returned as `[chunk, decode rows...]`.
//! * Images (manifest `mm`, Qwen4 with `vision=True` step programs): the host gathers the step's
//!   rotary rows (`rope_cos` / `rope_sin`, and the `_c` / `_d` halves of mixed steps) from rank 0's
//!   `cos_table` / `sin_table` files at `StepInputs::rope_pos`, and writes `image_slots`
//!   (`super::mm_io`). The resident `enc_cache` (kind `enc_cache`, zeroed at load) holds encoder rows.
//! * Vision encoder (manifest `vision`, `engines/qwen4_35b_a3b/vision_export.py`): one NEFF on every
//!   rank with its own resident weights (`rank{r}/vision/*.bin`). [`Executor::encode`] writes the
//!   image's inputs on every rank, runs it, reads rank 0's `image_embeds` (every rank holds the same
//!   rows) and writes them into every rank's `enc_cache` at the given row (a host bounce).
//! * TP: rank r runs on NeuronCore `start_core + r`, loaded with
//!   `nrt_load_collectives` (device id r of tp) when tp > 1. libnrt then needs
//!   `NEURON_RT_ROOT_COMM_ID` (single node: `127.0.0.1:62182`, loopback only). Every rank executes
//!   each step concurrently; rank 0's `next_tokens` is the result.
//! * Load: the resident tensors and each call's NEFF load on one scoped thread per rank (results kept in
//!   rank order; every rank finishes call c before any loads call c + 1). `nrt_load_collectives` does not
//!   wait for its peers: the rollout / timing tools load rank by rank on one thread. `USMITH_SERIAL_LOAD=1`
//!   restores that serial load. A progress line goes to stderr after the weights and after each program.
//!
//! v0 runtime choices that are optimization directions, not settled design:
//! persistent per-rank threads (`pool::RankPool`; `USMITH_NRTA=1` queues every rank with `nrta_execute_schedule`
//! from one thread instead; `USMITH_SCOPED_THREADS=1` restores a scoped thread per
//! rank per call),
//! synchronous `nrt_execute` (nrt_async.h next), and host-written inputs every
//! step (device-side token feedback next). Each rank writes its own step inputs, and zeroes its own
//! `seq_state` rows on admission, on its pool thread; an input whose bytes equal the program's last write
//! is skipped (`staged::InputCache`, `USMITH_INPUT_CACHE=0` writes all). `USMITH_STEP_TRACE=1` prints the
//! write / execute / read split of every step to stderr.

use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::path::Path;

use anyhow::{Context, Result, bail};
use serde::Deserialize;

use super::mm_io::{self, MM_INPUTS, RopeTables};
use super::pool::{Job, RankPool, each_rank, first_error};
use super::slot_rows::{NEXT_TOKENS_DEC, SLOT_ROW_INPUTS, SlotRows};
use super::staged::{self, InputCache, NEXT_TOKENS, Plan, ProgramSpec, Target};
use super::{Executor, Phase, StepInputs};
use crate::config::{Layout, MixedProgram, MmSpec, ModelInfo};
use crate::mm::EncoderInputs;
use crate::ple::PLE_ROWS;

/// NKI's suffix for the input half of an aliased (in-place) tensor.
pub const MUST_ALIAS_SUFFIX: &str = ".must_alias_input";

#[repr(C)]
pub struct NrtModel {
    _p: [u8; 0],
}
#[repr(C)]
pub struct NrtTensor {
    _p: [u8; 0],
}
type NrtTensorSet = c_void;
type NrtStatus = c_int;

const NRT_SUCCESS: NrtStatus = 0;
const NRT_FRAMEWORK_TYPE_NO_FW: c_int = 1;
const NRT_TENSOR_PLACEMENT_DEVICE: c_int = 0;
const NRT_TENSOR_USAGE_INPUT: c_int = 0;
const NRT_TENSOR_NAME_MAX: usize = 256;

#[repr(C)]
struct NrtTensorInfo {
    name: [c_char; NRT_TENSOR_NAME_MAX],
    usage: c_int,
    size: usize,
    dtype: c_int,
    shape: *mut u32,
    ndim: u32,
}

#[repr(C)]
struct NrtTensorInfoArray {
    tensor_count: u64,
    tensor_array: [NrtTensorInfo; 0],
}

unsafe extern "C" {
    fn nrt_init(framework: c_int, fw_version: *const c_char, fal_version: *const c_char) -> NrtStatus;
    fn nrt_close();
    fn nrt_load(neff: *const c_void, size: usize, vnc: i32, vnc_count: i32, model: *mut *mut NrtModel) -> NrtStatus;
    fn nrt_load_collectives(
        neff: *const c_void,
        size: usize,
        vnc: i32,
        vnc_count: i32,
        ctx_device_id: u32,
        ctx_device_count: u32,
        model: *mut *mut NrtModel,
    ) -> NrtStatus;
    fn nrt_unload(model: *mut NrtModel) -> NrtStatus;
    fn nrt_get_model_tensor_info(model: *mut NrtModel, info: *mut *mut NrtTensorInfoArray) -> NrtStatus;
    fn nrt_free_model_tensor_info(info: *mut NrtTensorInfoArray) -> NrtStatus;
    fn nrt_allocate_tensor_set(result: *mut *mut NrtTensorSet) -> NrtStatus;
    fn nrt_destroy_tensor_set(set: *mut *mut NrtTensorSet);
    fn nrt_add_tensor_to_tensor_set(set: *mut NrtTensorSet, name: *const c_char, tensor: *mut NrtTensor) -> NrtStatus;
    fn nrt_execute(model: *mut NrtModel, inputs: *const NrtTensorSet, outputs: *mut NrtTensorSet) -> NrtStatus;
    // nrt/nrt_async.h: queue an execution on the LNC's compute XU (queue 0); `ret` is written on completion
    fn nrta_execute_schedule(
        model: *mut NrtModel,
        inputs: *const NrtTensorSet,
        outputs: *mut NrtTensorSet,
        queue: c_int,
        ret: *mut NrtStatus,
        seq: *mut u64,
    ) -> NrtStatus;
    fn nrta_is_completed(seq: u64, done: *mut bool) -> NrtStatus;
    fn nrt_tensor_allocate(
        placement: c_int,
        vnc: c_int,
        size: usize,
        name: *const c_char,
        t: *mut *mut NrtTensor,
    ) -> NrtStatus;
    fn nrt_tensor_free(t: *mut *mut NrtTensor);
    fn nrt_tensor_read(t: *const NrtTensor, buf: *mut c_void, offset: usize, size: usize) -> NrtStatus;
    fn nrt_tensor_write(t: *mut NrtTensor, buf: *const c_void, offset: usize, size: usize) -> NrtStatus;
}

fn ck(st: NrtStatus, what: &str) -> Result<()> {
    if st != NRT_SUCCESS {
        bail!("{what} failed: NRT_STATUS {st}");
    }
    Ok(())
}

/// Initialize the runtime (once per process). Pair with [`close`].
pub fn init() -> Result<()> {
    let (fw, fal) = (CString::new("usmith")?, CString::new("")?);
    ck(
        unsafe { nrt_init(NRT_FRAMEWORK_TYPE_NO_FW, fw.as_ptr(), fal.as_ptr()) },
        "nrt_init",
    )
}

pub fn close() {
    unsafe { nrt_close() }
}

/// A device tensor owned by this process.
pub struct DevTensor {
    ptr: *mut NrtTensor,
    size: usize,
}

impl DevTensor {
    pub fn alloc(vnc: i32, size: usize, name: &str) -> Result<Self> {
        let c = CString::new(name)?;
        let mut t = std::ptr::null_mut();
        ck(
            unsafe { nrt_tensor_allocate(NRT_TENSOR_PLACEMENT_DEVICE, vnc, size, c.as_ptr(), &mut t) },
            &format!("nrt_tensor_allocate({name})"),
        )?;
        Ok(DevTensor { ptr: t, size })
    }
    pub fn size(&self) -> usize {
        self.size
    }
    pub fn write(&self, bytes: &[u8], offset: usize) -> Result<()> {
        ck(
            unsafe { nrt_tensor_write(self.ptr, bytes.as_ptr().cast(), offset, bytes.len()) },
            "nrt_tensor_write",
        )
    }
    pub fn read(&self, buf: &mut [u8], offset: usize) -> Result<()> {
        ck(
            unsafe { nrt_tensor_read(self.ptr, buf.as_mut_ptr().cast(), offset, buf.len()) },
            "nrt_tensor_read",
        )
    }
    /// Zero `size` bytes in chunks of at most 64 MiB.
    pub fn zero(&self, size: usize) -> Result<()> {
        let zeros = vec![0u8; size.min(64 << 20)];
        let mut off = 0;
        while off < size {
            let n = zeros.len().min(size - off);
            self.write(&zeros[..n], off)?;
            off += n;
        }
        Ok(())
    }
}

// SAFETY: a DevTensor is a libnrt tensor handle; libnrt's tensor API is thread safe, and the parallel
// loaders give each rank thread its own rank's tensors (shared resident maps are only read).
unsafe impl Send for DevTensor {}
unsafe impl Sync for DevTensor {}

impl Drop for DevTensor {
    fn drop(&mut self) {
        unsafe { nrt_tensor_free(&mut self.ptr) }
    }
}

struct TensorSet(*mut NrtTensorSet);

impl TensorSet {
    fn new() -> Result<Self> {
        let mut s = std::ptr::null_mut();
        ck(unsafe { nrt_allocate_tensor_set(&mut s) }, "nrt_allocate_tensor_set")?;
        Ok(TensorSet(s))
    }
    fn add(&self, name: &str, t: &DevTensor) -> Result<()> {
        let c = CString::new(name)?;
        ck(
            unsafe { nrt_add_tensor_to_tensor_set(self.0, c.as_ptr(), t.ptr) },
            &format!("add {name} to tensor set"),
        )
    }
}

// SAFETY: a tensor set handle is only used by the thread that owns its LoadedNeff at the time.
unsafe impl Send for TensorSet {}

impl Drop for TensorSet {
    fn drop(&mut self) {
        unsafe { nrt_destroy_tensor_set(&mut self.0) }
    }
}

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub name: String,
    pub is_input: bool,
    pub size: usize,
    pub shape: Vec<u32>,
}

/// One NEFF loaded on one NeuronCore, with every tensor bound.
pub struct LoadedNeff {
    model: *mut NrtModel,
    pub tensors: Vec<TensorInfo>,
    /// Device buffers this NEFF owns (inputs it is fed, outputs it writes),
    /// keyed by NEFF tensor name. Resident tensors are not in here.
    pub owned: HashMap<String, DevTensor>,
    in_set: TensorSet,
    out_set: TensorSet,
}

// SAFETY: a loaded model is moved from the rank thread that loaded it to the engine; it is executed
// from one thread at a time (pool / scoped rank threads, see `SendPtr`).
unsafe impl Send for LoadedNeff {}

/// Run `f(r, items[r])` for every rank, one scoped thread per rank (`USMITH_SERIAL_LOAD=1`: in order on
/// this thread), and return the results in rank order; the first rank's error wins.
fn per_rank<I: Send, T: Send>(items: Vec<I>, f: impl Fn(usize, I) -> Result<T> + Sync) -> Result<Vec<T>> {
    if std::env::var_os("USMITH_SERIAL_LOAD").is_some_and(|v| v == "1") {
        return items.into_iter().enumerate().map(|(r, it)| f(r, it)).collect();
    }
    let f = &f;
    std::thread::scope(|s| {
        let hs: Vec<_> = items
            .into_iter()
            .enumerate()
            .map(|(r, it)| s.spawn(move || f(r, it)))
            .collect();
        hs.into_iter()
            .enumerate()
            .map(|(r, h)| h.join().unwrap_or_else(|_| bail!("rank {r} load thread panicked")))
            .collect()
    })
}

impl LoadedNeff {
    /// Load `neff` on `vnc` (rank `rank` of `tp`) and bind its tensors: names that
    /// match a resident tensor (directly or as `<resident>.must_alias_input`)
    /// bind to it, everything else gets an owned device buffer.
    pub fn load(neff: &[u8], vnc: i32, rank: usize, tp: usize, resident: &HashMap<String, DevTensor>) -> Result<Self> {
        let mut ln = Self::open(neff, vnc, rank, tp)?;
        ln.bind(vnc, |_, base| resident.get(base))?;
        Ok(ln)
    }

    /// Load `neff` with nothing bound yet (`tensors` is filled in).
    pub fn open(neff: &[u8], vnc: i32, rank: usize, tp: usize) -> Result<Self> {
        let mut model = std::ptr::null_mut();
        if tp > 1 {
            ck(
                unsafe {
                    nrt_load_collectives(
                        neff.as_ptr().cast(),
                        neff.len(),
                        vnc,
                        1,
                        rank as u32,
                        tp as u32,
                        &mut model,
                    )
                },
                &format!("nrt_load_collectives(rank {rank} of {tp})"),
            )?;
        } else {
            ck(
                unsafe { nrt_load(neff.as_ptr().cast(), neff.len(), vnc, 1, &mut model) },
                "nrt_load",
            )?;
        }
        let mut ln = LoadedNeff {
            model,
            tensors: Vec::new(),
            owned: HashMap::new(),
            in_set: TensorSet::new()?,
            out_set: TensorSet::new()?,
        };
        ln.tensors = tensor_info(model)?;
        Ok(ln)
    }

    /// Bind every tensor: `lookup(info, base name)` gives the device tensor to use (`base` is the
    /// name without `.must_alias_input`); where it gives none, the NEFF gets an owned buffer.
    pub fn bind<'a>(&mut self, vnc: i32, lookup: impl Fn(&TensorInfo, &str) -> Option<&'a DevTensor>) -> Result<()> {
        for t in &self.tensors {
            let set = if t.is_input { &self.in_set } else { &self.out_set };
            let base = t.name.strip_suffix(MUST_ALIAS_SUFFIX).unwrap_or(&t.name);
            if let Some(d) = lookup(t, base) {
                if d.size() != t.size {
                    bail!(
                        "{}: bound tensor has {} bytes, NEFF expects {}",
                        t.name,
                        d.size(),
                        t.size
                    );
                }
                set.add(&t.name, d)?;
            } else {
                let d = DevTensor::alloc(vnc, t.size, &t.name)?;
                set.add(&t.name, &d)?;
                self.owned.insert(t.name.clone(), d);
            }
        }
        Ok(())
    }

    pub fn execute(&self) -> Result<()> {
        ck(
            unsafe { nrt_execute(self.model, self.in_set.0, self.out_set.0) },
            "nrt_execute",
        )
    }

    /// Queue this NEFF (nrt_async.h). The runtime writes the final status into `ret` when the returned
    /// sequence completes.
    ///
    /// # Safety
    /// `ret` must stay valid until the returned sequence completes.
    pub unsafe fn schedule(&self, ret: *mut NrtStatus) -> Result<u64> {
        let mut seq = 0u64;
        ck(
            unsafe { nrta_execute_schedule(self.model, self.in_set.0, self.out_set.0, 0, ret, &mut seq) },
            "nrta_execute_schedule",
        )?;
        Ok(seq)
    }

    pub fn info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }
}

impl Drop for LoadedNeff {
    fn drop(&mut self) {
        unsafe {
            nrt_unload(self.model);
        }
    }
}

fn tensor_info(model: *mut NrtModel) -> Result<Vec<TensorInfo>> {
    let mut arr = std::ptr::null_mut();
    ck(
        unsafe { nrt_get_model_tensor_info(model, &mut arr) },
        "nrt_get_model_tensor_info",
    )?;
    let mut out = Vec::new();
    unsafe {
        let n = (*arr).tensor_count as usize;
        let first = (*arr).tensor_array.as_ptr();
        for i in 0..n {
            let t = &*first.add(i);
            let shape = if t.shape.is_null() {
                vec![]
            } else {
                std::slice::from_raw_parts(t.shape, t.ndim as usize).to_vec()
            };
            out.push(TensorInfo {
                name: CStr::from_ptr(t.name.as_ptr()).to_string_lossy().into_owned(),
                is_input: t.usage == NRT_TENSOR_USAGE_INPUT,
                size: t.size,
                shape,
            });
        }
        nrt_free_model_tensor_info(arr);
    }
    Ok(out)
}

#[derive(Deserialize)]
struct ResidentSpec {
    name: String,
    /// `weight` (files per rank), `state` (zeroed at load) or `seq_state` (zeroed at load and per
    /// state slot on admission; leading axis = state slots).
    kind: String,
    #[serde(default)]
    shape: Vec<usize>,
    bytes: usize,
    files: Vec<String>,
}

#[derive(Deserialize)]
struct Manifest {
    #[serde(default)]
    model: Option<String>,
    tp: usize,
    layout: Layout,
    decode_buckets: Vec<usize>,
    prefill_buckets: Vec<usize>,
    vocab: Option<usize>,
    #[serde(default, deserialize_with = "crate::config::eos_ids")]
    eos_id: Vec<i32>,
    tokenizer: Option<String>,
    #[serde(default)]
    prefill_back_pad: bool,
    #[serde(default)]
    mixed_chunk: Option<usize>,
    #[serde(default)]
    neffs: HashMap<String, String>,
    #[serde(default)]
    ple: Option<crate::config::PleSpec>,
    #[serde(default)]
    mm: Option<MmSpec>,
    #[serde(default)]
    vision: Option<VisionSection>,
    #[serde(default)]
    slot_rows: Option<SlotRowsSection>,
    programs: HashMap<String, ProgramSpec>,
    resident: Vec<ResidentSpec>,
}

/// Manifest `slot_rows` (`engines/deepseek_v4_1_flash/serve_manifest.py`): the programs take state-slot
/// step inputs (`super::slot_rows`); `engram` is the n-gram hash tables file, relative to the manifest.
#[derive(Deserialize)]
struct SlotRowsSection {
    #[serde(default)]
    engram: Option<String>,
}

/// Manifest `vision` (`engines/qwen4_35b_a3b/vision_export.py`).
#[derive(Deserialize)]
struct VisionSection {
    patches: usize,
    image_tokens: usize,
    tp: usize,
    neff: String,
    inputs: Vec<IoSpec>,
    output: IoSpec,
    resident: Vec<ResidentSpec>,
}

#[derive(Deserialize)]
#[allow(dead_code)] // shape and dtype document the section; sizes come from the NEFF
struct IoSpec {
    name: String,
    shape: Vec<usize>,
    dtype: String,
}

/// The vision encoder loaded on every rank.
struct Vision {
    // field order = drop order: NEFFs before their resident weights
    ranks: Vec<LoadedNeff>,
    _resident: Vec<HashMap<String, DevTensor>>,
    inputs: Vec<String>,
    output: String,
    image_tokens: usize,
}

/// The resident encoder cache: name, bytes per row, rows.
struct EncCache {
    name: String,
    row_bytes: usize,
    rows: usize,
}

struct SendPtr(*const LoadedNeff);
unsafe impl Send for SendPtr {}

/// One step program loaded on every rank (see `staged`).
struct Program {
    // field order = drop order: NEFFs (and their tensor sets) before the buffers they bind
    /// `calls[c][r]`: call c on rank r.
    calls: Vec<Vec<LoadedNeff>>,
    /// Per rank: step inputs the host writes, and activations passed between calls.
    inputs: Vec<HashMap<String, DevTensor>>,
    acts: Vec<HashMap<String, DevTensor>>,
    paged_kv: Option<staged::PagedKv>,
    /// The last bytes written to each step input (the same on every rank); unchanged inputs are skipped.
    cache: InputCache,
}

pub struct NrtExecutor {
    // field order = drop order: programs before resident tensors
    programs: Vec<Program>,
    index: HashMap<(Phase, usize), Vec<usize>>,
    pool: Option<RankPool>,
    /// USMITH_NRTA=1: queue every rank with nrta_execute_schedule from this thread and poll for completion
    nrta: bool,
    /// `seq_state` tensors: (name, bytes per state slot), and the slot count.
    seq_state: Vec<(String, usize)>,
    state_slots: usize,
    /// Zeros for `reset_state` (the largest per-slot row).
    zeros: Vec<u8>,
    /// Images: the rotary tables the step's rotary rows are gathered from, the encoder cache, the encoder.
    rope: Option<RopeTables>,
    enc_cache: Option<EncCache>,
    vision: Option<Vision>,
    /// State-slot step inputs (manifest `slot_rows`).
    slot_rows: Option<SlotRows>,
    /// USMITH_STEP_TRACE=1: one stderr line per step with the input-write, execute and read times.
    trace: bool,
    _resident: Vec<HashMap<String, DevTensor>>,
}

// Raw libnrt handles are used from the engine thread and the scoped rank threads only.
unsafe impl Send for NrtExecutor {}

fn load_program(
    key: &str,
    plan: &Plan,
    neffs: &HashMap<String, Vec<u8>>,
    resident: &[HashMap<String, DevTensor>],
    start_core: i32,
) -> Result<Program> {
    let tp = resident.len();
    let paged = plan.paged_kv.is_some();
    let mut p = Program {
        calls: Vec::with_capacity(plan.calls.len()),
        inputs: (0..tp).map(|_| HashMap::new()).collect(),
        acts: (0..tp).map(|_| HashMap::new()).collect(),
        paged_kv: plan.paged_kv.clone(),
        cache: InputCache::new(),
    };
    for (ci, call) in plan.calls.iter().enumerate() {
        let what = || format!("{key} call {ci} ({})", call.neff);
        // Per-call TP: use call.ranks when set, else fall back to the global tp.
        let call_tp = if call.ranks > 0 { call.ranks } else { tp };
        if call_tp != tp {
            bail!(
                "{}: call {} ranks={} differs from manifest tp={}",
                key,
                call.neff,
                call_tp,
                tp
            );
        }
        let neff = &neffs[&call.neff];
        let items: Vec<_> = resident
            .iter()
            .zip(p.inputs.iter_mut())
            .zip(p.acts.iter_mut())
            .map(|((res, inp), act)| (res, inp, act))
            .collect();
        let ranks = per_rank(items, |r, (res, inputs, acts)| -> Result<LoadedNeff> {
            let vnc = start_core + r as i32;
            let mut ln = LoadedNeff::open(neff, vnc, r, call_tp).with_context(what)?;
            let target = |t: &TensorInfo| {
                let base = t.name.strip_suffix(MUST_ALIAS_SUFFIX).unwrap_or(&t.name);
                staged::resolve(call, base, |n| res.contains_key(n), paged)
            };
            let mut reads = Vec::new();
            for t in ln.tensors.iter().filter(|t| t.is_input) {
                match target(t) {
                    Target::Input(n) => {
                        if !inputs.contains_key(&n) {
                            inputs.insert(n.clone(), DevTensor::alloc(vnc, t.size, &n)?);
                        }
                    }
                    Target::Activation(n) => {
                        if !acts.contains_key(&n) {
                            bail!(
                                "{}: NEFF input {} reads {n}, which no earlier call writes",
                                what(),
                                t.name
                            );
                        }
                        reads.push(n);
                    }
                    Target::Resident(_) => {}
                }
            }
            for t in ln.tensors.iter().filter(|t| !t.is_input) {
                match target(t) {
                    Target::Input(n) => bail!("{}: NEFF output {} is bound to step input {n}", what(), t.name),
                    Target::Activation(n) => {
                        if reads.contains(&n) {
                            bail!("{}: {n} is both read and written by one call (not aliased)", what());
                        }
                        if !acts.contains_key(&n) {
                            acts.insert(n.clone(), DevTensor::alloc(vnc, t.size, &n)?);
                        }
                    }
                    Target::Resident(_) => {}
                }
            }
            let (inputs, acts) = (&*inputs, &*acts);
            ln.bind(vnc, |t, _| match target(t) {
                Target::Resident(n) => res.get(&n),
                Target::Input(n) => inputs.get(&n),
                Target::Activation(n) => acts.get(&n),
            })
            .with_context(what)?;
            Ok(ln)
        })?;
        p.calls.push(ranks);
    }
    let out = p.acts[0]
        .get(NEXT_TOKENS)
        .with_context(|| format!("{key}: no call writes {NEXT_TOKENS}"))?;
    if let Ok((phase, bucket)) = staged::parse_key(key) {
        let elems = out.size / 4;
        if let Some(dec) = p.acts[0].get(NEXT_TOKENS_DEC) {
            if phase == Phase::Mixed && (elems < 1 || dec.size / 4 < bucket) {
                bail!(
                    "{key}: {NEXT_TOKENS} has {elems} i32s and {NEXT_TOKENS_DEC} has {}, need >= 1 and {bucket}",
                    dec.size / 4
                );
            }
        } else {
            let need = match phase {
                Phase::Mixed => bucket + 1,
                Phase::Decode => bucket,
                Phase::Prefill => 1,
            };
            if elems < need {
                bail!("{key}: {NEXT_TOKENS} has {elems} i32s, need >= {need}");
            }
        }
    }
    Ok(p)
}

impl NrtExecutor {
    pub fn load(manifest_path: &Path, start_core: i32) -> Result<(Self, ModelInfo, Option<String>)> {
        let root = manifest_path.parent().unwrap_or(Path::new("."));
        let m: Manifest = serde_json::from_str(&std::fs::read_to_string(manifest_path)?).context("parsing manifest")?;
        if m.tp > 1 && std::env::var_os("NEURON_RT_ROOT_COMM_ID").is_none() {
            // libnrt refuses collective NEFFs without a bootstrap address; single node uses loopback.
            bail!(
                "tp={} needs NEURON_RT_ROOT_COMM_ID (single node: 127.0.0.1:62182)",
                m.tp
            );
        }
        let (plans, index, neff_paths) = staged::plans(&m.programs, &m.neffs)?;
        let seq_specs: Vec<&ResidentSpec> = m.resident.iter().filter(|s| s.kind == "seq_state").collect();
        let state_slots = staged::state_slot_count(seq_specs.iter().map(|s| (s.name.as_str(), &s.shape[..])))?;
        let mut seq_state = Vec::with_capacity(seq_specs.len());
        for s in &seq_specs {
            let n = state_slots.unwrap();
            if s.bytes % n != 0 {
                bail!("seq_state {}: {} bytes do not split into {n} slots", s.name, s.bytes);
            }
            seq_state.push((s.name.clone(), s.bytes / n));
        }
        let zeros = vec![0u8; seq_state.iter().map(|x| x.1).max().unwrap_or(0)];
        let mut neffs = HashMap::new();
        for (k, rel) in &neff_paths {
            let path = root.join(rel); // manifest paths are relative to the manifest
            neffs.insert(
                k.clone(),
                std::fs::read(&path).with_context(|| format!("reading NEFF {}", path.display()))?,
            );
        }
        init()?;

        let t0 = std::time::Instant::now();
        let resident = per_rank((0..m.tp).collect(), |r, _| -> Result<HashMap<String, DevTensor>> {
            let vnc = start_core + r as i32;
            let mut ts = HashMap::new();
            for spec in &m.resident {
                let t = DevTensor::alloc(vnc, spec.bytes, &spec.name)?;
                if spec.kind == "weight" {
                    let f = spec
                        .files
                        .get(r)
                        .with_context(|| format!("{}: no file for rank {r}", spec.name))?;
                    let bytes = std::fs::read(root.join(f)).with_context(|| format!("reading {f}"))?;
                    if bytes.len() != spec.bytes {
                        bail!("{f}: {} bytes, manifest says {}", bytes.len(), spec.bytes);
                    }
                    t.write(&bytes, 0)?;
                } else {
                    t.zero(spec.bytes)?;
                }
                ts.insert(spec.name.clone(), t);
            }
            Ok(ts)
        })?;
        let gb = m.resident.iter().map(|s| s.bytes).sum::<usize>() as f64 * m.tp as f64 / 1e9;
        eprintln!(
            "usmith-serve: resident tensors on {} ranks in {:.1}s ({gb:.1} GB)",
            m.tp,
            t0.elapsed().as_secs_f64()
        );

        let mut names: HashMap<usize, String> = HashMap::new();
        for (k, v) in &index {
            for i in v {
                names.entry(*i).or_insert_with(|| format!("{}:{}", k.0.as_str(), k.1));
            }
        }
        let mut programs = Vec::with_capacity(plans.len());
        for (i, plan) in plans.iter().enumerate() {
            let t0 = std::time::Instant::now();
            programs.push(load_program(&names[&i], plan, &neffs, &resident, start_core)?);
            eprintln!(
                "usmith-serve: loaded {} on {} ranks in {:.1}s",
                names[&i],
                m.tp,
                t0.elapsed().as_secs_f64()
            );
        }
        let reads_ple = programs.iter().any(|p| p.inputs[0].contains_key(PLE_ROWS));
        match (&m.ple, reads_ple) {
            (None, true) => bail!("a program reads {PLE_ROWS} but the manifest has no `ple`"),
            (Some(_), false) => eprintln!("usmith-serve: manifest has `ple` but no program reads {PLE_ROWS}"),
            _ => {}
        }
        let reads_slot_rows = programs
            .iter()
            .any(|p| SLOT_ROW_INPUTS.iter().any(|n| p.inputs[0].contains_key(*n)));
        let slot_rows = match &m.slot_rows {
            Some(sec) => {
                let engram = match &sec.engram {
                    Some(f) => Some(crate::engram::EngramHash::from_file(&root.join(f))?),
                    None => None,
                };
                let reads_engram = programs
                    .iter()
                    .any(|p| p.inputs[0].keys().any(|n| n.starts_with(crate::engram::ENGRAM_IDS)));
                if reads_engram != engram.is_some() {
                    bail!(
                        "slot_rows: programs read engram ids: {reads_engram}, manifest has engram tables: {}",
                        engram.is_some()
                    );
                }
                let n = state_slots.context("slot_rows programs need seq_state tensors (state slots)")?;
                Some(SlotRows::new(engram, n))
            }
            None if reads_slot_rows => {
                bail!("a program reads state-slot inputs ({SLOT_ROW_INPUTS:?}) but the manifest has no `slot_rows`")
            }
            None => None,
        };
        let reads_mm = programs
            .iter()
            .any(|p| MM_INPUTS.iter().any(|n| p.inputs[0].contains_key(*n)));
        let (rope, enc_cache) = match &m.mm {
            Some(mm) => {
                let (rope, ec) = load_mm(mm, &m.resident, root)?;
                (Some(rope), Some(ec))
            }
            None if reads_mm => bail!("a program reads the image inputs ({MM_INPUTS:?}) but the manifest has no `mm`"),
            None => (None, None),
        };
        let vision = match (&m.vision, &enc_cache) {
            (Some(sec), Some(ec)) => Some(load_vision(sec, root, m.tp, start_core, ec)?),
            (Some(_), None) => bail!("the manifest has a `vision` encoder but no `mm` section"),
            (None, Some(_)) => {
                eprintln!("usmith-serve: manifest has `mm` but no `vision` encoder: image requests are rejected");
                None
            }
            (None, None) => None,
        };
        let chat_format = crate::config::chat_format(m.model.as_deref(), m.mm.is_some());
        let mm = m.mm.map(|mut s| {
            s.encoder_patches = m.vision.as_ref().map(|v| vec![v.patches]).unwrap_or_default();
            s
        });
        let ple = m.ple.map(|mut s| {
            s.model_path = root.join(&s.model_path);
            s
        });
        let mut prefill_prior: HashMap<usize, usize> = HashMap::new();
        let mut mixed_prior: Option<usize> = None;
        for ((ph, b), v) in &index {
            for &i in v {
                let Some(kv) = plans[i].paged_kv.as_ref() else { continue };
                match ph {
                    // prefill:1 runs the decode NEFF, which attends through the block tables: any start fits
                    Phase::Prefill if *b == 1 => {
                        prefill_prior.insert(1, usize::MAX);
                    }
                    Phase::Prefill => {
                        let e = prefill_prior.entry(*b).or_insert(0);
                        *e = (*e).max(kv.prior);
                    }
                    Phase::Mixed => mixed_prior = Some(mixed_prior.unwrap_or(0).max(kv.prior)),
                    Phase::Decode => {}
                }
            }
        }
        // one mixed program per `mixed:<b>` key; its chunk rows from paged_kv.chunk (else the manifest's)
        let mut mixed_programs: Vec<MixedProgram> = Vec::new();
        if let Some(mc) = m.mixed_chunk {
            for ((ph, b), v) in &index {
                if *ph != Phase::Mixed {
                    continue;
                }
                let kvs: Vec<&staged::PagedKv> = v.iter().filter_map(|&i| plans[i].paged_kv.as_ref()).collect();
                let chunk = kvs.iter().map(|kv| kv.chunk).find(|&c| c > 0).unwrap_or(mc);
                let prior = kvs.iter().map(|kv| kv.prior).max();
                mixed_programs.push(MixedProgram { b: *b, chunk, prior });
            }
            mixed_programs.sort_by_key(|p| p.b);
        }
        let info = ModelInfo {
            layout: m.layout,
            decode_buckets: m.decode_buckets,
            prefill_buckets: m.prefill_buckets,
            vocab: m.vocab,
            eos_id: m.eos_id,
            prefill_back_pad: m.prefill_back_pad,
            mixed_chunk: m.mixed_chunk,
            prefill_prior,
            mixed_prior,
            mixed_programs,
            state_slots,
            ple,
            mm,
            chat_format,
        };
        Ok((
            NrtExecutor {
                programs,
                index,
                pool: (m.tp > 1 && std::env::var("USMITH_SCOPED_THREADS").as_deref() != Ok("1"))
                    .then(|| RankPool::new(m.tp)),
                nrta: std::env::var("USMITH_NRTA").as_deref() == Ok("1"),
                seq_state,
                state_slots: state_slots.unwrap_or(0),
                zeros,
                rope,
                enc_cache,
                vision,
                slot_rows,
                trace: std::env::var("USMITH_STEP_TRACE").as_deref() == Ok("1"),
                _resident: resident,
            },
            info,
            m.tokenizer,
        ))
    }
}

impl Executor for NrtExecutor {
    fn reset_state(&mut self, slots: &[i32]) -> Result<()> {
        if self.seq_state.is_empty() {
            bail!("manifest declares no seq_state tensors (asked to reset slots {slots:?})");
        }
        for &slot in slots {
            if slot < 0 || slot as usize >= self.state_slots {
                bail!("state slot {slot} out of range (manifest has {})", self.state_slots);
            }
        }
        // Every rank zeroes its own rows on its pool thread (DeepSeek-V4.1: 54 tensors, 31 MB per slot per
        // rank, 2 GB over 64 ranks; one thread wrote them all, one rank after another).
        let (res, seq, zeros) = (&self._resident, &self.seq_state, &self.zeros);
        let zero_rank = |r: usize| -> Result<()> {
            for &slot in slots {
                for (name, row) in seq {
                    res[r][name]
                        .write(&zeros[..*row], slot as usize * row)
                        .with_context(|| format!("zero {name} slot {slot}"))?;
                }
            }
            Ok(())
        };
        first_error(each_rank(self.pool.as_ref(), res.len(), &zero_rank))?;
        if let Some(sr) = &mut self.slot_rows {
            for &slot in slots {
                sr.reset(slot);
            }
        }
        Ok(())
    }

    fn encode(&mut self, image: &EncoderInputs, cache_row: usize) -> Result<()> {
        let v = self
            .vision
            .as_ref()
            .context("no vision encoder loaded (manifest `vision`)")?;
        let ec = self.enc_cache.as_ref().context("no encoder cache (manifest `mm`)")?;
        if cache_row + v.image_tokens > ec.rows {
            bail!(
                "encoder-cache rows {cache_row}..{} out of {}",
                cache_row + v.image_tokens,
                ec.rows
            );
        }
        for ln in &v.ranks {
            for name in &v.inputs {
                let t = &ln.owned[name];
                t.write(&mm_io::encoder_input(image, name, t.size())?, 0)?;
            }
        }
        self.exec_ranks(&v.ranks).context("vision encoder")?;
        let out = &v.ranks[0].owned[&v.output];
        let mut rows = vec![0u8; out.size()];
        out.read(&mut rows, 0)?;
        for res in &self._resident {
            res[&ec.name].write(&rows, cache_row * ec.row_bytes)?;
        }
        Ok(())
    }

    fn run(&mut self, phase: Phase, bucket: usize, inputs: &StepInputs) -> Result<Vec<i32>> {
        let variants = self
            .index
            .get(&(phase, bucket))
            .with_context(|| format!("no program {}:{bucket}", phase.as_str()))?;
        // variants: chunked programs by prefix buffer, decode programs by context; run the smallest that fits
        let i = if variants.len() == 1 {
            variants[0]
        } else {
            let fits = |i: usize| {
                self.programs[i].paged_kv.as_ref().is_none_or(|kv| {
                    let dec = &inputs.positions[kv.chunk.min(inputs.positions.len())..];
                    let start = if kv.chunk > 0 || phase == Phase::Prefill {
                        inputs.positions[0]
                    } else {
                        0
                    };
                    kv.fits(start, dec.iter().copied().max().unwrap_or(0))
                })
            };
            staged::pick(variants, fits)
        };
        let bytes: Vec<(String, Vec<u8>)> = match &mut self.slot_rows {
            Some(sr) => sr.step_bytes(phase, bucket, inputs)?,
            None => staged::step_input_bytes(&inputs.named(phase), bucket, self.programs[i].paged_kv.as_ref())?
                .into_iter()
                .map(|(n, b)| (n.to_string(), b))
                .collect(),
        };
        let t_w = std::time::Instant::now();
        let p = &mut self.programs[i];
        let mm_bytes = if MM_INPUTS.iter().any(|n| p.inputs[0].contains_key(*n)) {
            let what = || format!("{}:{bucket} reads the image inputs", phase.as_str());
            let rope_pos = inputs
                .rope_pos
                .with_context(|| format!("{}, the step has no rope_pos", what()))?;
            let t = self.rope.as_ref().with_context(what)?;
            mm_io::step_bytes(phase, bucket, rope_pos, inputs.image_slots, t).with_context(what)?
        } else {
            Vec::new()
        };
        // The writes of this step: (input name, bytes), the same on every rank (every rank's program has
        // the same inputs).
        let ins = &p.inputs[0];
        let mut writes: Vec<(String, &[u8])> = Vec::new();
        for (name, b) in &bytes {
            let key = staged::input_key(name, |n| ins.contains_key(n));
            if let Some(t) = ins.get(key) {
                if t.size() != b.len() {
                    bail!("step input {key}: {} bytes, NEFF expects {}", b.len(), t.size());
                }
                writes.push((key.to_string(), b));
            }
        }
        for (name, b) in &mm_bytes {
            if let Some(t) = ins.get(*name) {
                if t.size() != b.len() {
                    bail!("step input {name}: {} bytes, NEFF expects {}", b.len(), t.size());
                }
                writes.push((name.to_string(), b));
            }
        }
        for n in MM_INPUTS {
            if ins.contains_key(n) && !mm_bytes.iter().any(|(k, _)| *k == n) {
                bail!("{}:{bucket} reads {n}, the step has none", phase.as_str());
            }
        }
        if let Some(t) = ins.get(PLE_ROWS) {
            let rows = inputs
                .ple_rows
                .with_context(|| format!("{}:{bucket} reads {PLE_ROWS}, the step has none", phase.as_str()))?;
            // bf16 bits as little-endian bytes (the host is little-endian, as the i32 inputs)
            let b = unsafe { std::slice::from_raw_parts(rows.as_ptr().cast::<u8>(), rows.len() * 2) };
            if t.size() != b.len() {
                bail!("step input {PLE_ROWS}: {} bytes, NEFF expects {}", b.len(), t.size());
            }
            writes.push((PLE_ROWS.to_string(), b));
        }
        let n_all = writes.len();
        writes.retain(|(k, b)| p.cache.changed(k, b));
        // Each rank writes its own inputs on its pool thread (one thread wrote ranks x inputs in turn).
        let (per_rank_ins, w) = (&p.inputs, &writes);
        let write_rank = |r: usize| -> Result<()> {
            for (k, b) in w {
                per_rank_ins[r]
                    .get(k)
                    .with_context(|| format!("rank {r} has no step input {k}"))?
                    .write(b, 0)
                    .with_context(|| format!("step input {k}"))?;
            }
            Ok(())
        };
        if !writes.is_empty()
            && let Err(e) = first_error(each_rank(self.pool.as_ref(), per_rank_ins.len(), &write_rank))
        {
            p.cache.clear();
            return Err(e);
        }
        let n_written = writes.len();
        drop(writes);
        let p = &self.programs[i];
        let t_x = std::time::Instant::now();
        for (ci, ranks) in p.calls.iter().enumerate() {
            self.exec_ranks(ranks)
                .with_context(|| format!("{}:{bucket} call {ci}", phase.as_str()))?;
        }
        // Decode writes one token per row; prefill may write only the last row's token (the engine uses
        // out[0]); a single-output mixed NEFF writes the chunk's token followed by `bucket` decode rows.
        let read = |t: &DevTensor, n: usize| -> Result<Vec<i32>> {
            let mut v = vec![0i32; n];
            let buf = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast::<u8>(), n * 4) };
            t.read(buf, 0)?;
            Ok(v)
        };
        let t_r = std::time::Instant::now();
        let out = &p.acts[0][NEXT_TOKENS];
        let v = if let Some(dec) = p.acts[0].get(NEXT_TOKENS_DEC) {
            // state-slot mixed program: the chunk's token, then one per decode row
            let mut v = read(out, 1)?;
            v.extend(read(dec, (dec.size / 4).min(bucket))?);
            v
        } else {
            read(out, staged::next_token_count(phase, bucket, out.size / 4))?
        };
        if self.trace {
            let us = |a: std::time::Instant, b: std::time::Instant| (b - a).as_secs_f64() * 1e6;
            let end = std::time::Instant::now();
            eprintln!(
                "step {}:{bucket}: write {n_written}/{n_all} inputs x {} ranks {:.0} us, execute {} calls {:.0} us, \
                 read {:.0} us",
                phase.as_str(),
                p.inputs.len(),
                us(t_w, t_x),
                p.calls.len(),
                us(t_x, t_r),
                us(t_r, end)
            );
        }
        Ok(v)
    }
}

impl NrtExecutor {
    /// Run one NEFF on every rank (rank threads, nrta, or inline for one rank); errors carry the rank.
    fn exec_ranks(&self, ranks: &[LoadedNeff]) -> Result<()> {
        if self.nrta {
            return schedule_and_wait(ranks);
        }
        if ranks.len() == 1 {
            return ranks[0].execute();
        }
        let ptrs: Vec<SendPtr> = ranks.iter().map(|r| SendPtr(r as *const LoadedNeff)).collect();
        let results: Vec<Result<()>> = if let Some(pool) = &self.pool {
            // run() returns only after every job finished, so the pointers outlive their use
            let jobs: Vec<Job> = ptrs
                .into_iter()
                .map(|p| {
                    Box::new(move || {
                        let p = p;
                        unsafe { &*p.0 }.execute()
                    }) as Job
                })
                .collect();
            pool.run(jobs)
        } else {
            std::thread::scope(|s| {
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
            })
        };
        for (r, res) in results.into_iter().enumerate() {
            res.with_context(|| format!("rank {r}"))?;
        }
        Ok(())
    }
}

/// Rank 0's rotary tables (`mm.rope_tables`, fp32 `[max_pos, n_freq]` weights) and the encoder cache.
fn load_mm(mm: &MmSpec, resident: &[ResidentSpec], root: &Path) -> Result<(RopeTables, EncCache)> {
    let find = |n: &str| {
        resident
            .iter()
            .find(|s| s.name == n)
            .with_context(|| format!("manifest `mm` names resident {n:?}, which the manifest does not have"))
    };
    if mm.rope_tables.len() != 2 {
        bail!(
            "mm.rope_tables must name the cos and sin tables, got {:?}",
            mm.rope_tables
        );
    }
    let mut tabs = Vec::with_capacity(2);
    let mut n_freq = 0;
    for n in &mm.rope_tables {
        let spec = find(n)?;
        let f = spec.files.first().with_context(|| format!("{n}: no files"))?;
        let bytes = std::fs::read(root.join(f)).with_context(|| format!("reading {f}"))?;
        n_freq = match spec.shape[..] {
            [_, nf] => nf,
            _ => bail!("{n}: shape {:?}, expected [max_pos, n_freq]", spec.shape),
        };
        tabs.push(mm_io::f32_values(&bytes).with_context(|| f.to_string())?);
    }
    let sin = tabs.pop().unwrap();
    let cos = tabs.pop().unwrap();
    let rope = RopeTables::new(cos, sin, n_freq, &mm.mrope_section)?;
    let ec = find(&mm.enc_cache)?;
    let (rows, hidden) = match ec.shape[..] {
        [r, h] => (r, h),
        _ => bail!("{}: shape {:?}, expected [rows, hidden]", ec.name, ec.shape),
    };
    if rows != mm.enc_cache_rows || ec.bytes != rows * hidden * 2 {
        bail!(
            "{}: shape {:?} ({} bytes) does not match mm.enc_cache_rows {} of bf16 rows",
            ec.name,
            ec.shape,
            ec.bytes,
            mm.enc_cache_rows
        );
    }
    Ok((
        rope,
        EncCache {
            name: ec.name.clone(),
            row_bytes: hidden * 2,
            rows,
        },
    ))
}

/// The vision encoder NEFF on every rank, bound to its own weights; inputs and output get owned buffers.
fn load_vision(sec: &VisionSection, root: &Path, tp: usize, start_core: i32, ec: &EncCache) -> Result<Vision> {
    if sec.tp != tp {
        bail!("vision encoder tp {} differs from manifest tp {tp}", sec.tp);
    }
    let path = root.join(&sec.neff);
    let neff = std::fs::read(&path).with_context(|| format!("reading vision NEFF {}", path.display()))?;
    let inputs: Vec<String> = sec.inputs.iter().map(|i| i.name.clone()).collect();
    let mut residents = Vec::with_capacity(tp);
    let mut ranks = Vec::with_capacity(tp);
    let mut output = String::new();
    for r in 0..tp {
        let vnc = start_core + r as i32;
        let mut ts = HashMap::new();
        for spec in &sec.resident {
            if spec.kind != "weight" {
                bail!("vision resident {}: kind {:?}, expected weight", spec.name, spec.kind);
            }
            let f = spec
                .files
                .get(r)
                .with_context(|| format!("vision {}: no file for rank {r}", spec.name))?;
            let bytes = std::fs::read(root.join(f)).with_context(|| format!("reading {f}"))?;
            if bytes.len() != spec.bytes {
                bail!("{f}: {} bytes, manifest says {}", bytes.len(), spec.bytes);
            }
            let t = DevTensor::alloc(vnc, spec.bytes, &spec.name)?;
            t.write(&bytes, 0)?;
            ts.insert(spec.name.clone(), t);
        }
        let ln = LoadedNeff::load(&neff, vnc, r, tp, &ts).with_context(|| format!("vision NEFF, rank {r}"))?;
        for t in ln.tensors.iter().filter(|t| t.is_input && !ts.contains_key(&t.name)) {
            if !inputs.contains(&t.name) {
                bail!(
                    "vision NEFF input {} is neither a vision weight nor an encoder input {inputs:?}",
                    t.name
                );
            }
        }
        for n in &inputs {
            if !ln.owned.contains_key(n) {
                bail!("vision NEFF has no input {n}");
            }
        }
        // the output by its program name, else the NEFF's only output (NKI names it output_0)
        let outs: Vec<&TensorInfo> = ln.tensors.iter().filter(|t| !t.is_input).collect();
        let out = match outs.iter().find(|t| t.name == sec.output.name) {
            Some(t) => *t,
            None if outs.len() == 1 => outs[0],
            None => bail!(
                "vision NEFF: no output {} among {:?}",
                sec.output.name,
                outs.iter().map(|t| &t.name).collect::<Vec<_>>()
            ),
        };
        if out.size != sec.image_tokens * ec.row_bytes {
            bail!(
                "vision NEFF output {}: {} bytes, expected {} rows of {} bytes (enc_cache rows)",
                out.name,
                out.size,
                sec.image_tokens,
                ec.row_bytes
            );
        }
        output = out.name.clone();
        ranks.push(ln);
        residents.push(ts);
    }
    if sec.image_tokens > ec.rows {
        bail!("an image has {} rows, the encoder cache {}", sec.image_tokens, ec.rows);
    }
    Ok(Vision {
        ranks,
        _resident: residents,
        inputs,
        output,
        image_tokens: sec.image_tokens,
    })
}

/// Queue one call on every rank, then spin until all complete; each rank's completion status is checked.
/// Whether queued sequence `seq` (`LoadedNeff::schedule`) has completed.
pub fn is_completed(seq: u64) -> Result<bool> {
    let mut done = false;
    let st = unsafe { nrta_is_completed(seq, &mut done) };
    if !done && st == 2 {
        bail!("nrta_is_completed: sequence {seq} is not valid");
    }
    Ok(done)
}

/// Queue every rank with `nrta_execute_schedule` from this thread, then wait for all of them.
pub fn schedule_and_wait(ranks: &[LoadedNeff]) -> Result<()> {
    const PENDING: NrtStatus = -1;
    let mut rets = vec![PENDING; ranks.len()];
    let mut seqs = Vec::with_capacity(ranks.len());
    for (r, ln) in ranks.iter().enumerate() {
        // SAFETY: rets outlives wait_all below, which waits for every queued sequence
        match unsafe { ln.schedule(&mut rets[r]) } {
            Ok(s) => seqs.push(s),
            Err(e) => {
                let _ = wait_all(&seqs);
                return Err(e.context(format!("rank {r}")));
            }
        }
    }
    wait_all(&seqs)?;
    for (r, ret) in rets.iter().enumerate() {
        if *ret != NRT_SUCCESS {
            bail!("rank {r}: execution finished with NRT_STATUS {ret}");
        }
    }
    Ok(())
}

fn wait_all(seqs: &[u64]) -> Result<()> {
    const NRT_INVALID: NrtStatus = 2;
    let t0 = std::time::Instant::now();
    for &s in seqs {
        loop {
            let mut done = false;
            let st = unsafe { nrta_is_completed(s, &mut done) };
            if done {
                break;
            }
            if st == NRT_INVALID {
                bail!("nrta_is_completed: sequence {s} is not valid");
            }
            if t0.elapsed() > std::time::Duration::from_secs(60) {
                bail!("sequence {s} not complete after 60 s");
            }
            std::hint::spin_loop();
        }
    }
    Ok(())
}

impl Drop for NrtExecutor {
    fn drop(&mut self) {
        self.pool = None; // join the rank threads before unloading
        self.programs.clear();
        self.vision = None;
        self._resident.clear();
        close();
    }
}
