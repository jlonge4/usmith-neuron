//! Host half of Qwen4 PLE (per-layer n-gram embedding): hash each token's n-grams to table rows and
//! gather those rows for a step.
//!
//! Same semantics as HF `transformers.models.qwen4_moe.modeling_qwen4_moe` (5.27.1):
//! `_splitmix64`, `_build_layer_multipliers`, `_find_nth_prime_after` and
//! `Qwen4MoeTextNGramEmbedding` (`_shift_right_ignore_eos`, `forward`). For a token at position `p`
//! of a sequence, the `s`-th previous token (`s = 1 .. ngram_size - 1`) is the token at `p - s`, or eos
//! when `p - s` is before the sequence start or any token in `p - s .. p - 1` is eos (an eos starts a
//! new segment). The n-gram of order `g` (2 ..= ngram_size) mixes the token and its `g - 1` previous
//! tokens as `xor_k (prev_k * multiplier_k)` (int64, wrapping) and takes it modulo each of its
//! `heads_per_ngram` primes (non-negative remainder), plus that head's row offset. The token's PLE
//! input is the `heads` table rows concatenated: `heads * head_dim` (= `ple_embed_dim`) bf16 values.
//!
//! The ids depend only on the token and its previous `ngram_size - 1` tokens, so the engine computes
//! them from a request's own tokens (prompt then output): prefill, chunked prefill and decode give the
//! ids of one forward over the whole sequence (HF with a cache does the same; the test vectors check
//! both). [`NgramHistory`] is the streaming form of the same rule.
//!
//! Memory: the real table is `[160_003_584, 128]` bf16 (41 GB), stored as `shard_{i}` tensors
//! concatenated along rows in shard order. The table is memory mapped read-only from the checkpoint's
//! safetensors files, not copied: the pages are the page cache's (no second 41 GB copy while loading,
//! a restarted server finds them warm), RSS grows only by the pages touched, and the kernel is told
//! to expect random access. [`PleTable::prefault`] reads one byte per page of every shard so serving
//! does not wait on the disk (startup; the device box has 124 GB of host RAM). The pages are clean, so
//! under host memory pressure the kernel may drop and reread some (a slower step, never a wrong one).

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use memmap2::Mmap;
use serde_json::Value;

/// The step program input holding each row's PLE embedding: `[rows, ple_embed_dim]` bf16.
pub const PLE_ROWS: &str = "ple_rows";

const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_M1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_M2: u64 = 0x94D0_49BB_1331_11EB;
const PRIME_1: u64 = 10007;

pub fn splitmix64(v: u64) -> u64 {
    let v = v.wrapping_add(SPLITMIX_GAMMA);
    let v = (v ^ (v >> 30)).wrapping_mul(SPLITMIX_M1);
    let v = (v ^ (v >> 27)).wrapping_mul(SPLITMIX_M2);
    v ^ (v >> 31)
}

/// HF `_build_layer_multipliers`: one odd multiplier per n-gram position.
pub fn layer_multipliers(vocab_size: u64, ngram_size: usize, ple_layer_index: usize, seed: i64) -> Vec<i64> {
    let multiplier_max = i64::MAX as u64 / vocab_size.max(1);
    let half_bound = (multiplier_max / 2).max(1);
    // Python ints masked to 64 bits: two's complement wrapping
    let base_seed = (seed as u64).wrapping_add(PRIME_1.wrapping_mul(ple_layer_index as u64));
    (0..ngram_size as u64)
        .map(|i| {
            let v = base_seed.wrapping_add(SPLITMIX_GAMMA.wrapping_mul(i + 1));
            (2 * (splitmix64(v) % half_bound) + 1) as i64
        })
        .collect()
}

fn is_prime(v: u64) -> bool {
    if v < 2 {
        return false;
    }
    if v.is_multiple_of(2) {
        return v == 2;
    }
    let mut d = 3;
    while d * d <= v {
        if v.is_multiple_of(d) {
            return false;
        }
        d += 2;
    }
    true
}

/// HF `_find_nth_prime_after(start, count)`: the `count`-th prime greater than `start`.
pub fn nth_prime_after(start: u64, count: usize) -> u64 {
    let mut p = start;
    for _ in 0..count {
        p += 1;
        while !is_prime(p) {
            p += 1;
        }
    }
    p
}

/// The PLE fields of a Qwen4 text config (HF `Qwen4MoeTextConfig` defaults where absent).
#[derive(Clone, Debug, PartialEq)]
pub struct PleConfig {
    pub vocab_size: u64,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub ngram_vocab_size_base: u64,
    pub make_ngram_vocab_size_divisible_by: u64,
    pub split_ngram_parts: usize,
    pub ple_embed_dim: usize,
    pub seed: i64,
    /// First eos id (HF uses `eos_token_id[0]` when it is a list).
    pub eos: i32,
    /// One-indexed decoder layers with PLE.
    pub ple_layer_ids: Vec<usize>,
}

fn int(v: &Value, key: &str) -> Result<Option<i64>> {
    match v.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(x) => {
            if let Some(i) = x.as_i64() {
                return Ok(Some(i));
            }
            // e.g. 1e7 written as a float
            match x.as_f64() {
                Some(f) if f.fract() == 0.0 && f.abs() < 9.0e15 => Ok(Some(f as i64)),
                _ => bail!("config {key}: expected an integer, got {x}"),
            }
        }
    }
}

impl PleConfig {
    /// From a `config.json` value: the `text_config` if there is one (keys missing there fall back to
    /// the top level, e.g. `eos_token_id`), else the top level.
    pub fn from_json(cfg: &Value) -> Result<Self> {
        let text = cfg.get("text_config").unwrap_or(cfg);
        let get = |k: &str| -> Result<Option<i64>> {
            match int(text, k)? {
                Some(v) => Ok(Some(v)),
                None => int(cfg, k),
            }
        };
        let or = |k: &str, d: i64| -> Result<i64> { Ok(get(k)?.unwrap_or(d)) };
        let pick = |k: &str| {
            text.get(k)
                .filter(|v| !v.is_null())
                .or(cfg.get(k).filter(|v| !v.is_null()))
        };
        let eos = match pick("eos_token_id") {
            Some(Value::Array(a)) => a.first().and_then(Value::as_i64),
            Some(v) => v.as_i64(),
            None => None,
        }
        .context("config has no eos_token_id (PLE needs it)")?;
        let ple_layer_ids = match pick("ple_layer_ids") {
            Some(Value::Array(a)) => a
                .iter()
                .map(|x| x.as_u64().map(|u| u as usize).context("ple_layer_ids: not an integer"))
                .collect::<Result<Vec<_>>>()?,
            _ => vec![],
        };
        let hidden = get("hidden_size")?;
        let c = PleConfig {
            vocab_size: get("vocab_size")?.context("config has no vocab_size")? as u64,
            ngram_size: or("ngram_size", 3)? as usize,
            heads_per_ngram: or("heads_per_ngram", 8)? as usize,
            ngram_vocab_size_base: or("ngram_vocab_size_base", 20_000_000)? as u64,
            make_ngram_vocab_size_divisible_by: or("make_ngram_vocab_size_divisible_by", 128)? as u64,
            split_ngram_parts: or("split_ngram_parts", 512)? as usize,
            ple_embed_dim: match get("ple_embed_dim")?.or(hidden) {
                Some(d) => d as usize,
                None => bail!("config has neither ple_embed_dim nor hidden_size"),
            },
            seed: or("seed", 1234)?,
            eos: eos as i32,
            ple_layer_ids,
        };
        if c.ngram_size < 2 || c.heads_per_ngram == 0 || !c.ple_embed_dim.is_multiple_of(c.heads()) {
            bail!(
                "PLE config: ngram_size {} heads_per_ngram {} ple_embed_dim {} (must split into {} heads)",
                c.ngram_size,
                c.heads_per_ngram,
                c.ple_embed_dim,
                c.heads()
            );
        }
        Ok(c)
    }

    pub fn from_file(path: &Path) -> Result<Self> {
        let s = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        Self::from_json(&serde_json::from_str(&s).with_context(|| format!("parsing {}", path.display()))?)
    }

    /// Hashed heads per token: `(ngram_size - 1) * heads_per_ngram`.
    pub fn heads(&self) -> usize {
        (self.ngram_size - 1) * self.heads_per_ngram
    }

    pub fn head_dim(&self) -> usize {
        self.ple_embed_dim / self.heads()
    }

    /// Zero-indexed decoder layer of PLE module `ple_layer_index`.
    pub fn layer_idx(&self, ple_layer_index: usize) -> Result<usize> {
        match self.ple_layer_ids.get(ple_layer_index) {
            Some(&l) if l >= 1 => Ok(l - 1),
            _ => bail!(
                "ple_layer_index {ple_layer_index}: config ple_layer_ids {:?}",
                self.ple_layer_ids
            ),
        }
    }
}

/// Multipliers, per-head primes and row offsets of one PLE module.
#[derive(Clone, Debug)]
pub struct PleHash {
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub eos: i32,
    pub multipliers: Vec<i64>,
    pub head_vocab_sizes: Vec<i64>,
    pub head_offsets: Vec<i64>,
    /// Table rows: the head sizes' sum rounded up to `make_ngram_vocab_size_divisible_by`.
    pub rows: u64,
}

impl PleHash {
    pub fn new(cfg: &PleConfig, ple_layer_index: usize) -> Self {
        let heads = cfg.heads();
        let first = ple_layer_index * heads;
        // global head g takes the (g + 1)-th prime >= base: walk the primes once
        let mut sizes = Vec::with_capacity(heads);
        let mut p = nth_prime_after(cfg.ngram_vocab_size_base - 1, first + 1);
        for _ in 0..heads {
            sizes.push(p as i64);
            p = nth_prime_after(p, 1);
        }
        let mut offsets = Vec::with_capacity(heads);
        let mut total = 0i64;
        for &s in &sizes {
            offsets.push(total);
            total += s;
        }
        let d = cfg.make_ngram_vocab_size_divisible_by.max(1);
        PleHash {
            ngram_size: cfg.ngram_size,
            heads_per_ngram: cfg.heads_per_ngram,
            eos: cfg.eos,
            multipliers: layer_multipliers(cfg.vocab_size, cfg.ngram_size, ple_layer_index, cfg.seed),
            head_vocab_sizes: sizes,
            head_offsets: offsets,
            rows: (total as u64).div_ceil(d) * d,
        }
    }

    pub fn heads(&self) -> usize {
        self.head_vocab_sizes.len()
    }

    /// Table row of every head for token `tok`; `prev(s)` is the token `s` positions back (`s >= 1`),
    /// None before the sequence start. Writes `heads()` ids to `out`.
    pub fn ids_with(&self, tok: i32, prev: impl Fn(usize) -> Option<i32>, out: &mut [i64]) {
        let n = self.ngram_size;
        let mut shifted = [0i64; 8];
        let mut shifted_vec;
        let sh: &mut [i64] = if n <= shifted.len() {
            &mut shifted[..n]
        } else {
            shifted_vec = vec![0i64; n];
            &mut shifted_vec
        };
        sh[0] = tok as i64;
        // an eos at or after p - s (before p) cuts the context: p - s is in an earlier segment
        let mut cut = false;
        for (s, v) in sh.iter_mut().enumerate().skip(1) {
            let t = if cut { None } else { prev(s) };
            *v = match t {
                Some(t) if t != self.eos => t as i64,
                _ => {
                    cut = true;
                    self.eos as i64
                }
            };
        }
        let h = self.heads_per_ngram;
        let mut mixed = sh[0].wrapping_mul(self.multipliers[0]);
        for g in 2..=n {
            mixed ^= sh[g - 1].wrapping_mul(self.multipliers[g - 1]);
            for k in (g - 2) * h..(g - 1) * h {
                out[k] = mixed.rem_euclid(self.head_vocab_sizes[k]) + self.head_offsets[k];
            }
        }
    }

    /// Ids of token `seq[pos]` in sequence `seq`.
    pub fn ids(&self, seq: &[i32], pos: usize, out: &mut [i64]) {
        self.ids_with(seq[pos], |s| pos.checked_sub(s).map(|i| seq[i]), out)
    }
}

/// Streaming n-gram context of one sequence: the previous `ngram_size - 1` tokens (eos before the
/// start, as HF's empty cache). Pushing a sequence's tokens one at a time gives the one-shot ids.
#[derive(Clone, Debug)]
pub struct NgramHistory {
    /// Oldest first.
    prev: Vec<i32>,
}

impl NgramHistory {
    pub fn new(h: &PleHash) -> Self {
        NgramHistory {
            prev: vec![h.eos; h.ngram_size - 1],
        }
    }

    /// Ids of the next token, then append it to the context.
    pub fn push(&mut self, h: &PleHash, tok: i32, out: &mut [i64]) {
        let n = self.prev.len();
        h.ids_with(tok, |s| Some(self.prev[n - s]), out);
        self.prev.rotate_left(1);
        self.prev[n - 1] = tok;
    }
}

/// A tensor header from a safetensors file.
#[derive(Clone, Debug)]
struct TensorRef {
    file: usize,
    dtype: String,
    shape: Vec<usize>,
    /// Absolute byte range in the file.
    start: usize,
    end: usize,
}

/// Read-only views of the safetensors files of a checkpoint directory.
struct Checkpoint {
    maps: Vec<Mmap>,
    tensors: HashMap<String, TensorRef>,
}

impl Checkpoint {
    /// Map the files that hold any tensor `want` accepts (all of `model.safetensors.index.json`'s
    /// files that do, else `model.safetensors`).
    fn open(dir: &Path, want: impl Fn(&str) -> bool) -> Result<Self> {
        let index = dir.join("model.safetensors.index.json");
        let files: Vec<PathBuf> = if index.exists() {
            let v: Value = serde_json::from_str(&std::fs::read_to_string(&index)?)
                .with_context(|| format!("parsing {}", index.display()))?;
            let map = v
                .get("weight_map")
                .and_then(Value::as_object)
                .context("index has no weight_map")?;
            let mut fs: Vec<&str> = map
                .iter()
                .filter(|(k, _)| want(k))
                .filter_map(|(_, f)| f.as_str())
                .collect();
            fs.sort_unstable();
            fs.dedup();
            fs.into_iter().map(|f| dir.join(f)).collect()
        } else {
            vec![dir.join("model.safetensors")]
        };
        let mut maps = Vec::with_capacity(files.len());
        let mut tensors = HashMap::new();
        for (i, path) in files.iter().enumerate() {
            let f = File::open(path).with_context(|| format!("opening {}", path.display()))?;
            // SAFETY: the checkpoint is read-only input; nothing in this process writes the file.
            let map = unsafe { Mmap::map(&f) }.with_context(|| format!("mapping {}", path.display()))?;
            let bad = || format!("{}: not a safetensors file", path.display());
            let n = u64::from_le_bytes(map.get(..8).with_context(bad)?.try_into().unwrap()) as usize;
            let header: Value = serde_json::from_slice(map.get(8..8 + n).with_context(bad)?).with_context(bad)?;
            let base = 8 + n;
            for (name, t) in header.as_object().with_context(bad)? {
                if name == "__metadata__" || !want(name) {
                    continue;
                }
                let off = t["data_offsets"].as_array().with_context(bad)?;
                let (s, e) = (
                    off[0].as_u64().with_context(bad)? as usize,
                    off[1].as_u64().with_context(bad)? as usize,
                );
                if base + e > map.len() || s > e {
                    bail!("{}: {name} [{s}, {e}) is outside the file", path.display());
                }
                tensors.insert(
                    name.clone(),
                    TensorRef {
                        file: i,
                        dtype: t["dtype"].as_str().unwrap_or("").to_string(),
                        shape: t["shape"]
                            .as_array()
                            .with_context(bad)?
                            .iter()
                            .map(|x| x.as_u64().unwrap_or(0) as usize)
                            .collect(),
                        start: base + s,
                        end: base + e,
                    },
                );
            }
            maps.push(map);
        }
        Ok(Checkpoint { maps, tensors })
    }

    fn bytes(&self, t: &TensorRef) -> &[u8] {
        &self.maps[t.file][t.start..t.end]
    }

    fn i64s(&self, name: &str) -> Result<Option<Vec<i64>>> {
        let Some(t) = self.tensors.get(name) else {
            return Ok(None);
        };
        if t.dtype != "I64" {
            bail!("{name}: dtype {}, expected I64", t.dtype);
        }
        Ok(Some(
            self.bytes(t)
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| i64::from_le_bytes(*c))
                .collect(),
        ))
    }
}

/// The n-gram table of one PLE module, mapped from the checkpoint's `shard_{i}` tensors.
pub struct PleTable {
    ck: Checkpoint,
    /// Shards in row order: (tensor, first row).
    shards: Vec<(TensorRef, u64)>,
    pub rows: u64,
    pub head_dim: usize,
}

impl PleTable {
    /// Map `<prefix>ngram_embedding.shard_{i}.weight` (or one `ngram_embedding.weight`) of decoder
    /// layer `layer_idx` (zero-indexed), and check it and the stored `ngram_heads_offsets`,
    /// `ngram_heads_vocab_sizes` and `layer_multipliers` buffers against `hash`.
    pub fn open(dir: &Path, layer_idx: usize, hash: &PleHash, head_dim: usize) -> Result<Self> {
        let module = format!("layers.{layer_idx}.ple.ple_embedding.");
        let in_module = |n: &str| {
            ["model.language_model.", "model.", ""]
                .iter()
                .any(|p| n.strip_prefix(p).is_some_and(|r| r.starts_with(&module)))
        };
        let ck = Checkpoint::open(dir, in_module)?;
        // shard number (None: the unsharded weight)
        let shard_of = |name: &str| -> Option<Option<u64>> {
            let rest = &name[name.find(&module)? + module.len()..];
            if rest == "ngram_embedding.weight" {
                return Some(None);
            }
            let num = rest.strip_prefix("ngram_embedding.shard_")?.strip_suffix(".weight")?;
            num.parse().ok().map(Some)
        };
        let mut by_num: BTreeMap<u64, TensorRef> = BTreeMap::new();
        let mut whole = None;
        let mut buffers: HashMap<&str, String> = HashMap::new();
        for (name, t) in &ck.tensors {
            match shard_of(name) {
                Some(Some(i)) => {
                    by_num.insert(i, t.clone());
                }
                Some(None) => whole = Some(t.clone()),
                None => {
                    for b in ["ngram_heads_offsets", "ngram_heads_vocab_sizes", "layer_multipliers"] {
                        if name.ends_with(&format!("{module}{b}")) {
                            buffers.insert(b, name.clone());
                        }
                    }
                }
            }
        }
        let parts: Vec<TensorRef> = match (whole, by_num.is_empty()) {
            (Some(w), true) => vec![w],
            (None, false) => {
                let n = by_num.len() as u64;
                if by_num.keys().copied().ne(0..n) {
                    bail!(
                        "{module}: shard numbers are not 0..{n}: {:?}",
                        by_num.keys().collect::<Vec<_>>()
                    );
                }
                by_num.into_values().collect()
            }
            (Some(_), false) => bail!("{module}: both ngram_embedding.weight and shard_* tensors"),
            (None, true) => bail!("{}: no {module}ngram_embedding tensors", dir.display()),
        };
        let mut shards = Vec::with_capacity(parts.len());
        let mut rows = 0u64;
        for (i, t) in parts.into_iter().enumerate() {
            if t.dtype != "BF16" || t.shape.len() != 2 || t.shape[1] != head_dim {
                bail!(
                    "{module} shard {i}: {} {:?}, expected BF16 [rows, {head_dim}]",
                    t.dtype,
                    t.shape
                );
            }
            if t.end - t.start != t.shape[0] * head_dim * 2 {
                bail!("{module} shard {i}: {} bytes for shape {:?}", t.end - t.start, t.shape);
            }
            let r = t.shape[0] as u64;
            shards.push((t, rows));
            rows += r;
        }
        if rows != hash.rows {
            bail!("{module}: table has {rows} rows, config gives {}", hash.rows);
        }
        for (b, want) in [
            ("ngram_heads_offsets", &hash.head_offsets),
            ("ngram_heads_vocab_sizes", &hash.head_vocab_sizes),
            ("layer_multipliers", &hash.multipliers),
        ] {
            if let Some(name) = buffers.get(b)
                && let Some(got) = ck.i64s(name)?
                && &got != want
            {
                bail!("{name}: checkpoint has {got:?}, computed {want:?}");
            }
        }
        let t = PleTable {
            ck,
            shards,
            rows,
            head_dim,
        };
        t.advise();
        Ok(t)
    }

    /// Shard tensors the table is mapped from.
    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    #[cfg(unix)]
    fn advise(&self) {
        for (t, _) in &self.shards {
            // random gathers: no readahead beyond the touched page
            let _ = self.ck.maps[t.file].advise_range(memmap2::Advice::Random, t.start, t.end - t.start);
        }
    }

    #[cfg(not(unix))]
    fn advise(&self) {}

    /// Touch every page of every shard (reads the table into the page cache). Returns bytes touched.
    pub fn prefault(&self) -> usize {
        let mut sum = 0u8;
        let mut n = 0;
        for (t, _) in &self.shards {
            let b = self.ck.bytes(t);
            for i in (0..b.len()).step_by(4096) {
                sum = sum.wrapping_add(b[i]);
            }
            n += b.len();
        }
        std::hint::black_box(sum);
        n
    }

    /// Row `id` as little-endian bf16 bytes (`head_dim * 2`).
    pub fn row_bytes(&self, id: u64) -> &[u8] {
        assert!(id < self.rows, "PLE row {id} out of {} rows", self.rows);
        let k = self.shards.partition_point(|(_, first)| *first <= id) - 1;
        let (t, first) = &self.shards[k];
        let w = self.head_dim * 2;
        let o = (id - first) as usize * w;
        &self.ck.bytes(t)[o..o + w]
    }
}

/// One PLE module: hash and table. [`Ple::row_into`] writes one token's `ple_embed_dim` bf16 values.
pub struct Ple {
    pub cfg: PleConfig,
    pub hash: PleHash,
    pub table: PleTable,
    pub layer_idx: usize,
}

impl Ple {
    /// Load PLE module `ple_layer_index` from an HF checkpoint dir (`config.json` + safetensors).
    pub fn load(model_dir: &Path, ple_layer_index: usize) -> Result<Self> {
        let cfg = PleConfig::from_file(&model_dir.join("config.json"))?;
        let layer_idx = cfg.layer_idx(ple_layer_index)?;
        let hash = PleHash::new(&cfg, ple_layer_index);
        let table = PleTable::open(model_dir, layer_idx, &hash, cfg.head_dim())?;
        Ok(Ple {
            cfg,
            hash,
            table,
            layer_idx,
        })
    }

    /// bf16 values per row (`ple_embed_dim`).
    pub fn dim(&self) -> usize {
        self.cfg.ple_embed_dim
    }

    /// Token `tok`'s embedding into `out` (`dim()` values); `prev(s)` as in [`PleHash::ids_with`].
    pub fn row_into(&self, out: &mut [u16], tok: i32, prev: impl Fn(usize) -> Option<i32>) {
        let mut ids = [0i64; 64];
        let heads = self.hash.heads();
        assert!(heads <= ids.len(), "{heads} PLE heads");
        self.hash.ids_with(tok, prev, &mut ids[..heads]);
        let d = self.table.head_dim;
        for (h, &id) in ids[..heads].iter().enumerate() {
            let src = self.table.row_bytes(id as u64);
            for (o, c) in out[h * d..(h + 1) * d].iter_mut().zip(src.as_chunks::<2>().0) {
                *o = u16::from_le_bytes(*c);
            }
        }
    }

    /// The step input for `rows`: each row is `Some((sequence, position))` (that token, with the
    /// sequence before it as context) or None (a padded row: zeros). `[rows, dim()]` bf16 bits.
    pub fn gather(&self, rows: &[Option<(&[i32], usize)>]) -> Vec<u16> {
        let d = self.dim();
        let mut out = vec![0u16; rows.len() * d];
        for (r, row) in rows.iter().enumerate() {
            if let Some((seq, pos)) = *row {
                self.row_into(&mut out[r * d..(r + 1) * d], seq[pos], |s| {
                    pos.checked_sub(s).map(|i| seq[i])
                });
            }
        }
        out
    }
}
