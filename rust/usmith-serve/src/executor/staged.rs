//! Manifest form of a step and the host-side logic of running it, independent of libnrt
//! (so it is tested on CPU). The `nrt` executor does the device work.
//!
//! A step program is an ordered list of calls. Each call runs one NEFF; its `bind` map renames
//! NEFF tensor names (for an aliased tensor, the name without `.must_alias_input`) to step
//! tensor names. Unbound names keep their own name. A step tensor name resolves, in order, to:
//!
//! 1. a resident tensor (weights, KV cache), shared by every program;
//! 2. a step input the executor writes each step ([`ENGINE_INPUTS`], the image inputs
//!    [`super::mm_io::MM_INPUTS`], plus [`DERIVED_INPUTS`] when the program declares `paged_kv`);
//! 3. an activation: a device buffer of this program, created by the first call that writes it
//!    and read by later calls. Reading one before any call writes it is a load error.
//!
//! The program's result is the activation `next_tokens` (one i32 per row).
//!
//! The single-NEFF form `{"neff", "outputs": [{name, neff_name}]}` is one call binding each
//! `neff_name` to its program name. `{"same_as": "decode:1"}` reuses another program.

use std::collections::HashMap;

use anyhow::{Context, Result, bail};
use serde::Deserialize;

use super::Phase;

/// Names the engine writes every step (`StepInputs::named`); prefill's `block_table` is
/// stored as `block_tables` when the program has no `block_table` tensor, and likewise its
/// `state_slot` as `state_slots` (prefill:1 runs the decode program). `state_slots` / `state_slot`
/// (int32 state slot per decode row / for the chunk) exist only for models with per-sequence state,
/// `ple_rows` (bf16 `[rows, ple_embed_dim]`, `StepInputs::ple_rows`) only for models with PLE.
pub const ENGINE_INPUTS: [&str; 9] = [
    "tokens",
    "positions",
    "slots",
    "block_tables",
    "block_table",
    "seq_lens",
    "state_slots",
    "state_slot",
    crate::ple::PLE_ROWS,
];

/// The step input a program reads for engine input `name`: a prefill step's `block_table` and
/// `state_slot` go to the decode program's `block_tables` / `state_slots` when the program has only
/// those (prefill:1 runs the decode NEFF).
/// The bytes last written to each step input of one program. Step inputs are written only by the host
/// (a NEFF output never binds to one), so an input whose new bytes equal the last write can be skipped.
/// `USMITH_INPUT_CACHE=0` writes every input every step.
#[derive(Default)]
pub struct InputCache {
    last: HashMap<String, Vec<u8>>,
    off: bool,
}

impl InputCache {
    pub fn new() -> Self {
        InputCache {
            last: HashMap::new(),
            off: std::env::var("USMITH_INPUT_CACHE").as_deref() == Ok("0"),
        }
    }

    /// True (and remembered) when `bytes` differ from the last write of `key`.
    pub fn changed(&mut self, key: &str, bytes: &[u8]) -> bool {
        if self.off {
            return true;
        }
        match self.last.get_mut(key) {
            Some(v) if v.as_slice() == bytes => false,
            Some(v) => {
                v.clear();
                v.extend_from_slice(bytes);
                true
            }
            None => {
                self.last.insert(key.to_string(), bytes.to_vec());
                true
            }
        }
    }

    /// Forget every write (after a failed write: the device may hold neither the old nor the new bytes).
    pub fn clear(&mut self) {
        self.last.clear();
    }
}

pub fn input_key(name: &str, has: impl Fn(&str) -> bool) -> &str {
    match name {
        "block_table" if !has("block_table") => "block_tables",
        "state_slot" if !has("state_slot") => "state_slots",
        n => n,
    }
}

/// Per-sequence state tensors (resident kind `seq_state`): `[state_slots, ...]`, one row per state
/// slot. Returns the common slot count, or an error if the leading axes disagree.
pub fn state_slot_count<'a>(shapes: impl IntoIterator<Item = (&'a str, &'a [usize])>) -> Result<Option<usize>> {
    let mut n: Option<(usize, &str)> = None;
    for (name, shape) in shapes {
        let lead = *shape
            .first()
            .with_context(|| format!("seq_state {name} has no slot axis"))?;
        match n {
            None => n = Some((lead, name)),
            Some((m, other)) if m != lead => {
                bail!("seq_state {name} has {lead} slots, {other} has {m}")
            }
            _ => {}
        }
    }
    if let Some((m, name)) = n
        && m < 2
    {
        bail!("seq_state {name}: {m} slots, need >= 2 (slot 0 is scratch)");
    }
    Ok(n.map(|(m, _)| m))
}

/// Inputs computed on the host from the engine inputs for a head-major paged KV cache
/// `[pages, heads, page_size, d]` (the layout nkilib's attention_block_tkg reads):
/// * `positions_f32`: positions as f32;
/// * `block_tables_hm` `[B, heads, pages_per_seq]` (decode) or `[1, heads, pages_per_seq]` (prefill:
///   one request per step): `page * heads + g` (per-head page index);
/// * `kv_rows` `[B * heads]`: row of the new token's slot for head g in the cache viewed as
///   `[pages * heads * page_size, d]`.
///
/// With `paged_kv.prior = P > 0` (chunked prefill: the chunk attends to the sequence's cached prefix; the
/// engine back-pads and passes `seq_lens = [start + real rows]`), also:
/// * `prior_rows` `[heads * P]` (head-major): cache row of every prior position `p < start` for head g, the
///   scratch page's row for `p >= start` (masked on device by `prior_len`);
/// * `prior_len` `[1]` f32: the chunk start (positions already in the cache);
/// * `last_row` `[1]`: index of the chunk's last real row (its logits give the next token);
/// * `prior_used` `[1]` int32: the chunk start (as `prior_len`, for kernels that take it as int32);
/// * `chunk_len` `[1]` int32: the chunk's real rows (`last_row + 1`);
/// * decode programs with `prior`: `prior_rows` `[B, heads * P]` (each row's own prefix) and
///   `prior_used` `[B]` (each row's position);
/// * mixed programs: `tokens_c` / `positions_c` / `slots_c` (the chunk rows), `tokens_d` /
///   `positions_d` / `slots_d` (the decode rows), `prior_rows_d` `[B, heads * P]`, `prior_used_d` `[B]`.
pub const DERIVED_INPUTS: [&str; 16] = [
    "positions_f32",
    "block_tables_hm",
    "kv_rows",
    "prior_rows",
    "prior_len",
    "last_row",
    "prior_used",
    "chunk_len",
    "tokens_c",
    "positions_c",
    "slots_c",
    "tokens_d",
    "positions_d",
    "slots_d",
    "prior_rows_d",
    "prior_used_d",
];

pub const NEXT_TOKENS: &str = "next_tokens";

/// How many i32 tokens to read from a single `next_tokens` output tensor of `tensor_elems`
/// elements. Decode writes one token per row (`bucket`); prefill may write only the last row's
/// token (`1`); mixed writes the chunk's token followed by `bucket` decode tokens (`bucket + 1`).
pub fn next_token_count(phase: Phase, bucket: usize, tensor_elems: usize) -> usize {
    let cap = match phase {
        Phase::Mixed => bucket + 1,
        Phase::Decode | Phase::Prefill => bucket,
    };
    tensor_elems.min(cap)
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct PagedKv {
    pub heads: usize,
    pub page_size: usize,
    /// Prior (cached-prefix) positions a chunked prefill program gathers; 0 = none.
    #[serde(default)]
    pub prior: usize,
    /// Mixed programs: rows of the prefill chunk (the step has chunk + bucket rows); 0 = not mixed.
    #[serde(default)]
    pub chunk: usize,
    /// Decode rows attend over `ctx / page_size` block-table pages (a shorter-context variant reads less
    /// KV per step); 0 = every page of the layout.
    #[serde(default)]
    pub ctx: usize,
}

impl PagedKv {
    /// Whether this program can run a step whose chunk starts at `start` (cached prefix) and whose
    /// decode rows sit at positions up to `max_decode_pos`.
    pub fn fits(&self, start: i32, max_decode_pos: i32) -> bool {
        // prior 0: no cached prefix, so only a chunk that starts at position 0 fits. A program with a prefix
        // buffer gathers every decode row's prefix into it too (`step_input_bytes`), so those must fit as well.
        let dec = max_decode_pos.max(0) as usize;
        self.prior >= start.max(0) as usize
            && (self.prior == 0 || self.prior >= dec)
            && (self.ctx == 0 || self.ctx > dec)
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct CallSpec {
    pub neff: String,
    #[serde(default)]
    pub bind: HashMap<String, String>,
    /// Number of TP ranks for this call (0 = use the manifest's top-level `tp`).
    /// Must equal the manifest `tp` when non-zero; mismatches are caught at export time.
    #[serde(default)]
    pub ranks: usize,
}

#[derive(Deserialize)]
pub struct OutputSpec {
    pub name: String,
    pub neff_name: String,
}

#[derive(Deserialize)]
pub struct ProgramSpec {
    neff: Option<String>,
    #[serde(default)]
    outputs: Vec<OutputSpec>,
    #[serde(default)]
    calls: Vec<CallSpec>,
    same_as: Option<String>,
    paged_kv: Option<PagedKv>,
}

/// One program after normalization: NEFF keys (into the manifest's `neffs`) and calls.
#[derive(Clone, Debug)]
pub struct Plan {
    pub calls: Vec<CallSpec>,
    pub paged_kv: Option<PagedKv>,
}

/// `phase:bucket`, optionally with a `@variant` suffix (e.g. `prefill:256@p1024`: same step, another
/// prefix-buffer size; see [`pick`]).
pub fn parse_key(k: &str) -> Result<(Phase, usize)> {
    let k = k.split('@').next().unwrap_or(k);
    let (p, b) = k.split_once(':').context("program key must be phase:bucket")?;
    let phase = match p {
        "decode" => Phase::Decode,
        "prefill" => Phase::Prefill,
        "mixed" => Phase::Mixed,
        _ => bail!("unknown phase {p}"),
    };
    Ok((phase, b.parse()?))
}

/// Normalize the manifest's programs. Returns the plans, which (phase, bucket) runs which
/// plan, and the full NEFF table (manifest `neffs` plus one entry per single-NEFF program).
#[allow(clippy::type_complexity)]
pub fn plans(
    programs: &HashMap<String, ProgramSpec>,
    neffs: &HashMap<String, String>,
) -> Result<(Vec<Plan>, HashMap<(Phase, usize), Vec<usize>>, HashMap<String, String>)> {
    let mut neffs = neffs.clone();
    let mut out = Vec::new();
    let mut by_name: HashMap<&str, usize> = HashMap::new();
    let mut keys: Vec<&String> = programs.keys().collect();
    keys.sort();
    for k in &keys {
        let spec = &programs[*k];
        if spec.same_as.is_some() {
            continue;
        }
        let calls = match (&spec.neff, spec.calls.is_empty()) {
            (Some(path), true) => {
                let nk = format!("program:{k}");
                neffs.insert(nk.clone(), path.clone());
                let bind = spec
                    .outputs
                    .iter()
                    .map(|o| (o.neff_name.clone(), o.name.clone()))
                    .collect();
                vec![CallSpec {
                    neff: nk,
                    bind,
                    ranks: 0,
                }]
            }
            (None, false) => spec.calls.clone(),
            _ => bail!("program {k}: give exactly one of `neff` or `calls`"),
        };
        for c in &calls {
            if !neffs.contains_key(&c.neff) {
                bail!("program {k}: call uses unknown NEFF {}", c.neff);
            }
        }
        by_name.insert(k.as_str(), out.len());
        out.push(Plan {
            calls,
            paged_kv: spec.paged_kv.clone(),
        });
    }
    let mut index: HashMap<(Phase, usize), Vec<usize>> = HashMap::new();
    for k in keys {
        let target = programs[k].same_as.as_deref().unwrap_or(k);
        let i = *by_name
            .get(target)
            .with_context(|| format!("program {k}: same_as {target} is not a program with calls"))?;
        index.entry(parse_key(k)?).or_default().push(i);
    }
    // variants of one step, smallest prefix buffer and decode context first (0 = full, so last)
    let full = |x: usize| if x == 0 { usize::MAX } else { x };
    let key = |i: &usize| {
        out[*i]
            .paged_kv
            .as_ref()
            .map_or((0, 0), |p| (full(p.prior), full(p.ctx)))
    };
    for v in index.values_mut() {
        v.sort_by_key(key);
        v.dedup();
    }
    Ok((out, index, neffs))
}

/// The program to run among a step's variants (sorted smallest first, see `plans`): the first that
/// `fits` the step, else the last (the full-size program).
pub fn pick(variants: &[usize], fits: impl Fn(usize) -> bool) -> usize {
    variants
        .iter()
        .copied()
        .find(|&i| fits(i))
        .unwrap_or(*variants.last().expect("no variants"))
}

/// What a NEFF tensor binds to.
#[derive(Debug, PartialEq, Eq)]
pub enum Target {
    Resident(String),
    Input(String),
    Activation(String),
}

/// Resolve NEFF tensor `neff_name` of `call` (suffix `.must_alias_input` stripped by the caller).
pub fn resolve(call: &CallSpec, base: &str, is_resident: impl Fn(&str) -> bool, paged: bool) -> Target {
    let name = call.bind.get(base).map(String::as_str).unwrap_or(base);
    if is_resident(name) {
        Target::Resident(name.to_string())
    } else if ENGINE_INPUTS.contains(&name)
        || super::mm_io::MM_INPUTS.contains(&name)
        || super::slot_rows::SLOT_ROW_INPUTS.contains(&name)
        || (paged && DERIVED_INPUTS.contains(&name))
    {
        Target::Input(name.to_string())
    } else {
        Target::Activation(name.to_string())
    }
}

fn i32_bytes(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Host bytes for every step input of a `bucket`-row step: the engine's inputs as given and,
/// with `paged`, the derived ones.
pub fn step_input_bytes(
    named: &[(&'static str, &[i32])],
    bucket: usize,
    paged: Option<&PagedKv>,
) -> Result<Vec<(&'static str, Vec<u8>)>> {
    let mut out: Vec<(&'static str, Vec<u8>)> = named.iter().map(|(n, d)| (*n, i32_bytes(d))).collect();
    let Some(kv) = paged else { return Ok(out) };
    let get = |n: &str| named.iter().find(|(k, _)| *k == n).map(|(_, d)| *d);
    let pos = get("positions").context("paged_kv needs positions")?;
    let slots = get("slots").context("paged_kv needs slots")?;
    // Decode: one block table per row (`block_tables`, bucket x pages_per_seq). Prefill: one
    // request per step, so one table (`block_table`) shared by every row of the chunk.
    let (table, seqs) = match get("block_tables") {
        Some(t) => (t, bucket),
        None => (get("block_table").context("paged_kv needs block tables")?, 1),
    };
    // Mixed: chunk rows then `bucket` decode rows; the chunk's own table is `block_table`.
    let rows = kv.chunk + bucket;
    if table.len() % seqs != 0 || slots.len() != rows || pos.len() != rows {
        bail!("paged_kv: inputs do not have {rows} rows");
    }
    let mpp = table.len() / seqs;
    let (h, ps) = (kv.heads as i32, kv.page_size as i32);
    // a shorter-context decode variant walks only the first ctx / page_size pages of each row's table
    let width = if kv.ctx > 0 && seqs == bucket {
        if kv.ctx % kv.page_size != 0 || kv.ctx / kv.page_size > mpp {
            bail!("paged_kv: ctx {} is not a page multiple within {mpp} pages", kv.ctx);
        }
        kv.ctx / kv.page_size
    } else {
        mpp
    };
    out.push((
        "positions_f32",
        pos.iter().flat_map(|&p| (p as f32).to_le_bytes()).collect(),
    ));
    let mut hm = Vec::with_capacity(seqs * kv.heads * width);
    for b in 0..seqs {
        for g in 0..h {
            hm.extend(table[b * mpp..b * mpp + width].iter().map(|&p| p * h + g));
        }
    }
    out.push(("block_tables_hm", i32_bytes(&hm)));
    let rows: Vec<i32> = slots
        .iter()
        .flat_map(|&s| (0..h).map(move |g| ((s / ps) * h + g) * ps + s % ps))
        .collect();
    out.push(("kv_rows", i32_bytes(&rows)));
    if kv.prior > 0 {
        // the prefix rows of one sequence: cache row of every position p < start for head g, else the
        // scratch page's row (masked on device by the prefix length)
        let prefix = |tbl: &[i32], start: i32, pr: &mut Vec<i32>| {
            for g in 0..h {
                for p in 0..kv.prior as i32 {
                    pr.push(if p < start {
                        let page = tbl[(p / ps) as usize];
                        (page * h + g) * ps + p % ps
                    } else {
                        g * ps // scratch page 0
                    });
                }
            }
        };
        if kv.chunk == 0 && seqs == bucket && get("block_table").is_none() {
            // decode: each row attends to its own prefix [0, position)
            let mut pr = Vec::with_capacity(bucket * kv.heads * kv.prior);
            for b in 0..bucket {
                if pos[b] as usize > kv.prior {
                    bail!(
                        "paged_kv.prior: decode row {b} at position {} past {} prior",
                        pos[b],
                        kv.prior
                    );
                }
                prefix(&table[b * mpp..(b + 1) * mpp], pos[b], &mut pr);
            }
            out.push(("prior_rows", i32_bytes(&pr)));
            out.push(("prior_used", i32_bytes(&pos[..bucket])));
            if bucket == 1 {
                out.push(("prior_len", (pos[0] as f32).to_le_bytes().to_vec()));
                out.push(("last_row", i32_bytes(&[0])));
                out.push(("chunk_len", i32_bytes(&[1])));
            }
            return Ok(out);
        }
        let (ctable, chunk_rows) = if kv.chunk > 0 {
            (
                get("block_table").context("mixed paged_kv needs the chunk's block_table")?,
                kv.chunk,
            )
        } else if seqs == 1 {
            (table, bucket)
        } else {
            bail!("paged_kv.prior is for decode, prefill or mixed programs");
        };
        let start = pos[0];
        let end = get("seq_lens")
            .and_then(|l| l.first().copied())
            .context("paged_kv.prior needs seq_lens")?;
        if end <= start || (end - start) as usize > chunk_rows || start as usize > kv.prior {
            bail!(
                "paged_kv.prior: chunk [{start}, {end}) does not fit {chunk_rows} rows after {} prior",
                kv.prior
            );
        }
        let mut pr = Vec::with_capacity(kv.heads * kv.prior);
        prefix(ctable, start, &mut pr);
        out.push(("prior_rows", i32_bytes(&pr)));
        out.push(("prior_len", (start as f32).to_le_bytes().to_vec()));
        out.push(("last_row", i32_bytes(&[end - start - 1])));
        out.push(("prior_used", i32_bytes(&[start])));
        out.push(("chunk_len", i32_bytes(&[end - start])));
        if kv.chunk > 0 {
            // mixed: the chunk rows and the decode rows as separate inputs, and each decode row's prefix
            let c = kv.chunk;
            let mut prd = Vec::with_capacity(bucket * kv.heads * kv.prior);
            for b in 0..bucket {
                let p = pos[c + b];
                if p as usize > kv.prior {
                    bail!("paged_kv.prior: decode row {b} at position {p} past {} prior", kv.prior);
                }
                prefix(&table[b * mpp..(b + 1) * mpp], p, &mut prd);
            }
            if let Some(t) = get("tokens") {
                out.push(("tokens_c", i32_bytes(&t[..c])));
                out.push(("tokens_d", i32_bytes(&t[c..])));
            }
            out.push(("positions_c", i32_bytes(&pos[..c])));
            out.push(("positions_d", i32_bytes(&pos[c..])));
            out.push(("slots_c", i32_bytes(&slots[..c])));
            out.push(("slots_d", i32_bytes(&slots[c..])));
            out.push(("prior_rows_d", i32_bytes(&prd)));
            out.push(("prior_used_d", i32_bytes(&pos[c..])));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn input_cache_skips_repeated_bytes_and_clears() {
        let mut c = InputCache::default();
        assert!(c.changed("slots", &[1, 0, 0, 0]));
        assert!(!c.changed("slots", &[1, 0, 0, 0]));
        assert!(c.changed("slots", &[2, 0, 0, 0]));
        assert!(!c.changed("slots", &[2, 0, 0, 0]));
        assert!(c.changed("nvalid", &[2, 0, 0, 0]));
        c.clear();
        assert!(c.changed("slots", &[2, 0, 0, 0]));
        let mut off = InputCache {
            off: true,
            ..Default::default()
        };
        assert!(off.changed("x", &[0]) && off.changed("x", &[0]));
    }

    #[test]
    fn state_slot_inputs_and_slot_count() {
        let has = |n: &str| n == "state_slots" || n == "block_tables";
        assert_eq!(input_key("state_slot", has), "state_slots");
        assert_eq!(input_key("block_table", has), "block_tables");
        assert_eq!(input_key("state_slot", |_| true), "state_slot");
        assert_eq!(input_key("tokens", has), "tokens");
        let c = CallSpec {
            neff: "x".into(),
            bind: HashMap::new(),
            ranks: 0,
        };
        assert_eq!(
            resolve(&c, "state_slots", |_| false, false),
            Target::Input("state_slots".into())
        );
        assert_eq!(
            resolve(&c, "state_slot", |_| false, true),
            Target::Input("state_slot".into())
        );
        let (a, b) = ([9usize, 1024, 3], [9usize, 4, 128, 128]);
        assert_eq!(state_slot_count([("c", &a[..]), ("r", &b[..])]).unwrap(), Some(9));
        assert_eq!(state_slot_count(std::iter::empty()).unwrap(), None);
        let bad = [8usize, 4, 128, 128];
        assert!(state_slot_count([("c", &a[..]), ("r", &bad[..])]).is_err());
        let one = [1usize, 3];
        assert!(state_slot_count([("c", &one[..])]).is_err());
    }

    #[test]
    fn qwen36_export_programs_parse() {
        // the form usmith/runtime/export_qwen36.py writes
        let p = progs(
            r#"{"decode:8": {"calls": [{"neff": "decode_8", "bind": {"output_0": "next_tokens"}}],
                              "paged_kv": {"heads": 1, "page_size": 32}},
                "mixed:8": {"calls": [{"neff": "mixed_8", "bind": {"output_0": "next_tokens"}}],
                             "paged_kv": {"heads": 1, "page_size": 32, "prior": 4096, "chunk": 1024}}}"#,
        );
        let neffs: HashMap<String, String> = [
            ("decode_8", "neff/step_decode_8.neff"),
            ("mixed_8", "neff/step_mixed_8.neff"),
        ]
        .iter()
        .map(|(a, b)| (a.to_string(), b.to_string()))
        .collect();
        let (plans, index, _) = plans(&p, &neffs).unwrap();
        let m = &plans[index[&(Phase::Mixed, 8)][0]];
        assert_eq!(m.paged_kv.as_ref().map(|k| (k.prior, k.chunk)), Some((4096, 1024)));
        assert_eq!(
            resolve(&m.calls[0], "output_0", |_| false, true),
            Target::Activation(NEXT_TOKENS.into())
        );
        assert_eq!(
            resolve(&m.calls[0], "l0_conv_state", |n| n == "l0_conv_state", true),
            Target::Resident("l0_conv_state".into())
        );
    }

    #[test]
    fn zero_prior_fits_only_a_chunk_at_position_zero() {
        let kv = PagedKv {
            heads: 1,
            page_size: 16,
            prior: 0,
            chunk: 0,
            ctx: 0,
        };
        assert!(kv.fits(0, 0));
        assert!(!kv.fits(1, 0));
    }

    fn progs(json: &str) -> HashMap<String, ProgramSpec> {
        serde_json::from_str(json).unwrap()
    }

    #[test]
    fn single_neff_program_is_one_call_binding_outputs() {
        let p = progs(
            r#"{"decode:1": {"neff": "a.neff", "inputs": [], "outputs": [{"name": "next_tokens", "neff_name": "output_0"}]}}"#,
        );
        let (plans, index, neffs) = plans(&p, &HashMap::new()).unwrap();
        assert_eq!(plans.len(), 1);
        assert_eq!(index[&(Phase::Decode, 1)], vec![0]);
        let c = &plans[0].calls[0];
        assert_eq!(neffs[&c.neff], "a.neff");
        assert_eq!(c.bind["output_0"], "next_tokens");
    }

    #[test]
    fn staged_program_and_same_as() {
        let p = progs(
            r#"{"decode:1": {"calls": [{"neff": "prep", "bind": {"output_0": "x0"}}, {"neff": "head"}],
                              "paged_kv": {"heads": 8, "page_size": 32}},
                "prefill:1": {"same_as": "decode:1"}}"#,
        );
        let neffs: HashMap<String, String> = [("prep", "p.neff"), ("head", "h.neff")]
            .iter()
            .map(|(a, b)| (a.to_string(), b.to_string()))
            .collect();
        let (plans, index, _) = plans(&p, &neffs).unwrap();
        assert_eq!(plans.len(), 1);
        assert_eq!(index[&(Phase::Prefill, 1)], index[&(Phase::Decode, 1)]);
        assert_eq!(
            plans[0].paged_kv,
            Some(PagedKv {
                heads: 8,
                page_size: 32,
                prior: 0,
                chunk: 0,
                ctx: 0,
            })
        );
        let bad = progs(r#"{"decode:1": {"calls": [{"neff": "nope"}]}}"#);
        assert!(super::plans(&bad, &neffs).is_err());
        let dangling = progs(r#"{"prefill:1": {"same_as": "decode:1"}}"#);
        assert!(super::plans(&dangling, &neffs).is_err());
    }

    #[test]
    fn resolve_order_resident_input_activation() {
        let c = CallSpec {
            neff: "attn".into(),
            ranks: 0,
            bind: [
                ("k_cache", "l3.k_cache"),
                ("pos_ids", "positions_f32"),
                ("output_0", "a"),
            ]
            .iter()
            .map(|(a, b)| (a.to_string(), b.to_string()))
            .collect(),
        };
        let res = |n: &str| n.starts_with("l3.") || n == "mask";
        assert_eq!(resolve(&c, "k_cache", res, true), Target::Resident("l3.k_cache".into()));
        assert_eq!(resolve(&c, "mask", res, true), Target::Resident("mask".into()));
        assert_eq!(resolve(&c, "pos_ids", res, true), Target::Input("positions_f32".into()));
        assert_eq!(
            resolve(&c, "pos_ids", res, false),
            Target::Activation("positions_f32".into())
        );
        assert_eq!(resolve(&c, "tokens", res, false), Target::Input("tokens".into()));
        assert_eq!(resolve(&c, "output_0", res, true), Target::Activation("a".into()));
    }

    #[test]
    fn derived_inputs_head_major() {
        let table = [3, 5, 0, 0];
        let named: Vec<(&'static str, &[i32])> = vec![
            ("tokens", &[7][..]),
            ("positions", &[33][..]),
            ("slots", &[5 * 32 + 1][..]),
            ("block_tables", &table[..]),
        ];
        let kv = PagedKv {
            heads: 2,
            page_size: 32,
            prior: 0,
            chunk: 0,
            ctx: 0,
        };
        let out = step_input_bytes(&named, 1, Some(&kv)).unwrap();
        let get = |n: &str| out.iter().find(|(k, _)| *k == n).unwrap().1.clone();
        let ints =
            |b: Vec<u8>| -> Vec<i32> { b.chunks(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect() };
        assert_eq!(f32::from_le_bytes(get("positions_f32")[..4].try_into().unwrap()), 33.0);
        assert_eq!(ints(get("block_tables_hm")), vec![6, 10, 0, 0, 7, 11, 1, 1]);
        // slot = page 5, offset 1 -> rows ((5*2+g)*32+1)
        assert_eq!(ints(get("kv_rows")), vec![321, 353]);
        assert_eq!(ints(get("tokens")), vec![7]);
        assert_eq!(step_input_bytes(&named, 1, None).unwrap().len(), 4);
    }

    #[test]
    fn prefill_chunk_shares_one_block_table() {
        let kv = PagedKv {
            heads: 2,
            page_size: 4,
            prior: 0,
            chunk: 0,
            ctx: 0,
        };
        let (pos, slots, table) = (vec![0, 1, 2, 3, 4, 5], vec![8, 9, 10, 11, 12, 13], vec![2, 3, 0]);
        let named: Vec<(&'static str, &[i32])> = vec![("positions", &pos), ("slots", &slots), ("block_table", &table)];
        let out = step_input_bytes(&named, 6, Some(&kv)).unwrap();
        let get = |n: &str| out.iter().find(|(k, _)| *k == n).unwrap().1.clone();
        let ints = |b: Vec<u8>| {
            b.chunks(4)
                .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        assert_eq!(ints(get("block_tables_hm")), vec![4, 6, 0, 5, 7, 1]);
        // slot 8 = page 2, offset 0 -> head 0 row (2*2+0)*4+0 = 16, head 1 row 20
        assert_eq!(ints(get("kv_rows"))[..4], [16, 20, 17, 21]);
        let decode: Vec<(&'static str, &[i32])> =
            vec![("positions", &pos), ("slots", &slots), ("block_tables", &table)];
        assert!(step_input_bytes(&decode, 6, Some(&kv)).is_err());
    }

    #[test]
    fn decode_and_mixed_rows_get_their_own_prefix() {
        let ints = |b: &Vec<u8>| {
            b.chunks(4)
                .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let kv = PagedKv {
            heads: 1,
            page_size: 4,
            prior: 6,
            chunk: 0,
            ctx: 0,
        };
        // two decode rows: row 0 at position 5 on pages [2, 3], row 1 at position 2 on pages [1, 0]
        let (pos, slots, table, lens) = (vec![5, 2], vec![13, 6], vec![2, 3, 1, 0], vec![6, 3]);
        let named: Vec<(&'static str, &[i32])> = vec![
            ("positions", &pos),
            ("slots", &slots),
            ("block_tables", &table),
            ("seq_lens", &lens),
        ];
        let out = step_input_bytes(&named, 2, Some(&kv)).unwrap();
        let get = |n: &str| out.iter().find(|(k, _)| *k == n).unwrap().1.clone();
        assert_eq!(ints(&get("prior_rows")), vec![8, 9, 10, 11, 12, 0, 4, 5, 0, 0, 0, 0]);
        assert_eq!(ints(&get("prior_used")), vec![5, 2]);
        // mixed: a 2-row chunk at [0, 2) on page [4], then the same two decode rows
        let kv = PagedKv { chunk: 2, ..kv };
        let (tok, pos, slots, ctab, lens) = (
            vec![7, 8, 1, 2],
            vec![0, 1, 5, 2],
            vec![16, 17, 13, 6],
            vec![4],
            vec![2],
        );
        let named: Vec<(&'static str, &[i32])> = vec![
            ("tokens", &tok),
            ("positions", &pos),
            ("slots", &slots),
            ("block_tables", &table),
            ("block_table", &ctab),
            ("seq_lens", &lens),
        ];
        let out = step_input_bytes(&named, 2, Some(&kv)).unwrap();
        let get = |n: &str| out.iter().find(|(k, _)| *k == n).unwrap().1.clone();
        assert_eq!(ints(&get("tokens_c")), vec![7, 8]);
        assert_eq!(ints(&get("tokens_d")), vec![1, 2]);
        assert_eq!(ints(&get("positions_d")), vec![5, 2]);
        assert_eq!(ints(&get("slots_c")), vec![16, 17]);
        assert_eq!(ints(&get("prior_used")), vec![0]);
        assert_eq!(ints(&get("chunk_len")), vec![2]);
        assert_eq!(ints(&get("prior_rows_d")), vec![8, 9, 10, 11, 12, 0, 4, 5, 0, 0, 0, 0]);
        assert_eq!(ints(&get("prior_used_d")), vec![5, 2]);
    }

    #[test]
    fn chunked_prefill_derives_prior_rows() {
        // second chunk of a sequence on pages [2, 3, 5]: start 5, 2 real rows of a 4-row bucket
        let kv = PagedKv {
            heads: 2,
            page_size: 4,
            prior: 8,
            chunk: 0,
            ctx: 0,
        };
        let (pos, slots, table, lens) = (vec![5, 6, 7, 7], vec![13, 14, 0, 0], vec![2, 3, 5], vec![7]);
        let named: Vec<(&'static str, &[i32])> = vec![
            ("positions", &pos),
            ("slots", &slots),
            ("block_table", &table),
            ("seq_lens", &lens),
        ];
        let out = step_input_bytes(&named, 4, Some(&kv)).unwrap();
        let get = |n: &str| out.iter().find(|(k, _)| *k == n).unwrap().1.clone();
        let ints = |b: Vec<u8>| {
            b.chunks(4)
                .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        // p 0..3 on page 2 -> head0 rows (2*2+0)*4+p = 16..19; p 4 on page 3 -> 24; p >= 5 -> scratch row 0
        assert_eq!(ints(get("prior_rows"))[..8], [16, 17, 18, 19, 24, 0, 0, 0]);
        // head 1: (2*2+1)*4+p = 20..23, page 3 -> 28, scratch row g*ps = 4
        assert_eq!(ints(get("prior_rows"))[8..], [20, 21, 22, 23, 28, 4, 4, 4]);
        assert_eq!(f32::from_le_bytes(get("prior_len")[..4].try_into().unwrap()), 5.0);
        assert_eq!(ints(get("last_row")), vec![1]);
        assert_eq!(ints(get("prior_used")), vec![5]);
        assert_eq!(ints(get("chunk_len")), vec![2]);
        let no_lens: Vec<(&'static str, &[i32])> =
            vec![("positions", &pos), ("slots", &slots), ("block_table", &table)];
        assert!(step_input_bytes(&no_lens, 4, Some(&kv)).is_err());
    }

    #[test]
    fn mixed_derives_decode_and_chunk_inputs() {
        // chunk of 4 rows (2 real, start 5, pages [2, 3]) + 2 decode rows (pages [6] and [7])
        let kv = PagedKv {
            heads: 1,
            page_size: 4,
            prior: 8,
            chunk: 4,
            ctx: 0,
        };
        let pos = vec![5, 6, 7, 7, 3, 0];
        let slots = vec![13, 14, 0, 0, 27, 0];
        let dec_tables = vec![6, 0, 7, 0];
        let ctable = vec![2, 3];
        let lens = vec![7];
        let named: Vec<(&'static str, &[i32])> = vec![
            ("positions", &pos),
            ("slots", &slots),
            ("block_tables", &dec_tables),
            ("block_table", &ctable),
            ("seq_lens", &lens),
        ];
        let out = step_input_bytes(&named, 2, Some(&kv)).unwrap();
        let get = |n: &str| out.iter().find(|(k, _)| *k == n).unwrap().1.clone();
        let ints = |b: Vec<u8>| {
            b.chunks(4)
                .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        assert_eq!(ints(get("kv_rows")), vec![13, 14, 0, 0, 27, 0]);
        assert_eq!(ints(get("block_tables_hm")), vec![6, 0, 7, 0]);
        assert_eq!(ints(get("prior_rows")), vec![8, 9, 10, 11, 12, 0, 0, 0]);
        assert_eq!(ints(get("last_row")), vec![1]);
        assert!(step_input_bytes(&named, 3, Some(&kv)).is_err()); // wrong row count
    }

    #[test]
    fn prefix_buffer_variants_pick_the_smallest_that_fits() {
        let neffs: HashMap<String, String> = [
            ("a".to_string(), "a.neff".to_string()),
            ("b".to_string(), "b.neff".to_string()),
        ]
        .into();
        let progs: HashMap<String, ProgramSpec> = serde_json::from_str(
            r#"{"prefill:256": {"calls": [{"neff": "a"}], "paged_kv": {"heads": 1, "page_size": 16, "prior": 3840}},
                "prefill:256@p1024": {"calls": [{"neff": "b"}], "paged_kv": {"heads": 1, "page_size": 16, "prior": 1024}}}"#,
        )
        .unwrap();
        let (plans, index, _) = super::plans(&progs, &neffs).unwrap();
        let v = &index[&(Phase::Prefill, 256)];
        assert_eq!(v.len(), 2);
        assert_eq!(
            plans[pick(v, |i| plans[i].paged_kv.as_ref().unwrap().fits(0, 0))]
                .paged_kv
                .as_ref()
                .unwrap()
                .prior,
            1024
        );
        assert_eq!(
            plans[pick(v, |i| plans[i].paged_kv.as_ref().unwrap().fits(1024, 0))]
                .paged_kv
                .as_ref()
                .unwrap()
                .prior,
            1024
        );
        assert_eq!(
            plans[pick(v, |i| plans[i].paged_kv.as_ref().unwrap().fits(1025, 0))]
                .paged_kv
                .as_ref()
                .unwrap()
                .prior,
            3840
        );
    }

    #[test]
    fn capped_prior_mixed_variant_is_skipped_when_a_decode_row_is_past_its_prior() {
        let neffs: HashMap<String, String> = [
            ("a".to_string(), "a.neff".to_string()),
            ("b".to_string(), "b.neff".to_string()),
        ]
        .into();
        let progs: HashMap<String, ProgramSpec> = serde_json::from_str(
            r#"{"mixed:8": {"calls": [{"neff": "a"}], "paged_kv": {"heads": 1, "page_size": 16, "prior": 3840, "chunk": 256}},
                "mixed:8@p1024": {"calls": [{"neff": "b"}], "paged_kv": {"heads": 1, "page_size": 16, "prior": 1024, "chunk": 256}}}"#,
        )
        .unwrap();
        let (plans, index, _) = super::plans(&progs, &neffs).unwrap();
        let v = &index[&(Phase::Mixed, 8)];
        let prior = |start: i32, dec: i32| {
            plans[pick(v, |i| plans[i].paged_kv.as_ref().unwrap().fits(start, dec))]
                .paged_kv
                .as_ref()
                .unwrap()
                .prior
        };
        assert_eq!(prior(0, 1024), 1024); // chunk and every decode row inside the capped prefix
        assert_eq!(prior(0, 1025), 3840); // a decode row past 1024: the capped variant cannot hold its prefix
        assert_eq!(prior(1025, 10), 3840);
    }

    #[test]
    fn decode_context_variants_walk_fewer_pages_and_pick_by_longest_row() {
        let neffs: HashMap<String, String> = [
            ("a".to_string(), "a.neff".to_string()),
            ("b".to_string(), "b.neff".to_string()),
        ]
        .into();
        let progs: HashMap<String, ProgramSpec> = serde_json::from_str(
            r#"{"decode:2": {"calls": [{"neff": "a"}], "paged_kv": {"heads": 1, "page_size": 16}},
                "decode:2@c32": {"calls": [{"neff": "b"}], "paged_kv": {"heads": 1, "page_size": 16, "ctx": 32}}}"#,
        )
        .unwrap();
        let (plans, index, _) = super::plans(&progs, &neffs).unwrap();
        let v = &index[&(Phase::Decode, 2)];
        let plans = &plans;
        let ctx = |i: usize| plans[i].paged_kv.as_ref().unwrap().ctx;
        let fits = |m: i32| move |i: usize| plans[i].paged_kv.as_ref().unwrap().fits(0, m);
        assert_eq!(ctx(pick(v, fits(31))), 32);
        assert_eq!(ctx(pick(v, fits(32))), 0); // position 32 needs a third page
        // 4 pages per row in the layout; the c32 variant gets the first 2 of each row
        let kv = plans[pick(v, fits(5))].paged_kv.clone().unwrap();
        let tables = [3, 4, 0, 0, 5, 6, 0, 0];
        let named = [
            ("positions", &[5, 20][..]),
            ("slots", &[3 * 16 + 5, 6 * 16 + 4][..]),
            ("block_tables", &tables[..]),
        ];
        let bytes = step_input_bytes(&named, 2, Some(&kv)).unwrap();
        let hm = &bytes.iter().find(|(n, _)| *n == "block_tables_hm").unwrap().1;
        let ints: Vec<i32> = hm
            .chunks(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(ints, vec![3, 4, 5, 6]);
    }

    #[test]
    fn next_token_count_reads_chunk_plus_decode_rows_for_mixed() {
        assert_eq!(next_token_count(Phase::Decode, 8, 8), 8);
        assert_eq!(next_token_count(Phase::Decode, 16, 16), 16);
        assert_eq!(next_token_count(Phase::Prefill, 1024, 1), 1);
        // Mixed single-output NEFFs hold [chunk_tok, dec_0..dec_{b-1}] = b + 1 elements.
        assert_eq!(next_token_count(Phase::Mixed, 8, 9), 9);
        assert_eq!(next_token_count(Phase::Mixed, 16, 17), 17);
        assert_eq!(next_token_count(Phase::Mixed, 8, 12), 9);
    }
}
