//! PLE host side (`usmith_serve::ple`) against HF `Qwen4MoeTextNGramEmbedding` (transformers 5.27.1).
//!
//! `tests/ple/vectors.json` and `tests/ple/tiny_table/` come from `tests/ple/gen_vectors.py`, which
//! also checks that HF with a cache (prefill then decode, and uneven chunks) gives the one-shot ids.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::Result;
use serde_json::{Value, json};
use usmith_serve::config::Layout;
use usmith_serve::engine::Engine;
use usmith_serve::executor::{Executor, Phase, StepInputs};
use usmith_serve::ple::{NgramHistory, Ple, PleConfig, PleHash, PleTable};

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/ple")
}

fn cases() -> Vec<Value> {
    let s = std::fs::read_to_string(dir().join("vectors.json")).unwrap();
    serde_json::from_str::<Value>(&s).unwrap()["cases"]
        .as_array()
        .unwrap()
        .clone()
}

fn case(name: &str) -> Value {
    cases().into_iter().find(|c| c["name"] == name).unwrap()
}

fn i64s(v: &Value) -> Vec<i64> {
    v.as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect()
}

fn i32s(v: &Value) -> Vec<i32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_i64().unwrap() as i32)
        .collect()
}

/// (tokens, ids[pos][head]) of every sequence of a case.
fn seqs(c: &Value) -> Vec<(Vec<i32>, Vec<Vec<i64>>)> {
    c["sequences"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| {
            (
                i32s(&s["tokens"]),
                s["ids"].as_array().unwrap().iter().map(i64s).collect(),
            )
        })
        .collect()
}

fn hash_of(c: &Value) -> PleHash {
    // the case config as a config.json (text_config nested, as the checkpoint has it)
    let cfg = PleConfig::from_json(&json!({"text_config": c["config"]})).unwrap();
    PleHash::new(&cfg, c["ple_layer_index"].as_u64().unwrap() as usize)
}

#[test]
fn multipliers_primes_offsets_match_hf() {
    for c in cases() {
        let h = hash_of(&c);
        let name = c["name"].as_str().unwrap();
        assert_eq!(h.multipliers, i64s(&c["multipliers"]), "{name}");
        assert_eq!(h.head_vocab_sizes, i64s(&c["head_vocab_sizes"]), "{name}");
        assert_eq!(h.head_offsets, i64s(&c["head_offsets"]), "{name}");
        if let Some(r) = c["table_rows"].as_u64() {
            assert_eq!(h.rows, r, "{name}");
        }
    }
}

#[test]
fn real_config_values() {
    // Qwen4-35B-A3B text_config: 16 heads, primes from 1e7, 160_003_584 rows (41 GB of bf16 x 128)
    let c = case("real_config");
    let h = hash_of(&c);
    assert_eq!(h.heads(), 16);
    assert_eq!(h.head_vocab_sizes[0], 10_000_019);
    assert_eq!(h.rows, 160_003_584);
    assert_eq!(h.rows % 512, 0);
    // the real config.json: no `seed` (HF default 1234), eos in text_config, base written as 1e7
    let real = json!({
        "model_type": "qwen4_moe",
        "text_config": {
            "vocab_size": 248320, "ngram_size": 3, "heads_per_ngram": 8, "ngram_vocab_size_base": 1e7,
            "make_ngram_vocab_size_divisible_by": 512, "split_ngram_parts": 128, "ple_embed_dim": 2048,
            "hidden_size": 2048, "eos_token_id": 248044, "ple_layer_ids": [2]
        }
    });
    let cfg = PleConfig::from_json(&real).unwrap();
    assert_eq!(
        (cfg.seed, cfg.eos, cfg.heads(), cfg.head_dim()),
        (1234, 248044, 16, 128)
    );
    assert_eq!(cfg.layer_idx(0).unwrap(), 1);
    let h2 = PleHash::new(&cfg, 0);
    assert_eq!(h2.multipliers, h.multipliers);
    assert_eq!(h2.head_offsets, h.head_offsets);
}

#[test]
fn one_shot_ids_match_hf() {
    for c in cases() {
        let h = hash_of(&c);
        for (toks, want) in seqs(&c) {
            let mut got = vec![0i64; h.heads()];
            for (p, w) in want.iter().enumerate() {
                h.ids(&toks, p, &mut got);
                assert_eq!(&got, w, "{} {toks:?} position {p}", c["name"]);
            }
        }
    }
}

#[test]
fn streaming_history_matches_one_shot() {
    // decode: one token at a time with the carried context (chunked prefill is checked in the engine test)
    for c in cases() {
        let h = hash_of(&c);
        for (toks, want) in seqs(&c) {
            let mut hist = NgramHistory::new(&h);
            let mut got = vec![0i64; h.heads()];
            for (p, &t) in toks.iter().enumerate() {
                hist.push(&h, t, &mut got);
                assert_eq!(got, want[p], "{} {toks:?} position {p}", c["name"]);
            }
        }
    }
}

fn tiny() -> Ple {
    Ple::load(&dir().join("tiny_table"), 1).unwrap()
}

#[test]
fn table_from_shards_matches_hf_embedding() {
    let c = case("tiny_table");
    let ple = tiny();
    assert_eq!(ple.layer_idx, 1);
    assert_eq!(ple.table.shard_count(), 12);
    assert_eq!(ple.table.rows, c["table_rows"].as_u64().unwrap());
    let toks = i32s(&c["embedding"]["tokens"]);
    let want: Vec<u16> = c["embedding"]["bf16_bits"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|r| r.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u16))
        .collect();
    // every token of the sequence, then a padded row
    let mut rows: Vec<Option<(&[i32], usize)>> = (0..toks.len()).map(|p| Some((&toks[..], p))).collect();
    rows.push(None);
    let got = ple.gather(&rows);
    let d = ple.dim();
    assert_eq!(got.len(), rows.len() * d);
    assert_eq!(&got[..toks.len() * d], &want[..]);
    assert!(got[toks.len() * d..].iter().all(|&x| x == 0));
}

/// Copy the tiny checkpoint with an edited config.
fn edited_copy(tag: &str, edit: impl Fn(&mut Value)) -> PathBuf {
    let src = dir().join("tiny_table");
    let dst = std::env::temp_dir().join(format!("usmith-ple-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dst).unwrap();
    for e in std::fs::read_dir(&src).unwrap() {
        let p = e.unwrap().path();
        std::fs::copy(&p, dst.join(p.file_name().unwrap())).unwrap();
    }
    let mut cfg: Value = serde_json::from_str(&std::fs::read_to_string(src.join("config.json")).unwrap()).unwrap();
    edit(&mut cfg);
    std::fs::write(dst.join("config.json"), cfg.to_string()).unwrap();
    dst
}

fn load_err(dir: &Path) -> String {
    format!("{:#}", Ple::load(dir, 1).err().expect("load should fail"))
}

#[test]
fn table_load_checks_stored_buffers_and_rows() {
    let d = edited_copy("seed", |c| c["text_config"]["seed"] = json!(8));
    assert!(load_err(&d).contains("layer_multipliers"), "{}", load_err(&d));
    let d = edited_copy("base", |c| c["text_config"]["ngram_vocab_size_base"] = json!(13));
    assert!(load_err(&d).contains("rows"), "{}", load_err(&d));
    // the stored offsets and sizes are checked too: same rows, other primes
    let cfg = PleConfig::from_file(&dir().join("tiny_table/config.json")).unwrap();
    let mut h = PleHash::new(&cfg, 1);
    h.head_offsets[1] += 1;
    let e = PleTable::open(&dir().join("tiny_table"), 1, &h, cfg.head_dim())
        .err()
        .unwrap();
    assert!(format!("{e:#}").contains("ngram_heads_offsets"), "{e:#}");
}

// ---------------------------------------------------------------- engine plumbing

struct Call {
    phase: Phase,
    positions: Vec<i32>,
    /// Sequence index of every row (None: padded row).
    rows: Vec<Option<usize>>,
    ple: Vec<u16>,
}

/// Plays back fixed sequences: state slot k + 1 holds sequence k (slots are handed out in admission
/// order). The next token of a row is its sequence's token after the row's position.
struct Script {
    seqs: Vec<Vec<i32>>,
    calls: Arc<Mutex<Vec<Call>>>,
}

impl Executor for Script {
    fn reset_state(&mut self, _: &[i32]) -> Result<()> {
        Ok(())
    }

    fn run(&mut self, phase: Phase, bucket: usize, i: &StepInputs) -> Result<Vec<i32>> {
        let seq = |slot: i32| (slot > 0).then(|| slot as usize - 1);
        let n_rows = i.tokens.len();
        let mut rows = vec![None; n_rows];
        // (chunk rows, chunk's real rows, chunk sequence)
        let chunk = match phase {
            Phase::Prefill => Some((
                bucket,
                i.seq_lens.unwrap()[0] - i.positions[0],
                i.state_slot.unwrap()[0],
            )),
            Phase::Mixed => Some((
                n_rows - bucket,
                i.seq_lens.unwrap()[0] - i.positions[0],
                i.state_slot.unwrap()[0],
            )),
            Phase::Decode => None,
        };
        let dec0 = chunk.map_or(0, |c| c.0);
        if let Some((_, real, slot)) = chunk {
            for r in rows.iter_mut().take(real as usize) {
                *r = seq(slot);
            }
        }
        if let Some(ss) = i.state_slots {
            for (j, &s) in ss.iter().enumerate() {
                rows[dec0 + j] = seq(s);
            }
        }
        let next = |row: usize| -> i32 {
            rows[row]
                .and_then(|k| self.seqs[k].get(i.positions[row] as usize + 1).copied())
                .unwrap_or(0)
        };
        let out: Vec<i32> = match chunk {
            Some((_, real, _)) => std::iter::once(next(real as usize - 1))
                .chain((dec0..n_rows).map(next))
                .collect(),
            None => (0..n_rows).map(next).collect(),
        };
        self.calls.lock().unwrap().push(Call {
            phase,
            positions: i.positions.to_vec(),
            rows,
            ple: i.ple_rows.expect("PLE engine step without ple_rows").to_vec(),
        });
        Ok(out)
    }
}

#[test]
fn engine_steps_carry_ple_rows_of_one_shot_ids() {
    let c = case("tiny_table");
    let all = seqs(&c);
    // (sequence index, prompt length): chunks of 4 that split an eos pair, then decode across eos
    let reqs = [(2usize, 3usize), (4, 7), (5, 6), (6, 2)];
    for mixed in [None, Some(4)] {
        let seq_toks: Vec<Vec<i32>> = reqs.iter().map(|&(k, _)| all[k].0.clone()).collect();
        let calls = Arc::new(Mutex::new(Vec::new()));
        let ex = Script {
            seqs: seq_toks.clone(),
            calls: calls.clone(),
        };
        let lay = Layout {
            page_size: 4,
            num_pages: 64,
            max_pages_per_seq: 8,
        };
        let mut e = Engine::new(Box::new(ex), lay, vec![1, 2, 4], vec![4], None, vec![])
            .with_state_slots(Some(reqs.len() + 1))
            .with_mixed(mixed)
            .with_ple(Some(tiny()));
        for (k, &(_, plen)) in reqs.iter().enumerate() {
            let s = &seq_toks[k];
            e.submit(s[..plen].to_vec(), s.len() - plen, true, None).unwrap();
        }
        e.run_until_idle(200).unwrap();
        // every request produced exactly its sequence's tail
        let mut done = e.completed.clone();
        done.sort();
        for (k, (_, out)) in done.iter().enumerate() {
            assert_eq!(out[..], seq_toks[k][reqs[k].1..], "request {k}");
        }
        let ple = tiny();
        let d = ple.dim();
        let calls = calls.lock().unwrap();
        let phases: Vec<Phase> = calls.iter().map(|c| c.phase).collect();
        assert!(phases.contains(&Phase::Decode));
        assert_eq!(phases.contains(&Phase::Mixed), mixed.is_some(), "{phases:?}");
        let mut checked = 0;
        for call in calls.iter() {
            assert_eq!(call.ple.len(), call.rows.len() * d);
            for (r, row) in call.rows.iter().enumerate() {
                let got = &call.ple[r * d..(r + 1) * d];
                match row {
                    None => assert!(got.iter().all(|&x| x == 0), "padded row {r} not zero"),
                    Some(k) => {
                        let pos = call.positions[r] as usize;
                        let ids = &all[reqs[*k].0].1[pos];
                        let want: Vec<u16> = ids
                            .iter()
                            .flat_map(|&id| {
                                ple.table
                                    .row_bytes(id as u64)
                                    .as_chunks::<2>()
                                    .0
                                    .iter()
                                    .map(|b| u16::from_le_bytes(*b))
                                    .collect::<Vec<_>>()
                            })
                            .collect();
                        assert_eq!(got, &want[..], "{:?} row {r} request {k} position {pos}", call.phase);
                        checked += 1;
                    }
                }
            }
        }
        // every prompt token once, every fed-back output token once
        let fed: usize = reqs.iter().map(|&(k, _)| all[k].0.len() - 1).sum();
        assert_eq!(checked, fed, "mixed {mixed:?}");
    }
}
