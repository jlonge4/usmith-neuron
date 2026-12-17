//! DeepSeek-V4.1 engram hashing (`usmith_serve::engram`) and the state-slot step inputs
//! (`executor::slot_rows`) against the golden `NgramHashState`.
//!
//! `tests/engram/vectors.json` comes from `tests/engram/gen_vectors.py` (the golden's one-shot ids; the
//! script checks the golden fed in chunks gives the same ids). With `DSV41_ENGRAM_REAL=<file>` (the
//! script's `--ckpt` output: the real tokenizer's tables) the same checks run on the real tables.

use std::path::PathBuf;

use serde_json::Value;
use usmith_serve::engram::{ENGRAM_IDS, EngramHash};
use usmith_serve::executor::slot_rows::SlotRows;
use usmith_serve::executor::{Phase, StepInputs};

struct Case {
    hash: EngramHash,
    seqs: Vec<(Vec<i32>, Vec<i32>)>, // tokens, ids flattened [T * layers * cols]
}

fn load(path: PathBuf) -> Case {
    let v: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let hash = EngramHash::from_json(&v["tables"].to_string()).unwrap();
    let seqs = v["sequences"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| {
            let toks = s["tokens"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_i64().unwrap() as i32)
                .collect();
            let mut ids = Vec::new();
            for pos in s["ids"].as_array().unwrap() {
                for layer in pos.as_array().unwrap() {
                    ids.extend(layer.as_array().unwrap().iter().map(|x| x.as_i64().unwrap() as i32));
                }
            }
            (toks, ids)
        })
        .collect();
    Case { hash, seqs }
}

fn small() -> Case {
    load(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/engram/vectors.json"))
}

fn ints(v: &[(String, Vec<u8>)], n: &str) -> Vec<i32> {
    let b = &v.iter().find(|x| x.0 == n).unwrap_or_else(|| panic!("no {n}")).1;
    b.chunks(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn step<'a>(
    tokens: &'a [i32],
    positions: &'a [i32],
    seq_lens: Option<&'a [i32]>,
    state_slots: Option<&'a [i32]>,
    state_slot: Option<&'a [i32]>,
) -> StepInputs<'a> {
    StepInputs {
        tokens,
        positions,
        slots: positions,
        block_tables: &[],
        seq_lens,
        chunk_table: None,
        state_slots,
        state_slot,
        ple_rows: None,
        rope_pos: None,
        image_slots: None,
    }
}

fn one_shot(c: &Case) {
    for (toks, ids) in &c.seqs {
        assert_eq!(&c.hash.sequence(toks).unwrap(), ids);
    }
}

/// Two sequences through the server's step shapes: each prefills its first half as a back-padded chunk
/// (sequence 0 in a prefill step, sequence 1 in a mixed step next to sequence 0's decode row), then both
/// decode one token per step in one decode:4 step (rows 2 and 3 padded). Every real row's ids are the
/// one-shot ids at its position.
fn streamed(c: &Case) {
    let w = c.hash.row_len();
    let mut seqs: Vec<&(Vec<i32>, Vec<i32>)> = c.seqs.iter().filter(|s| s.0.len() >= 2).collect();
    seqs.truncate(2);
    assert_eq!(seqs.len(), 2);
    let mut sr = SlotRows::new(Some(c.hash.clone()), 5);
    let (slot_a, slot_b) = (3, 1);
    sr.reset(slot_a);
    sr.reset(slot_b);
    let row = |s: &(Vec<i32>, Vec<i32>), p: usize| s.1[p * w..(p + 1) * w].to_vec();

    // sequence a: one back-padded prefill chunk of `cr` rows
    let (a, b) = (seqs[0], seqs[1]);
    let na = (a.0.len() / 2).max(1);
    let nb = (b.0.len() / 2).max(1);
    let cr = na.max(nb) + 2;
    let mut toks = a.0[..na].to_vec();
    toks.resize(cr, 0);
    let pos: Vec<i32> = (0..cr as i32).collect();
    let out = sr
        .step_bytes(
            Phase::Prefill,
            cr,
            &step(&toks, &pos, Some(&[na as i32]), None, Some(&[slot_a])),
        )
        .unwrap();
    let ids = ints(&out, ENGRAM_IDS);
    for p in 0..cr {
        let want = if p < na { row(a, p) } else { vec![0; w] };
        assert_eq!(ids[p * w..(p + 1) * w], want[..], "prefill row {p}");
    }
    // sequence b's first half as the chunk of a mixed step, with a's next token as its decode row
    let mut toks = b.0[..nb].to_vec();
    toks.resize(cr, 0);
    let mut pos: Vec<i32> = (0..cr as i32).collect();
    let mut a_next = na;
    let a_tok = a.0.get(a_next).copied();
    toks.extend([a_tok.unwrap_or(0), 0]);
    pos.extend([a_next as i32, 0]);
    let dslots = [if a_tok.is_some() { slot_a } else { 0 }, 0];
    let out = sr
        .step_bytes(
            Phase::Mixed,
            2,
            &step(&toks, &pos, Some(&[nb as i32]), Some(&dslots), Some(&[slot_b])),
        )
        .unwrap();
    let (ic, id) = (ints(&out, "engram_ids_chunk"), ints(&out, "engram_ids_dec"));
    for p in 0..nb {
        assert_eq!(ic[p * w..(p + 1) * w], row(b, p)[..], "mixed chunk row {p}");
    }
    if a_tok.is_some() {
        assert_eq!(id[..w], row(a, a_next)[..], "mixed decode row");
        a_next += 1;
    }
    // both decode the rest
    let mut b_next = nb;
    while a_next < a.0.len() || b_next < b.0.len() {
        let mut toks = vec![0; 4];
        let mut pos = vec![0; 4];
        let mut ss = vec![0; 4];
        if a_next < a.0.len() {
            (toks[0], pos[0], ss[0]) = (a.0[a_next], a_next as i32, slot_a);
        }
        if b_next < b.0.len() {
            (toks[1], pos[1], ss[1]) = (b.0[b_next], b_next as i32, slot_b);
        }
        let out = sr
            .step_bytes(Phase::Decode, 4, &step(&toks, &pos, None, Some(&ss), None))
            .unwrap();
        let ids = ints(&out, ENGRAM_IDS);
        if ss[0] != 0 {
            assert_eq!(ids[..w], row(a, a_next)[..], "decode a at {a_next}");
            a_next += 1;
        }
        if ss[1] != 0 {
            assert_eq!(ids[w..2 * w], row(b, b_next)[..], "decode b at {b_next}");
            b_next += 1;
        }
        assert!(ids[2 * w..].iter().all(|&x| x == 0));
    }
}

#[test]
fn small_tables_one_shot() {
    one_shot(&small());
}

#[test]
fn small_tables_streamed_through_step_inputs() {
    streamed(&small());
}

#[test]
fn real_tables() {
    let Some(p) = std::env::var_os("DSV41_ENGRAM_REAL") else {
        eprintln!("skipped: set DSV41_ENGRAM_REAL to gen_vectors.py --ckpt output");
        return;
    };
    let c = load(PathBuf::from(p));
    assert_eq!(c.hash.cols(), 24);
    one_shot(&c);
    streamed(&c);
}

/// The engine's own scheduling (prefill chunks, mixed steps, padded decode batches, state slots reused
/// after a request finishes) through a fake executor that builds every step's inputs with `SlotRows` and
/// checks each real row: its state slot, `nvalid`, and its engram ids equal the one-shot ids of that
/// request's tokens at that position. The fake's next token depends on the row's token and position, so a
/// row fed to the wrong sequence changes every later token; outputs must equal each request run alone.
mod engine_driven {
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use anyhow::{Result, bail, ensure};
    use usmith_serve::config::Layout;
    use usmith_serve::engine::Engine;
    use usmith_serve::engram::{ENGRAM_IDS, EngramHash};
    use usmith_serve::executor::slot_rows::SlotRows;
    use usmith_serve::executor::{Executor, Phase, StepInputs};

    use super::{ints, small};

    /// Steps run per phase (decode, prefill, mixed), across the test's engines.
    static STEPS: [AtomicUsize; 3] = [AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0)];

    struct Fake {
        hash: EngramHash,
        sr: SlotRows,
        /// tokens of the sequence in each state slot, by position
        seen: HashMap<i32, Vec<i32>>,
        vocab: i32,
    }

    impl Fake {
        fn next(&self, tok: i32, pos: i32) -> i32 {
            (tok * 31 + pos * 7 + 3).rem_euclid(self.vocab)
        }

        /// Check `n` real rows of one row set and return their next tokens.
        fn rows(&mut self, out: &[(String, Vec<u8>)], sfx: &str, real: usize) -> Result<Vec<i32>> {
            let w = self.hash.row_len();
            let (t, p, s) = (
                ints(out, &format!("tokens{sfx}")),
                ints(out, &format!("positions{sfx}")),
                ints(out, &format!("slots{sfx}")),
            );
            let ids = ints(out, &format!("{ENGRAM_IDS}{sfx}"));
            let nv = ints(out, &format!("nvalid{sfx}"))[0] as usize;
            ensure!(nv >= real, "{sfx}: nvalid {nv} < {real} real rows");
            let mut nxt = Vec::new();
            for k in 0..t.len() {
                if k >= real {
                    ensure!(
                        ids[k * w..(k + 1) * w].iter().all(|&x| x == 0),
                        "{sfx}: pad row {k} has ids"
                    );
                    nxt.push(0);
                    continue;
                }
                let seq = self.seen.entry(s[k]).or_default();
                ensure!(
                    seq.len() == p[k] as usize,
                    "{sfx}: slot {} at position {} after {} tokens",
                    s[k],
                    p[k],
                    seq.len()
                );
                seq.push(t[k]);
                let want = self.hash.sequence(seq)?;
                let pos = p[k] as usize;
                ensure!(
                    ids[k * w..(k + 1) * w] == want[pos * w..(pos + 1) * w],
                    "{sfx}: ids of row {k}"
                );
                nxt.push(self.next(t[k], p[k]));
            }
            Ok(nxt)
        }
    }

    impl Executor for Fake {
        fn run(&mut self, phase: Phase, bucket: usize, inputs: &StepInputs) -> Result<Vec<i32>> {
            let out = self.sr.step_bytes(phase, bucket, inputs)?;
            STEPS[phase as usize].fetch_add(1, Ordering::Relaxed);
            match phase {
                Phase::Decode => {
                    let real = inputs.state_slots.unwrap().iter().filter(|&&x| x != 0).count();
                    self.rows(&out, "", real)
                }
                Phase::Prefill => {
                    let n = (inputs.seq_lens.unwrap()[0] - inputs.positions[0]) as usize;
                    let v = self.rows(&out, "", n)?;
                    Ok(vec![v[n - 1]])
                }
                Phase::Mixed => {
                    let c = inputs.tokens.len() - bucket;
                    let n = (inputs.seq_lens.unwrap()[0] - inputs.positions[0]) as usize;
                    let ch = self.rows(&out, "_chunk", n)?;
                    ensure!(ints(&out, "tokens_chunk").len() == c);
                    let real = inputs.state_slots.unwrap().iter().filter(|&&x| x != 0).count();
                    let mut v = vec![ch[n - 1]];
                    v.extend(self.rows(&out, "_dec", real)?);
                    Ok(v)
                }
            }
        }

        fn reset_state(&mut self, slots: &[i32]) -> Result<()> {
            for &s in slots {
                if s == 0 {
                    bail!("admitted to scratch slot 0");
                }
                self.sr.reset(s);
                self.seen.remove(&s);
            }
            Ok(())
        }
    }

    fn engine(slots: usize, mixed: Option<usize>) -> Engine {
        let c = small();
        let vocab = c.hash.token_map.len() as i32;
        let ex = Fake {
            sr: SlotRows::new(Some(c.hash.clone()), slots),
            hash: c.hash,
            seen: HashMap::new(),
            vocab,
        };
        let lay = Layout {
            page_size: 4,
            num_pages: slots * 16,
            max_pages_per_seq: 16,
        };
        Engine::new(Box::new(ex), lay, vec![1, 2, 4], vec![8, 16], None, vec![])
            .with_back_pad(true)
            .with_mixed(mixed)
            .with_state_slots(Some(slots))
    }

    fn run(slots: usize, mixed: Option<usize>, reqs: &[(Vec<i32>, usize)]) -> Vec<Vec<i32>> {
        let mut e = engine(slots, mixed);
        for (p, m) in reqs {
            e.submit(p.clone(), *m, true, None).unwrap();
        }
        e.run_until_idle(10_000).unwrap();
        let mut c = e.completed.clone();
        c.sort_by_key(|x| x.0);
        c.into_iter().map(|x| x.1).collect()
    }

    #[test]
    fn engine_steps_feed_each_sequence_its_own_history() {
        let mut x: u64 = 99;
        let reqs: Vec<(Vec<i32>, usize)> = [(3, 9), (21, 4), (1, 6), (12, 11), (30, 2), (7, 7)]
            .iter()
            .map(|&(n, m)| {
                let p = (0..n)
                    .map(|_| {
                        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        ((x >> 33) % 500) as i32
                    })
                    .collect();
                (p, m)
            })
            .collect();
        let alone: Vec<Vec<i32>> = reqs
            .iter()
            .map(|r| run(2, None, std::slice::from_ref(r))[0].clone())
            .collect();
        // 4 slots = scratch + 3: requests wait for slots, slots are reused; with and without mixed steps
        for mixed in [None, Some(8)] {
            assert_eq!(run(4, mixed, &reqs), alone, "mixed {mixed:?}");
        }
        let n: Vec<usize> = STEPS.iter().map(|x| x.load(Ordering::Relaxed)).collect();
        eprintln!("steps run (prefill, decode, mixed): {n:?}");
        assert!(n.iter().all(|&x| x > 0), "every phase ran: {n:?}");
    }
}
