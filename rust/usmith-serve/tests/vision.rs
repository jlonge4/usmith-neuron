//! Image prompts through the engine with a stub encoder (no device): the encoder runs before the prefill
//! that needs its rows, the encoder cache is keyed by image hash (hits, eviction, waiting for rows), and
//! every step carries the M-RoPE positions and image slots the step programs expect.

use std::sync::{Arc, Mutex};

use anyhow::{Result, bail};
use usmith_serve::config::{Layout, MmSpec};
use usmith_serve::engine::Engine;
use usmith_serve::executor::{Executor, Phase, StepInputs};
use usmith_serve::mm::{EncoderInputs, ImageInput, MmPrompt};
use usmith_serve::mrope;

const IMG: i32 = 248056;
const VS: i32 = 248053;
const VE: i32 = 248054;
const ROWS: usize = 16; // encoder-cache rows

type Step = (Phase, Vec<i32>, Vec<i32>, Option<Vec<i32>>);

#[derive(Default)]
struct Log {
    /// (image id, cache row) of every encode
    encodes: Vec<(u16, usize)>,
    /// (phase, tokens, rope_pos, image_slots) of every step
    steps: Vec<Step>,
}

/// The cache holds (image id, row within the image) per row; a step fails if an image row reads a cache
/// row the encoder has not written for it. Next token = sum of (token, rope positions) of the last row % 50.
struct Stub {
    cache: Vec<Option<(u16, usize)>>,
    log: Arc<Mutex<Log>>,
    fail_encode: bool,
}

impl Executor for Stub {
    fn encode(&mut self, img: &EncoderInputs, row: usize) -> Result<()> {
        if self.fail_encode {
            bail!("encoder down");
        }
        let id = img.pixels[0];
        for k in 0..img.patches / 4 {
            self.cache[row + k] = Some((id, k));
        }
        self.log.lock().unwrap().encodes.push((id, row));
        Ok(())
    }

    fn run(&mut self, phase: Phase, bucket: usize, i: &StepInputs) -> Result<Vec<i32>> {
        let rows = i.tokens.len();
        let rope = i.rope_pos.expect("an image model gets rope_pos every step").to_vec();
        assert_eq!(rope.len(), 3 * rows);
        let slots = i.image_slots.map(<[i32]>::to_vec);
        if let Some(s) = &slots {
            for (k, &sl) in s.iter().enumerate() {
                if (sl as usize) < ROWS {
                    assert_eq!(i.tokens[k], IMG, "image slot on a text row {k}");
                    assert!(
                        self.cache[sl as usize].is_some(),
                        "row {k} reads cache row {sl} before it was encoded"
                    );
                } else {
                    assert_eq!(sl as usize, ROWS, "text rows carry the out-of-range slot");
                    assert_ne!(i.tokens[k], IMG, "image row {k} without a slot");
                }
            }
        }
        self.log
            .lock()
            .unwrap()
            .steps
            .push((phase, i.tokens.to_vec(), rope.clone(), slots));
        let tok = |k: usize| (i.tokens[k] % 50 + rope[k] + rope[rows + k] + rope[2 * rows + k]).rem_euclid(50);
        Ok(match phase {
            Phase::Prefill => vec![tok((i.seq_lens.unwrap()[0] - i.positions[0] - 1) as usize)],
            Phase::Decode => (0..bucket).map(tok).collect(),
            Phase::Mixed => {
                let c = rows - bucket;
                let last = (i.seq_lens.unwrap()[0] - i.positions[0] - 1) as usize;
                std::iter::once(last).chain(c..c + bucket).map(tok).collect()
            }
        })
    }
}

fn engine(fail: bool, mixed: Option<usize>) -> (Engine, Arc<Mutex<Log>>) {
    let log = Arc::new(Mutex::new(Log::default()));
    let lay = Layout {
        page_size: 4,
        num_pages: 64,
        max_pages_per_seq: 16,
    };
    let ex = Stub {
        cache: vec![None; ROWS],
        log: log.clone(),
        fail_encode: fail,
    };
    let mut spec = MmSpec::qwen4(ROWS);
    spec.encoder_patches = vec![];
    let e = Engine::new(Box::new(ex), lay, vec![1, 2], vec![4, 8], None, vec![])
        .with_back_pad(true)
        .with_mixed(mixed)
        .with_mm(Some(&spec));
    (e, log)
}

/// An image of `tokens` merged tokens whose content is `id`: merged grid 2 x tokens/2 for an even count of
/// at least 4, else 1 x tokens.
fn image(id: u16, tokens: usize) -> ImageInput {
    let (h, w) = if tokens >= 4 && tokens.is_multiple_of(2) {
        (2, tokens / 2)
    } else {
        (1, tokens)
    };
    let enc = EncoderInputs {
        patches: tokens * 4,
        grid: (1, 2 * h, 2 * w),
        pixels: vec![id; 4],
        pos_idx: vec![],
        pos_w: vec![],
        cos: vec![],
        sin: vec![],
    };
    ImageInput {
        hash: 1000 + id as u64,
        tokens,
        enc: Arc::new(enc),
    }
}

/// text, [vision_start, image..., vision_end] per image, text
fn prompt(images: &[ImageInput]) -> (Vec<i32>, MmPrompt) {
    let mut ids = vec![11, 12, 13];
    for im in images {
        ids.push(VS);
        ids.extend(std::iter::repeat_n(IMG, im.tokens));
        ids.push(VE);
        ids.push(14);
    }
    let mm = MmPrompt::new(&ids, images.to_vec(), &MmSpec::qwen4(ROWS)).unwrap();
    (ids, mm)
}

#[test]
fn encoder_runs_before_prefill_and_rows_and_positions_follow_the_prompt() {
    let (mut e, log) = engine(false, None);
    let imgs = [image(1, 4), image(2, 2)];
    let (ids, mm) = prompt(&imgs);
    let (want, delta) = mrope::rope_index(&ids, &[(1, 4, 4), (1, 2, 4)], IMG, 2).unwrap();
    assert_eq!(delta, -2); // the 2 x 2 image spans 2 positions for 4 tokens
    e.submit_mm(ids.clone(), Some(mm), 3, true, None).unwrap();
    e.run_until_idle(100).unwrap();
    let l = log.lock().unwrap();
    assert_eq!(l.encodes, vec![(1, 0), (2, 4)]);
    // prompt of 15 tokens: chunks of 8 and 7 (bucket 8), then 2 decodes
    let n = ids.len();
    let pre: Vec<_> = l.steps.iter().filter(|s| s.0 == Phase::Prefill).collect();
    assert_eq!(pre.len(), 2);
    let mut start = 0;
    for (_, toks, rope, slots) in &pre {
        let rows = toks.len();
        let real = (n - start).min(rows);
        for k in 0..real {
            for ax in 0..3 {
                assert_eq!(
                    rope[ax * rows + k],
                    want[ax * n + start + k],
                    "axis {ax} row {}",
                    start + k
                );
            }
        }
        // image rows point at consecutive cache rows of their image
        let s = slots.as_ref().unwrap();
        for k in 0..real {
            if toks[k] == IMG {
                let first = ids.iter().position(|&t| t == IMG).unwrap();
                let p = start + k;
                let want_row = if p < first + 4 {
                    p - first
                } else {
                    4 + (p - (first + 4 + 3))
                };
                assert_eq!(s[k] as usize, want_row, "slot of prompt position {p}");
            }
        }
        start += real;
    }
    let dec: Vec<_> = l.steps.iter().filter(|s| s.0 == Phase::Decode).collect();
    assert_eq!(dec.len(), 2);
    for (j, (_, toks, rope, slots)) in dec.iter().enumerate() {
        let (rows, p) = (toks.len(), (n + j) as i32);
        assert_eq!((rope[0], rope[rows], rope[2 * rows]), (p + delta, p + delta, p + delta));
        assert!(slots.is_none());
    }
    assert_eq!(e.completed[0].1.len(), 3);
}

#[test]
fn a_repeated_image_hits_the_cache() {
    let (mut e, log) = engine(false, None);
    let (ids, mm) = prompt(&[image(7, 4)]);
    e.submit_mm(ids.clone(), Some(mm.clone()), 2, true, None).unwrap();
    e.run_until_idle(100).unwrap();
    e.submit_mm(ids, Some(mm), 2, true, None).unwrap();
    e.run_until_idle(100).unwrap();
    assert_eq!(log.lock().unwrap().encodes.len(), 1);
    assert_eq!(e.completed[0].1, e.completed[1].1);
    let c = e.encoder_cache().unwrap();
    assert_eq!((c.hits, c.misses), (1, 1));
    assert_eq!(c.usage(), (1, 0)); // kept for reuse, no longer referenced
    let s = e.log.lock().unwrap().stats();
    assert_eq!(s["encoder_cache"]["hits"], 1);
    assert_eq!(s["encode"]["steps"], 1);
}

#[test]
fn full_cache_evicts_unreferenced_images_and_a_request_waits_for_held_rows() {
    let (mut e, log) = engine(false, None);
    let (a, ma) = prompt(&[image(1, 10)]);
    let (b, mb) = prompt(&[image(2, 10)]); // 10 + 10 > 16 rows
    e.submit_mm(a.clone(), Some(ma.clone()), 4, true, None).unwrap();
    e.submit_mm(b, Some(mb), 4, true, None).unwrap();
    e.run_until_idle(200).unwrap();
    {
        let l = log.lock().unwrap();
        assert_eq!(l.encodes, vec![(1, 0), (2, 0)]); // B reused A's rows once A finished
        // A: 2 chunks and 3 decodes, then B (it waited for A's rows): 2 chunks and 3 decodes
        let phases: Vec<Phase> = l.steps.iter().map(|s| s.0).collect();
        let one = [
            Phase::Prefill,
            Phase::Prefill,
            Phase::Decode,
            Phase::Decode,
            Phase::Decode,
        ];
        assert_eq!(phases, [one, one].concat());
    }
    assert_eq!(e.completed.len(), 2);
    // A again: its rows were evicted by B, so it is encoded again
    e.submit_mm(a, Some(ma), 1, true, None).unwrap();
    e.run_until_idle(100).unwrap();
    assert_eq!(log.lock().unwrap().encodes.len(), 3);
}

#[test]
fn text_requests_on_an_image_model_get_plain_positions() {
    let (mut e, log) = engine(false, Some(4));
    e.submit(vec![5, 6, 7, 8, 9], 3, true, None).unwrap();
    let (ids, mm) = prompt(&[image(3, 2)]);
    e.submit_mm(ids, Some(mm), 3, true, None).unwrap();
    e.run_until_idle(100).unwrap();
    let l = log.lock().unwrap();
    let (_, toks, rope, slots) = &l.steps[0];
    let rows = toks.len();
    assert_eq!(&rope[..rows], &rope[rows..2 * rows]);
    assert!(slots.as_ref().unwrap().iter().all(|&s| s as usize == ROWS));
    assert!(l.steps.iter().any(|s| s.0 == Phase::Mixed)); // the image prompt rode with the text decode
    assert_eq!(e.completed.len(), 2);
}

#[test]
fn encode_failure_fails_only_that_request_and_frees_its_rows() {
    let (mut e, _) = engine(true, None);
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let (ids, mm) = prompt(&[image(4, 2)]);
    e.submit_mm(ids, Some(mm), 2, true, Some(tx)).unwrap();
    e.submit(vec![5, 6, 7], 2, true, None).unwrap();
    e.run_until_idle(100).unwrap();
    match rx.try_recv() {
        Ok(usmith_serve::engine::Event::Error(m)) => assert!(m.contains("encoder down"), "{m}"),
        _ => panic!("no error event"),
    }
    assert_eq!(e.encoder_cache().unwrap().usage(), (0, 0));
    assert_eq!(e.completed.len(), 1); // the text request still ran
    assert_eq!(e.free_pages(), 63); // every page but the scratch page
}

#[test]
fn mismatched_images_are_rejected_at_submit() {
    let (mut e, _) = engine(false, None);
    let (ids, mut mm) = prompt(&[image(5, 2)]);
    mm.images.clear();
    assert!(e.submit_mm(ids.clone(), Some(mm), 2, true, None).is_err());
    let (ids17, big) = prompt(&[image(6, 17)]);
    assert!(e.submit_mm(ids17, Some(big), 2, true, None).is_err()); // more rows than the cache
    // a text-only engine rejects images
    let lay = Layout {
        page_size: 4,
        num_pages: 8,
        max_pages_per_seq: 8,
    };
    struct Nop;
    impl Executor for Nop {
        fn run(&mut self, _: Phase, _: usize, _: &StepInputs) -> Result<Vec<i32>> {
            Ok(vec![])
        }
    }
    let mut t = Engine::new(Box::new(Nop), lay, vec![1], vec![4], None, vec![]);
    let (ids, mm) = prompt(&[image(5, 2)]);
    assert!(t.submit_mm(ids, Some(mm), 1, true, None).is_err());
}
