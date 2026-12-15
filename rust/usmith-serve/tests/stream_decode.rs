//! Streaming detokenization with a real HF tokenizer (byte-level BPE).
//! `USMITH_TEST_TOKENIZER=<tokenizer.json> cargo test --test stream_decode -- --ignored`

use usmith_serve::server::StreamDecoder;
use usmith_serve::tokenizer::{HfTokenizer, Tokenizer};

#[test]
#[ignore = "needs USMITH_TEST_TOKENIZER=<path to a tokenizer.json>"]
fn streamed_text_equals_one_shot_decode() {
    let path = std::env::var("USMITH_TEST_TOKENIZER").expect("set USMITH_TEST_TOKENIZER");
    let tok = HfTokenizer::from_file(&path).unwrap();
    let text = "Résumé: 東京の天気は晴れ 🙂🚀, naïve café, Ελληνικά, ১২৩ and plain ASCII.";
    let ids = tok.encode(text).unwrap();
    let whole = tok.decode(&ids).unwrap();
    let mut dec = StreamDecoder::new();
    let mut parts: Vec<String> = ids.iter().map(|&id| dec.push(&tok, id)).collect();
    parts.push(dec.flush(&tok));
    assert!(parts.iter().all(|p| !p.contains('\u{FFFD}')), "{parts:?}");
    assert_eq!(parts.concat(), whole);
    let naive: String = ids.iter().map(|&id| tok.decode(&[id]).unwrap()).collect();
    assert_ne!(naive, whole, "the test string should split a character across tokens");
}
