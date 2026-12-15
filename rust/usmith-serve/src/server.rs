//! OpenAI-compatible completions server, same API as `usmith/runtime/server.py`.
//!
//!   POST /v1/completions  {prompt: str | [int], max_tokens, stream, ignore_eos, temperature}
//!   GET  /health
//!   GET  /stats           per-phase host vs exec time, padding fraction
//!
//! Greedy only: a request with temperature > 0 is rejected rather than
//! silently answered greedily. The listener binds loopback only (see `main`).

use std::convert::Infallible;
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event as SseEvent, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::stream::{self, Stream};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::mpsc::{UnboundedReceiver, unbounded_channel};

use crate::config::Layout;
use crate::engine::{Cmd, Event, StepLog, validate};
use crate::tokenizer::Tokenizer;

#[derive(Clone)]
pub struct AppState {
    pub tx: Arc<Mutex<Sender<Cmd>>>,
    pub layout: Layout,
    pub log: Arc<Mutex<StepLog>>,
    pub tokenizer: Arc<dyn Tokenizer>,
    pub model_name: String,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Prompt {
    Text(String),
    Ids(Vec<i32>),
}

#[derive(Deserialize)]
struct CompletionReq {
    #[serde(default = "empty_prompt")]
    prompt: Prompt,
    #[serde(default = "default_max_tokens")]
    max_tokens: usize,
    #[serde(default)]
    stream: bool,
    #[serde(default = "yes")]
    ignore_eos: bool,
    #[serde(default)]
    temperature: Option<f64>,
    /// Non-streaming only: also return the generated ids as `choices[0].token_ids`
    /// (the logit gate compares ids, not detokenized text).
    #[serde(default)]
    return_token_ids: bool,
    #[serde(default)]
    stream_options: Option<StreamOptions>,
}

/// OpenAI `stream_options`: `include_usage` adds a final chunk with `"choices": []` and `usage`.
#[derive(Deserialize, Default)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

/// Incremental detokenizer for streaming. Decoding each token alone splits multi-byte
/// characters (byte-level BPE): the text of a token can be an incomplete UTF-8 sequence.
/// This decodes a short window of ids and emits only new text, holding it back while it
/// ends in an incomplete character (U+FFFD). Concatenated output equals `decode(all ids)`
/// whenever decoding is prefix-stable, as for byte-level BPE.
pub struct StreamDecoder {
    ids: Vec<i32>,
    prefix: usize,
    read: usize,
}

impl Default for StreamDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamDecoder {
    pub fn new() -> Self {
        StreamDecoder {
            ids: Vec::new(),
            prefix: 0,
            read: 0,
        }
    }

    /// Add one token; return the newly complete text (possibly empty).
    pub fn push(&mut self, tok: &dyn Tokenizer, id: i32) -> String {
        self.ids.push(id);
        self.emit(tok, false)
    }

    /// Text still held back at the end of the stream (may contain U+FFFD).
    pub fn flush(&mut self, tok: &dyn Tokenizer) -> String {
        self.emit(tok, true)
    }

    fn emit(&mut self, tok: &dyn Tokenizer, last: bool) -> String {
        let old = tok.decode(&self.ids[self.prefix..self.read]).unwrap_or_default();
        let new = tok.decode(&self.ids[self.prefix..]).unwrap_or_default();
        if new.len() <= old.len() || !new.is_char_boundary(old.len()) || (!last && new.ends_with('\u{FFFD}')) {
            return String::new();
        }
        let out = new[old.len()..].to_string();
        self.prefix = self.read;
        self.read = self.ids.len();
        out
    }
}

fn empty_prompt() -> Prompt {
    Prompt::Text(String::new())
}
fn default_max_tokens() -> usize {
    16
}
fn yes() -> bool {
    true
}

pub fn router(state: AppState) -> Router {
    Router::new()
        .route("/health", get(|| async { Json(json!({"status": "ok"})) }))
        .route("/stats", get(stats))
        .route("/v1/completions", post(completions))
        .with_state(state)
}

async fn stats(State(s): State<AppState>) -> Json<Value> {
    Json(s.log.lock().unwrap().stats())
}

fn err(status: StatusCode, msg: impl Into<String>) -> Response {
    (status, Json(json!({"error": msg.into()}))).into_response()
}

fn now_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

async fn completions(
    State(s): State<AppState>,
    body: Result<Json<CompletionReq>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let Json(req) = match body {
        Ok(b) => b,
        Err(e) => return err(StatusCode::BAD_REQUEST, e.body_text()),
    };
    if req.temperature.unwrap_or(0.0) > 0.0 {
        return err(StatusCode::BAD_REQUEST, "greedy only: set temperature to 0");
    }
    let ids = match req.prompt {
        Prompt::Ids(v) => v,
        Prompt::Text(t) => match s.tokenizer.encode(&t) {
            Ok(v) => v,
            Err(e) => return err(StatusCode::BAD_REQUEST, e.to_string()),
        },
    };
    if let Err(e) = validate(&s.layout, &ids, req.max_tokens) {
        return err(StatusCode::BAD_REQUEST, e.to_string());
    }
    let (sink, rx) = unbounded_channel();
    let n_prompt = ids.len();
    let cmd = Cmd::Submit {
        prompt: ids,
        max_tokens: req.max_tokens,
        ignore_eos: req.ignore_eos,
        sink,
        mm: None,
    };
    if s.tx.lock().unwrap().send(cmd).is_err() {
        return err(StatusCode::SERVICE_UNAVAILABLE, "engine stopped");
    }
    let rid = format!("cmpl-{}", NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed));
    let created = now_s();
    if req.stream {
        let usage = req.stream_options.unwrap_or_default().include_usage;
        Sse::new(token_stream(rx, s, rid, created, n_prompt, usage)).into_response()
    } else {
        collect(rx, s, rid, created, n_prompt, req.return_token_ids).await
    }
}

async fn collect(
    mut rx: UnboundedReceiver<Event>,
    s: AppState,
    rid: String,
    created: u64,
    n_prompt: usize,
    return_ids: bool,
) -> Response {
    let mut toks = Vec::new();
    while let Some(ev) = rx.recv().await {
        match ev {
            Event::Token(t) => toks.push(t),
            Event::Done => break,
            Event::Error(e) => return err(StatusCode::INTERNAL_SERVER_ERROR, e),
        }
    }
    let text = match s.tokenizer.decode(&toks) {
        Ok(t) => t,
        Err(e) => return err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };
    let mut choice = json!({"index": 0, "text": text, "finish_reason": "length"});
    if return_ids {
        choice["token_ids"] = json!(toks);
    }
    Json(json!({
        "id": rid, "object": "text_completion", "created": created, "model": s.model_name,
        "choices": [choice],
        "usage": {"prompt_tokens": n_prompt, "completion_tokens": toks.len(), "total_tokens": n_prompt + toks.len()},
    }))
    .into_response()
}

enum Phase {
    Streaming,
    SendUsage,
    SendDone,
    End,
}

struct StreamState {
    rx: UnboundedReceiver<Event>,
    phase: Phase,
    n: usize,
    dec: StreamDecoder,
}

fn token_stream(
    rx: UnboundedReceiver<Event>,
    s: AppState,
    rid: String,
    created: u64,
    n_prompt: usize,
    include_usage: bool,
) -> impl Stream<Item = Result<SseEvent, Infallible>> {
    let init = StreamState {
        rx,
        phase: Phase::Streaming,
        n: 0,
        dec: StreamDecoder::new(),
    };
    stream::unfold(init, move |mut st| {
        let (s, rid) = (s.clone(), rid.clone());
        async move {
            let chunk = |choices: Value| {
                json!({"id": rid, "object": "text_completion", "created": created, "model": s.model_name,
                       "choices": choices})
            };
            let data = match st.phase {
                Phase::End => return None,
                Phase::SendDone => {
                    st.phase = Phase::End;
                    "[DONE]".to_string()
                }
                Phase::SendUsage => {
                    st.phase = Phase::SendDone;
                    let mut c = chunk(json!([]));
                    c["usage"] = json!({"prompt_tokens": n_prompt, "completion_tokens": st.n,
                                        "total_tokens": n_prompt + st.n});
                    c.to_string()
                }
                Phase::Streaming => match st.rx.recv().await {
                    // One chunk per token, even when its text is held back, so client ITL stays per token.
                    Some(Event::Token(t)) => {
                        st.n += 1;
                        let text = st.dec.push(s.tokenizer.as_ref(), t);
                        chunk(json!([{"index": 0, "text": text, "finish_reason": null}])).to_string()
                    }
                    Some(Event::Done) | None => {
                        st.phase = if include_usage {
                            Phase::SendUsage
                        } else {
                            Phase::SendDone
                        };
                        let text = st.dec.flush(s.tokenizer.as_ref());
                        chunk(json!([{"index": 0, "text": text, "finish_reason": "length"}])).to_string()
                    }
                    Some(Event::Error(e)) => {
                        st.phase = Phase::SendDone;
                        json!({"error": e}).to_string()
                    }
                },
            };
            Some((Ok(SseEvent::default().data(data)), st))
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Result;

    /// One id per UTF-8 byte, decoded lossily: like byte-level BPE, a lone id can be part of a character.
    struct Utf8Bytes;
    impl Tokenizer for Utf8Bytes {
        fn encode(&self, text: &str) -> Result<Vec<i32>> {
            Ok(text.bytes().map(i32::from).collect())
        }
        fn decode(&self, ids: &[i32]) -> Result<String> {
            Ok(String::from_utf8_lossy(&ids.iter().map(|&i| i as u8).collect::<Vec<u8>>()).into_owned())
        }
    }

    #[test]
    fn stream_decoder_never_splits_a_character() {
        let text = "héllo 世界 ok 🙂!";
        let tok = Utf8Bytes;
        let mut dec = StreamDecoder::new();
        let mut parts: Vec<String> = tok
            .encode(text)
            .unwrap()
            .into_iter()
            .map(|id| dec.push(&tok, id))
            .collect();
        parts.push(dec.flush(&tok));
        assert!(parts.iter().all(|p| !p.contains('\u{FFFD}')), "{parts:?}");
        assert_eq!(parts.concat(), text);
        // the old per-token decode garbles it
        let naive: String = tok
            .encode(text)
            .unwrap()
            .iter()
            .map(|&id| tok.decode(&[id]).unwrap())
            .collect();
        assert_ne!(naive, text);
    }

    #[test]
    fn stream_decoder_flushes_an_incomplete_tail() {
        let tok = Utf8Bytes;
        let mut dec = StreamDecoder::new();
        assert_eq!(dec.push(&tok, b'a' as i32), "a");
        assert_eq!(dec.push(&tok, 0xE4), ""); // first byte of a 3-byte character
        assert_eq!(dec.flush(&tok), "\u{FFFD}");
    }
}
