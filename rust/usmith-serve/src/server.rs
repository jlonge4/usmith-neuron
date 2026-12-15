//! OpenAI-compatible completions server, same API as `usmith/runtime/server.py`.
//!
//!   POST /v1/completions  {prompt: str | [int], max_tokens, stream, ignore_eos, temperature}
//!   POST /v1/chat/completions  {messages, max_tokens | max_completion_tokens, stream, ignore_eos,
//!                         temperature, reasoning_effort, chat_template_kwargs.enable_thinking}
//!                         Qwen4 chat format (`crate::mm::render_chat`); message content is a string or a
//!                         list of `text` and `image_url` parts (data: URLs). Served for Qwen4 manifests
//!                         (`AppState::chat`); image parts need a manifest with a vision encoder.
//!   GET  /health
//!   GET  /stats           per-phase host vs exec time, padding fraction
//!
//! Greedy only: a request with temperature > 0 is rejected rather than
//! silently answered greedily. The listener binds loopback only (see `main`).

use std::convert::Infallible;
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::{DefaultBodyLimit, State};
use axum::http::StatusCode;
use axum::response::sse::{Event as SseEvent, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::stream::{self, Stream};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::mpsc::{UnboundedReceiver, unbounded_channel};

use crate::config::{Layout, MmSpec};
use crate::engine::{Cmd, Event, StepLog, validate};
use crate::mm::{self, ImageInput, MmPrompt, Msg, Part};
use crate::tokenizer::Tokenizer;

/// Request body limit of the chat route (base64 images).
const CHAT_BODY_LIMIT: usize = 32 << 20;

#[derive(Clone)]
pub struct AppState {
    pub tx: Arc<Mutex<Sender<Cmd>>>,
    pub layout: Layout,
    pub log: Arc<Mutex<StepLog>>,
    pub tokenizer: Arc<dyn Tokenizer>,
    pub model_name: String,
    /// Serve `/v1/chat/completions` with the Qwen4 chat format (`ModelInfo::chat_format` is `"qwen4"`).
    pub chat: bool,
    /// Image input (`ModelInfo::mm`). Without it, chat requests with images get a 400.
    pub mm: Option<Arc<MmSpec>>,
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
        .route(
            "/v1/chat/completions",
            post(chat_completions).layer(DefaultBodyLimit::max(CHAT_BODY_LIMIT)),
        )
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
    let opts = Out {
        chat: false,
        max_tokens: req.max_tokens,
        return_ids: req.return_token_ids,
        include_usage: req.stream_options.unwrap_or_default().include_usage,
        think: false,
        think_end: None,
    };
    submit(s, ids, None, req.ignore_eos, req.stream, opts).await
}

/// How a request's output is returned.
#[derive(Clone, Copy)]
struct Out {
    /// Chat (`chat.completion`, `message` / `delta`) or completions (`text_completion`, `text`).
    chat: bool,
    max_tokens: usize,
    return_ids: bool,
    include_usage: bool,
    /// Chat with thinking on: the prompt ends in `<think>`, so the text up to the first `</think>` is
    /// returned as `reasoning_content` and the rest as `content` (vLLM's reasoning-parser fields).
    think: bool,
    /// The `</think>` token id. It is a special token, so decoding drops it: the split is made on ids.
    /// None: split the decoded text instead (tokenizers that keep it as text).
    think_end: Option<i32>,
}

const THINK_END: &str = "</think>";

/// Split generated text into (reasoning, content) at the first `</think>`. Without one, all of it is
/// reasoning (the request ran out of tokens while thinking).
pub fn split_reasoning(text: &str) -> (String, String) {
    match text.split_once(THINK_END) {
        Some((r, c)) => (r.trim().to_string(), c.trim_start().to_string()),
        None => (text.trim().to_string(), String::new()),
    }
}

async fn submit(s: AppState, ids: Vec<i32>, mm: Option<MmPrompt>, ignore_eos: bool, stream: bool, o: Out) -> Response {
    let (sink, rx) = unbounded_channel();
    let n_prompt = ids.len();
    let cmd = Cmd::Submit {
        prompt: ids,
        max_tokens: o.max_tokens,
        ignore_eos,
        sink,
        mm,
    };
    if s.tx.lock().unwrap().send(cmd).is_err() {
        return err(StatusCode::SERVICE_UNAVAILABLE, "engine stopped");
    }
    let pre = if o.chat { "chatcmpl" } else { "cmpl" };
    let rid = format!("{pre}-{}", NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed));
    let created = now_s();
    if stream {
        Sse::new(token_stream(rx, s, rid, created, n_prompt, o)).into_response()
    } else {
        collect(rx, s, rid, created, n_prompt, o).await
    }
}

#[derive(Deserialize)]
struct ChatReq {
    messages: Vec<ChatMsg>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    ignore_eos: bool,
    #[serde(default)]
    temperature: Option<f64>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    chat_template_kwargs: Option<ChatTemplateKwargs>,
    #[serde(default)]
    return_token_ids: bool,
    #[serde(default)]
    stream_options: Option<StreamOptions>,
}

#[derive(Deserialize, Default)]
struct ChatTemplateKwargs {
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    reasoning_effort: Option<String>,
}

#[derive(Deserialize)]
struct ChatMsg {
    role: String,
    #[serde(default)]
    content: Option<Content>,
    #[serde(default)]
    reasoning_content: Option<String>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Content {
    Text(String),
    Parts(Vec<ContentPart>),
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ContentPart {
    Text { text: String },
    ImageUrl { image_url: ImageUrl },
}

#[derive(Deserialize)]
struct ImageUrl {
    url: String,
}

/// Messages to the renderer's form, and the image urls in order.
fn chat_messages(msgs: Vec<ChatMsg>) -> (Vec<Msg>, Vec<String>) {
    let mut urls = Vec::new();
    let out = msgs
        .into_iter()
        .map(|m| {
            let parts = match m.content {
                None => vec![],
                Some(Content::Text(t)) => vec![Part::Text(t)],
                Some(Content::Parts(ps)) => ps
                    .into_iter()
                    .map(|p| match p {
                        ContentPart::Text { text } => Part::Text(text),
                        ContentPart::ImageUrl { image_url } => {
                            urls.push(image_url.url);
                            Part::Image(urls.len() - 1)
                        }
                    })
                    .collect(),
            };
            Msg {
                role: m.role,
                parts,
                reasoning: m.reasoning_content,
            }
        })
        .collect();
    (out, urls)
}

/// Decode and preprocess one image url (CPU work, run off the async threads).
fn load_image(url: &str, spec: &MmSpec) -> anyhow::Result<ImageInput> {
    let bytes = crate::vision::decode_data_url(url)?;
    let enc = mm::prepare_image(&bytes, spec)?;
    let m2 = spec.merge_size * spec.merge_size;
    Ok(ImageInput {
        hash: mm::image_hash(&bytes),
        tokens: enc.patches / m2,
        enc: Arc::new(enc),
    })
}

async fn chat_completions(
    State(s): State<AppState>,
    body: Result<Json<ChatReq>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let Json(req) = match body {
        Ok(b) => b,
        Err(e) => return err(StatusCode::BAD_REQUEST, e.body_text()),
    };
    if !s.chat {
        return err(
            StatusCode::NOT_FOUND,
            "this model has no chat format: use /v1/completions",
        );
    }
    if req.temperature.unwrap_or(0.0) > 0.0 {
        return err(StatusCode::BAD_REQUEST, "greedy only: set temperature to 0");
    }
    let kw = req.chat_template_kwargs.unwrap_or_default();
    let effort_req = req.reasoning_effort.as_deref().or(kw.reasoning_effort.as_deref());
    let effort = match mm::reasoning_effort(kw.enable_thinking, effort_req) {
        Ok(e) => e,
        Err(e) => return err(StatusCode::BAD_REQUEST, e.to_string()),
    };
    let (msgs, urls) = chat_messages(req.messages);
    let spec = match (&s.mm, urls.is_empty()) {
        (Some(m), _) => Some(m.clone()),
        (None, true) => None,
        (None, false) => {
            return err(
                StatusCode::BAD_REQUEST,
                "the deployed manifest has no vision encoder: image_url parts are not supported",
            );
        }
    };
    let sp = spec.clone();
    let images = tokio::task::spawn_blocking(move || {
        urls.iter()
            .enumerate()
            .map(|(i, u)| {
                let sp = sp.as_ref().expect("images need the mm spec");
                load_image(u, sp).map_err(|e| e.context(format!("image {i}")))
            })
            .collect::<anyhow::Result<Vec<_>>>()
    })
    .await;
    let images = match images {
        Ok(Ok(v)) => v,
        Ok(Err(e)) => return err(StatusCode::BAD_REQUEST, format!("{e:#}")),
        Err(e) => return err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };
    let counts: Vec<usize> = images.iter().map(|i| i.tokens).collect();
    let ids = match mm::render_chat(s.tokenizer.as_ref(), &msgs, effort, &counts, spec.as_deref()) {
        Ok(v) => v,
        Err(e) => return err(StatusCode::BAD_REQUEST, e.to_string()),
    };
    let max_model_len = s.layout.max_model_len();
    let max_tokens = req
        .max_completion_tokens
        .or(req.max_tokens)
        .unwrap_or(max_model_len.saturating_sub(ids.len()));
    if let Err(e) = validate(&s.layout, &ids, max_tokens) {
        return err(StatusCode::BAD_REQUEST, e.to_string());
    }
    let mmp = match &spec {
        Some(spec) if !images.is_empty() => match MmPrompt::new(&ids, images, spec) {
            Ok(m) => Some(m),
            Err(e) => return err(StatusCode::BAD_REQUEST, e.to_string()),
        },
        _ => None,
    };
    let opts = Out {
        chat: true,
        max_tokens,
        return_ids: req.return_token_ids,
        include_usage: req.stream_options.unwrap_or_default().include_usage,
        think: effort != "off",
        think_end: s.tokenizer.token_id(THINK_END),
    };
    submit(s, ids, mmp, req.ignore_eos, req.stream, opts).await
}

/// Chat: "stop" when the request ended before `max_tokens` (end of sequence). Completions always report
/// "length", as `usmith/runtime/server.py` does.
fn finish_reason(o: &Out, n: usize) -> &'static str {
    if o.chat && n < o.max_tokens { "stop" } else { "length" }
}

async fn collect(
    mut rx: UnboundedReceiver<Event>,
    s: AppState,
    rid: String,
    created: u64,
    n_prompt: usize,
    o: Out,
) -> Response {
    let mut toks = Vec::new();
    while let Some(ev) = rx.recv().await {
        match ev {
            Event::Token(t) => toks.push(t),
            Event::Done => break,
            Event::Error(e) => return err(StatusCode::INTERNAL_SERVER_ERROR, e),
        }
    }
    let dec = |ids: &[i32]| s.tokenizer.decode(ids);
    let split = match (
        o.chat && o.think,
        o.think_end.and_then(|e| toks.iter().position(|&t| t == e)),
    ) {
        (true, Some(i)) => Some(dec(&toks[..i]).and_then(|r| Ok((r, dec(&toks[i + 1..])?)))),
        _ => None,
    };
    let text = match dec(&toks) {
        Ok(t) => t,
        Err(e) => return err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };
    let fin = finish_reason(&o, toks.len());
    let mut choice = if o.chat && o.think {
        let (reasoning, content) = match split {
            Some(Ok((r, c))) => (r.trim().to_string(), c.trim_start().to_string()),
            Some(Err(e)) => return err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
            None => split_reasoning(&text),
        };
        json!({"index": 0, "message": {"role": "assistant", "content": content, "reasoning_content": reasoning},
               "finish_reason": fin})
    } else if o.chat {
        json!({"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": fin})
    } else {
        json!({"index": 0, "text": text, "finish_reason": fin})
    };
    if o.return_ids {
        choice["token_ids"] = json!(toks);
    }
    let object = if o.chat { "chat.completion" } else { "text_completion" };
    Json(json!({
        "id": rid, "object": object, "created": created, "model": s.model_name,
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
    /// Chat with thinking: still before `</think>`.
    reasoning: bool,
}

fn token_stream(
    rx: UnboundedReceiver<Event>,
    s: AppState,
    rid: String,
    created: u64,
    n_prompt: usize,
    o: Out,
) -> impl Stream<Item = Result<SseEvent, Infallible>> {
    let init = StreamState {
        rx,
        phase: Phase::Streaming,
        n: 0,
        dec: StreamDecoder::new(),
        reasoning: o.think,
    };
    stream::unfold(init, move |mut st| {
        let (s, rid) = (s.clone(), rid.clone());
        async move {
            let object = if o.chat {
                "chat.completion.chunk"
            } else {
                "text_completion"
            };
            let chunk = |choices: Value| {
                json!({"id": rid, "object": object, "created": created, "model": s.model_name,
                       "choices": choices})
            };
            // chat: the first chunk also carries the role
            // `tok`: the token this chunk is for (None for the final chunk)
            let mut choice = |text: String, fin: Option<&str>, first: bool, tok: Option<i32>| {
                if o.chat {
                    let mut d = json!({});
                    if st.reasoning && tok.is_some() && tok == o.think_end {
                        st.reasoning = false;
                    }
                    if st.reasoning && o.think_end.is_some() {
                        d["reasoning_content"] = json!(text);
                    } else if st.reasoning {
                        match text.split_once(THINK_END) {
                            Some((r, c)) => {
                                st.reasoning = false;
                                d["reasoning_content"] = json!(r);
                                d["content"] = json!(c);
                            }
                            None => d["reasoning_content"] = json!(text),
                        }
                    } else {
                        d["content"] = json!(text);
                    }
                    if first {
                        d["role"] = json!("assistant");
                    }
                    json!([{"index": 0, "delta": d, "finish_reason": fin}])
                } else {
                    json!([{"index": 0, "text": text, "finish_reason": fin}])
                }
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
                        chunk(choice(text, None, st.n == 1, Some(t))).to_string()
                    }
                    Some(Event::Done) | None => {
                        st.phase = if o.include_usage {
                            Phase::SendUsage
                        } else {
                            Phase::SendDone
                        };
                        let text = st.dec.flush(s.tokenizer.as_ref());
                        let fin = finish_reason(&o, st.n);
                        chunk(choice(text, Some(fin), st.n == 0, None)).to_string()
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
