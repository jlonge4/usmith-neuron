//! Chat completions with image_url parts against a stub encoder and executor (no Python, no device).

use std::io::Cursor;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use base64::Engine as _;
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tower::ServiceExt;

use usmith_serve::config::{Layout, MmSpec};
use usmith_serve::engine::Engine;
use usmith_serve::executor::{Executor, Phase, StepInputs};
use usmith_serve::mm::{EncoderInputs, Msg, Part, render_chat};
use usmith_serve::server::{AppState, router};
use usmith_serve::tokenizer::{ByteTokenizer, Tokenizer};

/// next token = the last row's temporal rope position + 1, so outputs show the M-RoPE delta.
struct Stub {
    encodes: Arc<AtomicUsize>,
}

impl Executor for Stub {
    fn encode(&mut self, img: &EncoderInputs, row: usize) -> anyhow::Result<()> {
        assert_eq!((img.patches, img.grid), (784, (1, 28, 28)));
        assert_eq!(img.pixels.len(), 784 * 1536);
        assert_eq!(row % 196, 0); // first-fit: the second image goes after the first (kept for reuse)
        self.encodes.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    fn run(&mut self, phase: Phase, bucket: usize, i: &StepInputs) -> anyhow::Result<Vec<i32>> {
        // text-only models get no rope_pos: plain positions
        let rope = i.rope_pos.unwrap_or(i.positions);
        Ok(match phase {
            Phase::Prefill => {
                let last = (i.seq_lens.unwrap()[0] - i.positions[0] - 1) as usize;
                vec![rope[last] + 1]
            }
            Phase::Decode => rope[..bucket].iter().map(|p| p + 1).collect(),
            Phase::Mixed => unreachable!("no mixed program"),
        })
    }
}

const TOK: ByteTokenizer = ByteTokenizer { vocab: 512 };

/// `chat`: the manifest has a chat format (Qwen4); `mm`: it also has the vision encoder.
fn app_with(chat: bool, mm: bool) -> (axum::Router, Arc<AtomicUsize>) {
    app_tok(chat, mm, Arc::new(TOK))
}

fn app_tok(chat: bool, mm: bool, tok: Arc<dyn Tokenizer>) -> (axum::Router, Arc<AtomicUsize>) {
    let lay = Layout {
        page_size: 16,
        num_pages: 64,
        max_pages_per_seq: 32,
    };
    let encodes = Arc::new(AtomicUsize::new(0));
    let spec = MmSpec::qwen4(1024);
    let e = Engine::new(
        Box::new(Stub {
            encodes: encodes.clone(),
        }),
        lay.clone(),
        vec![1, 2],
        vec![128, 256],
        None,
        vec![],
    )
    .with_back_pad(true)
    .with_mm(mm.then_some(&spec));
    let log = e.log.clone();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || e.serve(rx));
    let state = AppState {
        tx: Arc::new(Mutex::new(tx)),
        layout: lay,
        log,
        tokenizer: tok,
        model_name: "usmith".into(),
        chat,
        mm: mm.then(|| Arc::new(spec)),
    };
    (router(state), encodes)
}

async fn post(app: &axum::Router, body: Value) -> (StatusCode, String) {
    let req = Request::post("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}

fn png_url(w: u32, h: u32, seed: u8) -> String {
    let img = image::RgbImage::from_fn(w, h, |x, y| {
        image::Rgb([
            (x as u8).wrapping_mul(seed),
            (y as u8).wrapping_add(seed),
            (x ^ y) as u8,
        ])
    });
    let mut buf = Cursor::new(Vec::new());
    img.write_to(&mut buf, image::ImageFormat::Png).unwrap();
    let b64 = base64::engine::general_purpose::STANDARD.encode(buf.into_inner());
    format!("data:image/png;base64,{b64}")
}

fn image_msg(url: &str) -> Value {
    json!([{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "text", "text": "What is in the image?"},
    ]}])
}

/// The prompt the server should build for `image_msg` (196 image tokens for 448 x 448).
fn want_prompt_len() -> usize {
    let msgs = [Msg {
        role: "user".into(),
        parts: vec![Part::Image(0), Part::Text("What is in the image?".into())],
        reasoning: None,
    }];
    render_chat(&TOK, &msgs, "high", &[196], Some(&MmSpec::qwen4(1024)))
        .unwrap()
        .len()
}

#[tokio::test]
async fn chat_with_an_image_encodes_once_and_streams_the_same_text() {
    let (app, encodes) = app(true);
    let url = png_url(448, 448, 3);
    let n = want_prompt_len();
    let body = json!({"messages": image_msg(&url), "max_tokens": 4, "return_token_ids": true});
    let (st, out) = post(&app, body.clone()).await;
    assert_eq!(st, StatusCode::OK, "{out}");
    let v: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["object"], "chat.completion");
    assert_eq!(v["usage"]["prompt_tokens"], n);
    assert_eq!(v["usage"]["completion_tokens"], 4);
    assert_eq!(v["usage"]["total_tokens"], n + 4);
    assert_eq!(v["choices"][0]["finish_reason"], "length");
    assert_eq!(v["choices"][0]["message"]["role"], "assistant");
    // a 14 x 14 token image spans 14 positions: delta = 14 - 196
    let d = n as i32 - 182;
    assert_eq!(v["choices"][0]["token_ids"], json!([d, d + 1, d + 2, d + 3]));
    assert_eq!(encodes.load(Ordering::SeqCst), 1);

    // the same image again: an encoder-cache hit, streamed
    let mut sbody = body.clone();
    sbody["stream"] = json!(true);
    sbody["stream_options"] = json!({"include_usage": true});
    let (st, out) = post(&app, sbody).await;
    assert_eq!(st, StatusCode::OK, "{out}");
    assert_eq!(encodes.load(Ordering::SeqCst), 1);
    let data: Vec<&str> = out.lines().filter_map(|l| l.strip_prefix("data: ")).collect();
    assert_eq!(data.len(), 4 + 3, "{out}"); // 4 tokens, finish chunk, usage chunk, [DONE]
    assert_eq!(*data.last().unwrap(), "[DONE]");
    let chunks: Vec<Value> = data[..5].iter().map(|d| serde_json::from_str(d).unwrap()).collect();
    assert!(chunks.iter().all(|c| c["object"] == "chat.completion.chunk"));
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
    assert_eq!(chunks[4]["choices"][0]["finish_reason"], "length");
    // thinking is on (effort high) and the stub never writes </think>: everything is reasoning
    let part = |c: &Value, k: &str| c["choices"][0]["delta"][k].as_str().unwrap_or("").to_string();
    let streamed: String = chunks.iter().map(|c| part(c, "reasoning_content")).collect();
    assert!(chunks.iter().all(|c| part(c, "content").is_empty()));
    let msg = &v["choices"][0]["message"];
    assert_eq!(msg["content"], "");
    assert_eq!(streamed.trim(), msg["reasoning_content"].as_str().unwrap());
    let usage: Value = serde_json::from_str(data[5]).unwrap();
    assert_eq!(usage["choices"], json!([]));
    assert_eq!(usage["usage"]["prompt_tokens"], n);
    assert_eq!(usage["usage"]["completion_tokens"], 4);

    // a different image is encoded
    let (st, _) = post(
        &app,
        json!({"messages": image_msg(&png_url(448, 448, 5)), "max_tokens": 1}),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(encodes.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn text_chat_and_thinking_settings() {
    let (app, encodes) = app(true);
    let msgs = json!([{"role": "user", "content": "hi"}]);
    let (st, out) = post(&app, json!({"messages": msgs, "max_tokens": 2})).await;
    assert_eq!(st, StatusCode::OK, "{out}");
    let v: Value = serde_json::from_str(&out).unwrap();
    let on = v["usage"]["prompt_tokens"].as_u64().unwrap();
    // text rows have equal positions on all axes: next token = position + 1
    assert_eq!(encodes.load(Ordering::SeqCst), 0);
    let (_, out) = post(
        &app,
        json!({"messages": msgs, "max_tokens": 2, "chat_template_kwargs": {"enable_thinking": false}}),
    )
    .await;
    let v: Value = serde_json::from_str(&out).unwrap();
    // "off" instead of "high" in the system turn (-1 byte) and "</think>" after "<think>" (+8 bytes)
    assert_eq!(v["usage"]["prompt_tokens"].as_u64().unwrap(), on - 1 + 8);
    let (st, _) = post(
        &app,
        json!({"messages": msgs, "chat_template_kwargs": {"enable_thinking": false}, "reasoning_effort": "low"}),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    // no max_tokens: the rest of the context
    let (st, out) = post(&app, json!({"messages": msgs})).await;
    assert_eq!(st, StatusCode::OK);
    let v: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["usage"]["total_tokens"], 512);
}

#[tokio::test]
async fn bad_requests_are_400() {
    let (app, encodes) = app(true);
    for (url, why) in [
        ("https://example.com/cat.png".to_string(), "data: urls"),
        ("data:image/png;base64,AAAA".to_string(), "image 0"),
        (png_url(300, 200, 1), "patches"),
    ] {
        let (st, out) = post(&app, json!({"messages": image_msg(&url), "max_tokens": 2})).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{out}");
        assert!(out.contains(why), "{out}");
    }
    let url = png_url(448, 448, 3);
    let (st, _) = post(&app, json!({"messages": image_msg(&url), "temperature": 0.5})).await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    let (st, out) = post(&app, json!({"messages": image_msg(&url), "max_tokens": 400})).await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    assert!(out.contains("max_model_len"), "{out}");
    let (st, _) = post(&app, json!({"messages": [{"role": "tool", "content": "x"}]})).await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    assert_eq!(encodes.load(Ordering::SeqCst), 0);
    // a model without a chat format (not Qwen4) has no chat route
    let (app, _) = app_no_chat();
    let (st, _) = post(&app, json!({"messages": [{"role": "user", "content": "hi"}]})).await;
    assert_eq!(st, StatusCode::NOT_FOUND);
}

fn app(mm: bool) -> (axum::Router, Arc<AtomicUsize>) {
    app_with(true, mm)
}

#[tokio::test]
async fn text_only_qwen4_manifest_serves_text_chat_and_rejects_images() {
    let (app, encodes) = app(false);
    let msgs = json!([{"role": "user", "content": "hi"}]);
    let (st, out) = post(
        &app,
        json!({"messages": msgs, "max_tokens": 3, "return_token_ids": true}),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{out}");
    let v: Value = serde_json::from_str(&out).unwrap();
    let want = render_chat(
        &TOK,
        &[Msg {
            role: "user".into(),
            parts: vec![Part::Text("hi".into())],
            reasoning: None,
        }],
        "high",
        &[],
        None,
    )
    .unwrap()
    .len();
    assert_eq!(v["usage"]["prompt_tokens"], want);
    // plain positions: next token = position + 1
    let n = want as i32;
    assert_eq!(v["choices"][0]["token_ids"], json!([n, n + 1, n + 2]));
    let (st, out) = post(
        &app,
        json!({"messages": image_msg(&png_url(448, 448, 3)), "max_tokens": 2}),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{out}");
    assert!(out.contains("the deployed manifest has no vision encoder"), "{out}");
    assert_eq!(encodes.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn image_model_without_its_encoder_rejects_images() {
    // manifest `mm` but no `vision` section: encoder_patches is empty
    let mut spec = MmSpec::qwen4(1024);
    spec.encoder_patches.clear();
    let err = usmith_serve::mm::prepare_image(
        &base64::engine::general_purpose::STANDARD
            .decode(png_url(448, 448, 3).split_once(',').unwrap().1)
            .unwrap(),
        &spec,
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("the deployed manifest has no vision encoder"),
        "{err}"
    );
}

fn app_no_chat() -> (axum::Router, Arc<AtomicUsize>) {
    app_with(false, false)
}

#[test]
fn qwen4_manifests_have_the_qwen4_chat_format() {
    use usmith_serve::config::chat_format;
    assert_eq!(chat_format(Some("qwen4_moe"), false).as_deref(), Some("qwen4"));
    assert_eq!(chat_format(None, true).as_deref(), Some("qwen4"));
    assert_eq!(chat_format(Some("qwen3"), false), None);
}

#[test]
fn reasoning_splits_at_the_first_think_end() {
    use usmith_serve::server::split_reasoning;
    let (r, c) = split_reasoning("A red sign.\n</think>\n\nIt is a stop sign. </think>");
    assert_eq!((r.as_str(), c.as_str()), ("A red sign.", "It is a stop sign. </think>"));
    assert_eq!(
        split_reasoning("still thinking"),
        ("still thinking".into(), String::new())
    );
}

/// Bytes, with `</think>` as the special token `think` (decoded to nothing, as HF does).
struct ThinkTok {
    think: i32,
}
impl Tokenizer for ThinkTok {
    fn encode(&self, t: &str) -> anyhow::Result<Vec<i32>> {
        TOK.encode(t)
    }
    fn decode(&self, ids: &[i32]) -> anyhow::Result<String> {
        let kept: Vec<i32> = ids.iter().copied().filter(|&i| i != self.think).collect();
        TOK.decode(&kept)
    }
    fn token_id(&self, t: &str) -> Option<i32> {
        (t == "</think>").then_some(self.think)
    }
}

#[tokio::test]
async fn the_think_end_token_splits_reasoning_and_content() {
    let msgs = json!([{"role": "user", "content": "hi"}]);
    let n = render_chat(
        &TOK,
        &[Msg {
            role: "user".into(),
            parts: vec![Part::Text("hi".into())],
            reasoning: None,
        }],
        "high",
        &[],
        None,
    )
    .unwrap()
    .len() as i32;
    // outputs are n, n+1, n+2, n+3 (plain positions); n+1 is </think>
    let (app, _) = app_tok(true, false, Arc::new(ThinkTok { think: n + 1 }));
    let (st, out) = post(&app, json!({"messages": msgs, "max_tokens": 4})).await;
    assert_eq!(st, StatusCode::OK, "{out}");
    let v: Value = serde_json::from_str(&out).unwrap();
    let m = &v["choices"][0]["message"];
    assert_eq!(m["reasoning_content"], TOK.decode(&[n]).unwrap());
    assert_eq!(m["content"], TOK.decode(&[n + 2, n + 3]).unwrap());
    let (_, out) = post(&app, json!({"messages": msgs, "max_tokens": 4, "stream": true})).await;
    let chunks: Vec<Value> = out
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .map(|d| serde_json::from_str(d).unwrap())
        .collect();
    let part = |k: &str| -> String {
        chunks
            .iter()
            .map(|c| c["choices"][0]["delta"][k].as_str().unwrap_or("").to_string())
            .collect()
    };
    assert_eq!(part("reasoning_content"), TOK.decode(&[n]).unwrap());
    assert_eq!(part("content"), TOK.decode(&[n + 2, n + 3]).unwrap());
    // thinking off: all content
    let (_, out) = post(
        &app,
        json!({"messages": msgs, "max_tokens": 2, "reasoning_effort": "off"}),
    )
    .await;
    let v: Value = serde_json::from_str(&out).unwrap();
    assert!(v["choices"][0]["message"].get("reasoning_content").is_none());
}
