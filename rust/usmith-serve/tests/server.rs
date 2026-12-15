//! HTTP API tests against a fake executor (no Python, no device).

use std::sync::{Arc, Mutex, mpsc};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use tower::ServiceExt;

use usmith_serve::config::Layout;
use usmith_serve::engine::{Cmd, Engine};
use usmith_serve::executor::{Executor, Phase, StepInputs};
use usmith_serve::server::{AppState, router};
use usmith_serve::tokenizer::ByteTokenizer;

/// next token = position + 1 (so outputs are predictable)
struct Counter;
impl Executor for Counter {
    fn run(&mut self, phase: Phase, bucket: usize, i: &StepInputs) -> anyhow::Result<Vec<i32>> {
        Ok(match phase {
            Phase::Prefill => vec![i.positions[bucket - 1] + 1],
            Phase::Decode => i.positions.iter().map(|p| p + 1).collect(),
            Phase::Mixed => {
                let c = i.tokens.len() - bucket;
                let last = (i.seq_lens.unwrap()[0] - i.positions[0] - 1) as usize;
                std::iter::once(last)
                    .chain(c..c + bucket)
                    .map(|k| i.positions[k] + 1)
                    .collect()
            }
        })
    }
}

fn app() -> (axum::Router, mpsc::Sender<Cmd>) {
    let lay = Layout {
        page_size: 4,
        num_pages: 64,
        max_pages_per_seq: 8,
    };
    let e = Engine::new(Box::new(Counter), lay.clone(), vec![1, 2, 4], vec![4, 8], None, vec![]);
    let log = e.log.clone();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || e.serve(rx));
    let state = AppState {
        tx: Arc::new(Mutex::new(tx.clone())),
        layout: lay,
        log,
        tokenizer: Arc::new(ByteTokenizer { vocab: 512 }),
        model_name: "usmith".into(),
        chat: false,
        mm: None,
    };
    (router(state), tx)
}

async fn post(app: &axum::Router, body: serde_json::Value) -> (StatusCode, String) {
    let req = Request::post("/v1/completions")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}

#[tokio::test]
async fn completion_non_streaming() {
    let (app, _tx) = app();
    let (st, body) = post(&app, serde_json::json!({"prompt": [7, 8, 9], "max_tokens": 4})).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    let v: serde_json::Value = serde_json::from_str(&body).unwrap();
    // positions 2 (last prompt row), then 3, 4, 5 -> tokens 3, 4, 5, 6 -> chr(32+t)
    assert_eq!(v["choices"][0]["text"], "#$%&");
    assert_eq!(v["usage"]["completion_tokens"], 4);
    assert_eq!(v["usage"]["prompt_tokens"], 3);
    assert!(v["choices"][0].get("token_ids").is_none());
    let (_, body) = post(
        &app,
        serde_json::json!({"prompt": [7, 8, 9], "max_tokens": 4, "return_token_ids": true}),
    )
    .await;
    let v: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["choices"][0]["token_ids"], serde_json::json!([3, 4, 5, 6]));
}

#[tokio::test]
async fn completion_streaming_ends_with_usage_and_done() {
    let (app, _tx) = app();
    let req = serde_json::json!({"prompt": "ab", "max_tokens": 3, "stream": true,
                                 "stream_options": {"include_usage": true}});
    let (st, body) = post(&app, req).await;
    assert_eq!(st, StatusCode::OK);
    let data: Vec<&str> = body.lines().filter_map(|l| l.strip_prefix("data: ")).collect();
    // 3 token chunks, finish_reason chunk, usage chunk, [DONE]
    assert_eq!(data.len(), 3 + 3, "{body}");
    assert_eq!(*data.last().unwrap(), "[DONE]");
    let fin: serde_json::Value = serde_json::from_str(data[3]).unwrap();
    assert_eq!(fin["choices"][0]["finish_reason"], "length");
    assert!(fin.get("usage").is_none(), "{fin}");
    // vllm bench reads usage only from a chunk without choices
    let usage: serde_json::Value = serde_json::from_str(data[4]).unwrap();
    assert_eq!(usage["choices"], serde_json::json!([]));
    assert_eq!(usage["usage"]["completion_tokens"], 3);
    assert_eq!(usage["usage"]["prompt_tokens"], 2);
    // streamed text equals the non-streaming text
    let streamed: String = data[..4]
        .iter()
        .map(|d| {
            serde_json::from_str::<serde_json::Value>(d).unwrap()["choices"][0]["text"]
                .as_str()
                .unwrap()
                .to_string()
        })
        .collect();
    let (_, whole) = post(&app, serde_json::json!({"prompt": "ab", "max_tokens": 3})).await;
    let whole: serde_json::Value = serde_json::from_str(&whole).unwrap();
    assert_eq!(streamed, whole["choices"][0]["text"].as_str().unwrap());
}

#[tokio::test]
async fn completion_streaming_without_include_usage_has_no_usage_chunk() {
    let (app, _tx) = app();
    let (_, body) = post(
        &app,
        serde_json::json!({"prompt": "ab", "max_tokens": 3, "stream": true}),
    )
    .await;
    let data: Vec<&str> = body.lines().filter_map(|l| l.strip_prefix("data: ")).collect();
    assert_eq!(data.len(), 3 + 2, "{body}"); // 3 tokens, finish_reason chunk, [DONE]
    assert!(!body.contains("\"usage\""), "{body}");
}

#[tokio::test]
async fn rejects_sampling_and_oversized_requests() {
    let (app, _tx) = app();
    let (st, _) = post(&app, serde_json::json!({"prompt": [1], "temperature": 0.7})).await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    let (st, body) = post(&app, serde_json::json!({"prompt": [1], "max_tokens": 64})).await;
    assert_eq!(st, StatusCode::BAD_REQUEST); // 65 > 4*8
    assert!(body.contains("max_model_len"));
}

#[tokio::test]
async fn health_and_stats() {
    let (app, _tx) = app();
    let _ = post(&app, serde_json::json!({"prompt": [1, 2], "max_tokens": 2})).await;
    let resp = app
        .clone()
        .oneshot(Request::get("/stats").body(Body::empty()).unwrap())
        .await
        .unwrap();
    let v: serde_json::Value = serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(v["prefill"]["steps"], 1);
    assert_eq!(v["decode"]["steps"], 1);
    let resp = app
        .clone()
        .oneshot(Request::get("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
}
