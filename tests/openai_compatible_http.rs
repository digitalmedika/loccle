//! End-to-end tests: Agent -> openai-compatible provider -> local mock HTTP SSE server.

use std::convert::Infallible;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde::Deserialize;
use serde_json::{Value, json};
use loccle::{
    Agent, AgentConfig, AgentEvent, AgentMessage, AgentPrepareTurnResult, AgentRunStatus,
    AgentRuntimeHooks, ProviderErrorClass, create_tool, prepare_turn_handler,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

/// Start a local server that serves `responses.len()` sequential requests on one port,
/// returning `(base_url, captured raw HTTP requests)`.
async fn serve_sequence(
    responses: Vec<(&'static str, &'static str, String)>,
) -> (String, Arc<Mutex<Vec<String>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let captured = Arc::new(Mutex::new(Vec::new()));
    let sink = captured.clone();
    tokio::spawn(async move {
        for (status, content_type, body) in responses {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut buf = Vec::new();
            let mut chunk = [0u8; 4096];
            loop {
                let n = socket.read(&mut chunk).await.unwrap();
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&chunk[..n]);
                let text = String::from_utf8_lossy(&buf);
                if let Some(header_end) = text.find("\r\n\r\n") {
                    let len = text[..header_end]
                        .lines()
                        .find_map(|l| {
                            let l = l.to_ascii_lowercase();
                            l.strip_prefix("content-length:")
                                .map(|v| v.trim().parse::<usize>().unwrap())
                        })
                        .unwrap_or(0);
                    if buf.len() >= header_end + 4 + len {
                        break;
                    }
                }
            }
            sink.lock()
                .unwrap()
                .push(String::from_utf8_lossy(&buf).to_string());
            let response = format!(
                "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nX-Request-ID: req_mock_42\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            socket.write_all(response.as_bytes()).await.unwrap();
            socket.shutdown().await.ok();
        }
    });
    (format!("http://{addr}/v1/"), captured)
}

fn extract_json_body(raw_http_request: &str) -> Value {
    let (_, body) = raw_http_request.split_once("\r\n\r\n").unwrap();
    serde_json::from_str(body).unwrap()
}

fn sse(chunks: &[&str]) -> String {
    chunks.iter().map(|c| format!("data: {c}\n\n")).collect()
}

#[tokio::test]
async fn streams_text_from_openai_compatible_server() {
    let body = sse(&[
        r#"{"choices":[{"delta":{"role":"assistant","content":"Halo"}}]}"#,
        r#"{"choices":[{"delta":{"content":" dari Rust"}}]}"#,
        r#"{"choices":[{"delta":{},"finish_reason":"stop"}]}"#,
        r#"{"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":4}}"#,
        "[DONE]",
    ]);
    let (base_url, captured) = serve_sequence(vec![("200 OK", "text/event-stream", body)]).await;

    let seen_req_id = Arc::new(Mutex::new(None));
    let req_id_sink = seen_req_id.clone();
    let hooks = AgentRuntimeHooks::new().on_after_model(move |ctx| {
        let req_id_sink = req_id_sink.clone();
        async move {
            *req_id_sink.lock().unwrap() = ctx.request_id;
            None
        }
    });

    let mut agent = Agent::new(AgentConfig {
        provider_id: "openai-compatible".into(),
        model_id: "test-model".into(),
        api_key: Some("sk-test".into()),
        base_url: Some(base_url),
        system_prompt: Some("Be concise.".into()),
        hooks: Some(hooks),
        ..Default::default()
    })
    .unwrap();

    let deltas = Arc::new(Mutex::new(Vec::new()));
    let sink = deltas.clone();
    agent.subscribe(move |e| {
        if let AgentEvent::AssistantTextDelta { text, .. } = e {
            sink.lock().unwrap().push(text.clone());
        }
    });

    let result = agent.run("Hai").await;
    assert_eq!(
        result.status,
        AgentRunStatus::Completed,
        "{:?}",
        result.error
    );
    assert_eq!(result.output_text, "Halo dari Rust");
    assert_eq!(result.usage.input_tokens, 12);
    assert_eq!(result.usage.output_tokens, 4);
    assert_eq!(*deltas.lock().unwrap(), vec!["Halo", " dari Rust"]);

    let request = captured.lock().unwrap()[0].clone();
    assert!(
        request.starts_with("POST /v1/chat/completions "),
        "{request}"
    );
    assert!(
        request
            .to_ascii_lowercase()
            .contains("authorization: bearer sk-test")
    );
    let parsed = extract_json_body(&request);
    assert_eq!(parsed["model"], "test-model");
    assert_eq!(parsed["stream"], true);
    assert_eq!(
        parsed["messages"][0],
        json!({ "role": "system", "content": "Be concise." })
    );
    assert_eq!(
        *seen_req_id.lock().unwrap(),
        Some("req_mock_42".to_string())
    );
}

#[tokio::test]
async fn executes_multi_turn_tool_call_over_http_sse() {
    #[derive(Deserialize)]
    struct CityArg {
        city: String,
    }

    let turn1 = sse(&[
        r#"{"choices":[{"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"call_sby","type":"function","function":{"name":"get_weather","arguments":"{\"ci"}}]}}]}"#,
        r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"ty\":\"Surabaya\"}"}}]}}]}"#,
        r#"{"choices":[{"delta":{},"finish_reason":"tool_calls"}]}"#,
        r#"{"choices":[],"usage":{"prompt_tokens":20,"completion_tokens":8}}"#,
        "[DONE]",
    ]);
    let turn2 = sse(&[
        r#"{"choices":[{"delta":{"role":"assistant","content":"Suhu Surabaya 34C."}}]}"#,
        r#"{"choices":[{"delta":{},"finish_reason":"stop"}]}"#,
        r#"{"choices":[],"usage":{"prompt_tokens":35,"completion_tokens":6}}"#,
        "[DONE]",
    ]);

    let (base_url, captured) = serve_sequence(vec![
        ("200 OK", "text/event-stream", turn1),
        ("200 OK", "text/event-stream", turn2),
    ])
    .await;

    let weather =
        create_tool(
            "get_weather",
            "Ambil cuaca kota",
            json!({
                "properties": { "city": { "type": "string" } },
                "required": ["city"]
            }),
            |arg: CityArg, _| async move {
                Ok::<_, Infallible>(json!({ "city": arg.city, "temp_c": 34 }))
            },
        )
        .arced();

    let mut agent = Agent::new(AgentConfig {
        provider_id: "openai-compatible".into(),
        model_id: "test-model".into(),
        api_key: Some("sk-test".into()),
        base_url: Some(base_url),
        tools: vec![weather],
        ..Default::default()
    })
    .unwrap();

    let result = agent.run("Berapa suhu Surabaya?").await;
    assert_eq!(
        result.status,
        AgentRunStatus::Completed,
        "{:?}",
        result.error
    );
    assert_eq!(result.iterations, 2);
    assert_eq!(result.output_text, "Suhu Surabaya 34C.");
    assert_eq!(result.usage.input_tokens, 55);
    assert_eq!(result.usage.output_tokens, 14);

    let reqs = captured.lock().unwrap();
    assert_eq!(reqs.len(), 2);

    let body1 = extract_json_body(&reqs[0]);
    assert_eq!(body1["tools"][0]["function"]["name"], "get_weather");
    assert_eq!(
        body1["tools"][0]["function"]["parameters"]["type"],
        "object"
    );

    let body2 = extract_json_body(&reqs[1]);
    let msgs = body2["messages"].as_array().unwrap();
    assert_eq!(msgs.len(), 3);
    assert_eq!(msgs[1]["role"], "assistant");
    assert_eq!(msgs[1]["tool_calls"][0]["id"], "call_sby");
    assert_eq!(msgs[2]["role"], "tool");
    assert_eq!(msgs[2]["tool_call_id"], "call_sby");
    assert!(msgs[2]["content"].as_str().unwrap().contains("34"));
}

#[tokio::test]
async fn http_401_fails_with_auth_class() {
    let (base_url, _) = serve_sequence(vec![(
        "401 Unauthorized",
        "application/json",
        r#"{"error":{"message":"invalid api key"}}"#.into(),
    )])
    .await;

    let mut agent = Agent::new(AgentConfig {
        provider_id: "openai-compatible".into(),
        model_id: "test-model".into(),
        base_url: Some(base_url),
        ..Default::default()
    })
    .unwrap();

    let class = Arc::new(Mutex::new(None));
    let sink = class.clone();
    agent.subscribe(move |e| {
        if let AgentEvent::RunFailed { error_class, .. } = e {
            *sink.lock().unwrap() = *error_class;
        }
    });

    let result = agent.run("Hi").await;
    assert_eq!(result.status, AgentRunStatus::Failed);
    assert!(result.error.unwrap().contains("invalid api key"));
    assert_eq!(*class.lock().unwrap(), Some(ProviderErrorClass::Auth));
}

#[tokio::test]
async fn retries_http_503_and_429_then_succeeds() {
    let ok_sse = sse(&[
        r#"{"choices":[{"delta":{"role":"assistant","content":"Resilient OK"}}]}"#,
        r#"{"choices":[{"delta":{},"finish_reason":"stop"}]}"#,
        "[DONE]",
    ]);
    let (base_url, captured) = serve_sequence(vec![
        (
            "503 Service Unavailable",
            "application/json",
            r#"{"error":{"message":"upstream overloaded"}}"#.into(),
        ),
        (
            "429 Too Many Requests",
            "application/json",
            r#"{"error":{"message":"rate limit"}}"#.into(),
        ),
        ("200 OK", "text/event-stream", ok_sse),
    ])
    .await;

    let mut agent = Agent::new(AgentConfig {
        provider_id: "openai-compatible".into(),
        model_id: "test-model".into(),
        base_url: Some(base_url),
        retry_base_delay: Some(Duration::from_millis(5)),
        ..Default::default()
    })
    .unwrap();

    let result = agent.run("Hello").await;
    assert_eq!(
        result.status,
        AgentRunStatus::Completed,
        "{:?}",
        result.error
    );
    assert_eq!(result.output_text, "Resilient OK");
    assert_eq!(captured.lock().unwrap().len(), 3);
}

#[tokio::test]
async fn recovers_from_http_400_context_length_exceeded_via_prepare_turn() {
    let ok_sse = sse(&[
        r#"{"choices":[{"delta":{"role":"assistant","content":"Compacted OK"}}]}"#,
        r#"{"choices":[{"delta":{},"finish_reason":"stop"}]}"#,
        "[DONE]",
    ]);
    let (base_url, captured) = serve_sequence(vec![
        (
            "400 Bad Request",
            "application/json",
            r#"{"error":{"code":"context_length_exceeded","message":"context window exceeded"}}"#
                .into(),
        ),
        ("200 OK", "text/event-stream", ok_sse),
    ])
    .await;

    let prepare = prepare_turn_handler(|ctx| async move {
        if !ctx.overflow_recovery {
            return None;
        }
        Some(AgentPrepareTurnResult {
            messages: Some(vec![AgentMessage::user("short")]),
            system_prompt: None,
        })
    });

    let mut agent = Agent::new(AgentConfig {
        provider_id: "openai-compatible".into(),
        model_id: "test-model".into(),
        base_url: Some(base_url),
        prepare_turn: Some(prepare),
        ..Default::default()
    })
    .unwrap();

    let result = agent
        .run("a very long initial user prompt that triggers context overflow on the first request")
        .await;
    assert_eq!(
        result.status,
        AgentRunStatus::Completed,
        "{:?}",
        result.error
    );
    assert_eq!(result.output_text, "Compacted OK");

    let reqs = captured.lock().unwrap();
    assert_eq!(reqs.len(), 2);
    let body2 = extract_json_body(&reqs[1]);
    assert_eq!(body2["messages"][0]["content"], "short");
}

#[tokio::test]
#[cfg(feature = "core")]
async fn read_files_sends_text_and_a_separate_user_image_over_http() {
    use base64::{Engine, engine::general_purpose::STANDARD};
    use std::fs;

    // A single-pixel GIF; check the exact bytes on the wire.
    const GIF: &str = "R0lGODlhAQABAIAAAAAAAP///ywAAAAAAQABAAACAUwAOw==";
    let dir = std::env::temp_dir().join(format!("loccle-http-read-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    fs::write(dir.join("notes.txt"), "first\nselected\nlast\n").unwrap();
    fs::write(dir.join("pixel.gif"), STANDARD.decode(GIF).unwrap()).unwrap();

    let args =
        json!({"files":[{"path":"notes.txt","start_line":2,"end_line":2},{"path":"pixel.gif"}]});
    let delta = json!({"choices":[{"delta":{"role":"assistant","tool_calls":[{
        "index":0,"id":"call_read","type":"function","function":{"name":"read_files","arguments":args.to_string()}
    }]}}]});
    let (base_url, captured) = serve_sequence(vec![
        (
            "200 OK",
            "text/event-stream",
            sse(&[
                &delta.to_string(),
                r#"{"choices":[{"delta":{},"finish_reason":"tool_calls"}]}"#,
                "[DONE]",
            ]),
        ),
        (
            "200 OK",
            "text/event-stream",
            sse(&[
                r#"{"choices":[{"delta":{"content":"Done"},"finish_reason":"stop"}]}"#,
                "[DONE]",
            ]),
        ),
    ])
    .await;
    let mut agent = Agent::new(AgentConfig {
        provider_id: "openai-compatible".into(),
        model_id: "test-model".into(),
        api_key: Some("sk-test".into()),
        base_url: Some(base_url),
        cwd: Some(dir.clone()),
        tools: vec![loccle::core::read_files_tool().arced()],
        tool_context_metadata: Some(
            [("modelSupportsImages".into(), json!(true))]
                .into_iter()
                .collect(),
        ),
        ..Default::default()
    })
    .unwrap();
    let result = agent.run("Read the notes and image.").await;
    fs::remove_dir_all(dir).unwrap();
    assert_eq!(
        result.status,
        AgentRunStatus::Completed,
        "{:?}",
        result.error
    );
    assert_eq!(result.output_text, "Done");
    let requests = captured.lock().unwrap();
    assert_eq!(requests.len(), 2);
    let body = extract_json_body(&requests[1]);
    let msgs = body["messages"].as_array().unwrap();
    assert_eq!(msgs.len(), 4);
    assert_eq!(msgs[2]["role"], "tool");
    assert_eq!(msgs[2]["tool_call_id"], "call_read");
    let content = msgs[2]["content"].as_str().unwrap();
    assert!(!content.contains(GIF));
    let rows: Value = serde_json::from_str(content).unwrap();
    assert_eq!(rows[0]["result"], "2 | selected");
    assert_eq!(rows[1]["success"], true);
    assert_eq!(msgs[3]["role"], "user");
    assert!(msgs[3]["content"].as_array().unwrap().contains(
        &json!({"type":"image_url","image_url":{"url":format!("data:image/gif;base64,{GIF}")}})
    ));
}
