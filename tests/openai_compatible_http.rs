//! Uji end-to-end: Agent → provider openai-compatible → server HTTP lokal (SSE palsu).

use std::sync::{Arc, Mutex};

use sontoloyo::{Agent, AgentConfig, AgentEvent, AgentRunStatus, ProviderErrorClass};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

/// Jalankan server satu-koneksi yang membalas `status` + `body`, dan
/// kembalikan (base_url, request mentah yang diterima).
async fn serve_once(
    status: &'static str,
    content_type: &'static str,
    body: String,
) -> (String, Arc<Mutex<String>>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let captured = Arc::new(Mutex::new(String::new()));
    let sink = captured.clone();
    tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut buf = Vec::new();
        let mut chunk = [0u8; 4096];
        // Baca header + body (sesuai Content-Length).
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
        *sink.lock().unwrap() = String::from_utf8_lossy(&buf).to_string();
        let response = format!(
            "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        socket.write_all(response.as_bytes()).await.unwrap();
        socket.shutdown().await.ok();
    });
    (format!("http://{addr}/v1/"), captured)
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
    let (base_url, captured) = serve_once("200 OK", "text/event-stream", body).await;

    let mut agent = Agent::new(AgentConfig {
        provider_id: "openai-compatible".into(),
        model_id: "test-model".into(),
        api_key: Some("sk-test".into()),
        base_url: Some(base_url),
        system_prompt: Some("Kamu ringkas.".into()),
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

    let request = captured.lock().unwrap().clone();
    assert!(
        request.starts_with("POST /v1/chat/completions "),
        "{request}"
    );
    assert!(
        request
            .to_ascii_lowercase()
            .contains("authorization: bearer sk-test")
    );
    assert!(request.contains(r#""model":"test-model""#));
    assert!(request.contains(r#""stream":true"#));
    assert!(
        request.contains(r#"{"content":"Kamu ringkas.","role":"system"}"#)
            || request.contains(r#"{"role":"system","content":"Kamu ringkas."}"#)
    );
}

#[tokio::test]
async fn http_401_fails_with_auth_class() {
    let (base_url, _) = serve_once(
        "401 Unauthorized",
        "application/json",
        r#"{"error":{"message":"invalid api key"}}"#.into(),
    )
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

    let result = agent.run("Hai").await;
    assert_eq!(result.status, AgentRunStatus::Failed);
    assert!(result.error.unwrap().contains("invalid api key"));
    assert_eq!(*class.lock().unwrap(), Some(ProviderErrorClass::Auth));
}
