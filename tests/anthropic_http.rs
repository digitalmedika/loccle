//! Native Anthropic Messages API tests against a local SSE server.

use std::convert::Infallible;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::StreamExt;
use loccle::{
    Agent, AgentConfig, AgentEvent, AgentMessage, AgentModelEvent, AgentModelFinishReason,
    AgentModelRequest, AgentRunStatus, ModelTool, ProviderConfig, ProviderErrorClass,
    ToolExecutionMode, WebSearchModelTool, WebSearchUserLocation, create_model, create_tool,
};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpListener;
use tokio::task::JoinHandle;
use tokio::time::timeout;

async fn serve(
    responses: Vec<(&'static str, &'static str, String)>,
) -> (String, JoinHandle<Vec<(String, Value)>>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base_url = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        let mut requests = Vec::new();
        for (status, content_type, body) in responses {
            let (socket, _) = listener.accept().await.unwrap();
            let mut socket = BufReader::new(socket);
            let mut headers = String::new();
            loop {
                assert_ne!(socket.read_line(&mut headers).await.unwrap(), 0);
                if headers.ends_with("\r\n\r\n") {
                    break;
                }
            }
            let length = headers
                .to_ascii_lowercase()
                .lines()
                .find_map(|line| line.strip_prefix("content-length:")?.trim().parse().ok())
                .unwrap();
            let mut input = vec![0; length];
            socket.read_exact(&mut input).await.unwrap();
            requests.push((headers, serde_json::from_slice(&input).unwrap()));
            let reply = format!(
                "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nRequest-Id: req_anthropic\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            let socket = socket.get_mut();
            socket.write_all(reply.as_bytes()).await.unwrap();
            for chunk in body.as_bytes().chunks(31) {
                socket.write_all(chunk).await.unwrap();
            }
        }
        requests
    });
    (base_url, server)
}

fn sse(events: &[Value]) -> (&'static str, &'static str, String) {
    let body = events
        .iter()
        .map(|event| {
            format!(
                "event: {}\r\ndata: {event}\r\n\r\n",
                event["type"].as_str().unwrap()
            )
        })
        .collect();
    ("200 OK", "text/event-stream", body)
}

#[tokio::test]
async fn round_trips_parallel_tools_images_and_usage() {
    let (base_url, server) = serve(vec![
        sse(&[
            json!({"type":"message_start","message":{"usage":{"input_tokens":10,"output_tokens":1,"cache_read_input_tokens":12,"cache_creation_input_tokens":3}}}),
            json!({"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_a","name":"lookup","input":{}}}),
            json!({"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"value\":"}}),
            json!({"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"41}"}}),
            json!({"type":"content_block_stop","index":0}),
            json!({"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_b","name":"lookup","input":{}}}),
            json!({"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"value\":42}"}}),
            json!({"type":"content_block_stop","index":1}),
            json!({"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":7}}),
            json!({"type":"message_stop"}),
        ]),
        sse(&[
            json!({"type":"message_start","message":{"usage":{"input_tokens":20,"output_tokens":1}}}),
            json!({"type":"ping"}),
            json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":"Selesai"}}),
            json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"."}}),
            json!({"type":"content_block_stop","index":0}),
            json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":4}}),
            json!({"type":"message_stop"}),
        ]),
    ]).await;
    #[derive(Deserialize)]
    struct Lookup {
        value: u32,
    }
    let tool = create_tool(
        "lookup",
        "Return an image with its label",
        json!({"type":"object","properties":{"value":{"type":"integer"}},"required":["value"]}),
        |input: Lookup, _| async move {
            Ok::<_, Infallible>(json!([
                {"type":"text","text":input.value.to_string()},
                {"type":"image","mediaType":"image/png","data":"dGVzdA=="},
            ]))
        },
    )
    .arced();
    let mut agent = Agent::new(AgentConfig {
        provider_id: "anthropic".into(),
        model_id: "claude-test".into(),
        base_url: Some(format!("{base_url}/v1/")),
        api_key: Some("test-key".into()),
        system_prompt: Some("Be concise.".into()),
        model_options: serde_json::Map::from_iter([("max_tokens".into(), json!(1024))]),
        tool_execution: ToolExecutionMode::Parallel,
        tools: vec![tool],
        ..Default::default()
    })
    .unwrap();
    let result = timeout(Duration::from_secs(5), agent.run("Mulai."))
        .await
        .unwrap();
    assert_eq!(
        result.status,
        AgentRunStatus::Completed,
        "{:?}",
        result.error
    );
    assert_eq!(result.output_text, "Selesai.");
    assert_eq!(result.usage.input_tokens, 45);
    assert_eq!(result.usage.output_tokens, 11);
    assert_eq!(result.usage.cache_read_tokens, 12);
    assert_eq!(result.usage.cache_write_tokens, 3);

    let requests = server.await.unwrap();
    let (head, first) = &requests[0];
    let head = head.to_ascii_lowercase();
    assert!(head.starts_with("post /v1/messages "));
    assert!(head.contains("\r\nx-api-key: test-key\r\n"));
    assert!(head.contains("\r\nanthropic-version: 2023-06-01\r\n"));
    assert_eq!(first["model"], "claude-test");
    assert_eq!(first["stream"], true);
    assert_eq!(first["system"], "Be concise.");
    assert_eq!(first["max_tokens"], 1024);
    assert_eq!(first["tools"][0]["input_schema"]["type"], "object");
    let messages = requests[1].1["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 3);
    let results = &messages[2]["content"];
    for (index, (id, value)) in [("toolu_a", 41), ("toolu_b", 42)].into_iter().enumerate() {
        assert_eq!(
            messages[1]["content"][index],
            json!({"type":"tool_use","id":id,"name":"lookup","input":{"value":value}})
        );
        assert_eq!(results[index]["type"], "tool_result");
        assert_eq!(results[index]["tool_use_id"], id);
        assert_eq!(results[index]["is_error"], false);
        let content = &results[index]["content"];
        assert!(
            content[0]["text"]
                .as_str()
                .unwrap()
                .contains(&value.to_string())
        );
        assert!(!content[0]["text"].as_str().unwrap().contains("dGVzdA=="));
        assert_eq!(
            content[1]["source"],
            json!({"type":"base64","media_type":"image/png","data":"dGVzdA=="})
        );
    }
}

#[tokio::test]
async fn surfaces_http_errors_stream_errors_and_premature_eof() {
    let (base_url, server) = serve(vec![
        ("401 Unauthorized", "application/json", r#"{"type":"error","error":{"type":"authentication_error","message":"invalid API key"}}"#.into()),
        sse(&[json!({"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}})]),
        sse(&[json!({"type":"ping"})]),
    ]).await;
    let model = create_model(ProviderConfig {
        provider_id: "anthropic".into(),
        model_id: "claude-test".into(),
        base_url: Some(base_url),
        headers: [("anthropic-version".into(), "test-version".into())].into(),
        ..Default::default()
    })
    .unwrap();
    for (expected_class, retryable, message) in [
        (ProviderErrorClass::Auth, false, "invalid API key"),
        (ProviderErrorClass::Unknown, true, "Overloaded"),
        (ProviderErrorClass::Unknown, true, "before message_stop"),
    ] {
        let events: Vec<_> = timeout(
            Duration::from_secs(5),
            model
                .stream(AgentModelRequest {
                    messages: vec![AgentMessage::user("Hello")],
                    ..Default::default()
                })
                .collect(),
        )
        .await
        .unwrap();
        assert!(
            matches!(events.as_slice(), [AgentModelEvent::Finish {
            reason: AgentModelFinishReason::Error, request_id: Some(id), error: Some(error),
            error_class: Some(class), error_retryable: Some(retry),
        }] if id == "req_anthropic" && error.contains(message) && *class == expected_class && *retry == retryable),
            "{events:?}"
        );
    }
    let requests = server.await.unwrap();
    assert!(requests[0].0.starts_with("POST /v1/messages "));
    assert!(
        requests[0]
            .0
            .contains("\r\nanthropic-version: test-version\r\n")
    );
    assert_eq!(requests[0].1["max_tokens"], 4096);
}

#[tokio::test]
async fn web_search_runs_at_anthropic_and_replays_results_and_citations() {
    let search_result = json!({"type":"web_search_tool_result","tool_use_id":"srvtoolu_a","content":[
        {"type":"web_search_result","url":"https://example.com","title":"Example","encrypted_content":"opaque-result","page_age":null}
    ]});
    let citation = json!({"type":"web_search_result_location","url":"https://example.com",
        "title":"Example","encrypted_index":"opaque-index","cited_text":"A fact."});
    let (base_url, server) = serve(vec![
        sse(&[
            json!({"type":"content_block_start","index":0,"content_block":{"type":"server_tool_use","id":"srvtoolu_a","name":"web_search","input":{}}}),
            json!({"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"query\":"}}),
            json!({"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"\"Rust\"}"}}),
            json!({"type":"content_block_stop","index":0}),
            json!({"type":"message_delta","delta":{"stop_reason":"pause_turn"},"usage":{"input_tokens":10,"output_tokens":2}}),
            json!({"type":"message_stop"}),
        ]),
        sse(&[
            json!({"type":"content_block_start","index":0,"content_block":search_result}),
            json!({"type":"content_block_stop","index":0}),
            json!({"type":"content_block_start","index":1,"content_block":{"type":"text","text":"","citations":[]}}),
            json!({"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"A fact."}}),
            json!({"type":"content_block_delta","index":1,"delta":{"type":"citations_delta","citation":citation}}),
            json!({"type":"content_block_stop","index":1}),
            json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"input_tokens":20,"output_tokens":3}}),
            json!({"type":"message_stop"}),
        ]),
        sse(&[
            json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":"Follow-up."}}),
            json!({"type":"content_block_stop","index":0}),
            json!({"type":"message_delta","delta":{"stop_reason":"end_turn"}}),
            json!({"type":"message_stop"}),
        ]),
    ]).await;
    let mut agent = Agent::new(AgentConfig {
        provider_id: "anthropic".into(),
        model_id: "claude-test".into(),
        base_url: Some(base_url),
        model_tools: vec![ModelTool::WebSearch(WebSearchModelTool {
            max_uses: Some(2),
            allowed_domains: Some(vec!["example.com".into()]),
            user_location: Some(WebSearchUserLocation {
                city: Some("Bandung".into()),
                ..Default::default()
            }),
            ..Default::default()
        })],
        ..Default::default()
    })
    .unwrap();
    let activity = Arc::new(Mutex::new(vec![]));
    let observed = activity.clone();
    agent.subscribe(move |event| match event {
        AgentEvent::ToolStarted { tool_call, .. } => {
            assert_eq!(tool_call.input, json!({"query":"Rust"}));
            assert_eq!(
                tool_call.metadata.as_ref().unwrap()["execution"],
                "provider"
            );
            observed.lock().unwrap().push("started");
        }
        AgentEvent::ToolFinished { message, .. } => {
            assert_eq!(message.tool_results().next().unwrap().is_error, Some(false));
            observed.lock().unwrap().push("finished");
        }
        _ => {}
    });
    let result = timeout(Duration::from_secs(5), agent.run("Search for Rust."))
        .await
        .unwrap();
    assert_eq!(
        result.status,
        AgentRunStatus::Completed,
        "{:?}",
        result.error
    );
    assert_eq!(result.output_text, "A fact.");
    assert_eq!(result.usage.input_tokens, 30);
    assert_eq!(result.iterations, 2);
    assert_eq!(*activity.lock().unwrap(), vec!["started", "finished"]);
    let meta = result.messages.last().unwrap().metadata.as_ref().unwrap();
    assert_eq!(meta["citations"], json!([citation]));
    assert_eq!(meta["modelToolActivities"][0]["execution"], "provider");
    assert!(
        result
            .messages
            .iter()
            .all(|m| m.tool_calls().next().is_none() && m.tool_results().next().is_none())
    );

    let followup = timeout(Duration::from_secs(5), agent.run("Tell me more."))
        .await
        .unwrap();
    assert_eq!(followup.output_text, "Follow-up.");
    let requests = server.await.unwrap();
    assert_eq!(
        requests[0].1["tools"],
        json!([{
            "name":"web_search","type":"web_search_20250305","max_uses":2,
            "allowed_domains":["example.com"],"user_location":{"type":"approximate","city":"Bandung"},
        }])
    );
    let paused = &requests[1].1["messages"][1]["content"];
    assert_eq!(
        paused,
        &json!([{"type":"server_tool_use","name":"web_search","id":"srvtoolu_a","input":{"query":"Rust"}}])
    );
    let replay = &requests[2].1["messages"][1]["content"];
    assert_eq!(replay[0], paused[0]);
    assert_eq!(replay[1], search_result);
    assert_eq!(replay[2]["citations"], json!([citation]));
}

#[tokio::test]
async fn local_tool_keeps_its_name_and_unsupported_provider_reports_error() {
    let search = ModelTool::WebSearch(WebSearchModelTool::default());
    let anthropic = loccle::llms::AnthropicModel::new(
        "http://localhost",
        "claude-test",
        None,
        Default::default(),
    )
    .unwrap();
    let body = anthropic.build_body(&AgentModelRequest {
        model_tools: vec![search.clone()],
        tools: vec![loccle::AgentToolDefinition::new(
            "web_search",
            "Local search",
            json!({"type":"object"}),
        )],
        ..Default::default()
    });
    assert_eq!(
        body["tools"],
        json!([{"name":"web_search","description":"Local search","input_schema":{"type":"object"}}])
    );
    let model = create_model(ProviderConfig {
        provider_id: "openai".into(),
        model_id: "test".into(),
        ..Default::default()
    })
    .unwrap();
    let events: Vec<_> = model
        .stream(AgentModelRequest {
            model_tools: vec![search],
            ..Default::default()
        })
        .collect()
        .await;
    assert!(matches!(events.as_slice(), [AgentModelEvent::Finish {
        reason: AgentModelFinishReason::Error, error: Some(message), error_retryable: Some(false), ..
    }] if message.contains("web_search")));
}
