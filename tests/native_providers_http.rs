//! Native provider wire tests. No provider credentials or network service required.

use std::{convert::Infallible, time::Duration};

use futures::StreamExt;
use loccle::{
    Agent, AgentConfig, AgentModelEvent, AgentModelFinishReason as Finish, AgentModelRequest,
    AgentRunStatus, AgentToolDefinition, ModelTool, ProviderConfig, ProviderErrorClass,
    WebSearchModelTool, create_model, create_tool,
};
use serde_json::{Value, json};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    net::TcpListener,
    task::JoinHandle,
    time::timeout,
};

type Requests = Vec<(String, Value)>;

async fn serve(replies: Vec<(&str, String)>) -> (String, JoinHandle<Requests>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base_url = format!("http://{}", listener.local_addr().unwrap());
    let replies: Vec<_> = replies
        .into_iter()
        .map(|(s, b)| (s.to_owned(), b))
        .collect();
    let server = tokio::spawn(async move {
        let mut requests = Vec::new();
        for (status, body) in replies {
            let mut socket = BufReader::new(listener.accept().await.unwrap().0);
            let mut headers = String::new();
            while !headers.ends_with("\r\n\r\n") {
                assert_ne!(socket.read_line(&mut headers).await.unwrap(), 0);
            }
            let lower = headers.to_ascii_lowercase();
            let length = lower
                .lines()
                .find_map(|line| line.strip_prefix("content-length:")?.trim().parse().ok())
                .unwrap();
            let mut data = vec![0; length];
            socket.read_exact(&mut data).await.unwrap();
            requests.push((lower, serde_json::from_slice(&data).unwrap()));
            let content_type = if status == "200 OK" {
                "text/event-stream"
            } else {
                "application/json"
            };
            let header = format!(
                "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nX-Request-ID: native-test\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            let socket = socket.get_mut();
            socket.write_all(header.as_bytes()).await.unwrap();
            for chunk in body.as_bytes().chunks(29) {
                socket.write_all(chunk).await.unwrap();
            }
        }
        requests
    });
    (base_url, server)
}

fn sse(events: &[Value]) -> (&'static str, String) {
    (
        "200 OK",
        events
            .iter()
            .map(|event| format!("data: {event}\r\n\r\n"))
            .collect(),
    )
}

fn lookup() -> std::sync::Arc<dyn loccle::AgentTool> {
    create_tool(
        "lookup",
        "Returns an image",
        json!({"type":"object", "properties":{"n":{"type":"integer"}}}),
        |input: Value, _| async move {
            assert!(input["n"].is_u64());
            Ok::<_, Infallible>(json!([
                {"type":"text","text":input["n"].to_string()},
                {"type":"image","mediaType":"image/png","data":"AQID"},
            ]))
        },
    )
    .arced()
}

#[tokio::test]
async fn gemini_replays_signed_parallel_calls_and_counts_final_usage() {
    let signed = json!({"functionCall":{"name":"lookup","args":{"n":1},"id":"g1"},"thoughtSignature":"c2ln"});
    let unsigned = json!({"functionCall":{"name":"lookup","args":{"n":2}}});
    let thought = json!({"text":"Check both.","thought":true});
    let (base_url, server) = serve(vec![
        sse(&[
            json!({"candidates":[{"content":{"role":"model","parts":[thought,signed]}}],"usageMetadata":{"promptTokenCount":10}}),
            json!({"candidates":[{"content":{"role":"model","parts":[unsigned]},"finishReason":"STOP"}]}),
            json!({"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":3,"thoughtsTokenCount":5,"cachedContentTokenCount":2}}),
        ]),
        sse(&[
            json!({"candidates":[{"content":{"role":"model","parts":[{"text":"Sé"}]}}]}),
            json!({"candidates":[{"content":{"role":"model","parts":[{"text":"lesai."}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":15,"candidatesTokenCount":4}}),
        ]),
    ]).await;
    let mut agent = Agent::new(AgentConfig {
        provider_id: "gemini".into(),
        model_id: "models/gemini-test".into(),
        base_url: Some(base_url),
        api_key: Some("test-key".into()),
        system_prompt: Some("Be concise.".into()),
        tools: vec![lookup()],
        model_options: [(
            "generationConfig".into(),
            json!({"maxOutputTokens":1024,"thinkingConfig":{"includeThoughts":true}}),
        )]
        .into_iter()
        .collect(),
        ..Default::default()
    })
    .unwrap();
    let result = timeout(Duration::from_secs(5), agent.run("Start"))
        .await
        .unwrap();
    assert_eq!(
        result.status,
        AgentRunStatus::Completed,
        "{:?}",
        result.error
    );
    assert_eq!(result.output_text, "Sélesai.");
    assert_eq!(result.usage.input_tokens, 25);
    assert_eq!(result.usage.output_tokens, 12);
    assert_eq!(result.usage.cache_read_tokens, 2);
    assert_eq!(result.usage.reasoning_token_count, Some(5));
    let requests = server.await.unwrap();
    let (head, first) = &requests[0];
    assert!(head.starts_with("post /v1beta/models/gemini-test:streamgeneratecontent?alt=sse "));
    assert!(head.contains("\r\nx-goog-api-key: test-key\r\n"));
    assert_eq!(
        first["systemInstruction"]["parts"][0]["text"],
        "Be concise."
    );
    assert_eq!(first["generationConfig"]["maxOutputTokens"], 1024);
    assert_eq!(
        first["tools"][0]["functionDeclarations"][0]["parametersJsonSchema"]["type"],
        "object"
    );
    let turns = &requests[1].1["contents"];
    assert_eq!(
        turns[1],
        json!({"role":"model","parts":[thought,signed,unsigned]})
    );
    let replies = &turns[2]["parts"];
    assert_eq!(replies[0]["functionResponse"]["id"], "g1");
    assert_eq!(replies[1]["functionResponse"]["name"], "lookup");
    assert!(replies[1]["functionResponse"].get("id").is_none());
    assert!(!replies[0].to_string().contains("AQID"));
    assert_eq!(
        replies[2]["inlineData"],
        json!({"mimeType":"image/png","data":"AQID"})
    );
}

#[tokio::test]
async fn responses_replays_encrypted_reasoning_and_uses_call_id_for_tool_output() {
    let reasoning = json!({"type":"reasoning","id":"rs_1","encrypted_content":"blob","summary":[{"type":"summary_text","text":"Look up."}]});
    let call = json!({"type":"function_call","id":"fc_1","call_id":"call_1","name":"lookup","arguments":"{\"n\":3}","status":"completed"});
    let message = json!({"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"Done.","annotations":[]}]});
    let (base_url, server) = serve(vec![
        sse(&[
            json!({"type":"response.reasoning_summary_text.delta","output_index":0,"summary_index":0,"delta":"Look up."}),
            json!({"type":"response.output_item.added","output_index":1,"item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"lookup","arguments":""}}),
            json!({"type":"response.function_call_arguments.delta","output_index":1,"delta":"{\"n\":"}),
            json!({"type":"response.function_call_arguments.delta","output_index":1,"delta":"3}"}),
            json!({"type":"response.output_item.done","output_index":1,"item":call}),
            json!({"type":"response.completed","response":{"output":[reasoning,call],"usage":{"input_tokens":12,"output_tokens":8,"input_tokens_details":{"cached_tokens":4},"output_tokens_details":{"reasoning_tokens":3}}}}),
        ]),
        sse(&[
            json!({"type":"response.output_text.delta","output_index":0,"content_index":0,"delta":"Done."}),
            json!({"type":"response.output_text.done","output_index":0,"content_index":0,"text":"Done."}),
            json!({"type":"response.completed","response":{"output":[message],"usage":{"input_tokens":15,"output_tokens":2}}}),
        ]),
    ]).await;
    let mut agent = Agent::new(AgentConfig {
        provider_id: "openai-native".into(),
        model_id: "gpt-test".into(),
        base_url: Some(format!("{base_url}/v1/")),
        api_key: Some("test-key".into()),
        system_prompt: Some("Be concise.".into()),
        tools: vec![lookup()],
        model_options: [
            ("max_output_tokens".into(), json!(1024)),
            ("reasoning".into(), json!({"effort":"low"})),
        ]
        .into_iter()
        .collect(),
        ..Default::default()
    })
    .unwrap();
    let result = timeout(Duration::from_secs(5), agent.run("Start"))
        .await
        .unwrap();
    assert_eq!(
        result.status,
        AgentRunStatus::Completed,
        "{:?}",
        result.error
    );
    assert_eq!(result.output_text, "Done.");
    assert_eq!(result.usage.input_tokens, 27);
    assert_eq!(result.usage.output_tokens, 10);
    assert_eq!(result.usage.cache_read_tokens, 4);
    assert_eq!(result.usage.reasoning_token_count, Some(3));
    let requests = server.await.unwrap();
    let (head, first) = &requests[0];
    assert!(head.starts_with("post /v1/responses "));
    assert!(head.contains("\r\nauthorization: bearer test-key\r\n"));
    assert_eq!(first["model"], "gpt-test");
    assert_eq!(first["instructions"], "Be concise.");
    assert_eq!(first["stream"], true);
    assert_eq!(first["store"], false);
    assert_eq!(first["reasoning"], json!({"effort":"low"}));
    assert_eq!(first["tools"][0]["type"], "function");
    let items = &requests[1].1["input"];
    assert_eq!(items[1], reasoning);
    assert_eq!(items[2], call);
    assert_eq!(items[3]["type"], "function_call_output");
    assert_eq!(items[3]["call_id"], "call_1");
    assert!(!items[3]["output"][0].to_string().contains("AQID"));
    assert_eq!(
        items[3]["output"][1]["image_url"],
        "data:image/png;base64,AQID"
    );
}

#[tokio::test]
async fn native_streams_map_failures_and_incomplete_turns() {
    for (provider, body, reason, class, retryable) in [
        (
            "gemini",
            (
                "403 Forbidden",
                json!({"error":{"message":"Denied"}}).to_string(),
            ),
            Finish::Error,
            Some(ProviderErrorClass::Auth),
            Some(false),
        ),
        (
            "gemini",
            sse(&[json!({"promptFeedback":{"blockReason":"SAFETY"}})]),
            Finish::ContentFilter,
            None,
            None,
        ),
        (
            "gemini",
            sse(&[json!({"candidates":[{"content":{"parts":[{"text":"partial"}]}}]})]),
            Finish::Error,
            Some(ProviderErrorClass::Unknown),
            Some(true),
        ),
        (
            "openai-responses",
            sse(&[
                json!({"type":"response.failed","response":{"error":{"code":"context_length_exceeded","message":"Too long"}}}),
            ]),
            Finish::Error,
            Some(ProviderErrorClass::ContextWindowExceeded),
            Some(false),
        ),
        (
            "openai-responses",
            sse(&[json!({"type":"error","code":"server_error","message":"Unavailable"})]),
            Finish::Error,
            Some(ProviderErrorClass::Unknown),
            Some(true),
        ),
        (
            "openai-responses",
            sse(&[
                json!({"type":"response.incomplete","response":{"incomplete_details":{"reason":"max_output_tokens"},"output":[{"type":"function_call","call_id":"call_1","name":"lookup","arguments":"{","status":"incomplete"}]}}),
            ]),
            Finish::MaxTokens,
            None,
            None,
        ),
        (
            "openai-responses",
            sse(&[
                json!({"type":"response.output_item.done","item":{"type":"function_call","call_id":"call_1","name":"lookup","arguments":"{}","status":"completed"}}),
            ]),
            Finish::Error,
            Some(ProviderErrorClass::Unknown),
            Some(true),
        ),
    ] {
        let (base_url, server) = serve(vec![body]).await;
        let model = create_model(ProviderConfig {
            provider_id: provider.into(),
            model_id: "test".into(),
            base_url: Some(format!("{base_url}/proxy/v1")),
            ..Default::default()
        })
        .unwrap();
        let events = timeout(
            Duration::from_secs(5),
            model
                .stream(AgentModelRequest::default())
                .collect::<Vec<_>>(),
        )
        .await
        .unwrap();
        assert!(
            !events
                .iter()
                .any(|e| matches!(e, AgentModelEvent::ToolCallDelta { .. }))
        );
        assert!(
            matches!(events.last(), Some(AgentModelEvent::Finish {
            reason: actual, error_class, error_retryable, request_id, ..
        }) if *actual == reason && *error_class == class && *error_retryable == retryable && request_id.as_deref() == Some("native-test")),
            "{events:?}"
        );
        let requests = server.await.unwrap();
        if provider == "gemini" {
            assert!(requests[0].0.starts_with("post /proxy/v1/models/"));
        }
    }
}

#[tokio::test]
async fn native_web_search_is_separate_from_local_calls() {
    for (provider, reply, expected_tool) in [
        (
            "gemini",
            sse(&[
                json!({"candidates":[{"finishReason":"STOP","groundingMetadata":{"webSearchQueries":["weather"]}}]}),
            ]),
            json!({"googleSearch":{}}),
        ),
        (
            "openai-responses",
            sse(&[
                json!({"type":"response.completed","response":{"output":[{"type":"web_search_call","id":"ws_1","status":"completed","action":{"type":"search","query":"weather"}}]}}),
            ]),
            json!({"type":"web_search"}),
        ),
    ] {
        let (base_url, server) = serve(vec![reply]).await;
        let model = create_model(ProviderConfig {
            provider_id: provider.into(),
            model_id: "test".into(),
            base_url: Some(base_url),
            ..Default::default()
        })
        .unwrap();
        let events = timeout(
            Duration::from_secs(5),
            model
                .stream(AgentModelRequest {
                    model_tools: vec![ModelTool::WebSearch(WebSearchModelTool::default())],
                    ..Default::default()
                })
                .collect::<Vec<_>>(),
        )
        .await
        .unwrap();
        assert!(
            matches!(&events[..], [AgentModelEvent::ModelToolCall { call }, AgentModelEvent::ModelToolResult { result }, AgentModelEvent::MessageMetadata { .. }, AgentModelEvent::Finish { reason: Finish::Stop, .. }]
            if call.tool_name == "web_search" && call.tool_call_id == result.tool_call_id)
        );
        assert_eq!(server.await.unwrap()[0].1["tools"], json!([expected_tool]));
    }
}

#[tokio::test]
async fn local_web_search_shadows_native_and_unsupported_options_fail_closed() {
    for (provider, reply) in [
        (
            "gemini",
            sse(&[json!({"candidates":[{"finishReason":"STOP"}]})]),
        ),
        (
            "openai-responses",
            sse(&[json!({"type":"response.completed","response":{"output":[]}})]),
        ),
    ] {
        let (base_url, server) = serve(vec![reply]).await;
        let model = create_model(ProviderConfig {
            provider_id: provider.into(),
            model_id: "test".into(),
            base_url: Some(base_url),
            ..Default::default()
        })
        .unwrap();
        let mut request = AgentModelRequest {
            model_tools: vec![ModelTool::WebSearch(WebSearchModelTool {
                blocked_domains: Some(vec!["example.com".into()]),
                ..Default::default()
            })],
            ..Default::default()
        };
        let events = timeout(
            Duration::from_secs(5),
            model.stream(request.clone()).collect::<Vec<_>>(),
        )
        .await
        .unwrap();
        assert!(matches!(
            &events[..],
            [AgentModelEvent::Finish {
                reason: Finish::Error,
                error_retryable: Some(false),
                request_id: None,
                ..
            }]
        ));

        request.tools.push(AgentToolDefinition::new(
            "web_search",
            "Local search",
            json!({"type":"object"}),
        ));
        let events = timeout(
            Duration::from_secs(5),
            model.stream(request).collect::<Vec<_>>(),
        )
        .await
        .unwrap();
        assert!(matches!(
            &events[..],
            [AgentModelEvent::Finish {
                reason: Finish::Stop,
                ..
            }]
        ));
        let requests = server.await.unwrap();
        let tools = requests[0].1["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 1);
        if provider == "gemini" {
            assert_eq!(tools[0]["functionDeclarations"][0]["name"], "web_search");
        } else {
            assert_eq!(tools[0]["type"], "function");
            assert_eq!(tools[0]["name"], "web_search");
        }
    }
}
