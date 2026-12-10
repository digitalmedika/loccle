//! Integration tests verifying `ask_question` matches Cline's contract:
//! input validation, verbatim/multimodal answers, empty-answer rejection,
//! `ToolSuccess` continuation context, unbounded wait without timeout,
//! `abort()` cancellation, and OpenAI-compatible HTTP SSE image forwarding.
#![cfg(feature = "core")]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::{StreamExt, stream};
use serde_json::{Value, json};
use loccle::{
    Agent, AgentAfterToolResult, AgentConfig, AgentMessage, AgentMessagePart, AgentModel,
    AgentModelEvent, AgentModelFinishReason, AgentModelRequest, AgentRunStatus, AgentRuntimeHooks,
    core::{
        ASK_QUESTION_EMPTY_ANSWER_ERROR, ASK_QUESTION_SUCCESS_CONTEXT, AskQuestionAnswer,
        AskQuestionContentPart, ask_question_tool, try_ask_question_tool,
    },
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::oneshot;

struct QuestionInspectorModel {
    payload: Value,
    recorded_requests: Arc<Mutex<Vec<Vec<AgentMessage>>>>,
}

impl AgentModel for QuestionInspectorModel {
    fn stream(&self, req: AgentModelRequest) -> stream::BoxStream<'static, AgentModelEvent> {
        let mut guard = self.recorded_requests.lock().unwrap();
        let first_turn = guard.is_empty();
        guard.push(req.messages.clone());
        drop(guard);

        let (event, reason) = if first_turn {
            (
                AgentModelEvent::ToolCallDelta {
                    index: Some(0),
                    tool_call_id: Some("question-1".into()),
                    tool_name: Some("ask_question".into()),
                    input_text: Some(self.payload.to_string()),
                    input: None,
                    metadata: None,
                },
                AgentModelFinishReason::ToolCalls,
            )
        } else {
            (
                AgentModelEvent::TextDelta {
                    text: "Done.".into(),
                },
                AgentModelFinishReason::Stop,
            )
        };

        stream::iter([
            event,
            AgentModelEvent::Finish {
                reason,
                request_id: None,
                error: None,
                error_class: None,
                error_retryable: None,
            },
        ])
        .boxed()
    }
}

#[tokio::test]
async fn preserves_verbatim_answer_and_injects_continuation_context_only_on_success() {
    // 1. Successful answer preserves `$&` and quotes verbatim and injects both
    //    `after_tool` hook context and `ASK_QUESTION_SUCCESS_CONTEXT`.
    let requests_ok = Arc::new(Mutex::new(Vec::new()));
    let seen_call = Arc::new(Mutex::new(None));
    let seen_call_clone = seen_call.clone();

    let tool_ok = ask_question_tool(move |question, options, ctx| {
        let seen = seen_call_clone.clone();
        async move {
            *seen.lock().unwrap() = Some((
                question,
                options,
                ctx.agent_id,
                ctx.conversation_id,
                ctx.iteration,
            ));
            "use $& and \"$1\""
        }
    });

    let mut agent_ok = Agent::new(AgentConfig {
        agent_id: Some("agent-1".into()),
        conversation_id: Some("conv-1".into()),
        model: Some(Arc::new(QuestionInspectorModel {
            payload: json!({
                "question": "Which replacement pattern should I use?",
                "options": ["Option 1", "Option 2"]
            }),
            recorded_requests: requests_ok.clone(),
        })),
        tools: vec![tool_ok.arced()],
        hooks: Some(AgentRuntimeHooks::new().on_after_tool(|_ctx| async move {
            Some(AgentAfterToolResult {
                append_context: Some("Existing hook context".into()),
                ..Default::default()
            })
        })),
        ..Default::default()
    })
    .unwrap();

    let run_ok = agent_ok.run("Work on the task").await;
    assert_eq!(run_ok.status, AgentRunStatus::Completed);
    assert_eq!(
        *seen_call.lock().unwrap(),
        Some((
            "Which replacement pattern should I use?".into(),
            vec!["Option 1".into(), "Option 2".into()],
            "agent-1".into(),
            Some("conv-1".into()),
            1,
        ))
    );

    {
        let reqs = requests_ok.lock().unwrap();
        assert_eq!(reqs.len(), 2);
        let second_turn_messages = &reqs[1];
        let tool_res = second_turn_messages
            .iter()
            .flat_map(|m| &m.content)
            .find_map(|p| match p {
                AgentMessagePart::ToolResult(r) => Some(r),
                _ => None,
            })
            .unwrap();
        assert_eq!(tool_res.output, json!("use $& and \"$1\""));
        assert_ne!(tool_res.is_error, Some(true));

        let serialized_turn2 = serde_json::to_string(second_turn_messages).unwrap();
        assert!(serialized_turn2.contains("Existing hook context"));
        assert!(serialized_turn2.contains(ASK_QUESTION_SUCCESS_CONTEXT));
    }

    // 2. Dismissed / empty answer produces `ASK_QUESTION_EMPTY_ANSWER_ERROR`,
    //    never retries, and does NOT inject `ASK_QUESTION_SUCCESS_CONTEXT`.
    let requests_fail = Arc::new(Mutex::new(Vec::new()));
    let attempts = Arc::new(AtomicUsize::new(0));
    let attempts_clone = attempts.clone();

    let tool_fail = ask_question_tool(move |_q, _opts, _ctx| {
        let attempts = attempts_clone.clone();
        async move {
            attempts.fetch_add(1, Ordering::SeqCst);
            "   "
        }
    });

    let mut agent_fail = Agent::new(AgentConfig {
        model: Some(Arc::new(QuestionInspectorModel {
            payload: json!({
                "question": "Which?",
                "options": ["a", "b"]
            }),
            recorded_requests: requests_fail.clone(),
        })),
        tools: vec![tool_fail.arced()],
        hooks: Some(AgentRuntimeHooks::new().on_after_tool(|_ctx| async move {
            Some(AgentAfterToolResult {
                append_context: Some("Existing hook context".into()),
                ..Default::default()
            })
        })),
        ..Default::default()
    })
    .unwrap();

    let run_fail = agent_fail.run("Work on the task").await;
    assert_eq!(run_fail.status, AgentRunStatus::Completed);
    assert_eq!(attempts.load(Ordering::SeqCst), 1);

    let fail_reqs = requests_fail.lock().unwrap();
    let fail_turn2 = &fail_reqs[1];
    let fail_res = fail_turn2
        .iter()
        .flat_map(|m| &m.content)
        .find_map(|p| match p {
            AgentMessagePart::ToolResult(r) => Some(r),
            _ => None,
        })
        .unwrap();
    assert_eq!(fail_res.is_error, Some(true));
    assert_eq!(fail_res.output["error"], ASK_QUESTION_EMPTY_ANSWER_ERROR);

    let serialized_fail = serde_json::to_string(fail_turn2).unwrap();
    assert!(serialized_fail.contains("Existing hook context"));
    assert!(!serialized_fail.contains(ASK_QUESTION_SUCCESS_CONTEXT));
}

#[tokio::test]
async fn rejects_invalid_option_counts_without_prompting_user_and_normalizes_double_encoded_options()
 {
    let invoked = Arc::new(AtomicUsize::new(0));

    for bad_payload in [
        json!({"question": "", "options": ["a", "b"]}),
        json!({"question": "One option?", "options": ["only-one"]}),
        json!({"question": "Six options?", "options": ["1", "2", "3", "4", "5", "6"]}),
        json!({"question": "Empty entry?", "options": ["valid", ""]}),
    ] {
        let invoked_clone = invoked.clone();
        let tool = ask_question_tool(move |_q, _opts, _ctx| {
            let cnt = invoked_clone.clone();
            async move {
                cnt.fetch_add(1, Ordering::SeqCst);
                "should not run"
            }
        });

        let mut agent = Agent::new(AgentConfig {
            model: Some(Arc::new(QuestionInspectorModel {
                payload: bad_payload.clone(),
                recorded_requests: Arc::new(Mutex::new(Vec::new())),
            })),
            tools: vec![tool.arced()],
            ..Default::default()
        })
        .unwrap();

        let run = agent.run("Ask invalid question").await;
        assert_eq!(run.status, AgentRunStatus::Completed);
        let res = run
            .messages
            .iter()
            .flat_map(|m| &m.content)
            .find_map(|p| match p {
                AgentMessagePart::ToolResult(r) => Some(r),
                _ => None,
            })
            .unwrap();
        assert_eq!(res.is_error, Some(true), "payload: {bad_payload}");
    }

    assert_eq!(
        invoked.load(Ordering::SeqCst),
        0,
        "invalid inputs must never invoke the host question handler"
    );

    // Double-encoded JSON `options` array is normalized by `Agent` against `input_schema`.
    let tool_norm =
        try_ask_question_tool(
            |_q, options, _ctx| async move { Ok::<_, String>(options.join(" / ")) },
        );
    let mut agent_norm = Agent::new(AgentConfig {
        model: Some(Arc::new(QuestionInspectorModel {
            payload: json!({
                "question": "Pick database?",
                "options": "[\"SQLite\", \"PostgreSQL\"]"
            }),
            recorded_requests: Arc::new(Mutex::new(Vec::new())),
        })),
        tools: vec![tool_norm.arced()],
        ..Default::default()
    })
    .unwrap();

    let run_norm = agent_norm.run("Ask double encoded").await;
    assert_eq!(run_norm.status, AgentRunStatus::Completed);
    let norm_res = run_norm
        .messages
        .iter()
        .flat_map(|m| &m.content)
        .find_map(|p| match p {
            AgentMessagePart::ToolResult(r) => Some(r),
            _ => None,
        })
        .unwrap();
    assert_eq!(norm_res.output, json!("SQLite / PostgreSQL"));
}

#[tokio::test]
async fn waits_without_timeout_and_cancels_cleanly_on_abort() {
    let (tx, rx) = oneshot::channel::<String>();
    let rx_slot = Arc::new(Mutex::new(Some(rx)));
    let rx_slot_clone = rx_slot.clone();

    let tool = ask_question_tool(move |_q, _opts, _ctx| {
        let rx = rx_slot_clone.lock().unwrap().take().unwrap();
        async move { rx.await.unwrap_or_default() }
    })
    .arced();
    assert_eq!(tool.timeout(), None, "ask_question must have no timeout");
    assert!(!tool.retryable());
    assert_eq!(tool.max_retries(), 0);

    let mut agent = Agent::new(AgentConfig {
        model: Some(Arc::new(QuestionInspectorModel {
            payload: json!({
                "question": "Take your time?",
                "options": ["Option 1", "Option 2"]
            }),
            recorded_requests: Arc::new(Mutex::new(Vec::new())),
        })),
        tools: vec![tool],
        ..Default::default()
    })
    .unwrap();

    let run_handle = tokio::spawn(async move { agent.run("Wait for user").await });

    tokio::time::sleep(Duration::from_millis(40)).await;
    assert!(
        !run_handle.is_finished(),
        "ask_question must remain pending until the user answers"
    );

    tx.send("Option 2".into()).unwrap();
    let finished = run_handle.await.unwrap();
    assert_eq!(finished.status, AgentRunStatus::Completed);
    let res = finished
        .messages
        .iter()
        .flat_map(|m| &m.content)
        .find_map(|p| match p {
            AgentMessagePart::ToolResult(r) => Some(r),
            _ => None,
        })
        .unwrap();
    assert_eq!(res.output, json!("Option 2"));

    // Also verify `abort()` unblocks a pending `ask_question` immediately.
    let pending_tool =
        ask_question_tool(
            |_q, _opts, _ctx| async move { futures::future::pending::<String>().await },
        );
    let mut abortable_agent = Agent::new(AgentConfig {
        model: Some(Arc::new(QuestionInspectorModel {
            payload: json!({
                "question": "Never answered?",
                "options": ["Yes", "No"]
            }),
            recorded_requests: Arc::new(Mutex::new(Vec::new())),
        })),
        tools: vec![pending_tool.arced()],
        ..Default::default()
    })
    .unwrap();
    let abort_handle = abortable_agent.abort_handle();
    let abort_task = tokio::spawn(async move { abortable_agent.run("Will abort").await });
    tokio::time::sleep(Duration::from_millis(20)).await;
    abort_handle.abort();
    let aborted_run = abort_task.await.unwrap();
    assert_eq!(aborted_run.status, AgentRunStatus::Aborted);
}

#[tokio::test]
async fn forwards_multimodal_answer_attachment_over_openai_compatible_http_sse() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let captured_bodies: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let bodies_for_server = captured_bodies.clone();

    tokio::spawn(async move {
        for turn in 0..2 {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut raw = Vec::new();
            let mut tmp = [0u8; 4096];
            let mut header_end = None;
            let mut content_len = 0usize;

            loop {
                let n = socket.read(&mut tmp).await.unwrap();
                if n == 0 {
                    break;
                }
                raw.extend_from_slice(&tmp[..n]);
                if header_end.is_none()
                    && let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n")
                {
                    let end = pos + 4;
                    header_end = Some(end);
                    let headers_str = String::from_utf8_lossy(&raw[..end]);
                    for line in headers_str.lines() {
                        if let Some((k, v)) = line.split_once(':')
                            && k.trim().eq_ignore_ascii_case("content-length")
                        {
                            content_len = v.trim().parse().unwrap_or(0);
                        }
                    }
                }
                if let Some(end) = header_end
                    && raw.len() >= end + content_len
                {
                    break;
                }
            }

            if let Some(end) = header_end {
                let body_json: Value =
                    serde_json::from_slice(&raw[end..end + content_len]).unwrap();
                bodies_for_server.lock().unwrap().push(body_json);
            }

            let sse = if turn == 0 {
                concat!(
                    "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"ask-img\",\"function\":{\"name\":\"ask_question\",\"arguments\":\"{\\\"question\\\":\\\"Upload wireframe?\\\",\\\"options\\\":[\\\"Attached\\\",\\\"Skip\\\"]}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
                    "data: [DONE]\n\n"
                )
            } else {
                concat!(
                    "data: {\"choices\":[{\"delta\":{\"content\":\"Received wireframe.\"},\"finish_reason\":\"stop\"}]}\n\n",
                    "data: [DONE]\n\n"
                )
            };

            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n{sse}"
            );
            socket.write_all(resp.as_bytes()).await.unwrap();
            let _ = socket.shutdown().await;
        }
    });

    let ask_tool = ask_question_tool(|_q, _opts, _ctx| async move {
        AskQuestionAnswer::parts(vec![AskQuestionContentPart::image("image/png", "AQID")])
    });

    let mut agent = Agent::new(AgentConfig {
        provider_id: "openai-compatible".into(),
        model_id: "gpt-4o-mini".into(),
        api_key: Some("test-key".into()),
        base_url: Some(format!("http://{addr}/v1")),
        tools: vec![ask_tool.arced()],
        ..Default::default()
    })
    .unwrap();

    let run = agent.run("Design the header").await;
    assert_eq!(run.status, AgentRunStatus::Completed, "{:?}", run.error);

    let bodies = captured_bodies.lock().unwrap();
    assert_eq!(bodies.len(), 2);
    let turn2_msgs = bodies[1]["messages"].as_array().unwrap();

    let tool_msg = turn2_msgs
        .iter()
        .find(|m| m["role"] == "tool")
        .expect("expected tool message");
    assert_eq!(tool_msg["tool_call_id"], "ask-img");
    assert!(!tool_msg["content"].as_str().unwrap().contains("AQID"));

    let has_attached_image = turn2_msgs.iter().any(|m| {
        m["role"] == "user"
            && m["content"].as_array().is_some_and(|parts| {
                parts
                    .iter()
                    .any(|p| p["image_url"]["url"] == "data:image/png;base64,AQID")
            })
    });
    assert!(
        has_attached_image,
        "expected attached answer image forwarded as user image_url: {turn2_msgs:?}"
    );
}
