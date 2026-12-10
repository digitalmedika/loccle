//! Integration tests verifying `submit_and_exit` matches Cline's terminal completion contract:
//! `lifecycle.completes_run = true`, `CompletionPolicy::require_tool()` reminder loop,
//! minimum summary validation, fallible host verifier rejection without premature exit,
//! and timeout handling without automatic retries.
#![cfg(feature = "core")]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::{StreamExt, stream};
use serde_json::{Value, json};
use loccle::{
    Agent, AgentConfig, AgentMessage, AgentMessagePart, AgentModel, AgentModelEvent,
    AgentModelFinishReason, AgentModelRequest, AgentRunStatus, CompletionPolicy,
    core::{
        SubmitAndExitOptions, VerifySubmitExecutor, submit_and_exit_tool,
        submit_and_exit_tool_with_options, try_submit_and_exit_tool,
    },
};

struct ScriptedTurn {
    text: Option<&'static str>,
    tool_call: Option<(&'static str, Value)>,
}

struct ScriptedSubmitModel {
    turns: Vec<ScriptedTurn>,
    cursor: AtomicUsize,
    recorded_requests: Arc<Mutex<Vec<Vec<AgentMessage>>>>,
}

impl AgentModel for ScriptedSubmitModel {
    fn stream(&self, req: AgentModelRequest) -> stream::BoxStream<'static, AgentModelEvent> {
        self.recorded_requests
            .lock()
            .unwrap()
            .push(req.messages.clone());
        let idx = self.cursor.fetch_add(1, Ordering::SeqCst);
        let Some(turn) = self.turns.get(idx) else {
            panic!("unexpected extra model turn #{idx} after terminal submit_and_exit");
        };

        let mut events = Vec::new();
        if let Some(text) = turn.text {
            events.push(AgentModelEvent::TextDelta {
                text: text.to_string(),
            });
        }
        let reason = if let Some((call_id, payload)) = &turn.tool_call {
            events.push(AgentModelEvent::ToolCallDelta {
                index: Some(0),
                tool_call_id: Some((*call_id).to_string()),
                tool_name: Some("submit_and_exit".into()),
                input_text: Some(payload.to_string()),
                input: None,
                metadata: None,
            });
            AgentModelFinishReason::ToolCalls
        } else {
            AgentModelFinishReason::Stop
        };

        events.push(AgentModelEvent::Finish {
            reason,
            request_id: None,
            error: None,
            error_class: None,
            error_retryable: None,
        });
        stream::iter(events).boxed()
    }
}

#[tokio::test]
async fn enforces_completion_policy_rejects_short_summary_and_exits_immediately_on_valid_submit() {
    let recorded = Arc::new(Mutex::new(Vec::new()));
    let model = Arc::new(ScriptedSubmitModel {
        turns: vec![
            // Turn 0: premature plain-text stop -> CompletionPolicy nudges model to call submit_and_exit.
            ScriptedTurn {
                text: Some("All tasks appear finished."),
                tool_call: None,
            },
            // Turn 1: summary < 10 chars -> validation error, run must NOT exit!
            ScriptedTurn {
                text: None,
                tool_call: Some(("sub-short", json!({ "summary": "done", "verified": true }))),
            },
            // Turn 2: valid summary >= 10 chars -> immediately completes run without Turn 3!
            ScriptedTurn {
                text: None,
                tool_call: Some((
                    "sub-ok",
                    json!({
                        "summary": "Implemented feature and verified all unit tests pass.",
                        "verified": true
                    }),
                )),
            },
        ],
        cursor: AtomicUsize::new(0),
        recorded_requests: recorded.clone(),
    });

    let mut agent = Agent::new(AgentConfig {
        model: Some(model.clone()),
        tools: vec![submit_and_exit_tool().arced()],
        completion_policy: Some(CompletionPolicy::require_tool()),
        ..Default::default()
    })
    .unwrap();

    let run = agent.run("Complete autonomous task").await;
    assert_eq!(run.status, AgentRunStatus::Completed, "{:?}", run.error);
    assert_eq!(
        run.output_text,
        "Implemented feature and verified all unit tests pass."
    );
    assert_eq!(
        model.cursor.load(Ordering::SeqCst),
        3,
        "successful submit_and_exit must terminate immediately without an extra LLM turn"
    );

    let requests = recorded.lock().unwrap();
    // Turn 1 request must contain the terminal completion tool reminder naming `submit_and_exit`.
    let turn1_json = serde_json::to_string(&requests[1]).unwrap();
    assert!(
        turn1_json.contains(
            "This run is not complete until you call one of these terminal completion tools: submit_and_exit"
        ),
        "{turn1_json}"
    );

    // Turn 2 request must contain the tool error for the short summary.
    let short_result = requests[2]
        .iter()
        .flat_map(|m| &m.content)
        .find_map(|p| match p {
            AgentMessagePart::ToolResult(r) if r.tool_call_id == "sub-short" => Some(r),
            _ => None,
        })
        .expect("expected failed sub-short tool result");
    assert_eq!(short_result.is_error, Some(true));
    assert!(
        short_result.output["error"]
            .as_str()
            .unwrap()
            .contains("at least 10 characters")
    );
}

#[tokio::test]
async fn fallible_verifier_keeps_run_alive_on_rejection_and_completes_once_verified() {
    let verifier_calls = Arc::new(AtomicUsize::new(0));
    let calls_for_tool = verifier_calls.clone();
    let seen_ctx = Arc::new(Mutex::new(Vec::new()));
    let seen_ctx_for_tool = seen_ctx.clone();

    let tool = try_submit_and_exit_tool(move |summary, verified, ctx| {
        let cnt = calls_for_tool.clone();
        let seen = seen_ctx_for_tool.clone();
        async move {
            cnt.fetch_add(1, Ordering::SeqCst);
            seen.lock()
                .unwrap()
                .push((ctx.agent_id, ctx.conversation_id, ctx.iteration, verified));
            if !verified {
                return Err("Cannot exit while verified=false; run verification checks first.");
            }
            Ok(format!("[VERIFIED] {summary}"))
        }
    });

    let model = Arc::new(ScriptedSubmitModel {
        turns: vec![
            ScriptedTurn {
                text: None,
                tool_call: Some((
                    "sub-unverified",
                    json!({
                        "summary": "Wrote code without running cargo test yet.",
                        "verified": false
                    }),
                )),
            },
            ScriptedTurn {
                text: None,
                tool_call: Some((
                    "sub-verified",
                    json!({
                        "summary": "Ran cargo test; all 12 suites passed.",
                        "verified": true
                    }),
                )),
            },
        ],
        cursor: AtomicUsize::new(0),
        recorded_requests: Arc::new(Mutex::new(Vec::new())),
    });

    let mut agent = Agent::new(AgentConfig {
        agent_id: Some("agent-auto".into()),
        conversation_id: Some("conv-auto".into()),
        model: Some(model),
        tools: vec![tool.arced()],
        completion_policy: Some(CompletionPolicy::require_tool()),
        ..Default::default()
    })
    .unwrap();

    let run = agent.run("Solve and verify").await;
    assert_eq!(run.status, AgentRunStatus::Completed);
    assert_eq!(
        run.output_text,
        "[VERIFIED] Ran cargo test; all 12 suites passed."
    );
    assert_eq!(
        verifier_calls.load(Ordering::SeqCst),
        2,
        "submit_and_exit must not auto-retry failed verifier calls"
    );
    assert_eq!(
        *seen_ctx.lock().unwrap(),
        vec![
            ("agent-auto".into(), Some("conv-auto".into()), 1, false),
            ("agent-auto".into(), Some("conv-auto".into()), 2, true),
        ]
    );
}

#[tokio::test]
async fn submit_and_exit_times_out_cleanly_without_completing_run_on_stalled_verifier() {
    let attempt = Arc::new(AtomicUsize::new(0));
    let attempt_clone = attempt.clone();

    let executor: VerifySubmitExecutor = Arc::new(move |summary, _verified, _ctx| {
        let idx = attempt_clone.fetch_add(1, Ordering::SeqCst);
        Box::pin(async move {
            if idx == 0 {
                tokio::time::sleep(Duration::from_millis(200)).await;
            }
            Ok(summary)
        })
    });

    let tool = submit_and_exit_tool_with_options(
        executor,
        SubmitAndExitOptions {
            timeout: Duration::from_millis(35),
        },
    );

    let recorded = Arc::new(Mutex::new(Vec::new()));
    let model = Arc::new(ScriptedSubmitModel {
        turns: vec![
            ScriptedTurn {
                text: None,
                tool_call: Some((
                    "sub-slow",
                    json!({
                        "summary": "First submission hits slow external verifier.",
                        "verified": true
                    }),
                )),
            },
            ScriptedTurn {
                text: None,
                tool_call: Some((
                    "sub-fast",
                    json!({
                        "summary": "Second submission succeeds within timeout.",
                        "verified": true
                    }),
                )),
            },
        ],
        cursor: AtomicUsize::new(0),
        recorded_requests: recorded.clone(),
    });

    let mut agent = Agent::new(AgentConfig {
        model: Some(model),
        tools: vec![tool.arced()],
        ..Default::default()
    })
    .unwrap();

    let run = agent.run("Submit with timeout").await;
    assert_eq!(run.status, AgentRunStatus::Completed);
    assert_eq!(
        run.output_text,
        "Second submission succeeds within timeout."
    );

    let reqs = recorded.lock().unwrap();
    let timeout_res = reqs[1]
        .iter()
        .flat_map(|m| &m.content)
        .find_map(|p| match p {
            AgentMessagePart::ToolResult(r) if r.tool_call_id == "sub-slow" => Some(r),
            _ => None,
        })
        .expect("expected timed-out sub-slow result");
    assert_eq!(timeout_res.is_error, Some(true));
    assert!(
        timeout_res.output["error"]
            .as_str()
            .unwrap()
            .contains("timed out after 35ms"),
        "{}",
        timeout_res.output
    );
}
