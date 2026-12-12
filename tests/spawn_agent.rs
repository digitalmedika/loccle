#![cfg(feature = "core")]

use futures::stream::{self, BoxStream};
use loccle::{
    Agent, AgentConfig, AgentEvent, AgentMessage, AgentModel, AgentModelEvent,
    AgentModelFinishReason, AgentModelRequest, AgentRunStatus, AgentUsage, ToolApprovalResult,
    ToolPolicy, approval_handler,
    core::{
        ForkSessionInput, SessionManifestStore, SessionStatus, SessionStore, SpawnAgentOptions,
        spawn_agent_tool,
    },
    create_tool,
};
use serde_json::json;
use std::{sync::Arc, time::Duration};
use tokio::sync::{Barrier, Notify};

struct Model<F>(F);
impl<F> AgentModel for Model<F>
where
    F: Fn(AgentModelRequest) -> BoxStream<'static, AgentModelEvent> + Send + Sync,
{
    fn stream(&self, request: AgentModelRequest) -> BoxStream<'static, AgentModelEvent> {
        (self.0)(request)
    }
}

fn finish(reason: AgentModelFinishReason, error: Option<&str>) -> AgentModelEvent {
    AgentModelEvent::Finish {
        reason,
        request_id: None,
        error: error.map(str::to_owned),
        error_class: None,
        error_retryable: Some(false),
    }
}

fn reply(text: &str) -> [AgentModelEvent; 2] {
    [
        AgentModelEvent::TextDelta { text: text.into() },
        finish(AgentModelFinishReason::Stop, None),
    ]
}

fn parent_config(options: SpawnAgentOptions, tasks: &'static [&'static str]) -> AgentConfig {
    AgentConfig {
        session_id: Some("root-session".into()),
        agent_id: Some("parent".into()),
        conversation_id: Some("root-conversation".into()),
        tools: vec![spawn_agent_tool(options).arced()],
        max_iterations: Some(2),
        model: Some(Arc::new(Model(
            move |request: AgentModelRequest| -> BoxStream<'static, _> {
                if request.messages.len() == 1 {
                    let calls = tasks.iter().map(|task| AgentModelEvent::ToolCallDelta {
                        index: None,
                        tool_call_id: Some((*task).into()),
                        tool_name: Some("spawn_agent".into()),
                        input_text: None,
                        input: Some(json!({"systemPrompt":"  focused prompt  ", "task":task})),
                        metadata: None,
                    });
                    Box::pin(stream::iter(
                        calls.chain([finish(AgentModelFinishReason::ToolCalls, None)]),
                    ))
                } else {
                    Box::pin(stream::iter(reply("parent done")))
                }
            },
        ))),
        ..Default::default()
    }
}

fn parent(options: SpawnAgentOptions, tasks: &'static [&'static str]) -> Agent {
    Agent::new(parent_config(options, tasks)).unwrap()
}

#[tokio::test]
async fn spawn_overlaps_isolated_children_and_persists_their_results() {
    let dir = tempfile::tempdir().unwrap();
    check_parallel_child_sessions(SessionStore::new(dir.path())).await;
}

#[cfg(feature = "sqlite")]
#[tokio::test]
async fn spawn_persists_child_sessions_with_sqlite_manifests() {
    let dir = tempfile::tempdir().unwrap();
    let adapter =
        loccle::core::SqliteSessionPersistence::open(dir.path().join("sessions.db")).unwrap();
    check_parallel_child_sessions(SessionStore::with_persistence_adapter(dir.path(), adapter))
        .await;
}

async fn check_parallel_child_sessions(store: SessionStore) {
    let barrier = Arc::new(Barrier::new(2));
    let root = store.root().to_owned();
    let mut options = SpawnAgentOptions::with_config_provider(move |input, ctx| {
        assert_eq!(ctx.session_id.as_deref(), Some("root-session"));
        let barrier = barrier.clone();
        let task = input.task.clone();
        Ok(AgentConfig {
            cwd: Some(root.clone()),
            initial_messages: vec![AgentMessage::user("must not leak")],
            model: Some(Arc::new(Model(
                move |req: AgentModelRequest| -> BoxStream<'static, _> {
                    assert_eq!(req.system_prompt.as_deref(), Some("focused prompt"));
                    assert_eq!(req.messages.len(), 1);
                    assert_eq!(req.messages[0].text(), task);
                    assert!(req.tools.is_empty());
                    let task = task.clone();
                    let barrier = barrier.clone();
                    Box::pin(async_stream::stream! {
                        barrier.wait().await;
                        yield AgentModelEvent::Usage { usage: AgentUsage { input_tokens: 3, output_tokens: 2, ..Default::default() } };
                        for event in reply(&task) { yield event; }
                    })
                },
            ))),
            ..Default::default()
        })
    });
    options.session_store = Some(store.clone());
    options.on_sub_agent_event = Some(Arc::new(|event| {
        if let AgentEvent::RunStarted { snapshot, .. } = event {
            assert_eq!(snapshot.parent_agent_id.as_deref(), Some("parent"));
            assert_eq!(snapshot.agent_role.as_deref(), Some("subagent"));
            assert_ne!(
                snapshot.conversation_id.as_deref(),
                Some("root-conversation")
            );
        }
    }));
    let manifests = SessionManifestStore::from_store(&store);
    let observed = manifests.clone();
    options.on_sub_agent_start = Some(Arc::new(move |start| {
        let manifest = observed.read(&start.conversation_id).unwrap().unwrap();
        assert_eq!(manifest.status, SessionStatus::Running);
    }));
    options.on_sub_agent_end = Some(Arc::new(|end| {
        assert_eq!(end.run_result.unwrap().agent_id, end.start.sub_agent_id);
        assert_eq!(end.output.unwrap().text, end.start.input.task);
        assert!(end.error.is_none());
    }));

    let result = tokio::time::timeout(
        Duration::from_secs(3),
        parent(options, &["one", "two"]).run("delegate"),
    )
    .await
    .unwrap();
    assert_eq!(result.output_text, "parent done");
    assert_eq!(result.usage, AgentUsage::default());
    let outputs: Vec<_> = result
        .messages
        .iter()
        .flat_map(AgentMessage::tool_results)
        .collect();
    assert_eq!(outputs.len(), 2);
    for (output, task) in outputs.iter().zip(["one", "two"]) {
        assert_eq!(
            output.output,
            json!({
                "text": task, "iterations": 1, "finishReason": "completed",
                "usage": {"inputTokens": 3, "outputTokens": 2}
            })
        );
    }
    let ids = store.list().unwrap();
    assert_eq!(ids.len(), 2);
    for id in &ids {
        let manifest = manifests.read(id).unwrap().unwrap();
        assert_eq!(manifest.status, SessionStatus::Completed);
        assert_eq!(manifest.exit_code, Some(0));
        assert_eq!(
            manifest.metadata["subagent"]["parentSessionId"],
            "root-session"
        );
        assert_eq!(
            store.load(id).unwrap()[0].text(),
            manifest.metadata["prompt"].as_str().unwrap()
        );
    }
    let fork = store
        .fork_session(ForkSessionInput::new(&ids[0], "fork"))
        .unwrap();
    assert!(!fork.metadata.contains_key("subagent"));
}

#[tokio::test]
async fn spawn_returns_failed_child_reason_and_honors_parent_policy() {
    let mut options = SpawnAgentOptions::new(AgentConfig {
        model: Some(Arc::new(Model(|_| -> BoxStream<'static, _> {
            Box::pin(stream::iter([finish(
                AgentModelFinishReason::Error,
                Some("child failed"),
            )]))
        }))),
        ..Default::default()
    });
    let dir = tempfile::tempdir().unwrap();
    let store = SessionStore::new(dir.path());
    options.session_store = Some(store.clone());
    let result = parent(options, &["task"]).run("delegate").await;
    assert_eq!(result.status, AgentRunStatus::Completed);
    let part = result
        .messages
        .iter()
        .flat_map(AgentMessage::tool_results)
        .next()
        .unwrap();
    assert_eq!(part.output["finishReason"], "error");
    assert_eq!(part.output["text"], "child failed");
    assert_eq!(
        SessionManifestStore::from_store(&store).list().unwrap()[0].status,
        SessionStatus::Failed
    );

    let options = SpawnAgentOptions::with_config_provider(|_, _| panic!("disabled tool started"));
    let mut config = parent_config(options, &["task"]);
    config.tool_policies.insert(
        "spawn_agent".into(),
        ToolPolicy {
            enabled: Some(false),
            auto_approve: None,
        },
    );
    let mut agent = Agent::new(config).unwrap();
    let result = agent.run("delegate").await;
    let part = result
        .messages
        .iter()
        .flat_map(AgentMessage::tool_results)
        .next()
        .unwrap();
    assert_eq!(part.is_error, Some(true));
    assert!(
        part.output["error"]
            .as_str()
            .unwrap()
            .contains("disabled by policy")
    );
}

#[tokio::test]
async fn spawn_can_override_the_child_iteration_limit() {
    let mut options = SpawnAgentOptions::new(AgentConfig {
        model: Some(Arc::new(Model(|_| -> BoxStream<'static, _> {
            panic!("model should not be called with an iteration limit of zero")
        }))),
        max_iterations: Some(8),
        ..Default::default()
    });
    options.default_max_iterations = Some(0);
    let result = parent(options, &["task"]).run("delegate").await;
    let part = result
        .messages
        .iter()
        .flat_map(AgentMessage::tool_results)
        .next()
        .unwrap();
    assert_eq!(part.output["finishReason"], "error");
    assert_eq!(part.output["iterations"], 0);
    assert!(
        part.output["text"]
            .as_str()
            .unwrap()
            .contains("maxIterations (0)")
    );
}

#[tokio::test]
async fn child_tool_approval_uses_child_identity_and_parent_session() {
    async fn must_not_run(_: serde_json::Value, _: loccle::AgentToolContext) -> Result<(), String> {
        panic!("rejected tool ran");
    }
    let tool = create_tool(
        "child_tool",
        "A tool for the child",
        json!({"type":"object"}),
        must_not_run,
    );
    let options = SpawnAgentOptions::new(AgentConfig {
        tools: vec![tool.arced()],
        tool_policies: [(
            "child_tool".into(),
            ToolPolicy {
                enabled: None,
                auto_approve: Some(false),
            },
        )]
        .into(),
        request_tool_approval: Some(approval_handler(|request| async move {
            assert_eq!(request.session_id, "root-session");
            assert_ne!(request.agent_id, "parent");
            assert_ne!(request.conversation_id, "root-conversation");
            assert_eq!(request.tool_name, "child_tool");
            ToolApprovalResult::reject("child approval denied")
        })),
        model: Some(Arc::new(Model(
            |req: AgentModelRequest| -> BoxStream<'static, _> {
                if req.messages.len() == 1 {
                    Box::pin(stream::iter([
                        AgentModelEvent::ToolCallDelta {
                            index: None,
                            tool_call_id: Some("child-call".into()),
                            tool_name: Some("child_tool".into()),
                            input_text: None,
                            input: Some(json!({})),
                            metadata: None,
                        },
                        finish(AgentModelFinishReason::ToolCalls, None),
                    ]))
                } else {
                    let part = req
                        .messages
                        .iter()
                        .flat_map(AgentMessage::tool_results)
                        .next()
                        .unwrap();
                    assert_eq!(part.is_error, Some(true));
                    assert!(
                        part.output["error"]
                            .as_str()
                            .unwrap()
                            .contains("child approval denied")
                    );
                    Box::pin(stream::iter(reply("child honored approval")))
                }
            },
        ))),
        max_iterations: Some(2),
        ..Default::default()
    });
    let result = parent(options, &["task"]).run("delegate").await;
    let part = result
        .messages
        .iter()
        .flat_map(AgentMessage::tool_results)
        .next()
        .unwrap();
    assert_eq!(part.output["text"], "child honored approval");
    assert_eq!(part.output["finishReason"], "completed");
}

#[tokio::test]
async fn parent_abort_and_timeout_stop_pending_children_and_finalize_sessions() {
    for abort in [true, false] {
        let dir = tempfile::tempdir().unwrap();
        let store = SessionStore::new(dir.path());
        let started = Arc::new(Notify::new());
        let ready = started.clone();
        let mut options = SpawnAgentOptions::new(AgentConfig {
            model: Some(Arc::new(Model(move |_| -> BoxStream<'static, _> {
                ready.notify_one();
                Box::pin(stream::pending())
            }))),
            ..Default::default()
        });
        options.session_store = Some(store.clone());
        if !abort {
            options.timeout = Duration::from_millis(50);
        }
        options.on_sub_agent_end = Some(Arc::new(move |end| {
            assert!(end.run_result.is_none());
            assert_eq!(end.error.is_none(), abort);
        }));
        let mut agent = parent(options, &["pending"]);
        let handle = agent.abort_handle();
        let result = tokio::time::timeout(Duration::from_secs(3), async {
            if abort {
                let (result, _) = tokio::join!(agent.run("delegate"), async {
                    started.notified().await;
                    handle.abort();
                });
                result
            } else {
                agent.run("delegate").await
            }
        })
        .await
        .unwrap();
        let manifest = SessionManifestStore::from_store(&store)
            .list()
            .unwrap()
            .pop()
            .unwrap();
        let part = result
            .messages
            .iter()
            .flat_map(AgentMessage::tool_results)
            .next()
            .unwrap();
        if abort {
            assert_eq!(result.status, AgentRunStatus::Aborted);
            assert_eq!(part.output["finishReason"], "aborted");
            assert_eq!(manifest.status, SessionStatus::Cancelled);
        } else {
            assert_eq!(result.status, AgentRunStatus::Completed);
            assert_eq!(part.is_error, Some(true));
            assert!(part.output["error"].as_str().unwrap().contains("timed out"));
            assert_eq!(manifest.status, SessionStatus::Failed);
        }
        assert_eq!(
            store.load(&manifest.session_id).unwrap()[0].text(),
            "pending"
        );
    }
}
