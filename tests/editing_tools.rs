//! Verify that either editing interface can be registered on its own and driven
//! through the normal tool-call loop without a provider or real user files.
#![cfg(feature = "core")]
use futures::{StreamExt, stream};
use serde_json::{Value, json};
use loccle::{
    Agent, AgentConfig, AgentMessagePart, AgentModel, AgentModelEvent, AgentModelFinishReason,
    AgentModelRequest, AgentRunStatus,
    core::{apply_patch_tool, editor_tool},
};
use std::sync::Arc;

struct EditCall(&'static str, Value);
impl AgentModel for EditCall {
    fn stream(&self, req: AgentModelRequest) -> stream::BoxStream<'static, AgentModelEvent> {
        let done = req
            .messages
            .iter()
            .flat_map(|m| &m.content)
            .any(|p| matches!(p, AgentMessagePart::ToolResult(_)));
        let (event, reason) = if done {
            (
                AgentModelEvent::TextDelta {
                    text: "done".into(),
                },
                AgentModelFinishReason::Stop,
            )
        } else {
            (
                AgentModelEvent::ToolCallDelta {
                    index: Some(0),
                    tool_call_id: Some("edit1".into()),
                    tool_name: Some(self.0.into()),
                    input_text: Some(self.1.to_string()),
                    input: None,
                    metadata: None,
                },
                AgentModelFinishReason::ToolCalls,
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
async fn editing_interfaces_use_workspace_and_return_cline_results() {
    for (name, tool, input) in [
        (
            "editor",
            editor_tool(),
            json!({"path":"notes/a.txt","new_text":"hello"}),
        ),
        (
            "apply_patch",
            apply_patch_tool(),
            json!({"input":"*** Begin Patch\n*** Add File: notes/a.txt\n+hello\n*** End Patch"}),
        ),
    ] {
        let root = tempfile::tempdir().unwrap();
        let mut agent = Agent::new(AgentConfig {
            cwd: Some(root.path().into()),
            model: Some(Arc::new(EditCall(name, input))),
            tools: vec![tool.arced()],
            ..Default::default()
        })
        .unwrap();
        let run = agent.run("Create a note").await;
        assert_eq!(run.status, AgentRunStatus::Completed);
        let result = run
            .messages
            .iter()
            .flat_map(|m| &m.content)
            .find_map(|p| match p {
                AgentMessagePart::ToolResult(r) => Some(r),
                _ => None,
            })
            .unwrap();
        assert_eq!(result.tool_name, name);
        assert_eq!(result.output["success"], true, "{}", result.output);
        assert_eq!(
            std::fs::read_to_string(root.path().join("notes/a.txt"))
                .unwrap()
                .trim_end(),
            "hello"
        );
    }
}
