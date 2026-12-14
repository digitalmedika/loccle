//! Verify that either editing interface can be registered on its own and driven
//! through the normal tool-call loop without a provider or real user files.
#![cfg(feature = "core")]
use futures::{StreamExt, stream};
use serde_json::{Value, json};
use loccle::{
    Agent, AgentConfig, AgentMessagePart, AgentModel, AgentModelEvent, AgentModelFinishReason,
    AgentModelRequest, AgentRunStatus,
    core::{
        FsToolOptions, apply_patch_tool, apply_patch_tool_with_options, editor_tool,
        editor_tool_with_options, read_files_tool_with_options,
    },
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

#[tokio::test]
async fn unrestricted_fs_options_allow_read_and_edit_outside_cwd() {
    let parent = tempfile::tempdir().unwrap();
    let workspace = parent.path().join("workspace");
    let external = parent.path().join("external");
    std::fs::create_dir_all(&workspace).unwrap();
    std::fs::create_dir_all(&external).unwrap();

    let patch_target = external.join("patched.txt");
    std::fs::write(&patch_target, "before\n").unwrap();

    // 1. apply_patch edits an external file via absolute path
    let patch_input = json!({
        "input": format!(
            "*** Begin Patch\n*** Update File: {}\n@@\n-before\n+after\n*** End Patch",
            patch_target.display()
        )
    });
    let mut agent = Agent::new(AgentConfig {
        cwd: Some(workspace.clone()),
        model: Some(Arc::new(EditCall("apply_patch", patch_input))),
        tools: vec![apply_patch_tool_with_options(FsToolOptions::unrestricted()).arced()],
        ..Default::default()
    })
    .unwrap();
    let run = agent.run("Update external file").await;
    assert_eq!(run.status, AgentRunStatus::Completed);
    assert_eq!(std::fs::read_to_string(&patch_target).unwrap(), "after\n");

    // 2. editor creates a new file outside cwd via relative `..` path
    let editor_input = json!({"path": "../external/created.txt", "new_text": "hello outside\n"});
    let mut agent = Agent::new(AgentConfig {
        cwd: Some(workspace.clone()),
        model: Some(Arc::new(EditCall("editor", editor_input))),
        tools: vec![editor_tool_with_options(FsToolOptions::unrestricted()).arced()],
        ..Default::default()
    })
    .unwrap();
    let run = agent.run("Create external file").await;
    assert_eq!(run.status, AgentRunStatus::Completed);
    assert_eq!(
        std::fs::read_to_string(external.join("created.txt")).unwrap(),
        "hello outside\n"
    );

    // 3. read_files reads external file outside cwd
    let read_input = json!({"files": [{"path": patch_target.to_str().unwrap()}]});
    let mut agent = Agent::new(AgentConfig {
        cwd: Some(workspace),
        model: Some(Arc::new(EditCall("read_files", read_input))),
        tools: vec![read_files_tool_with_options(FsToolOptions::unrestricted()).arced()],
        ..Default::default()
    })
    .unwrap();
    let run = agent.run("Read external file").await;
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
    assert_eq!(result.output[0]["success"], true, "{}", result.output);
    assert!(
        result.output[0]["result"]
            .as_str()
            .unwrap()
            .contains("1 | after")
    );
}
