//! Exercise the registered tool through the SDK without a network provider.
#![cfg(all(feature = "core", any(unix, windows)))]

use futures::{StreamExt, stream};
use serde_json::json;
use loccle::{
    Agent, AgentConfig, AgentMessagePart, AgentModel, AgentModelEvent, AgentModelFinishReason,
    AgentModelRequest, AgentRunStatus, core::run_commands_tool,
};
use std::sync::Arc;

#[cfg(unix)]
const SUCCESS: &str = "items=(one two); printf '%s' \"${items[1]}\"";
#[cfg(windows)]
const SUCCESS: &str = "for %i in (two) do @echo %i";
#[cfg(unix)]
const FAILURE: &str = "printf diagnostic; exit 7";
#[cfg(windows)]
const FAILURE: &str = "echo diagnostic&exit /b 7";

struct ShellCaller;

impl AgentModel for ShellCaller {
    fn stream(&self, request: AgentModelRequest) -> stream::BoxStream<'static, AgentModelEvent> {
        let mut events = Vec::new();
        let reason = if request
            .messages
            .iter()
            .flat_map(|m| &m.content)
            .any(|p| matches!(p, AgentMessagePart::ToolResult(_)))
        {
            events.push(AgentModelEvent::TextDelta {
                text: "done".into(),
            });
            AgentModelFinishReason::Stop
        } else {
            events.push(AgentModelEvent::ToolCallDelta {
                index: Some(0),
                tool_call_id: Some("shell-call".into()),
                tool_name: Some("run_commands".into()),
                input_text: Some(json!({"commands": [FAILURE, SUCCESS]}).to_string()),
                input: None,
                metadata: None,
            });
            AgentModelFinishReason::ToolCalls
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
async fn returns_ordered_cline_results_even_after_nonzero_exit() {
    let mut agent = Agent::new(AgentConfig {
        model: Some(Arc::new(ShellCaller)),
        tools: vec![run_commands_tool().arced()],
        ..Default::default()
    })
    .unwrap();
    let run = agent.run("run the shell checks").await;
    assert_eq!(run.status, AgentRunStatus::Completed, "{:?}", run.error);
    let results: Vec<_> = run
        .messages
        .iter()
        .flat_map(|m| &m.content)
        .filter_map(|p| match p {
            AgentMessagePart::ToolResult(r) => Some(r),
            _ => None,
        })
        .collect();
    let [part] = results.as_slice() else {
        panic!("expected one tool result: {results:?}")
    };
    assert_eq!(part.tool_name, "run_commands");
    assert_eq!(part.tool_call_id, "shell-call");
    assert_ne!(part.is_error, Some(true), "{}", part.output);
    let mut output = part.output.clone();
    // cmd's echo emits CRLF, whereas printf emits no line terminator.
    for row in output.as_array_mut().expect("expected a result array") {
        let text = row["result"].as_str().expect("expected captured output");
        row["result"] = json!(text.replace("\r\n", "\n").trim_end_matches('\n'));
    }
    assert_eq!(
        output,
        json!([
            {"query": FAILURE, "result": "[Command exited with code 7]\ndiagnostic", "success": false, "error": "Command exited with code 7"},
            {"query": SUCCESS, "result": "two", "success": true}
        ])
    );
}
