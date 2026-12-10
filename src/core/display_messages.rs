//! Presentation-only projection of the canonical session transcript.
use super::session_store::SessionStore;
use crate::{AgentMessage, AgentMessagePart, AgentMessageRole};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::io;

const MODEL_TOOL_ACTIVITIES: &str = "modelToolActivities";

/// Whether the model tool ran in the client or at the provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelToolExecution {
    Client,
    Provider,
}

/// Whether this entry is canonical history or a projected model-tool block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionDisplayMessageOrigin {
    History,
    ModelToolActivity,
}

/// An entry for transcript presentation, not model replay.
///
/// Display entries wrap messages so the projection cannot be passed directly
/// to resume, fork, compaction, or a model request. Use canonical history there.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(
    tag = "kind",
    rename = "session_display_message",
    rename_all = "camelCase"
)]
pub struct SessionDisplayMessage {
    pub origin: SessionDisplayMessageOrigin,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution: Option<ModelToolExecution>,
    pub message: AgentMessage,
    /// Zero-based index of the owning message in the canonical history.
    pub source_index: usize,
}

struct Activity<'a> {
    call_id: &'a str,
    name: &'a str,
    execution: ModelToolExecution,
    record: &'a Map<String, Value>,
}

impl<'a> Activity<'a> {
    fn parse(value: &'a Value) -> Option<Self> {
        let record = value.as_object()?;
        let call_id = record.get("toolCallId")?.as_str()?.trim();
        let name = record.get("toolName")?.as_str()?.trim();
        if call_id.is_empty() || name.is_empty() {
            return None;
        }
        let execution = match record.get("execution")?.as_str()? {
            "client" => ModelToolExecution::Client,
            "provider" => ModelToolExecution::Provider,
            _ => return None,
        };
        Some(Self {
            call_id,
            name,
            execution,
            record,
        })
    }
}

/// Project an assistant's observational `metadata.modelToolActivities` into
/// ordinary tool blocks, in recorded order immediately before its history entry.
/// Invalid activities are ignored, and unfinished tool calls have no result.
/// The source transcript is never mutated.
///
/// Synthetic results use Loccle's native `Tool` role and JSON output, just like
/// local tool results. Cline's persisted codec instead uses a user tool-result
/// block and stringifies non-string, non-array outputs.
pub fn project_session_messages_for_display(
    messages: &[AgentMessage],
) -> Vec<SessionDisplayMessage> {
    let mut projected = Vec::with_capacity(messages.len());
    for (source_index, source) in messages.iter().enumerate() {
        let mut history = source.clone();
        if source.role == AgentMessageRole::Assistant
            && let Some(activities) = source
                .metadata
                .as_ref()
                .and_then(|metadata| metadata.get(MODEL_TOOL_ACTIVITIES))
                .and_then(Value::as_array)
        {
            let mut activities = activities.iter().filter_map(Activity::parse).peekable();
            if activities.peek().is_some() {
                history.metadata = history.metadata.and_then(|mut metadata| {
                    metadata.remove(MODEL_TOOL_ACTIVITIES);
                    (!metadata.is_empty()).then_some(metadata)
                });
            }
            for (activity_index, activity) in activities.enumerate() {
                let source_id = source.id.trim();
                let id_prefix = if source_id.is_empty() {
                    format!(
                        "model_tool_{}_model_tool_{activity_index}",
                        activity.call_id
                    )
                } else {
                    format!("{source_id}_model_tool_{activity_index}")
                };
                let mut push_activity = |suffix, role, part, model_info| {
                    projected.push(SessionDisplayMessage {
                        origin: SessionDisplayMessageOrigin::ModelToolActivity,
                        execution: Some(activity.execution),
                        source_index,
                        message: AgentMessage {
                            id: format!("{id_prefix}_{suffix}"),
                            role,
                            content: vec![part],
                            created_at: source.created_at,
                            metadata: Some(Map::from_iter([(
                                "userRunSpan".into(),
                                Value::from(0),
                            )])),
                            model_info,
                            metrics: None,
                        },
                    });
                };
                let input = activity
                    .record
                    .get("input")
                    .filter(|input| !input.is_null())
                    .cloned()
                    .unwrap_or_else(|| Value::Object(Map::new()));
                push_activity(
                    "use",
                    AgentMessageRole::Assistant,
                    AgentMessagePart::tool_call(activity.call_id, activity.name, input),
                    source.model_info.clone(),
                );
                if activity.record.contains_key("output") || activity.record.contains_key("isError")
                {
                    let output = activity
                        .record
                        .get("output")
                        .cloned()
                        .unwrap_or(Value::Null);
                    let is_error = (activity.record.get("isError").and_then(Value::as_bool)
                        == Some(true))
                    .then_some(true);
                    push_activity(
                        "result",
                        AgentMessageRole::Tool,
                        AgentMessagePart::tool_result(
                            activity.call_id,
                            activity.name,
                            output,
                            is_error,
                        ),
                        None,
                    );
                }
            }
        }
        projected.push(SessionDisplayMessage {
            origin: SessionDisplayMessageOrigin::History,
            execution: None,
            source_index,
            message: history,
        });
    }
    projected
}

impl SessionStore {
    /// Read the persisted transcript for presentation. Uses the same missing
    /// session and error behavior as [`SessionStore::read_messages`].
    pub fn read_display_messages(&self, id: &str) -> io::Result<Vec<SessionDisplayMessage>> {
        self.read_messages(id)
            .map(|messages| project_session_messages_for_display(&messages))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AgentUsage, ModelInfoRef};
    use serde_json::json;

    fn assistant(id: &str, metadata: Value) -> AgentMessage {
        AgentMessage {
            id: id.into(),
            role: AgentMessageRole::Assistant,
            content: vec![AgentMessagePart::text("answer")],
            created_at: 42,
            metadata: metadata.as_object().cloned(),
            model_info: Some(ModelInfoRef {
                id: "model".into(),
                provider: "provider".into(),
            }),
            metrics: Some(AgentUsage {
                output_tokens: 12,
                ..Default::default()
            }),
        }
    }

    #[test]
    fn projects_in_order_without_changing_canonical_messages() {
        use SessionDisplayMessageOrigin::{History, ModelToolActivity};

        let local_result = AgentMessage::new(
            AgentMessageRole::Tool,
            vec![AgentMessagePart::tool_result(
                "local",
                "read",
                json!("ok"),
                None,
            )],
        );
        let source = [
            AgentMessage::user("question"),
            local_result,
            assistant(
                " assistant-1 ",
                json!({
                    "traceId": "trace-1",
                    "modelToolActivities": [
                        null,
                        {"toolCallId": "without-name", "execution": "provider"},
                        {"toolCallId": "pending", "toolName": "search", "execution": "provider", "input": null},
                        {"toolCallId": " finished ", "toolName": " search ", "execution": "client", "input": {"query": "hello"}, "output": {"sources": ["example.org"]}, "isError": true}
                    ]
                }),
            ),
        ];
        let display = project_session_messages_for_display(&source);
        assert_eq!(
            display
                .iter()
                .map(|entry| (entry.source_index, entry.origin, entry.execution))
                .collect::<Vec<_>>(),
            [
                (0, History, None),
                (1, History, None),
                (2, ModelToolActivity, Some(ModelToolExecution::Provider)),
                (2, ModelToolActivity, Some(ModelToolExecution::Client)),
                (2, ModelToolActivity, Some(ModelToolExecution::Client)),
                (2, History, None),
            ]
        );
        assert_eq!(display[0].message, source[0]);
        assert_eq!(display[1].message, source[1]);
        let pending = &display[2].message;
        assert_eq!(pending.id, "assistant-1_model_tool_0_use");
        assert_eq!(pending.tool_calls().next().unwrap().input, json!({}));

        let call = &display[3].message;
        assert_eq!(call.id, "assistant-1_model_tool_1_use");
        assert_eq!(call.created_at, 42);
        assert_eq!(call.model_info, source[2].model_info);
        assert_eq!(call.metrics, None);
        assert_eq!(call.metadata.as_ref().unwrap()["userRunSpan"], json!(0));
        assert_eq!(
            call.content,
            [AgentMessagePart::tool_call(
                "finished",
                "search",
                json!({"query": "hello"})
            )]
        );

        let result = &display[4].message;
        assert_eq!(result.id, "assistant-1_model_tool_1_result");
        assert_eq!(result.role, AgentMessageRole::Tool);
        assert_eq!(result.model_info, None);
        assert_eq!(
            result.content,
            [AgentMessagePart::tool_result(
                "finished",
                "search",
                json!({"sources": ["example.org"]}),
                Some(true),
            )]
        );
        let mut expected_history = source[2].clone();
        assert!(
            expected_history
                .metadata
                .as_mut()
                .unwrap()
                .remove(MODEL_TOOL_ACTIVITIES)
                .is_some()
        );
        assert_eq!(display[5].message, expected_history);
        let encoded = serde_json::to_value(&display[3]).unwrap();
        assert_eq!(encoded["kind"], "session_display_message");
        assert_eq!(encoded["origin"], "model_tool_activity");
        assert_eq!(encoded["execution"], "client");
        assert_eq!(encoded["sourceIndex"], 2);
        assert_eq!(
            serde_json::from_value::<SessionDisplayMessage>(encoded).unwrap(),
            display[3]
        );
    }

    #[test]
    fn handles_empty_ids_and_explicit_result_fields() {
        let invalid_metadata = json!({"modelToolActivities": [null, {"execution": "other"}]});
        let valid_metadata = json!({"modelToolActivities": [
            {"toolCallId": "blank-id", "toolName": "search", "execution": "provider", "isError": false},
            {"toolCallId": "null-output", "toolName": "search", "execution": "provider", "output": null},
            {"toolCallId": "array-output", "toolName": "search", "execution": "provider", "output": [{"source": "example.org"}]}
        ]});
        let mut user = assistant("user", valid_metadata.clone());
        user.role = AgentMessageRole::User;
        let source = [
            user,
            assistant("invalid", invalid_metadata),
            assistant(" ", valid_metadata),
        ];
        let display = project_session_messages_for_display(&source);
        assert_eq!(display.len(), 9);
        assert_eq!(display[0].message, source[0]);
        assert_eq!(display[1].message, source[1]);
        assert_eq!(
            display[2].message.id,
            "model_tool_blank-id_model_tool_0_use"
        );
        for index in [3, 5] {
            let result = display[index].message.tool_results().next().unwrap();
            assert_eq!(result.output, Value::Null);
            assert_eq!(result.is_error, None);
        }
        assert_eq!(
            display[7].message.tool_results().next().unwrap().output,
            json!([{"source": "example.org"}])
        );
        assert_eq!(display[8].message.metadata, None);
        let messages: Vec<_> = display.into_iter().map(|entry| entry.message).collect();
        assert_eq!(
            project_session_messages_for_display(&messages)
                .into_iter()
                .map(|entry| entry.message)
                .collect::<Vec<_>>(),
            messages
        );
    }

    #[test]
    fn reads_persisted_messages_without_changing_the_file() {
        let dir = tempfile::tempdir().unwrap();
        let store = SessionStore::new(dir.path());
        assert!(store.read_display_messages("absent").unwrap().is_empty());
        assert_eq!(
            store.read_display_messages("../escape").unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
        let source = [assistant(
            "recorded",
            json!({"modelToolActivities": [
                {"toolCallId": "search-1", "toolName": "search", "execution": "provider", "output": "found"}
            ]}),
        )];
        store.save("chat", &source).unwrap();
        let path = store.path("chat").unwrap();
        let before = std::fs::read(&path).unwrap();
        let display = store.read_display_messages("chat").unwrap();
        assert_eq!(display.len(), 3);
        assert_eq!(
            display[1].message.tool_results().next().unwrap().output,
            json!("found")
        );
        assert_eq!(store.read_messages("chat").unwrap(), source);
        assert_eq!(std::fs::read(&path).unwrap(), before);
        std::fs::write(path, "invalid transcript").unwrap();
        assert_eq!(
            store.read_display_messages("chat").unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
    }
}
