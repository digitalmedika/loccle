//! Native OpenAI Responses API with SSE streaming and local transcript replay.

use std::collections::{BTreeMap, HashMap, HashSet};

use futures::stream::BoxStream;
use serde_json::{Map, Value, json};

use super::native::{NativeHttp, NativeStream, StreamError, base_url, tool_output};
use crate::error::AgentError;
use crate::types::{
    AgentMessagePart, AgentMessageRole, AgentModel, AgentModelEvent,
    AgentModelFinishReason as Finish, AgentModelRequest, AgentToolCallPart, AgentToolResultPart,
    AgentUsage, ModelTool,
};

const REPLAY_ITEMS: &str = "openaiResponsesOutputItems";

/// Model using OpenAI's `/responses` endpoint, not Chat Completions.
pub struct OpenAIResponsesModel {
    http: NativeHttp,
    model_id: String,
}

impl OpenAIResponsesModel {
    /// `base_url` is the API prefix (e.g. `https://api.openai.com/v1`).
    pub fn new(
        base: impl AsRef<str>,
        model_id: impl Into<String>,
        api_key: Option<String>,
        headers: HashMap<String, String>,
    ) -> Result<Self, AgentError> {
        let mut endpoint = base_url(base.as_ref())?;
        let path = endpoint.path().trim_end_matches('/');
        endpoint.set_path(&format!("{path}/responses"));
        Ok(Self {
            http: NativeHttp::new(endpoint, "authorization", "Bearer ", api_key, headers)?,
            model_id: model_id.into(),
        })
    }

    /// Build a request with native Responses options (e.g. `max_output_tokens`, `reasoning`).
    pub fn build_body(&self, request: &AgentModelRequest) -> Value {
        let mut input = Vec::new();
        for message in &request.messages {
            let assistant = message.role == AgentMessageRole::Assistant;
            if assistant
                && let Some(replay) = message
                    .metadata
                    .as_ref()
                    .and_then(|meta| meta.get(REPLAY_ITEMS))
                    .and_then(Value::as_array)
            {
                input.extend(replay.iter().cloned().map(|mut item| {
                    if let Some(fields) = item.as_object_mut() {
                        // Responses may attach output-only provenance to an item.
                        fields.remove("created_by");
                    }
                    item
                }));
                continue;
            }
            for part in &message.content {
                match part {
                    AgentMessagePart::Text { text } if !text.is_empty() => input.push(json!({
                        "role":if assistant { "assistant" } else { "user" },"content":text,
                    })),
                    AgentMessagePart::ToolCall(call) if assistant => input.push(json!({
                        "type":"function_call","call_id":call.tool_call_id,
                        "name":call.tool_name,"arguments":call.input.to_string(),
                    })),
                    AgentMessagePart::ToolResult(result) if !assistant => {
                        let (text, images) = tool_output(result);
                        let output = if images.is_empty() {
                            json!(text)
                        } else {
                            let mut parts = vec![json!({"type":"input_text","text":text})];
                            parts.extend(images.into_iter().map(|(mime, data)| json!({
                                "type":"input_image","image_url":format!("data:{mime};base64,{data}"),"detail":"auto",
                            })));
                            json!(parts)
                        };
                        input.push(json!({"type":"function_call_output","call_id":result.tool_call_id,"output":output}));
                    }
                    _ => {}
                }
            }
        }
        let mut body = request.options.clone();
        body.insert("model".into(), json!(self.model_id));
        body.insert("input".into(), json!(input));
        body.insert("stream".into(), json!(true));
        body.entry("store").or_insert(json!(false));
        body.entry("include")
            .or_insert(json!(["reasoning.encrypted_content"]));
        // The runtime already supplies the full local transcript.
        body.remove("previous_response_id");
        body.remove("conversation");
        body.remove("background");
        if let Some(prompt) = request.system_prompt.as_deref().filter(|s| !s.is_empty()) {
            body.insert("instructions".into(), json!(prompt));
        }
        let mut tools: Vec<Value> = request
            .tools
            .iter()
            .map(|tool| {
                json!({
                    "type":"function","name":tool.name,"description":tool.description,
                    "parameters":tool.input_schema,"strict":false,
                })
            })
            .collect();
        if let Some(ModelTool::WebSearch(search)) = request.active_model_tools().next() {
            let mut tool = json!({"type":"web_search"});
            if let Some(domains) = &search.allowed_domains {
                tool["filters"] = json!({"allowed_domains":domains});
            }
            if let Some(location) = &search.user_location {
                let mut fields = Map::from_iter([("type".into(), json!("approximate"))]);
                for (key, value) in [
                    ("country", &location.country),
                    ("region", &location.region),
                    ("city", &location.city),
                    ("timezone", &location.timezone),
                ] {
                    if let Some(value) = value {
                        fields.insert(key.into(), json!(value));
                    }
                }
                tool["user_location"] = json!(fields);
            }
            tools.push(tool);
        }
        if !tools.is_empty() {
            body.insert("tools".into(), json!(tools));
        }
        Value::Object(body)
    }
}

impl AgentModel for OpenAIResponsesModel {
    fn stream(&self, request: AgentModelRequest) -> BoxStream<'static, AgentModelEvent> {
        if let Some(ModelTool::WebSearch(search)) = request.active_model_tools().next()
            && (search.max_uses.is_some() || search.blocked_domains.is_some())
        {
            return StreamError::invalid_request(
                "OpenAI Responses web_search does not support max_uses or blocked_domains",
            );
        }
        self.http
            .stream(self.build_body(&request), ResponsesStream::default())
    }
}

#[derive(Default)]
struct ResponsesStream {
    done_items: BTreeMap<usize, Value>,
    // Used to avoid replaying the full text or summary as a second delta.
    text_parts: HashSet<(usize, usize)>,
    summaries: HashSet<(usize, usize)>,
}

impl NativeStream for ResponsesStream {
    fn event(
        &mut self,
        event: Value,
        events: &mut Vec<AgentModelEvent>,
    ) -> Result<Option<Finish>, StreamError> {
        let index = item_index(&event, "output_index");
        match event["type"].as_str() {
            Some(
                kind @ ("response.output_text.delta"
                | "response.refusal.delta"
                | "response.output_text.done"
                | "response.refusal.done"),
            ) => {
                let part = (index, item_index(&event, "content_index"));
                let delta = kind.ends_with(".delta");
                let field = if delta {
                    "delta"
                } else if kind == "response.refusal.done" {
                    "refusal"
                } else {
                    "text"
                };
                if let Some(text) = event[field].as_str().filter(|s| !s.is_empty())
                    && (self.text_parts.insert(part) || delta)
                {
                    events.push(AgentModelEvent::TextDelta { text: text.into() });
                }
            }
            Some(
                kind @ ("response.reasoning_summary_text.delta"
                | "response.reasoning_summary_text.done"),
            ) => {
                let part = (index, item_index(&event, "summary_index"));
                let delta = kind.ends_with(".delta");
                if let Some(text) = event[if delta { "delta" } else { "text" }]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    && (self.summaries.insert(part) || delta)
                {
                    events.push(AgentModelEvent::ReasoningDelta {
                        text: text.into(),
                        redacted: None,
                    });
                }
            }
            Some("response.output_item.done") => {
                if let Some(item) = event.get("item") {
                    self.done_items.insert(index, item.clone());
                }
            }
            Some("response.completed" | "response.incomplete") => {
                let response = &event["response"];
                let mut reason = if event["type"] == "response.completed" {
                    Finish::Stop
                } else {
                    match response
                        .pointer("/incomplete_details/reason")
                        .and_then(Value::as_str)
                    {
                        Some("max_output_tokens") => Finish::MaxTokens,
                        Some("content_filter") => Finish::ContentFilter,
                        _ => Finish::Unknown,
                    }
                };
                let items: Vec<_> = response["output"].as_array().map_or_else(
                    || std::mem::take(&mut self.done_items).into_iter().collect(),
                    |items| items.iter().cloned().enumerate().collect(),
                );
                let mut replay = Vec::new();
                let mut calls = Vec::new();
                for (index, item) in items {
                    match item["type"].as_str() {
                        Some("message") => {
                            for (part_index, part) in array(&item["content"]).iter().enumerate() {
                                if !self.text_parts.contains(&(index, part_index))
                                    && let Some(text) = part["text"]
                                        .as_str()
                                        .or_else(|| part["refusal"].as_str())
                                        .filter(|s| !s.is_empty())
                                {
                                    events.push(AgentModelEvent::TextDelta { text: text.into() });
                                }
                            }
                            replay.push(item);
                        }
                        Some("reasoning") => {
                            for (summary_index, summary) in
                                array(&item["summary"]).iter().enumerate()
                            {
                                if !self.summaries.contains(&(index, summary_index))
                                    && let Some(text) =
                                        summary["text"].as_str().filter(|s| !s.is_empty())
                                {
                                    events.push(AgentModelEvent::ReasoningDelta {
                                        text: text.into(),
                                        redacted: None,
                                    });
                                }
                            }
                            if item["encrypted_content"].is_string() {
                                replay.push(item);
                            }
                        }
                        Some("function_call")
                            if matches!(reason, Finish::Stop | Finish::MaxTokens)
                                && !matches!(
                                    item["status"].as_str(),
                                    Some("in_progress" | "incomplete")
                                ) =>
                        {
                            let (Some(id), Some(name), Some(arguments)) = (
                                item["call_id"].as_str().filter(|s| !s.is_empty()),
                                item["name"].as_str().filter(|s| !s.is_empty()),
                                item["arguments"].as_str(),
                            ) else {
                                return Err(StreamError::transport(
                                    "OpenAI Responses function call is missing call_id, name, or arguments",
                                    false,
                                ));
                            };
                            // Commit calls only after terminal confirmation. Otherwise the agent
                            // could execute a partial call from a failed or truncated stream.
                            calls.push(AgentModelEvent::ToolCallDelta {
                                index: Some(index),
                                tool_call_id: Some(id.into()),
                                tool_name: Some(name.into()),
                                input_text: Some(arguments.into()),
                                input: None,
                                metadata: None,
                            });
                            replay.push(item);
                        }
                        Some("web_search_call") => {
                            if let Some(id) = item["id"].as_str() {
                                events.push(AgentModelEvent::ModelToolCall {
                                    call: AgentToolCallPart {
                                        tool_call_id: id.into(),
                                        tool_name: "web_search".into(),
                                        input: item["action"].clone(),
                                        metadata: None,
                                    },
                                });
                                events.push(AgentModelEvent::ModelToolResult {
                                    result: AgentToolResultPart {
                                        tool_call_id: id.into(),
                                        tool_name: "web_search".into(),
                                        output: item.clone(),
                                        is_error: Some(item["status"] != "completed"),
                                    },
                                });
                            }
                            if item["status"] == "completed" {
                                replay.push(item);
                            }
                        }
                        _ => {}
                    }
                }
                if !calls.is_empty() && reason == Finish::Stop {
                    reason = Finish::ToolCalls;
                }
                events.extend(calls);
                if !replay.is_empty() {
                    events.push(AgentModelEvent::MessageMetadata {
                        metadata: Map::from_iter([(REPLAY_ITEMS.into(), json!(replay))]),
                    });
                }
                if let Some(usage) = response.get("usage").filter(|v| v.is_object()) {
                    events.push(AgentModelEvent::Usage {
                        usage: AgentUsage {
                            input_tokens: usage["input_tokens"].as_u64().unwrap_or(0),
                            output_tokens: usage["output_tokens"].as_u64().unwrap_or(0),
                            cache_read_tokens: usage
                                .pointer("/input_tokens_details/cached_tokens")
                                .and_then(Value::as_u64)
                                .unwrap_or(0),
                            reasoning_token_count: usage
                                .pointer("/output_tokens_details/reasoning_tokens")
                                .and_then(Value::as_u64),
                            ..Default::default()
                        },
                    });
                }
                return Ok(Some(reason));
            }
            Some("response.failed" | "error") => {
                return Err(StreamError::provider(
                    event
                        .pointer("/response/error")
                        .or_else(|| event.get("error"))
                        .filter(|e| !e.is_null())
                        .unwrap_or(&event),
                ));
            }
            _ => {}
        }
        Ok(None)
    }

    fn end(&mut self, _: &mut Vec<AgentModelEvent>) -> Result<Finish, StreamError> {
        Err(StreamError::transport(
            "OpenAI Responses stream ended without a terminal response event",
            true,
        ))
    }
}

fn item_index(event: &Value, key: &str) -> usize {
    event[key]
        .as_u64()
        .and_then(|index| usize::try_from(index).ok())
        .unwrap_or(0)
}

fn array(value: &Value) -> &[Value] {
    value.as_array().map_or(&[], Vec::as_slice)
}
