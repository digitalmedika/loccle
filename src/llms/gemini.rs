//! Native Gemini GenerateContent API with SSE streaming.

use std::collections::{HashMap, HashSet};

use futures::stream::BoxStream;
use serde_json::{Map, Value, json};

use super::native::{NativeHttp, NativeStream, StreamError, base_url, tool_output};
use crate::error::AgentError;
use crate::types::{
    AgentMessagePart, AgentMessageRole, AgentModel, AgentModelEvent,
    AgentModelFinishReason as Finish, AgentModelRequest, AgentToolCallPart, AgentToolResultPart,
    AgentUsage, ModelTool, create_uid,
};

const REPLAY_PARTS: &str = "geminiContentParts";
const FUNCTION_ID: &str = "geminiFunctionId";

/// Model using Gemini's `streamGenerateContent` endpoint.
pub struct GeminiModel {
    http: NativeHttp,
}

impl GeminiModel {
    /// `base_url` may end in a Gemini API version such as `/v1` or `/v1beta`.
    pub fn new(
        base: impl AsRef<str>,
        model_id: impl Into<String>,
        api_key: Option<String>,
        headers: HashMap<String, String>,
    ) -> Result<Self, AgentError> {
        let mut endpoint = base_url(base.as_ref())?;
        let model_id = model_id.into();
        let model = model_id
            .trim()
            .strip_prefix("models/")
            .unwrap_or(model_id.trim());
        if model.is_empty()
            || !model
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
            || matches!(model, "." | "..")
        {
            return Err(AgentError::InvalidConfig("invalid Gemini modelId".into()));
        }
        let path = endpoint.path().trim_end_matches('/');
        let version = if is_version(path.rsplit('/').next().unwrap_or_default()) {
            ""
        } else {
            "/v1beta"
        };
        endpoint.set_path(&format!(
            "{path}{version}/models/{model}:streamGenerateContent"
        ));
        endpoint.query_pairs_mut().append_pair("alt", "sse");
        Ok(Self {
            http: NativeHttp::new(endpoint, "x-goog-api-key", "", api_key, headers)?,
        })
    }

    /// Build a request with native Gemini options (e.g. `generationConfig`).
    pub fn build_body(&self, request: &AgentModelRequest) -> Value {
        let mut contents = Vec::new();
        let mut ids = HashMap::new();
        for message in &request.messages {
            let role = if message.role == AgentMessageRole::Assistant {
                "model"
            } else {
                "user"
            };
            let mut parts = Vec::new();
            for part in &message.content {
                match part {
                    AgentMessagePart::Text { text } if !text.is_empty() => {
                        parts.push(json!({"text":text}))
                    }
                    AgentMessagePart::ToolCall(call) if role == "model" => {
                        let mut part =
                            json!({"functionCall":{"name":call.tool_name,"args":call.input}});
                        if let Some(id) = call
                            .metadata
                            .as_ref()
                            .and_then(|meta| meta[FUNCTION_ID].as_str())
                        {
                            ids.insert(call.tool_call_id.as_str(), id);
                            part["functionCall"]["id"] = json!(id);
                        }
                        parts.push(part);
                    }
                    AgentMessagePart::ToolResult(result) if role == "user" => {
                        let (output, images) = tool_output(result);
                        let key = if result.is_error == Some(true) {
                            "error"
                        } else {
                            "output"
                        };
                        let mut reply = json!({"name":result.tool_name,"response":{key:output}});
                        if let Some(id) = ids.get(result.tool_call_id.as_str()) {
                            reply["id"] = json!(id);
                        }
                        parts.push(json!({"functionResponse":reply}));
                        // Separate inline parts also work on models that don't support
                        // multimodal data nested inside a FunctionResponse.
                        parts.extend(images.into_iter().map(
                            |(mime, data)| json!({"inlineData":{"mimeType":mime,"data":data}}),
                        ));
                    }
                    _ => {}
                }
            }
            if role == "model"
                && let Some(replay) = message
                    .metadata
                    .as_ref()
                    .and_then(|meta| meta.get(REPLAY_PARTS))
                    .and_then(Value::as_array)
            {
                parts.clone_from(replay);
            }
            if !parts.is_empty() {
                push_content(&mut contents, role, parts);
            }
        }
        for content in contents
            .iter_mut()
            .filter(|content| content["role"] == "user")
        {
            if let Some(parts) = content["parts"].as_array_mut() {
                // Parallel replies must be contiguous, before images or hook text.
                parts.sort_by_key(|part| part.get("functionResponse").is_none());
            }
        }
        let mut body = request.options.clone();
        body.insert("contents".into(), json!(contents));
        if let Some(prompt) = request.system_prompt.as_deref().filter(|s| !s.is_empty()) {
            body.insert(
                "systemInstruction".into(),
                json!({"parts":[{"text":prompt}]}),
            );
        }
        let mut tools = Vec::new();
        if !request.tools.is_empty() {
            tools.push(json!({"functionDeclarations": request.tools.iter().map(|tool| json!({
                "name":tool.name,"description":tool.description,"parametersJsonSchema":tool.input_schema,
            })).collect::<Vec<_>>() }));
        }
        if request.active_model_tools().next().is_some() {
            tools.push(json!({"googleSearch":{}}));
        }
        if !tools.is_empty() {
            body.insert("tools".into(), json!(tools));
        }
        Value::Object(body)
    }
}

fn is_version(segment: &str) -> bool {
    let Some(version) = segment
        .strip_prefix('v')
        .filter(|s| s.starts_with(|c: char| c.is_ascii_digit()))
    else {
        return false;
    };
    let suffix = version.trim_start_matches(|c: char| c.is_ascii_digit());
    suffix.is_empty()
        || suffix
            .strip_prefix("alpha")
            .or_else(|| suffix.strip_prefix("beta"))
            .is_some_and(|s| s.bytes().all(|b| b.is_ascii_digit()))
}

fn push_content(contents: &mut Vec<Value>, role: &str, parts: Vec<Value>) {
    if role == "user"
        && let Some(last) = contents
            .last_mut()
            .filter(|content| content["role"] == role)
    {
        last["parts"].as_array_mut().unwrap().extend(parts);
    } else {
        contents.push(json!({"role":role,"parts":parts}));
    }
}

impl AgentModel for GeminiModel {
    fn stream(&self, request: AgentModelRequest) -> BoxStream<'static, AgentModelEvent> {
        if let Some(ModelTool::WebSearch(search)) = request.active_model_tools().next()
            && (search.max_uses.is_some()
                || search.allowed_domains.is_some()
                || search.blocked_domains.is_some()
                || search.user_location.is_some())
        {
            return StreamError::invalid_request(
                "Gemini googleSearch does not support WebSearchModelTool options",
            );
        }
        self.http
            .stream(self.build_body(&request), GeminiStream::default())
    }
}

#[derive(Default)]
struct GeminiStream {
    reason: Option<Finish>,
    parts: Vec<Value>,
    usage: Option<AgentUsage>,
    grounding: Option<Value>,
}

impl NativeStream for GeminiStream {
    fn event(
        &mut self,
        chunk: Value,
        events: &mut Vec<AgentModelEvent>,
    ) -> Result<Option<Finish>, StreamError> {
        if let Some(error) = chunk.get("error") {
            return Err(StreamError::provider(error));
        }
        if let Some(usage) = chunk.get("usageMetadata") {
            let thoughts = usage["thoughtsTokenCount"].as_u64();
            self.usage = Some(AgentUsage {
                input_tokens: usage["promptTokenCount"]
                    .as_u64()
                    .unwrap_or(0)
                    .saturating_add(usage["toolUsePromptTokenCount"].as_u64().unwrap_or(0)),
                output_tokens: usage["candidatesTokenCount"]
                    .as_u64()
                    .unwrap_or(0)
                    .saturating_add(thoughts.unwrap_or(0)),
                cache_read_tokens: usage["cachedContentTokenCount"].as_u64().unwrap_or(0),
                reasoning_token_count: thoughts,
                ..Default::default()
            });
        }
        if chunk
            .pointer("/promptFeedback/blockReason")
            .and_then(Value::as_str)
            .is_some_and(|s| s != "BLOCK_REASON_UNSPECIFIED")
        {
            self.reason = Some(Finish::ContentFilter);
        }
        let Some(candidate) = chunk["candidates"].as_array().and_then(|candidates| {
            candidates
                .iter()
                .find(|candidate| candidate["index"].as_u64().unwrap_or(0) == 0)
        }) else {
            return Ok(None);
        };
        if let Some(metadata) = candidate.get("groundingMetadata") {
            let grounding = self.grounding.get_or_insert_with(|| json!({}));
            if let Some(fields) = metadata.as_object() {
                grounding.as_object_mut().unwrap().extend(fields.clone());
            }
        }
        if let Some(parts) = candidate
            .pointer("/content/parts")
            .and_then(Value::as_array)
        {
            for part in parts {
                if let Some(text) = part["text"].as_str().filter(|text| !text.is_empty()) {
                    events.push(if part["thought"] == true {
                        AgentModelEvent::ReasoningDelta {
                            text: text.into(),
                            redacted: None,
                        }
                    } else {
                        AgentModelEvent::TextDelta { text: text.into() }
                    });
                }
                self.parts.push(part.clone());
            }
        }
        self.reason = match candidate["finishReason"].as_str() {
            Some("STOP") => Some(Finish::Stop),
            Some("MAX_TOKENS") => Some(Finish::MaxTokens),
            Some(
                "SAFETY"
                | "RECITATION"
                | "BLOCKLIST"
                | "PROHIBITED_CONTENT"
                | "SPII"
                | "IMAGE_SAFETY"
                | "IMAGE_PROHIBITED_CONTENT"
                | "IMAGE_RECITATION"
                | "MODEL_ARMOR",
            ) => Some(Finish::ContentFilter),
            Some("MALFORMED_FUNCTION_CALL" | "UNEXPECTED_TOOL_CALL" | "TOO_MANY_TOOL_CALLS") => {
                return Err(StreamError::transport(
                    format!("Gemini finish reason: {}", candidate["finishReason"]),
                    false,
                ));
            }
            Some("FINISH_REASON_UNSPECIFIED") | None => self.reason,
            Some(_) => Some(Finish::Unknown),
        };
        Ok(None)
    }

    fn end(&mut self, events: &mut Vec<AgentModelEvent>) -> Result<Finish, StreamError> {
        let Some(mut reason) = self.reason else {
            return Err(StreamError::transport(
                "Gemini stream ended before finishReason",
                true,
            ));
        };
        let mut metadata = Map::new();
        if reason == Finish::Stop {
            let mut emitted_ids = HashSet::new();
            let mut calls = Vec::new();
            for (index, part) in self.parts.iter().enumerate() {
                if let Some(call) = part.get("functionCall") {
                    let name =
                        call["name"]
                            .as_str()
                            .filter(|s| !s.is_empty())
                            .ok_or_else(|| {
                                StreamError::transport(
                                    "Gemini function call is missing its name",
                                    false,
                                )
                            })?;
                    let id = call["id"].as_str().filter(|s| !s.is_empty());
                    if let Some(id) = id
                        && !emitted_ids.insert(id)
                    {
                        return Err(StreamError::transport(
                            "Gemini returned a duplicate function call ID",
                            false,
                        ));
                    }
                    calls.push(AgentModelEvent::ToolCallDelta {
                        index: Some(index),
                        tool_call_id: Some(
                            id.map_or_else(|| create_uid("gemini_call"), str::to_owned),
                        ),
                        tool_name: Some(name.into()),
                        input_text: None,
                        input: Some(call.get("args").cloned().unwrap_or_else(|| json!({}))),
                        metadata: id.map(|id| json!({FUNCTION_ID:id})),
                    });
                    reason = Finish::ToolCalls;
                }
            }
            events.extend(calls);
            // Preserve signed part boundaries and the original order, including for parallel calls.
            if self
                .parts
                .iter()
                .any(|part| part["thoughtSignature"].is_string())
            {
                metadata.insert(REPLAY_PARTS.into(), json!(self.parts));
            }
        }
        if let Some(grounding) = self.grounding.take() {
            if let Some(queries) = grounding["webSearchQueries"]
                .as_array()
                .filter(|q| !q.is_empty())
            {
                let id = create_uid("gemini_search");
                events.push(AgentModelEvent::ModelToolCall {
                    call: AgentToolCallPart {
                        tool_call_id: id.clone(),
                        tool_name: "web_search".into(),
                        input: json!({"queries":queries}),
                        metadata: None,
                    },
                });
                events.push(AgentModelEvent::ModelToolResult {
                    result: AgentToolResultPart {
                        tool_call_id: id,
                        tool_name: "web_search".into(),
                        output: grounding.clone(),
                        is_error: Some(false),
                    },
                });
            }
            metadata.insert("geminiGroundingMetadata".into(), grounding);
        }
        if !metadata.is_empty() {
            events.push(AgentModelEvent::MessageMetadata { metadata });
        }
        if let Some(usage) = self.usage.take() {
            events.push(AgentModelEvent::Usage { usage });
        }
        Ok(reason)
    }
}
