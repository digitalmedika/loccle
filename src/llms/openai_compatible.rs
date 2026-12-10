//! OpenAI-compatible provider (Chat Completions API with SSE streaming).
//!
//! Used for `providerId = "openai-compatible"` (requires `baseUrl`) and
//! `providerId = "openai"` (defaults to `https://api.openai.com/v1`).

use std::collections::HashMap;

use futures::StreamExt;
use futures::stream::BoxStream;
use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderName, HeaderValue};
use serde_json::{Map, Value, json};

use super::error_classification::{
    classify_http_error, classify_provider_error_value, is_retryable_http_status,
    is_retryable_provider_error_value,
};
use super::sse::SseParser;
use crate::error::AgentError;
use crate::types::{
    AgentMessage, AgentMessageRole, AgentModel, AgentModelEvent, AgentModelFinishReason,
    AgentModelRequest, AgentUsage, ProviderErrorClass,
};

pub struct OpenAICompatibleModel {
    client: reqwest::Client,
    endpoint: String,
    model_id: String,
    headers: HeaderMap,
}

impl OpenAICompatibleModel {
    pub fn new(
        base_url: impl Into<String>,
        model_id: impl Into<String>,
        api_key: Option<String>,
        extra_headers: HashMap<String, String>,
    ) -> Result<Self, AgentError> {
        let base_url = base_url.into();
        let endpoint = format!("{}/chat/completions", base_url.trim_end_matches('/'));

        let mut headers = HeaderMap::new();
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        if let Some(key) = api_key.filter(|k| !k.trim().is_empty()) {
            let value = HeaderValue::from_str(&format!("Bearer {}", key.trim()))
                .map_err(|e| AgentError::InvalidConfig(format!("invalid apiKey: {e}")))?;
            headers.insert(AUTHORIZATION, value);
        }
        for (k, v) in extra_headers {
            let name = HeaderName::from_bytes(k.as_bytes())
                .map_err(|e| AgentError::InvalidConfig(format!("invalid header '{k}': {e}")))?;
            let value = HeaderValue::from_str(&v)
                .map_err(|e| AgentError::InvalidConfig(format!("invalid header '{k}': {e}")))?;
            headers.insert(name, value);
        }

        let client = reqwest::Client::builder()
            .build()
            .map_err(|e| AgentError::InvalidConfig(format!("failed to build HTTP client: {e}")))?;

        Ok(Self {
            client,
            endpoint,
            model_id: model_id.into(),
            headers,
        })
    }

    /// Build the Chat Completions request body for an `AgentModelRequest`.
    pub fn build_body(&self, request: &AgentModelRequest) -> Value {
        build_chat_completions_body(&self.model_id, request)
    }
}

impl AgentModel for OpenAICompatibleModel {
    fn stream(&self, request: AgentModelRequest) -> BoxStream<'static, AgentModelEvent> {
        if let Some(tool) = request.active_model_tools().next() {
            let event = error_finish_full(
                format!(
                    "OpenAI Chat Completions does not support model tool '{}'",
                    tool.name()
                ),
                ProviderErrorClass::Unknown,
                None,
                Some(false),
            );
            return futures::stream::iter([event]).boxed();
        }
        let body = self.build_body(&request);
        let req = self
            .client
            .post(&self.endpoint)
            .headers(self.headers.clone())
            .json(&body);

        let stream = async_stream::stream! {
            let response = match req.send().await {
                Ok(r) => r,
                Err(e) => {
                    yield error_finish_full(
                        format!("Provider request failed: {e}"),
                        ProviderErrorClass::Unknown,
                        None,
                        Some(true),
                    );
                    return;
                }
            };

            let status = response.status();
            let request_id = response
                .headers()
                .get("x-request-id")
                .and_then(|v| v.to_str().ok())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            if !status.is_success() {
                let code = status.as_u16();
                let text = response.text().await.unwrap_or_default();
                let class = classify_http_error(code, &text);
                let retryable = is_retryable_http_status(code);
                yield error_finish_full(
                    format!("Provider returned HTTP {status}: {}", text.trim()),
                    class,
                    request_id,
                    Some(retryable),
                );
                return;
            }

            let mut state = ChunkState::default();
            let mut parser = SseParser::new();
            let mut bytes = response.bytes_stream();
            let mut done = false;

            while !done {
                let payloads = match bytes.next().await {
                    Some(Ok(chunk)) => parser.push(&chunk),
                    Some(Err(e)) => {
                        yield error_finish_full(
                            format!("Provider stream interrupted: {e}"),
                            ProviderErrorClass::Unknown,
                            request_id,
                            Some(true),
                        );
                        return;
                    }
                    None => {
                        done = true;
                        parser.finish()
                    }
                };
                for payload in payloads {
                    if payload.trim() == "[DONE]" {
                        done = true;
                        break;
                    }
                    match state.handle_payload(&payload) {
                        Ok(events) => {
                            for ev in events {
                                yield ev;
                            }
                        }
                        Err((msg, class, retryable)) => {
                            yield error_finish_full(msg, class, request_id, Some(retryable));
                            return;
                        }
                    }
                }
            }

            if let Some(usage) = state.usage.take() {
                yield AgentModelEvent::Usage { usage };
            }
            yield AgentModelEvent::Finish {
                reason: state.finish_reason.unwrap_or(AgentModelFinishReason::Unknown),
                request_id,
                error: None,
                error_class: None,
                error_retryable: None,
            };
        };
        stream.boxed()
    }
}

// =============================================================================
// Request encoding
// =============================================================================

pub(crate) fn build_chat_completions_body(model_id: &str, request: &AgentModelRequest) -> Value {
    let mut messages = Vec::new();
    if let Some(system) = request.system_prompt.as_deref().filter(|s| !s.is_empty()) {
        messages.push(json!({ "role": "system", "content": system }));
    }
    // Chat Completions accepts images on user messages, not tool messages.
    // Keep all replies to a parallel batch adjacent before attaching its images.
    let mut images = Vec::new();
    for message in &request.messages {
        if message.role != AgentMessageRole::Tool && !images.is_empty() {
            messages.push(json!({"role":"user", "content": std::mem::take(&mut images)}));
        }
        encode_message(message, &mut messages, &mut images);
    }
    if !images.is_empty() {
        messages.push(json!({"role":"user", "content": images}));
    }

    let mut body = Map::new();
    body.insert("model".into(), json!(model_id));
    body.insert("messages".into(), Value::Array(messages));
    body.insert("stream".into(), json!(true));
    body.insert("stream_options".into(), json!({ "include_usage": true }));
    if !request.tools.is_empty() {
        let tools: Vec<Value> = request
            .tools
            .iter()
            .map(|t| {
                json!({
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.input_schema,
                    }
                })
            })
            .collect();
        body.insert("tools".into(), Value::Array(tools));
    }
    for (k, v) in &request.options {
        body.insert(k.clone(), v.clone());
    }
    Value::Object(body)
}

fn encode_message(message: &AgentMessage, out: &mut Vec<Value>, images: &mut Vec<Value>) {
    match message.role {
        AgentMessageRole::User => {
            let text = message.text();
            out.push(json!({ "role": "user", "content": text }));
            // Any tool results attached to a user message are still sent with role `tool`.
            encode_tool_results(message, out, images);
        }
        AgentMessageRole::Assistant => {
            let text = message.text();
            let reasoning = message.reasoning_text();
            let tool_calls: Vec<Value> = message
                .tool_calls()
                .map(|call| {
                    let mut obj = Map::new();
                    obj.insert("id".into(), json!(call.tool_call_id));
                    obj.insert("type".into(), json!("function"));
                    obj.insert(
                        "function".into(),
                        json!({
                            "name": call.tool_name,
                            "arguments": serde_json::to_string(&call.input)
                                .unwrap_or_else(|_| "{}".into()),
                        }),
                    );
                    if let Some(extra) = call.metadata.as_ref().and_then(|m| m.get("extra_content"))
                    {
                        obj.insert("extra_content".into(), extra.clone());
                    }
                    Value::Object(obj)
                })
                .collect();
            let mut obj = Map::new();
            obj.insert("role".into(), json!("assistant"));
            obj.insert(
                "content".into(),
                if text.is_empty() && !tool_calls.is_empty() {
                    Value::Null
                } else {
                    json!(text)
                },
            );
            if !reasoning.is_empty() {
                obj.insert("reasoning_content".into(), json!(reasoning));
            }
            if !tool_calls.is_empty() {
                obj.insert("tool_calls".into(), Value::Array(tool_calls));
            }
            out.push(Value::Object(obj));
        }
        AgentMessageRole::Tool => encode_tool_results(message, out, images),
    }
}

fn is_content_parts_array(parts: &[Value]) -> bool {
    !parts.is_empty()
        && parts.iter().all(|part| {
            matches!(
                part.get("type").and_then(Value::as_str),
                Some("text" | "image")
            )
        })
}

fn extract_images_from_parts(
    parts: &mut [Value],
    tool_call_id: &str,
    label: &str,
    images: &mut Vec<Value>,
) {
    for part in parts {
        if part["type"] != "image" {
            continue;
        }
        let (Some(mime), Some(data)) = (part["mediaType"].as_str(), part["data"].as_str()) else {
            continue;
        };
        if !matches!(
            mime,
            "image/png" | "image/jpeg" | "image/gif" | "image/webp"
        ) {
            continue;
        }
        images.push(json!({"type":"text", "text":format!("Image from {tool_call_id} ({label})")}));
        images.push(
            json!({"type":"image_url", "image_url":{"url":format!("data:{mime};base64,{data}")}}),
        );
        *part = json!({"type":"text", "text":"(see following user message for image)"});
    }
}

fn encode_tool_results(message: &AgentMessage, out: &mut Vec<Value>, images: &mut Vec<Value>) {
    for res in message.tool_results() {
        let content = match &res.output {
            Value::String(s) => s.clone(),
            Value::Array(rows) if res.tool_name == "read_files" && res.is_error != Some(true) => {
                let mut rows = rows.clone();
                for row in &mut rows {
                    if row.get("success") != Some(&Value::Bool(true)) {
                        continue;
                    }
                    let query = row["query"].as_str().unwrap_or("image").to_owned();
                    let Some(parts) = row.get_mut("result").and_then(Value::as_array_mut) else {
                        continue;
                    };
                    extract_images_from_parts(parts, &res.tool_call_id, &query, images);
                }
                Value::Array(rows).to_string()
            }
            Value::Array(parts) if res.is_error != Some(true) && is_content_parts_array(parts) => {
                let mut parts = parts.clone();
                extract_images_from_parts(&mut parts, &res.tool_call_id, &res.tool_name, images);
                Value::Array(parts).to_string()
            }
            other => other.to_string(),
        };
        out.push(json!({
            "role": "tool",
            "tool_call_id": res.tool_call_id,
            "content": content,
        }));
    }
}

// =============================================================================
// Response decoding
// =============================================================================

#[derive(Default)]
pub(crate) struct ChunkState {
    pub finish_reason: Option<AgentModelFinishReason>,
    pub usage: Option<AgentUsage>,
}

impl ChunkState {
    /// Convert a single SSE payload (JSON chunk) into model events. `Err` indicates
    /// the provider sent an inline error mid-stream.
    pub(crate) fn handle_payload(
        &mut self,
        payload: &str,
    ) -> Result<Vec<AgentModelEvent>, (String, ProviderErrorClass, bool)> {
        let chunk: Value = match serde_json::from_str(payload) {
            Ok(v) => v,
            // Ignore non-JSON payloads (e.g. keep-alive frames).
            Err(_) => return Ok(Vec::new()),
        };

        if let Some(err) = chunk.get("error") {
            let msg = err
                .get("message")
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| err.to_string());
            let class = classify_provider_error_value(err);
            let retryable = is_retryable_provider_error_value(err);
            return Err((msg, class, retryable));
        }

        let mut events = Vec::new();

        if let Some(choice) = chunk
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|c| c.first())
        {
            if let Some(delta) = choice.get("delta") {
                for key in ["reasoning_content", "reasoning"] {
                    if let Some(text) = delta.get(key).and_then(Value::as_str) {
                        if !text.is_empty() {
                            events.push(AgentModelEvent::ReasoningDelta {
                                text: text.to_string(),
                                redacted: None,
                            });
                        }
                        break;
                    }
                }
                if let Some(text) = delta.get("content").and_then(Value::as_str)
                    && !text.is_empty()
                {
                    events.push(AgentModelEvent::TextDelta {
                        text: text.to_string(),
                    });
                }
                if let Some(calls) = delta.get("tool_calls").and_then(Value::as_array) {
                    for (pos, call) in calls.iter().enumerate() {
                        let function = call.get("function");
                        let metadata = call
                            .get("extra_content")
                            .map(|ec| json!({ "extra_content": ec }));
                        events.push(AgentModelEvent::ToolCallDelta {
                            index: call
                                .get("index")
                                .and_then(Value::as_u64)
                                .map(|i| i as usize)
                                .or(Some(pos)),
                            tool_call_id: call
                                .get("id")
                                .and_then(Value::as_str)
                                .filter(|s| !s.is_empty())
                                .map(str::to_string),
                            tool_name: function
                                .and_then(|f| f.get("name"))
                                .and_then(Value::as_str)
                                .filter(|s| !s.is_empty())
                                .map(str::to_string),
                            input_text: function
                                .and_then(|f| f.get("arguments"))
                                .and_then(Value::as_str)
                                .filter(|s| !s.is_empty())
                                .map(str::to_string),
                            input: None,
                            metadata,
                        });
                    }
                }
            }
            if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str) {
                self.finish_reason = Some(map_finish_reason(reason));
            }
        }

        if let Some(usage) = chunk.get("usage").filter(|u| u.is_object()) {
            self.usage = Some(parse_usage(usage));
        }

        Ok(events)
    }
}

pub(crate) fn map_finish_reason(reason: &str) -> AgentModelFinishReason {
    match reason {
        "stop" | "end_turn" => AgentModelFinishReason::Stop,
        "tool_calls" | "function_call" => AgentModelFinishReason::ToolCalls,
        "length" | "max_tokens" => AgentModelFinishReason::MaxTokens,
        "content_filter" => AgentModelFinishReason::ContentFilter,
        _ => AgentModelFinishReason::Unknown,
    }
}

fn parse_usage(usage: &Value) -> AgentUsage {
    let num = |v: Option<&Value>| v.and_then(Value::as_u64).unwrap_or(0);
    AgentUsage {
        input_tokens: num(usage.get("prompt_tokens")),
        output_tokens: num(usage.get("completion_tokens")),
        cache_read_tokens: num(usage.pointer("/prompt_tokens_details/cached_tokens")),
        cache_write_tokens: 0,
        reasoning_token_count: usage
            .pointer("/completion_tokens_details/reasoning_tokens")
            .and_then(Value::as_u64),
        total_cost: usage.get("cost").and_then(Value::as_f64),
    }
}

fn error_finish_full(
    error: String,
    class: ProviderErrorClass,
    request_id: Option<String>,
    retryable: Option<bool>,
) -> AgentModelEvent {
    AgentModelEvent::Finish {
        reason: AgentModelFinishReason::Error,
        request_id,
        error: Some(error),
        error_class: Some(class),
        error_retryable: retryable,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{AgentMessagePart, AgentToolDefinition, AgentToolResultPart};

    #[test]
    fn parallel_replies_stay_together_before_their_images() {
        let reply = |id: &str, name: &str, output| {
            AgentMessage::tool_result(AgentToolResultPart {
                tool_call_id: id.into(),
                tool_name: name.into(),
                output,
                is_error: None,
            })
        };
        let read = reply(
            "a",
            "read_files",
            json!([{"query":"a.png", "success":true, "result":[
                {"type":"image", "mediaType":"image/png", "data":"AQID"}
            ]}]),
        );
        let request = AgentModelRequest {
            system_prompt: None,
            tools: vec![],
            options: Map::new(),
            model_tools: vec![],
            messages: vec![
                read,
                reply("b", "other", json!("ok")),
                AgentMessage::user("next"),
            ],
        };
        let body = build_chat_completions_body("vision", &request);
        let messages = body["messages"].as_array().unwrap();
        assert_eq!(messages[0]["tool_call_id"], "a");
        assert!(!messages[0]["content"].as_str().unwrap().contains("AQID"));
        assert_eq!(messages[1]["tool_call_id"], "b");
        assert_eq!(messages[2]["role"], "user");
        assert_eq!(
            messages[2]["content"][1]["image_url"]["url"],
            "data:image/png;base64,AQID"
        );
        assert_eq!(messages[3]["content"], "next");
    }

    #[test]
    fn direct_multimodal_tool_result_splits_images_into_following_user_message() {
        let ask_reply = AgentMessage::tool_result(AgentToolResultPart {
            tool_call_id: "q1".into(),
            tool_name: "ask_question".into(),
            output: json!([
                {"type": "text", "text": "Use this layout"},
                {"type": "image", "mediaType": "image/webp", "data": "UklGRg=="}
            ]),
            is_error: None,
        });
        let request = AgentModelRequest {
            system_prompt: None,
            tools: vec![],
            options: Map::new(),
            model_tools: vec![],
            messages: vec![ask_reply],
        };
        let body = build_chat_completions_body("vision", &request);
        let messages = body["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0]["role"], "tool");
        assert_eq!(messages[0]["tool_call_id"], "q1");
        assert!(
            !messages[0]["content"]
                .as_str()
                .unwrap()
                .contains("UklGRg==")
        );
        assert_eq!(messages[1]["role"], "user");
        assert_eq!(
            messages[1]["content"][0]["text"],
            "Image from q1 (ask_question)"
        );
        assert_eq!(
            messages[1]["content"][1]["image_url"]["url"],
            "data:image/webp;base64,UklGRg=="
        );
    }

    #[test]
    fn builds_body_with_system_tools_and_history() {
        let mut assistant = AgentMessage::new(
            AgentMessageRole::Assistant,
            vec![
                AgentMessagePart::Reasoning {
                    text: "cek kota".into(),
                    redacted: None,
                    metadata: None,
                },
                AgentMessagePart::tool_call("call_1", "get_weather", json!({ "city": "Jakarta" })),
            ],
        );
        assistant.model_info = None;
        let tool = AgentMessage::tool_result(AgentToolResultPart {
            tool_call_id: "call_1".into(),
            tool_name: "get_weather".into(),
            output: json!({ "forecast": "cerah" }),
            is_error: None,
        });
        let mut options = Map::new();
        options.insert("temperature".into(), json!(0.2));
        let request = AgentModelRequest {
            system_prompt: Some("Kamu asisten.".into()),
            messages: vec![AgentMessage::user("Cuaca?"), assistant, tool],
            tools: vec![AgentToolDefinition::new(
                "get_weather",
                "Cuaca kota",
                json!({ "type": "object" }),
            )],
            options,
            model_tools: vec![],
        };

        let body = build_chat_completions_body("m1", &request);
        assert_eq!(body["model"], "m1");
        assert_eq!(body["stream"], true);
        assert_eq!(body["temperature"], 0.2);
        assert_eq!(body["tools"][0]["function"]["name"], "get_weather");
        let msgs = body["messages"].as_array().unwrap();
        assert_eq!(
            msgs[0],
            json!({ "role": "system", "content": "Kamu asisten." })
        );
        assert_eq!(msgs[1], json!({ "role": "user", "content": "Cuaca?" }));
        assert_eq!(msgs[2]["content"], Value::Null);
        assert_eq!(msgs[2]["reasoning_content"], "cek kota");
        assert_eq!(
            msgs[2]["tool_calls"][0]["function"]["arguments"],
            "{\"city\":\"Jakarta\"}"
        );
        assert_eq!(
            msgs[3],
            json!({ "role": "tool", "tool_call_id": "call_1", "content": "{\"forecast\":\"cerah\"}" })
        );
    }

    #[test]
    fn decodes_text_reasoning_tool_calls_usage_and_finish() {
        let mut st = ChunkState::default();
        let ev = st
            .handle_payload(
                r#"{"choices":[{"delta":{"reasoning_content":"hmm","content":"Hai"}}]}"#,
            )
            .unwrap();
        assert_eq!(
            ev,
            vec![
                AgentModelEvent::ReasoningDelta {
                    text: "hmm".into(),
                    redacted: None
                },
                AgentModelEvent::TextDelta { text: "Hai".into() },
            ]
        );

        let ev = st
            .handle_payload(
                r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"f","arguments":"{\"a\""}}]}}]}"#,
            )
            .unwrap();
        assert_eq!(
            ev,
            vec![AgentModelEvent::ToolCallDelta {
                index: Some(0),
                tool_call_id: Some("c1".into()),
                tool_name: Some("f".into()),
                input_text: Some("{\"a\"".into()),
                input: None,
                metadata: None,
            }]
        );

        st.handle_payload(r#"{"choices":[{"delta":{},"finish_reason":"tool_calls"}]}"#)
            .unwrap();
        st.handle_payload(
            r#"{"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":5,"prompt_tokens_details":{"cached_tokens":4}}}"#,
        )
        .unwrap();
        assert_eq!(st.finish_reason, Some(AgentModelFinishReason::ToolCalls));
        let usage = st.usage.unwrap();
        assert_eq!(
            (
                usage.input_tokens,
                usage.output_tokens,
                usage.cache_read_tokens
            ),
            (10, 5, 4)
        );
    }

    #[test]
    fn stream_error_payload_becomes_error_finish() {
        let mut st = ChunkState::default();
        let err = st
            .handle_payload(r#"{"error":{"message":"too long","code":"context_length_exceeded"}}"#)
            .unwrap_err();
        assert_eq!(
            err,
            (
                "too long".into(),
                ProviderErrorClass::ContextWindowExceeded,
                false
            )
        );
    }

    #[test]
    fn classifies_auth_errors() {
        assert_eq!(classify_http_error(401, ""), ProviderErrorClass::Auth);
        assert_eq!(
            classify_http_error(500, "boom"),
            ProviderErrorClass::Unknown
        );
    }
}
