//! Native Anthropic Messages API with SSE streaming.

use std::collections::{BTreeMap, HashMap};

use futures::{StreamExt, stream::BoxStream};
use reqwest::header::{ACCEPT, HeaderMap, HeaderName, HeaderValue};
use serde_json::{Value, json};

use super::error_classification::{classify_http_error, is_retryable_http_status};
use super::sse::SseParser;
use crate::error::AgentError;
use crate::types::{
    AgentMessagePart, AgentMessageRole, AgentModel, AgentModelEvent, AgentModelFinishReason,
    AgentModelRequest, AgentToolCallPart, AgentToolResultPart, AgentUsage, ModelTool,
    ProviderErrorClass, WebSearchModelTool,
};

const REPLAY_BLOCKS: &str = "anthropicContentBlocks";

/// Model using the Anthropic Messages API.
pub struct AnthropicModel {
    client: reqwest::Client,
    endpoint: reqwest::Url,
    model_id: String,
    headers: HeaderMap,
}

impl AnthropicModel {
    /// `base_url` is the API root or a prefix ending in `/v1`.
    pub fn new(
        base_url: impl AsRef<str>,
        model_id: impl Into<String>,
        api_key: Option<String>,
        extra_headers: HashMap<String, String>,
    ) -> Result<Self, AgentError> {
        let mut endpoint = reqwest::Url::parse(base_url.as_ref().trim())
            .map_err(|e| AgentError::InvalidConfig(format!("invalid baseUrl: {e}")))?;
        if !matches!(endpoint.scheme(), "http" | "https")
            || endpoint.query().is_some()
            || endpoint.fragment().is_some()
        {
            return Err(AgentError::InvalidConfig(
                "Anthropic baseUrl must be an HTTP(S) URL without a query or fragment".into(),
            ));
        }
        let path = endpoint.path().trim_end_matches('/');
        let suffix = if path.ends_with("/v1") {
            "/messages"
        } else {
            "/v1/messages"
        };
        endpoint.set_path(&format!("{path}{suffix}"));

        let mut headers = HeaderMap::new();
        headers.insert(ACCEPT, HeaderValue::from_static("text/event-stream"));
        headers.insert("anthropic-version", HeaderValue::from_static("2023-06-01"));
        if let Some(key) = api_key.as_deref().map(str::trim).filter(|k| !k.is_empty()) {
            let mut value = HeaderValue::from_str(key)
                .map_err(|e| AgentError::InvalidConfig(format!("invalid apiKey: {e}")))?;
            value.set_sensitive(true);
            headers.insert("x-api-key", value);
        }
        for (k, v) in extra_headers {
            let invalid = |e| AgentError::InvalidConfig(format!("invalid header '{k}': {e}"));
            let name = HeaderName::from_bytes(k.as_bytes()).map_err(|e| invalid(e.to_string()))?;
            let mut value = HeaderValue::from_str(&v).map_err(|e| invalid(e.to_string()))?;
            if name == "x-api-key" || name == reqwest::header::AUTHORIZATION {
                value.set_sensitive(true);
            }
            headers.insert(name, value);
        }
        let client = reqwest::Client::builder()
            // Do not forward Anthropic's custom API key header to a redirect target.
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|e| AgentError::InvalidConfig(format!("failed to build HTTP client: {e}")))?;
        Ok(Self {
            client,
            endpoint,
            model_id: model_id.into(),
            headers,
        })
    }

    /// Build the Messages request. `options` can override the default `max_tokens` (4096).
    pub fn build_body(&self, request: &AgentModelRequest) -> Value {
        let mut messages = Vec::new();
        let mut role = "";
        let mut blocks = Vec::new();
        for message in &request.messages {
            let next_role = if message.role == AgentMessageRole::Assistant {
                "assistant"
            } else {
                "user"
            };
            if next_role != role && !blocks.is_empty() {
                messages.push(encode_turn(role, std::mem::take(&mut blocks)));
            }
            role = next_role;
            if role == "assistant"
                && let Some(replay) = message
                    .metadata
                    .as_ref()
                    .and_then(|m| m.get(REPLAY_BLOCKS))
                    .and_then(Value::as_array)
            {
                blocks.extend(replay.iter().cloned());
                continue;
            }
            for part in &message.content {
                match part {
                    AgentMessagePart::Text { text } if !text.is_empty() => {
                        blocks.push(json!({"type": "text", "text": text}));
                    }
                    AgentMessagePart::ToolCall(call) if role == "assistant" => {
                        blocks.push(json!({
                            "type": "tool_use", "id": call.tool_call_id,
                            "name": call.tool_name, "input": call.input,
                        }));
                    }
                    AgentMessagePart::ToolResult(result) if role == "user" => {
                        blocks.push(json!({
                            "type": "tool_result", "tool_use_id": result.tool_call_id,
                            "content": encode_tool_output(result),
                            "is_error": result.is_error.unwrap_or(false),
                        }));
                    }
                    _ => {}
                }
            }
        }
        if !blocks.is_empty() {
            messages.push(encode_turn(role, blocks));
        }
        let mut body = json!({"model": self.model_id, "messages": messages, "max_tokens": 4096});
        if let Some(system) = request.system_prompt.as_deref().filter(|s| !s.is_empty()) {
            body["system"] = json!(system);
        }
        if !request.tools.is_empty() {
            body["tools"] = Value::Array(request.tools.iter().map(|tool| json!({
                "name": tool.name, "description": tool.description, "input_schema": tool.input_schema,
            })).collect());
        }
        body.as_object_mut()
            .unwrap()
            .extend(request.options.clone());
        if let Some(ModelTool::WebSearch(search)) = request.active_model_tools().next() {
            let native = encode_web_search(search);
            if let Some(tools) = body["tools"].as_array_mut() {
                if !tools.iter().any(|tool| tool["name"] == "web_search") {
                    tools.push(native);
                }
            } else {
                body["tools"] = json!([native]);
            }
        }
        body["stream"] = json!(true);
        body
    }
}

fn encode_web_search(search: &WebSearchModelTool) -> Value {
    let mut tool = json!({"type": "web_search_20250305", "name": "web_search"});
    if let Some(max) = search.max_uses {
        tool["max_uses"] = json!(max);
    }
    if let Some(domains) = &search.allowed_domains {
        tool["allowed_domains"] = json!(domains);
    }
    if let Some(domains) = &search.blocked_domains {
        tool["blocked_domains"] = json!(domains);
    }
    if let Some(location) = &search.user_location {
        let mut value = json!({"type": "approximate"});
        for (key, field) in [
            ("country", &location.country),
            ("region", &location.region),
            ("city", &location.city),
            ("timezone", &location.timezone),
        ] {
            if let Some(field) = field {
                value[key] = json!(field);
            }
        }
        tool["user_location"] = value;
    }
    tool
}

fn encode_turn(role: &str, mut blocks: Vec<Value>) -> Value {
    if role == "user" {
        // All replies for a parallel batch must precede user text and hook context.
        blocks.sort_by_key(|block| block["type"] != "tool_result");
    }
    json!({"role": role, "content": blocks})
}

fn encode_tool_output(result: &AgentToolResultPart) -> Value {
    if let Some(text) = result.output.as_str() {
        return json!(text);
    }
    let mut output = result.output.clone();
    let mut images = Vec::new();
    if let Some(rows) = output
        .as_array_mut()
        .filter(|_| result.is_error != Some(true))
    {
        if result.tool_name == "read_files" {
            for row in rows.iter_mut().filter(|row| row["success"] == true) {
                if let Some(parts) = row["result"].as_array_mut() {
                    extract_images(parts, &mut images);
                }
            }
        } else if rows
            .iter()
            .all(|part| matches!(part["type"].as_str(), Some("text" | "image")))
        {
            extract_images(rows, &mut images);
        }
    }
    let text = output.to_string();
    if images.is_empty() {
        return json!(text);
    }
    images.insert(0, json!({"type": "text", "text": text}));
    json!(images)
}

fn extract_images(parts: &mut [Value], images: &mut Vec<Value>) {
    for part in parts.iter_mut().filter(|part| part["type"] == "image") {
        let (Some(media_type), Some(data)) = (part["mediaType"].as_str(), part["data"].as_str())
        else {
            continue;
        };
        if !matches!(
            media_type,
            "image/png" | "image/jpeg" | "image/gif" | "image/webp"
        ) {
            continue;
        }
        images.push(json!({
            "type": "image", "source": {"type": "base64", "media_type": media_type, "data": data},
        }));
        *part = json!({"type": "text", "text": "(see attached image)"});
    }
}

impl AgentModel for AnthropicModel {
    fn stream(&self, request: AgentModelRequest) -> BoxStream<'static, AgentModelEvent> {
        if let Some(ModelTool::WebSearch(search)) = request.active_model_tools().next() {
            if search.allowed_domains.is_some() && search.blocked_domains.is_some() {
                return futures::stream::iter([error_finish(
                    "Anthropic web_search cannot combine allowed_domains and blocked_domains"
                        .into(),
                    None,
                    ProviderErrorClass::Unknown,
                    false,
                )])
                .boxed();
            }
        }
        let req = self
            .client
            .post(self.endpoint.clone())
            .headers(self.headers.clone())
            .json(&self.build_body(&request));
        async_stream::stream! {
            let response = match req.send().await {
                Ok(response) => response,
                Err(err) => {
                    yield error_finish(format!("Provider request failed: {err}"), None,
                        ProviderErrorClass::Unknown, !err.is_builder());
                    return;
                }
            };
            let request_id = ["request-id", "x-request-id"].into_iter()
                .find_map(|key| response.headers().get(key)?.to_str().ok()
                    .map(str::trim).filter(|s| !s.is_empty()).map(str::to_owned));
            let status = response.status();
            if !status.is_success() {
                let body = response.text().await.unwrap_or_default();
                yield error_finish(format!("Provider returned HTTP {status}: {}", body.trim()),
                    request_id, classify_http_error(status.as_u16(), &body),
                    is_retryable_http_status(status.as_u16()));
                return;
            }

            let mut state = StreamState::default();
            let mut parser = SseParser::new();
            let mut bytes = response.bytes_stream();
            loop {
                let (payloads, eof) = match bytes.next().await {
                    Some(Ok(chunk)) => (parser.push(&chunk), false),
                    Some(Err(err)) => {
                        yield error_finish(format!("Provider stream interrupted: {err}"), request_id,
                            ProviderErrorClass::Unknown, true);
                        return;
                    }
                    None => (parser.finish(), true),
                };
                for payload in payloads {
                    let event: Value = match serde_json::from_str(&payload) {
                        Ok(event) => event,
                        Err(err) => {
                            yield error_finish(format!("Invalid Anthropic SSE payload: {err}"), request_id,
                                ProviderErrorClass::Unknown, true);
                            return;
                        }
                    };
                    match event["type"].as_str() {
                        Some("message_stop") => {
                            if let Some(metadata) = state.replay_metadata() {
                                yield AgentModelEvent::MessageMetadata { metadata };
                            }
                            if let Some(mut usage) = state.usage {
                                // Anthropic's input_tokens excludes both prompt cache counters.
                                usage.input_tokens = usage.input_tokens
                                    .saturating_add(usage.cache_read_tokens)
                                    .saturating_add(usage.cache_write_tokens);
                                yield AgentModelEvent::Usage { usage };
                            }
                            yield AgentModelEvent::Finish {
                                reason: state.reason.unwrap_or(AgentModelFinishReason::Unknown),
                                request_id, error: None, error_class: None, error_retryable: None,
                            };
                            return;
                        }
                        Some("error") => {
                            let error = &event["error"];
                            let status = match error["type"].as_str() {
                                Some("authentication_error") => 401,
                                Some("permission_error") => 403,
                                Some("rate_limit_error") => 429,
                                Some("overloaded_error") => 529,
                                Some("api_error") => 500,
                                _ => 400,
                            };
                            yield error_finish(error["message"].as_str().map(str::to_owned)
                                .unwrap_or_else(|| error.to_string()), request_id,
                                classify_http_error(status, &error.to_string()), is_retryable_http_status(status));
                            return;
                        }
                        _ => if let Some(delta) = state.handle_event(&event) { yield delta; },
                    }
                }
                if eof {
                    yield error_finish("Anthropic stream ended before message_stop".into(), request_id,
                        ProviderErrorClass::Unknown, true);
                    return;
                }
            }
        }.boxed()
    }
}

#[derive(Default)]
struct StreamState {
    reason: Option<AgentModelFinishReason>,
    usage: Option<AgentUsage>,
    blocks: BTreeMap<usize, ReplayBlock>,
}

struct ReplayBlock {
    value: Value,
    input_json: String,
}

impl ReplayBlock {
    fn apply(&mut self, delta: &Value) {
        let (field, chunk) = match delta["type"].as_str() {
            Some("text_delta") => ("text", "text"),
            Some("thinking_delta") => ("thinking", "thinking"),
            Some("signature_delta") => ("signature", "signature"),
            Some("input_json_delta") => {
                if let Some(fragment) = delta["partial_json"].as_str() {
                    self.input_json.push_str(fragment);
                }
                return;
            }
            Some("citations_delta") => {
                if !self.value["citations"].is_array() {
                    self.value["citations"] = json!([]);
                }
                if let Some(citations) = self.value["citations"].as_array_mut() {
                    citations.push(delta["citation"].clone());
                }
                return;
            }
            _ => return,
        };
        if let Some(fragment) = delta[chunk].as_str() {
            let mut text = self.value[field].as_str().unwrap_or_default().to_owned();
            text.push_str(fragment);
            self.value[field] = json!(text);
        }
    }

    fn finish(&mut self) -> bool {
        if !self.input_json.is_empty() {
            let Ok(input) = serde_json::from_str::<Value>(&self.input_json) else {
                return false;
            };
            self.value["input"] = input;
            self.input_json.clear();
        } else if self.value["type"] == "server_tool_use" && self.value.get("input").is_none() {
            self.value["input"] = json!({});
        }
        true
    }
}

impl StreamState {
    fn replay_metadata(&self) -> Option<serde_json::Map<String, Value>> {
        let preserve = self.reason == Some(AgentModelFinishReason::PauseTurn)
            || self.blocks.values().any(|block| {
                matches!(
                    block.value["type"].as_str(),
                    Some("server_tool_use" | "web_search_tool_result")
                ) || block.value["citations"]
                    .as_array()
                    .is_some_and(|c| !c.is_empty())
            });
        preserve.then(|| {
            let blocks: Vec<_> = self
                .blocks
                .values()
                .map(|block| block.value.clone())
                .collect();
            let citations: Vec<_> = blocks
                .iter()
                .filter_map(|block| block["citations"].as_array())
                .flatten()
                .cloned()
                .collect();
            let mut metadata = serde_json::Map::from_iter([(REPLAY_BLOCKS.into(), json!(blocks))]);
            if !citations.is_empty() {
                metadata.insert("citations".into(), json!(citations));
            }
            metadata
        })
    }

    fn handle_event(&mut self, event: &Value) -> Option<AgentModelEvent> {
        match event["type"].as_str()? {
            "message_start" => self.update_usage(&event["message"]["usage"]),
            "message_delta" => {
                self.update_usage(&event["usage"]);
                if let Some(reason) = event["delta"]["stop_reason"].as_str() {
                    self.reason = Some(match reason {
                        "end_turn" | "stop_sequence" => AgentModelFinishReason::Stop,
                        "max_tokens" | "model_context_window_exceeded" => {
                            AgentModelFinishReason::MaxTokens
                        }
                        "tool_use" => AgentModelFinishReason::ToolCalls,
                        "pause_turn" => AgentModelFinishReason::PauseTurn,
                        "refusal" => AgentModelFinishReason::ContentFilter,
                        _ => AgentModelFinishReason::Unknown,
                    });
                }
            }
            "content_block_start" => {
                let block = &event["content_block"];
                self.blocks.insert(
                    block_index(event)?,
                    ReplayBlock {
                        value: block.clone(),
                        input_json: String::new(),
                    },
                );
                match block["type"].as_str()? {
                    "text" => return text_delta(&block["text"]),
                    "thinking" => return reasoning_delta(&block["thinking"]),
                    "tool_use" => {
                        return Some(AgentModelEvent::ToolCallDelta {
                            index: Some(block_index(event)?),
                            tool_call_id: Some(block["id"].as_str()?.into()),
                            tool_name: Some(block["name"].as_str()?.into()),
                            input_text: None,
                            // An empty object is a placeholder for input_json_delta, not a final input.
                            input: block["input"]
                                .as_object()
                                .filter(|input| !input.is_empty())
                                .map(|_| block["input"].clone()),
                            metadata: None,
                        });
                    }
                    "web_search_tool_result" => {
                        return Some(AgentModelEvent::ModelToolResult {
                            result: AgentToolResultPart {
                                tool_call_id: block["tool_use_id"].as_str()?.into(),
                                tool_name: "web_search".into(),
                                output: block["content"].clone(),
                                is_error: Some(
                                    block["content"]["type"] == "web_search_tool_result_error",
                                ),
                            },
                        });
                    }
                    _ => {}
                }
            }
            "content_block_stop" => {
                let block = self.blocks.get_mut(&block_index(event)?)?;
                if block.finish() && block.value["type"] == "server_tool_use" {
                    let value = &block.value;
                    return Some(AgentModelEvent::ModelToolCall {
                        call: AgentToolCallPart {
                            tool_call_id: value["id"].as_str()?.into(),
                            tool_name: value["name"].as_str()?.into(),
                            input: value["input"].clone(),
                            metadata: None,
                        },
                    });
                }
            }
            "content_block_delta" => {
                let index = block_index(event)?;
                let block = self.blocks.get_mut(&index)?;
                block.apply(&event["delta"]);
                match event["delta"]["type"].as_str()? {
                    "text_delta" => return text_delta(&event["delta"]["text"]),
                    "thinking_delta" => return reasoning_delta(&event["delta"]["thinking"]),
                    "input_json_delta" if block.value["type"] == "tool_use" => {
                        return Some(AgentModelEvent::ToolCallDelta {
                            index: Some(index),
                            tool_call_id: None,
                            tool_name: None,
                            input_text: Some(event["delta"]["partial_json"].as_str()?.into()),
                            input: None,
                            metadata: None,
                        });
                    }
                    _ => {}
                }
            }
            _ => {}
        }
        None
    }

    fn update_usage(&mut self, usage: &Value) {
        if !usage.is_object() {
            return;
        }
        let output = self.usage.get_or_insert_with(AgentUsage::default);
        for (key, target) in [
            ("input_tokens", &mut output.input_tokens),
            ("output_tokens", &mut output.output_tokens),
            ("cache_read_input_tokens", &mut output.cache_read_tokens),
            (
                "cache_creation_input_tokens",
                &mut output.cache_write_tokens,
            ),
        ] {
            if let Some(tokens) = usage[key].as_u64() {
                *target = tokens;
            }
        }
    }
}

fn text_delta(text: &Value) -> Option<AgentModelEvent> {
    let text = text.as_str()?.to_owned();
    (!text.is_empty()).then_some(AgentModelEvent::TextDelta { text })
}

fn reasoning_delta(text: &Value) -> Option<AgentModelEvent> {
    let text = text.as_str()?.to_owned();
    (!text.is_empty()).then_some(AgentModelEvent::ReasoningDelta {
        text,
        redacted: None,
    })
}

fn block_index(event: &Value) -> Option<usize> {
    usize::try_from(event["index"].as_u64()?).ok()
}

fn error_finish(
    error: String,
    request_id: Option<String>,
    class: ProviderErrorClass,
    retryable: bool,
) -> AgentModelEvent {
    AgentModelEvent::Finish {
        reason: AgentModelFinishReason::Error,
        request_id,
        error: Some(error),
        error_class: Some(class),
        error_retryable: Some(retryable),
    }
}
