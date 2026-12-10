//! Shared HTTP/SSE transport for native provider adapters.

use std::collections::HashMap;

use futures::{StreamExt, stream::BoxStream};
use reqwest::header::{ACCEPT, HeaderMap, HeaderName, HeaderValue};
use serde_json::{Value, json};

use super::{
    classify_http_error, classify_provider_error_value, is_retryable_http_status,
    is_retryable_provider_error_value, sse::SseParser,
};
use crate::error::AgentError;
use crate::types::{
    AgentModelEvent, AgentModelFinishReason, AgentToolResultPart, ProviderErrorClass,
};

pub(super) fn base_url(url: &str) -> Result<reqwest::Url, AgentError> {
    let url = reqwest::Url::parse(url.trim())
        .map_err(|err| AgentError::InvalidConfig(format!("invalid baseUrl: {err}")))?;
    if !matches!(url.scheme(), "http" | "https")
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return Err(AgentError::InvalidConfig(
            "baseUrl must be an HTTP(S) URL without a query or fragment".into(),
        ));
    }
    Ok(url)
}

pub(super) struct NativeHttp {
    client: reqwest::Client,
    endpoint: reqwest::Url,
    headers: HeaderMap,
}

impl NativeHttp {
    pub(super) fn new(
        endpoint: reqwest::Url,
        auth_header: &'static str,
        key_prefix: &str,
        api_key: Option<String>,
        extra_headers: HashMap<String, String>,
    ) -> Result<Self, AgentError> {
        let mut headers = HeaderMap::new();
        headers.insert(ACCEPT, HeaderValue::from_static("text/event-stream"));
        if let Some(key) = api_key.as_deref().map(str::trim).filter(|k| !k.is_empty()) {
            let mut value = HeaderValue::from_str(&format!("{key_prefix}{key}"))
                .map_err(|err| AgentError::InvalidConfig(format!("invalid apiKey: {err}")))?;
            value.set_sensitive(true);
            headers.insert(auth_header, value);
        }
        for (key, value) in extra_headers {
            let invalid = |err| AgentError::InvalidConfig(format!("invalid header '{key}': {err}"));
            let name =
                HeaderName::from_bytes(key.as_bytes()).map_err(|err| invalid(err.to_string()))?;
            let mut value =
                HeaderValue::from_str(&value).map_err(|err| invalid(err.to_string()))?;
            if name == auth_header || name == "authorization" || name == "x-goog-api-key" {
                value.set_sensitive(true);
            }
            headers.insert(name, value);
        }
        let client = reqwest::Client::builder()
            // Custom credential headers must not reach redirect targets.
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|err| {
                AgentError::InvalidConfig(format!("failed to build HTTP client: {err}"))
            })?;
        Ok(Self {
            client,
            endpoint,
            headers,
        })
    }

    pub(super) fn stream(
        &self,
        body: Value,
        mut state: impl NativeStream + Send + 'static,
    ) -> BoxStream<'static, AgentModelEvent> {
        let req = self
            .client
            .post(self.endpoint.clone())
            .headers(self.headers.clone())
            .json(&body);
        async_stream::stream! {
            let response = match req.send().await {
                Ok(response) => response,
                Err(err) => {
                    yield StreamError::transport(format!("Provider request failed: {err}"), !err.is_builder()).finish(None);
                    return;
                }
            };
            let request_id = ["x-request-id", "request-id", "x-goog-request-id"].into_iter()
                .find_map(|name| response.headers().get(name)?.to_str().ok()
                    .map(str::trim).filter(|id| !id.is_empty()).map(str::to_owned));
            let status = response.status();
            if !status.is_success() {
                let body = response.text().await.unwrap_or_default();
                yield StreamError {
                    message: format!("Provider returned HTTP {status}: {}", body.trim()),
                    class: classify_http_error(status.as_u16(), &body),
                    retryable: is_retryable_http_status(status.as_u16()),
                }.finish(request_id);
                return;
            }

            let mut parser = SseParser::new();
            let mut bytes = response.bytes_stream();
            loop {
                let (payloads, eof) = match bytes.next().await {
                    Some(Ok(chunk)) => (parser.push(&chunk), false),
                    Some(Err(err)) => {
                        yield StreamError::transport(format!("Provider stream interrupted: {err}"), true).finish(request_id);
                        return;
                    }
                    None => (parser.finish(), true),
                };
                for payload in payloads {
                    let payload = payload.trim();
                    if payload.is_empty() { continue; }
                    let mut events = Vec::new();
                    let result = if payload == "[DONE]" {
                        state.end(&mut events).map(Some)
                    } else {
                        serde_json::from_str::<Value>(payload)
                            .map_err(|err| StreamError::transport(format!("Invalid provider SSE payload: {err}"), true))
                            .and_then(|event| state.event(event, &mut events))
                    };
                    for event in events { yield event; }
                    match result {
                        Ok(Some(reason)) => { yield finish(reason, request_id); return; }
                        Ok(None) => {}
                        Err(err) => { yield err.finish(request_id); return; }
                    }
                }
                if eof {
                    let mut events = Vec::new();
                    let result = state.end(&mut events);
                    for event in events { yield event; }
                    yield match result {
                        Ok(reason) => finish(reason, request_id),
                        Err(err) => err.finish(request_id),
                    };
                    return;
                }
            }
        }.boxed()
    }
}

pub(super) trait NativeStream {
    fn event(
        &mut self,
        event: Value,
        events: &mut Vec<AgentModelEvent>,
    ) -> Result<Option<AgentModelFinishReason>, StreamError>;
    fn end(
        &mut self,
        events: &mut Vec<AgentModelEvent>,
    ) -> Result<AgentModelFinishReason, StreamError>;
}

pub(super) struct StreamError {
    message: String,
    class: ProviderErrorClass,
    retryable: bool,
}

impl StreamError {
    pub(super) fn invalid_request(message: &str) -> BoxStream<'static, AgentModelEvent> {
        futures::stream::once(std::future::ready(
            Self::transport(message, false).finish(None),
        ))
        .boxed()
    }

    pub(super) fn transport(message: impl Into<String>, retryable: bool) -> Self {
        Self {
            message: message.into(),
            class: ProviderErrorClass::Unknown,
            retryable,
        }
    }

    pub(super) fn provider(error: &Value) -> Self {
        // Streaming errors often carry a symbolic code instead of an HTTP status.
        let status = match error["code"].as_str().or_else(|| error["status"].as_str()) {
            Some("invalid_api_key" | "UNAUTHENTICATED") => Some(401),
            Some("permission_denied" | "PERMISSION_DENIED") => Some(403),
            Some("rate_limit_exceeded" | "RESOURCE_EXHAUSTED") => Some(429),
            Some("server_error" | "INTERNAL") => Some(500),
            Some("overloaded_error" | "UNAVAILABLE") => Some(503),
            _ => None,
        };
        Self {
            message: error["message"]
                .as_str()
                .map_or_else(|| error.to_string(), str::to_owned),
            class: status.map_or_else(
                || classify_provider_error_value(error),
                |status| classify_http_error(status, &error.to_string()),
            ),
            retryable: status.map_or_else(
                || is_retryable_provider_error_value(error),
                is_retryable_http_status,
            ),
        }
    }

    fn finish(self, request_id: Option<String>) -> AgentModelEvent {
        AgentModelEvent::Finish {
            reason: AgentModelFinishReason::Error,
            request_id,
            error: Some(self.message),
            error_class: Some(self.class),
            error_retryable: Some(self.retryable),
        }
    }
}

fn finish(reason: AgentModelFinishReason, request_id: Option<String>) -> AgentModelEvent {
    AgentModelEvent::Finish {
        reason,
        request_id,
        error: None,
        error_class: None,
        error_retryable: None,
    }
}

/// Split SDK image attachments out of the textual JSON tool output.
pub(super) fn tool_output(result: &AgentToolResultPart) -> (String, Vec<(String, String)>) {
    if let Some(text) = result.output.as_str() {
        return (text.to_owned(), Vec::new());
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
            .all(|part| matches!(part["type"].as_str(), Some("image" | "text")))
        {
            extract_images(rows, &mut images);
        }
    }
    (output.to_string(), images)
}

fn extract_images(parts: &mut [Value], images: &mut Vec<(String, String)>) {
    for part in parts.iter_mut().filter(|part| part["type"] == "image") {
        if let (
            Some(mime @ ("image/png" | "image/jpeg" | "image/webp" | "image/gif")),
            Some(data),
        ) = (part["mediaType"].as_str(), part["data"].as_str())
        {
            images.push((mime.to_owned(), data.to_owned()));
            *part = json!({"type":"text", "text":"(see attached image)"});
        }
    }
}
