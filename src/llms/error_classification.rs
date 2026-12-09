//! Provider error and retryability classification
//! (equivalent to `@cline/llms/src/providers/error-classification.ts`).

use std::collections::HashSet;

use serde_json::Value;

use crate::types::ProviderErrorClass;

const MAX_WALK_DEPTH: usize = 8;

const CONTEXT_WINDOW_CODES: &[&str] = &["context_length_exceeded"];
const AUTH_STATUSES: &[u16] = &[401, 403];
const CONTEXT_WINDOW_STATUSES: &[u16] = &[400, 413, 422];
const RATE_LIMIT_STATUS: u16 = 429;
const RETRYABLE_STATUSES: &[u16] = &[408, 409, 425, 429, 500, 502, 503, 504, 529];

const DETAIL_KEYS: &[&str] = &[
    "message",
    "detail",
    "error_message",
    "error",
    "errors",
    "cause",
    "responseBody",
    "data",
    "value",
    "param",
];

const STATUS_KEYS: &[&str] = &["status", "statusCode", "code"];

#[derive(Default)]
struct ErrorSignals {
    messages: Vec<String>,
    statuses: HashSet<u16>,
    codes: HashSet<String>,
}

impl ErrorSignals {
    fn record_status(&mut self, status: u16) {
        if (100..=599).contains(&status) {
            self.statuses.insert(status);
        }
    }

    fn record_status_value(&mut self, value: &Value) {
        match value {
            Value::Number(n) => {
                if let Some(code) = n.as_u64().and_then(|v| u16::try_from(v).ok()) {
                    self.record_status(code);
                }
            }
            Value::String(s) => {
                let trimmed = s.trim();
                if trimmed.len() == 3
                    && trimmed.bytes().all(|b| b.is_ascii_digit())
                    && let Ok(code) = trimmed.parse::<u16>()
                {
                    self.record_status(code);
                }
            }
            _ => {}
        }
    }
}

fn collect_signals_value(value: &Value, signals: &mut ErrorSignals, depth: usize) {
    if depth > MAX_WALK_DEPTH {
        return;
    }
    match value {
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
        Value::String(s) => collect_signals_str(s, signals, depth),
        Value::Array(items) => {
            for item in items {
                collect_signals_value(item, signals, depth + 1);
            }
        }
        Value::Object(map) => {
            for key in STATUS_KEYS {
                if let Some(v) = map.get(*key) {
                    signals.record_status_value(v);
                }
            }
            for key in ["code", "type", "name"] {
                if let Some(code) = map.get(key).and_then(Value::as_str).map(str::trim)
                    && !code.is_empty()
                {
                    signals.codes.insert(code.to_string());
                }
            }
            for key in DETAIL_KEYS {
                if let Some(nested) = map.get(*key)
                    && !nested.is_number()
                {
                    collect_signals_value(nested, signals, depth + 1);
                }
            }
        }
    }
}

fn collect_signals_str(raw: &str, signals: &mut ErrorSignals, depth: usize) {
    if depth > MAX_WALK_DEPTH {
        return;
    }
    let text = raw.trim();
    if text.is_empty() {
        return;
    }
    signals.messages.push(text.to_string());

    if (text.starts_with('{') || text.starts_with('['))
        && let Ok(parsed) = serde_json::from_str::<Value>(text)
    {
        collect_signals_value(&parsed, signals, depth + 1);
        return;
    }

    // Extract embedded JSON body after a prefix such as `Provider returned HTTP 400 Bad Request: {...}`.
    if let Some(brace_pos) = text.find('{')
        && brace_pos > 0
        && let Ok(parsed) = serde_json::from_str::<Value>(&text[brace_pos..])
    {
        collect_signals_value(&parsed, signals, depth + 1);
    }

    for status in extract_embedded_statuses(text) {
        signals.record_status(status);
    }
}

/// Extract 3-digit HTTP statuses from patterns like `"code": 400`, `"status": "503"`, or `HTTP 429`.
fn extract_embedded_statuses(text: &str) -> Vec<u16> {
    let mut out = Vec::new();
    let lower = text.to_ascii_lowercase();

    // Match `http 429` or `http/1.1 503`.
    for marker in ["http ", "http/1.1 ", "http/2 "] {
        let mut search_from = 0;
        while let Some(idx) = lower[search_from..].find(marker) {
            let start = search_from + idx + marker.len();
            if let Some(code) = parse_leading_three_digits(&lower[start..]) {
                out.push(code);
            }
            search_from = start;
        }
    }

    // Match `"code": 400` or `"status": "429"`.
    for key in ["\"code\"", "\"status\"", "\"statuscode\""] {
        let mut search_from = 0;
        while let Some(idx) = lower[search_from..].find(key) {
            let after_key = search_from + idx + key.len();
            let rest = lower[after_key..].trim_start();
            if let Some(after_colon) = rest.strip_prefix(':') {
                let candidate = after_colon.trim_start().trim_start_matches('"');
                if let Some(code) = parse_leading_three_digits(candidate) {
                    out.push(code);
                }
            }
            search_from = after_key;
        }
    }

    out
}

fn parse_leading_three_digits(s: &str) -> Option<u16> {
    let bytes = s.as_bytes();
    if bytes.len() < 3
        || !bytes[0].is_ascii_digit()
        || !bytes[1].is_ascii_digit()
        || !bytes[2].is_ascii_digit()
    {
        return None;
    }
    if bytes.get(3).is_some_and(u8::is_ascii_digit) {
        return None;
    }
    s[..3].parse::<u16>().ok()
}

fn matches_rate_limit_message(message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    for needle in [
        "rate limit",
        "rate-limit",
        "rate_limit",
        "ratelimit",
        "per minute",
        "per-minute",
        "per_minute",
    ] {
        if lower.contains(needle) {
            return true;
        }
    }
    false
}

fn matches_context_window_message(message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    let compact: String = lower.split_whitespace().collect::<Vec<_>>().join(" ");

    for needle in [
        "context length",
        "context window",
        "context limit",
        "contextlength",
        "contextwindow",
        "maximum context",
        "tokens exceed",
        "token exceeds",
        "tokens exceeds",
        "token exceed",
        "too many tokens",
        "input is too long",
        "prompt is too long",
        "reduce the length of the messages or completion",
    ] {
        if compact.contains(needle) {
            return true;
        }
    }

    if let Some(pos) = compact.find("requested input length")
        && let Some(exc) = compact[pos..].find("exceeds")
        && compact[pos + exc..].contains("maximum")
    {
        return true;
    }

    false
}

fn verdict_from_signals(signals: &ErrorSignals) -> ProviderErrorClass {
    if signals
        .codes
        .iter()
        .any(|c| CONTEXT_WINDOW_CODES.contains(&c.as_str()))
    {
        return ProviderErrorClass::ContextWindowExceeded;
    }
    if signals.statuses.iter().any(|s| AUTH_STATUSES.contains(s)) {
        return ProviderErrorClass::Auth;
    }
    if signals.statuses.contains(&RATE_LIMIT_STATUS) {
        return ProviderErrorClass::Unknown;
    }
    if signals
        .messages
        .iter()
        .any(|m| matches_rate_limit_message(m))
    {
        return ProviderErrorClass::Unknown;
    }
    if !signals.statuses.is_empty()
        && !signals
            .statuses
            .iter()
            .any(|s| CONTEXT_WINDOW_STATUSES.contains(s))
    {
        return ProviderErrorClass::Unknown;
    }
    if signals
        .messages
        .iter()
        .any(|m| matches_context_window_message(m))
    {
        return ProviderErrorClass::ContextWindowExceeded;
    }
    ProviderErrorClass::Unknown
}

fn retryable_from_signals(signals: &ErrorSignals) -> bool {
    if signals.statuses.iter().any(|s| AUTH_STATUSES.contains(s)) {
        return false;
    }
    if signals
        .codes
        .iter()
        .any(|c| CONTEXT_WINDOW_CODES.contains(&c.as_str()))
    {
        return false;
    }
    if signals
        .statuses
        .iter()
        .any(|s| RETRYABLE_STATUSES.contains(s) || (500..=599).contains(s))
    {
        return true;
    }
    if signals.statuses.iter().any(|s| (400..500).contains(s)) {
        return false;
    }
    signals
        .messages
        .iter()
        .any(|m| m.to_ascii_lowercase().contains("provider returned error"))
}

/// Classify an HTTP error response when the authoritative HTTP status code is known.
pub fn classify_http_error(status: u16, body: &str) -> ProviderErrorClass {
    if AUTH_STATUSES.contains(&status) {
        return ProviderErrorClass::Auth;
    }
    if !CONTEXT_WINDOW_STATUSES.contains(&status) {
        return ProviderErrorClass::Unknown;
    }
    let mut signals = ErrorSignals::default();
    collect_signals_str(body, &mut signals, 0);
    signals.statuses.clear();
    signals.record_status(status);
    verdict_from_signals(&signals)
}

/// Determine whether an HTTP error status is transient and worth retrying.
pub fn is_retryable_http_status(status: u16) -> bool {
    RETRYABLE_STATUSES.contains(&status) || (500..=599).contains(&status)
}

/// Classify a structured JSON error object (e.g. a mid-stream SSE `{"error": ...}` payload).
pub fn classify_provider_error_value(value: &Value) -> ProviderErrorClass {
    let mut signals = ErrorSignals::default();
    collect_signals_value(value, &mut signals, 0);
    verdict_from_signals(&signals)
}

/// Determine whether a structured JSON error object represents a transient retryable error.
pub fn is_retryable_provider_error_value(value: &Value) -> bool {
    let mut signals = ErrorSignals::default();
    collect_signals_value(value, &mut signals, 0);
    retryable_from_signals(&signals)
}

/// Classify a flattened provider error message string into a [`ProviderErrorClass`].
pub fn classify_provider_error(error: &str) -> ProviderErrorClass {
    let mut signals = ErrorSignals::default();
    collect_signals_str(error, &mut signals, 0);
    verdict_from_signals(&signals)
}

/// Determine whether a flattened provider error message string is transient and retryable.
pub fn is_retryable_provider_error(error: &str) -> bool {
    let mut signals = ErrorSignals::default();
    collect_signals_str(error, &mut signals, 0);
    retryable_from_signals(&signals)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn classifies_overflow_and_vetoes_rate_limits() {
        assert_eq!(
            classify_provider_error("This model's maximum context length is 128000 tokens"),
            ProviderErrorClass::ContextWindowExceeded
        );
        assert_eq!(
            classify_provider_error("prompt is too long: 210000 tokens > 200000 maximum"),
            ProviderErrorClass::ContextWindowExceeded
        );
        // Token-per-minute rate limit mentions tokens exceeding limit, but rate-limit vetoes overflow!
        assert_eq!(
            classify_provider_error("Rate limit reached: tokens per minute exceeded"),
            ProviderErrorClass::Unknown
        );
        // Authoritative 429 HTTP status never classifies as overflow.
        assert_eq!(
            classify_http_error(429, r#"{"error":{"message":"too many tokens per minute"}}"#),
            ProviderErrorClass::Unknown
        );
        assert_eq!(classify_http_error(401, ""), ProviderErrorClass::Auth);
        assert_eq!(classify_http_error(403, ""), ProviderErrorClass::Auth);
    }

    #[test]
    fn detects_retryable_statuses_and_openrouter_quirk() {
        assert!(is_retryable_http_status(429));
        assert!(is_retryable_http_status(503));
        assert!(is_retryable_http_status(529));
        assert!(!is_retryable_http_status(400));
        assert!(!is_retryable_http_status(401));

        assert!(is_retryable_provider_error(
            "Provider returned HTTP 429 Too Many Requests: slow down"
        ));
        assert!(is_retryable_provider_error("Provider returned error"));
        assert!(!is_retryable_provider_error(
            "Provider returned HTTP 400 Bad Request: invalid parameter"
        ));
        assert!(!is_retryable_provider_error_value(&json!({
            "code": "context_length_exceeded",
            "message": "too long"
        })));
        assert!(is_retryable_provider_error_value(&json!({
            "status": 502,
            "message": "Bad gateway"
        })));
    }
}
