//! Per-server MCP request timeout contract.

use std::time::Duration;

/// Default MCP request timeout in seconds.
pub const DEFAULT_MCP_TIMEOUT_SECONDS: f64 = 60.0;
/// Minimum clamped MCP request timeout in seconds.
pub const MIN_MCP_TIMEOUT_SECONDS: f64 = 1.0;
/// Maximum clamped MCP request timeout in seconds (prevents ms/s mix-ups like 60000).
pub const MAX_MCP_TIMEOUT_SECONDS: f64 = 3600.0;

/// Default connect/initialize budget for stdio MCP servers when no explicit `timeout`
/// is configured (10 seconds).
pub const DEFAULT_MCP_CONNECT_TIMEOUT_MS: u64 = 10_000;

/// Default connect/initialize budget for remote HTTP/SSE MCP servers when no explicit
/// `timeout` is configured (10 seconds).
pub const DEFAULT_HTTP_MCP_CONNECT_TIMEOUT_MS: u64 = 10_000;

/// Whether a raw timeout value is explicitly configured as a finite number.
pub fn is_mcp_timeout_configured(value: Option<f64>) -> bool {
    matches!(value, Some(v) if v.is_finite())
}

/// Clamp a timeout in seconds into `[MIN_MCP_TIMEOUT_SECONDS, MAX_MCP_TIMEOUT_SECONDS]`.
pub fn clamp_mcp_timeout_seconds(value: f64) -> f64 {
    value.clamp(MIN_MCP_TIMEOUT_SECONDS, MAX_MCP_TIMEOUT_SECONDS)
}

/// Resolve an optional timeout (in seconds) to a finite clamped value in seconds.
/// Missing or non-finite values fall back to [`DEFAULT_MCP_TIMEOUT_SECONDS`].
pub fn resolve_mcp_timeout_seconds(value: Option<f64>) -> f64 {
    match value {
        Some(v) if v.is_finite() => clamp_mcp_timeout_seconds(v),
        _ => DEFAULT_MCP_TIMEOUT_SECONDS,
    }
}

/// Resolve an optional timeout (in seconds) to milliseconds.
pub fn resolve_mcp_request_timeout_ms(timeout_seconds: Option<f64>) -> u64 {
    (resolve_mcp_timeout_seconds(timeout_seconds) * 1000.0).round() as u64
}

/// Resolve an optional timeout (in seconds) to a [`Duration`].
pub fn resolve_mcp_request_timeout(timeout_seconds: Option<f64>) -> Duration {
    Duration::from_millis(resolve_mcp_request_timeout_ms(timeout_seconds))
}

/// Format a timeout diagnostic for an MCP server request.
pub fn format_mcp_timeout_error_message(
    server_name: &str,
    timeout_ms: u64,
    method: Option<&str>,
) -> String {
    let method_text = method.map(|m| format!(" ({m})")).unwrap_or_default();
    let seconds = ((timeout_ms as f64) / 100.0).round() / 10.0;
    let seconds_str = if (seconds.fract()).abs() < f64::EPSILON {
        format!("{}", seconds as u64)
    } else {
        format!("{seconds}")
    };
    format!(
        "MCP request to \"{server_name}\"{method_text} timed out after {seconds_str}s. \
         Increase the \"timeout\" field (in seconds) for this server in mcp_settings.json."
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_and_clamps_timeouts() {
        assert!(!is_mcp_timeout_configured(None));
        assert!(!is_mcp_timeout_configured(Some(f64::NAN)));
        assert!(!is_mcp_timeout_configured(Some(f64::INFINITY)));
        assert!(is_mcp_timeout_configured(Some(30.0)));

        assert_eq!(resolve_mcp_timeout_seconds(None), 60.0);
        assert_eq!(resolve_mcp_timeout_seconds(Some(f64::NAN)), 60.0);
        assert_eq!(resolve_mcp_timeout_seconds(Some(0.0)), 1.0);
        assert_eq!(resolve_mcp_timeout_seconds(Some(-5.0)), 1.0);
        assert_eq!(resolve_mcp_timeout_seconds(Some(60_000.0)), 3600.0);
        assert_eq!(resolve_mcp_timeout_seconds(Some(45.0)), 45.0);
        assert_eq!(resolve_mcp_request_timeout_ms(Some(12.5)), 12_500);
    }

    #[test]
    fn formats_timeout_message() {
        let msg = format_mcp_timeout_error_message("github", 10_000, Some("initialize"));
        assert!(msg.contains("\"github\" (initialize) timed out after 10s."));
        let msg2 = format_mcp_timeout_error_message("docs", 1_500, None);
        assert!(msg2.contains("\"docs\" timed out after 1.5s."));
    }
}
