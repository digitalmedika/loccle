//! Default MCP tool name normalization.

use aws_lc_rs::digest::{SHA1_FOR_LEGACY_USE_ONLY, digest};

/// 64 is OpenAI's function-name limit; Anthropic allows 128. Cap at the lower
/// bound so OpenAI-compatible providers don't reject long MCP tool names.
const MAX_MCP_TOOL_NAME_LENGTH: usize = 64;
const HASH_LENGTH: usize = 8;
const HASH_SEPARATOR_LENGTH: usize = 1;
const FALLBACK_BASE_NAME: &str = "mcp_tool";

fn build_mcp_tool_name_hash(value: &str) -> String {
    let hash = digest(&SHA1_FOR_LEGACY_USE_ONLY, value.as_bytes());
    let mut hex = String::with_capacity(HASH_LENGTH);
    for byte in &hash.as_ref()[..HASH_LENGTH / 2] {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    hex
}

fn is_valid_mcp_tool_name_char(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || ch == '_' || ch == '-'
}

fn sanitize_mcp_tool_name_candidate(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    let mut in_invalid_run = false;
    for ch in value.chars() {
        if is_valid_mcp_tool_name_char(ch) {
            out.push(ch);
            in_invalid_run = false;
        } else if !in_invalid_run {
            out.push('_');
            in_invalid_run = true;
        }
    }
    out
}

/// Transform `(server_name, tool_name)` into a provider-safe agent tool name
/// (`{server_name}__{tool_name}`, sanitized and truncated to <= 64 chars with a
/// deterministic 8-hex-char SHA-1 suffix when modified).
pub fn default_mcp_tool_name_transform(server_name: &str, tool_name: &str) -> String {
    let raw_name = format!("{server_name}__{tool_name}");
    let sanitized_name = sanitize_mcp_tool_name_candidate(&raw_name);
    if sanitized_name == raw_name && raw_name.len() <= MAX_MCP_TOOL_NAME_LENGTH {
        return raw_name;
    }

    let hash = build_mcp_tool_name_hash(&raw_name);
    let max_base_length = MAX_MCP_TOOL_NAME_LENGTH - HASH_SEPARATOR_LENGTH - HASH_LENGTH;
    // `sanitized_name` is guaranteed pure ASCII.
    let truncated = if sanitized_name.len() > max_base_length {
        &sanitized_name[..max_base_length]
    } else {
        sanitized_name.as_str()
    };
    let base_name = if truncated.is_empty() {
        FALLBACK_BASE_NAME
    } else {
        truncated
    };
    format!("{base_name}_{hash}")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn is_valid_name(name: &str) -> bool {
        !name.is_empty() && name.chars().all(is_valid_mcp_tool_name_char)
    }

    #[test]
    fn passes_through_short_valid_names_unchanged() {
        assert_eq!(default_mcp_tool_name_transform("mock", "echo"), "mock__echo");
    }

    #[test]
    fn sanitizes_invalid_characters_with_deterministic_hash() {
        let result = default_mcp_tool_name_transform("my.server", "tool/name");
        assert!(is_valid_name(&result));
        assert!(!result.contains('.'));
        assert!(!result.contains('/'));
        assert!(result.starts_with("my_server__tool_name_"));
        assert_eq!(result.len(), "my_server__tool_name_".len() + 8);
    }

    #[test]
    fn truncates_names_longer_than_64_characters() {
        let tool_name = "a".repeat(100);
        let result = default_mcp_tool_name_transform("server", &tool_name);
        assert!(result.len() <= MAX_MCP_TOOL_NAME_LENGTH);
        assert!(is_valid_name(&result));
    }

    #[test]
    fn keeps_names_at_exact_limit_unchanged() {
        let tool_name = "a".repeat(MAX_MCP_TOOL_NAME_LENGTH - "server__".len());
        let raw_name = format!("server__{tool_name}");
        assert_eq!(raw_name.len(), MAX_MCP_TOOL_NAME_LENGTH);
        assert_eq!(default_mcp_tool_name_transform("server", &tool_name), raw_name);
    }

    #[test]
    fn produces_distinct_names_for_distinct_long_inputs() {
        let a = default_mcp_tool_name_transform("server", &format!("{}_a", "x".repeat(80)));
        let b = default_mcp_tool_name_transform("server", &format!("{}_b", "x".repeat(80)));
        assert_ne!(a, b);
        assert!(a.len() <= MAX_MCP_TOOL_NAME_LENGTH);
        assert!(b.len() <= MAX_MCP_TOOL_NAME_LENGTH);
    }
}
