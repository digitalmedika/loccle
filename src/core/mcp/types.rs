//! Core MCP type contracts, traits, and annotations normalization.

use std::collections::BTreeMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use thiserror::Error;

use crate::AgentToolContext;

/// Errors returned by MCP client, manager, and settings operations.
#[derive(Debug, Error)]
pub enum McpError {
    #[error("Unknown MCP server: {0}")]
    UnknownServer(String),

    #[error("MCP server \"{0}\" is disabled and cannot be connected.")]
    ServerDisabled(String),

    #[error("{0}")]
    Timeout(String),

    #[error("{0}")]
    Aborted(String),

    #[error("{0}")]
    Unauthorized(String),

    #[error("{0}")]
    Unsupported(String),

    #[error("{0}")]
    Config(String),

    #[error("{0}")]
    Transport(String),

    #[error("{0}")]
    Protocol(String),

    #[error("MCP manager dispose failed: {0}")]
    DisposeFailed(String),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Tool behavior hints as declared by the server (MCP `ToolAnnotations`).
/// Hints are the server's claim, not a guarantee; a missing hint means
/// "unknown", not "safe".
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct McpToolAnnotations {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub read_only_hint: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub destructive_hint: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idempotent_hint: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub open_world_hint: Option<bool>,
}

impl McpToolAnnotations {
    pub fn is_empty(&self) -> bool {
        self.title.is_none()
            && self.read_only_hint.is_none()
            && self.destructive_hint.is_none()
            && self.idempotent_hint.is_none()
            && self.open_world_hint.is_none()
    }
}

/// Keep only the well-typed hints from a server's `annotations` object so
/// malformed values never reach a consumer. Returns `None` when nothing usable
/// is declared.
pub fn normalize_mcp_tool_annotations(value: Option<&Value>) -> Option<McpToolAnnotations> {
    let source = value?.as_object()?;
    let annotations = McpToolAnnotations {
        title: source.get("title").and_then(Value::as_str).map(String::from),
        read_only_hint: source.get("readOnlyHint").and_then(Value::as_bool),
        destructive_hint: source.get("destructiveHint").and_then(Value::as_bool),
        idempotent_hint: source.get("idempotentHint").and_then(Value::as_bool),
        open_world_hint: source.get("openWorldHint").and_then(Value::as_bool),
    };
    (!annotations.is_empty()).then_some(annotations)
}

/// Metadata describing one tool advertised by an MCP server (`tools/list`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct McpToolDescriptor {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    pub input_schema: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub annotations: Option<McpToolAnnotations>,
    #[serde(rename = "_meta", default, skip_serializing_if = "Option::is_none")]
    pub meta: Option<Map<String, Value>>,
}

/// Request to execute a tool on a registered MCP server.
#[derive(Debug, Clone)]
pub struct McpToolCallRequest {
    pub server_name: String,
    pub tool_name: String,
    pub arguments: Option<Map<String, Value>>,
    pub context: Option<AgentToolContext>,
}

/// Raw JSON value returned by an MCP `tools/call` invocation.
pub type McpToolCallResult = Value;

/// Request to read a resource URI from a registered MCP server.
#[derive(Debug, Clone)]
pub struct McpResourceReadRequest {
    pub server_name: String,
    pub uri: String,
    pub context: Option<AgentToolContext>,
}

/// Single content entry returned by MCP `resources/read`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct McpResourceContents {
    pub uri: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mime_type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blob: Option<String>,
    #[serde(rename = "_meta", default, skip_serializing_if = "Option::is_none")]
    pub meta: Option<Map<String, Value>>,
}

/// Result returned by MCP `resources/read`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct McpResourceReadResult {
    pub contents: Vec<McpResourceContents>,
    #[serde(rename = "_meta", default, skip_serializing_if = "Option::is_none")]
    pub meta: Option<Map<String, Value>>,
}

/// Custom transform mapping `(server_name, tool_name)` to an agent tool name.
pub type McpToolNameTransform = Arc<dyn Fn(&str, &str) -> String + Send + Sync>;

/// Connection lifecycle state for a managed MCP server.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum McpConnectionStatus {
    Disconnected,
    Connecting,
    Connected,
}

/// Stdio subprocess transport configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct McpStdioTransportConfig {
    pub command: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub args: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub env: Option<BTreeMap<String, String>>,
}

/// Legacy HTTP+SSE transport configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct McpSseTransportConfig {
    pub url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub headers: Option<BTreeMap<String, String>>,
}

/// Streamable HTTP transport configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct McpStreamableHttpTransportConfig {
    pub url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub headers: Option<BTreeMap<String, String>>,
}

/// Transport configuration for an MCP server.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "camelCase")]
pub enum McpServerTransportConfig {
    Stdio(McpStdioTransportConfig),
    Sse(McpSseTransportConfig),
    StreamableHttp(McpStreamableHttpTransportConfig),
}

impl McpServerTransportConfig {
    pub fn stdio(command: impl Into<String>) -> Self {
        Self::Stdio(McpStdioTransportConfig {
            command: command.into(),
            args: None,
            cwd: None,
            env: None,
        })
    }

    pub fn sse(url: impl Into<String>) -> Self {
        Self::Sse(McpSseTransportConfig {
            url: url.into(),
            headers: None,
        })
    }

    pub fn streamable_http(url: impl Into<String>) -> Self {
        Self::StreamableHttp(McpStreamableHttpTransportConfig {
            url: url.into(),
            headers: None,
        })
    }

    pub fn transport_type_name(&self) -> &'static str {
        match self {
            Self::Stdio(_) => "stdio",
            Self::Sse(_) => "sse",
            Self::StreamableHttp(_) => "streamableHttp",
        }
    }
}

/// OAuth client credentials block in MCP settings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct McpServerOAuthClientConfig {
    pub client_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client_secret: Option<String>,
}

/// Persisted OAuth state block in MCP settings (tokens may be reused as Bearer auth).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct McpServerOAuthState {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client_information: Option<Map<String, Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens: Option<Map<String, Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code_verifier: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub discovery_state: Option<Map<String, Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub redirect_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_authenticated_at: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub authorization_required: Option<bool>,
}

/// Calculated OAuth status for one MCP server registration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct McpServerOAuthStatus {
    pub server_name: String,
    pub oauth_supported: bool,
    pub oauth_configured: bool,
    pub authorization_required: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_authenticated_at: Option<u64>,
}

/// Registration record for an MCP server.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct McpServerRegistration {
    pub name: String,
    pub transport: McpServerTransportConfig,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disabled: Option<bool>,
    /// Per-server request timeout in seconds (`timeout` in `mcp_settings.json`).
    /// `None` preserves the distinction between an omitted timeout and an explicit default
    /// so connect/initialize can use its dedicated connect budget.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_seconds: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Map<String, Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub oauth_client: Option<McpServerOAuthClientConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub oauth: Option<McpServerOAuthState>,
}

impl McpServerRegistration {
    pub fn new(name: impl Into<String>, transport: McpServerTransportConfig) -> Self {
        Self {
            name: name.into(),
            transport,
            disabled: None,
            timeout_seconds: None,
            metadata: None,
            oauth_client: None,
            oauth: None,
        }
    }

    pub fn is_disabled(&self) -> bool {
        self.disabled == Some(true)
    }
}

/// Point-in-time snapshot of a managed MCP server.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct McpServerSnapshot {
    pub name: String,
    pub status: McpConnectionStatus,
    pub disabled: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
    pub tool_count: usize,
    pub updated_at: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Map<String, Value>>,
}

/// Per-client tool call parameters.
#[derive(Debug, Clone)]
pub struct McpClientToolCallRequest {
    pub name: String,
    pub arguments: Option<Map<String, Value>>,
    pub context: Option<AgentToolContext>,
}

/// Per-client resource read parameters.
#[derive(Debug, Clone)]
pub struct McpClientResourceReadRequest {
    pub uri: String,
    pub context: Option<AgentToolContext>,
}

/// Low-level transport client bound to one [`McpServerRegistration`].
#[async_trait]
pub trait McpServerClient: Send + Sync {
    async fn connect(&self) -> Result<(), McpError>;
    async fn disconnect(&self) -> Result<(), McpError>;
    async fn list_tools(&self) -> Result<Vec<McpToolDescriptor>, McpError>;
    async fn call_tool(
        &self,
        request: McpClientToolCallRequest,
    ) -> Result<McpToolCallResult, McpError>;

    /// Optional `resources/read` support. Returns `Err(McpError::Unsupported(_))` by default.
    async fn read_resource(
        &self,
        _request: McpClientResourceReadRequest,
    ) -> Result<McpResourceReadResult, McpError> {
        Err(McpError::Unsupported(
            "MCP server client does not support reading resources.".into(),
        ))
    }
}

pub type BoxMcpFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Factory producing an [`McpServerClient`] for a given [`McpServerRegistration`].
pub type McpServerClientFactory = Arc<
    dyn Fn(McpServerRegistration) -> BoxMcpFuture<'static, Result<Arc<dyn McpServerClient>, McpError>>
        + Send
        + Sync,
>;

/// Build an [`McpServerClientFactory`] from a synchronous closure.
pub fn sync_mcp_client_factory<F>(factory: F) -> McpServerClientFactory
where
    F: Fn(McpServerRegistration) -> Result<Arc<dyn McpServerClient>, McpError>
        + Send
        + Sync
        + 'static,
{
    let factory = Arc::new(factory);
    Arc::new(move |registration| {
        let factory = Arc::clone(&factory);
        Box::pin(async move { factory(registration) })
    })
}

/// Read/call interface for MCP tools.
#[async_trait]
pub trait McpToolProvider: Send + Sync {
    async fn list_tools(&self, server_name: &str) -> Result<Vec<McpToolDescriptor>, McpError>;
    async fn call_tool(&self, request: McpToolCallRequest) -> Result<McpToolCallResult, McpError>;
}

/// Full MCP server lifecycle manager.
#[async_trait]
pub trait McpManager: McpToolProvider {
    async fn register_server(&self, registration: McpServerRegistration) -> Result<(), McpError>;
    async fn unregister_server(&self, server_name: &str) -> Result<(), McpError>;
    async fn connect_server(&self, server_name: &str) -> Result<(), McpError>;
    async fn disconnect_server(&self, server_name: &str) -> Result<(), McpError>;
    async fn set_server_disabled(&self, server_name: &str, disabled: bool) -> Result<(), McpError>;
    async fn list_servers(&self) -> Vec<McpServerSnapshot>;
    async fn refresh_tools(&self, server_name: &str) -> Result<Vec<McpToolDescriptor>, McpError>;
    async fn read_resource(
        &self,
        request: McpResourceReadRequest,
    ) -> Result<McpResourceReadResult, McpError>;
    async fn dispose(&self) -> Result<(), McpError>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn normalizes_tool_annotations_keeping_only_well_typed_hints() {
        let raw = json!({
            "title": "Read file",
            "readOnlyHint": true,
            "destructiveHint": false,
            "idempotentHint": "yes",
            "openWorldHint": null,
            "custom": 1
        });
        assert_eq!(
            normalize_mcp_tool_annotations(Some(&raw)),
            Some(McpToolAnnotations {
                title: Some("Read file".into()),
                read_only_hint: Some(true),
                destructive_hint: Some(false),
                idempotent_hint: None,
                open_world_hint: None,
            })
        );
    }

    #[test]
    fn returns_none_for_missing_malformed_or_empty_annotations() {
        assert_eq!(normalize_mcp_tool_annotations(None), None);
        assert_eq!(normalize_mcp_tool_annotations(Some(&json!("read-only"))), None);
        assert_eq!(normalize_mcp_tool_annotations(Some(&json!([true]))), None);
        assert_eq!(
            normalize_mcp_tool_annotations(Some(&json!({"readOnlyHint": "true"}))),
            None
        );
        assert_eq!(normalize_mcp_tool_annotations(Some(&json!({}))), None);
    }
}
