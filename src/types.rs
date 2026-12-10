//! Core agent runtime contract types (equivalent to `@cline/shared/src/agent.ts`).

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use futures::stream::BoxStream;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

// =============================================================================
// Message parts
// =============================================================================

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AgentToolCallPart {
    pub tool_call_id: String,
    pub tool_name: String,
    pub input: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AgentToolResultPart {
    pub tool_call_id: String,
    pub tool_name: String,
    pub output: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_error: Option<bool>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "kebab-case")]
pub enum AgentMessagePart {
    Text {
        text: String,
    },
    Reasoning {
        text: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        redacted: Option<bool>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        metadata: Option<Value>,
    },
    ToolCall(AgentToolCallPart),
    ToolResult(AgentToolResultPart),
}

impl AgentMessagePart {
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text { text: text.into() }
    }

    pub fn tool_call(
        tool_call_id: impl Into<String>,
        tool_name: impl Into<String>,
        input: Value,
    ) -> Self {
        Self::ToolCall(AgentToolCallPart {
            tool_call_id: tool_call_id.into(),
            tool_name: tool_name.into(),
            input,
            metadata: None,
        })
    }

    pub fn tool_result(
        tool_call_id: impl Into<String>,
        tool_name: impl Into<String>,
        output: Value,
        is_error: Option<bool>,
    ) -> Self {
        Self::ToolResult(AgentToolResultPart {
            tool_call_id: tool_call_id.into(),
            tool_name: tool_name.into(),
            output,
            is_error,
        })
    }
}

// =============================================================================
// Messages and token usage
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AgentMessageRole {
    User,
    Assistant,
    Tool,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AgentUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cache_read_tokens: u64,
    pub cache_write_tokens: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_token_count: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_cost: Option<f64>,
}

impl AgentUsage {
    /// Accumulate usage from a single model request into the run total.
    pub fn add(&mut self, other: &AgentUsage) {
        self.input_tokens += other.input_tokens;
        self.output_tokens += other.output_tokens;
        self.cache_read_tokens += other.cache_read_tokens;
        self.cache_write_tokens += other.cache_write_tokens;
        if let Some(r) = other.reasoning_token_count {
            *self.reasoning_token_count.get_or_insert(0) += r;
        }
        if let Some(c) = other.total_cost {
            *self.total_cost.get_or_insert(0.0) += c;
        }
    }

    /// Usage delta between before and after a single model call (for `message.metrics`).
    pub fn delta_since(&self, start: &AgentUsage) -> Option<AgentUsage> {
        let input_tokens = self.input_tokens.saturating_sub(start.input_tokens);
        let output_tokens = self.output_tokens.saturating_sub(start.output_tokens);
        let cache_read_tokens = self
            .cache_read_tokens
            .saturating_sub(start.cache_read_tokens);
        let cache_write_tokens = self
            .cache_write_tokens
            .saturating_sub(start.cache_write_tokens);
        let reasoning = self
            .reasoning_token_count
            .unwrap_or(0)
            .saturating_sub(start.reasoning_token_count.unwrap_or(0));
        let cost = (self.total_cost.unwrap_or(0.0) - start.total_cost.unwrap_or(0.0)).max(0.0);

        if input_tokens == 0
            && output_tokens == 0
            && cache_read_tokens == 0
            && cache_write_tokens == 0
            && reasoning == 0
            && cost == 0.0
        {
            return None;
        }

        Some(AgentUsage {
            input_tokens,
            output_tokens,
            cache_read_tokens,
            cache_write_tokens,
            reasoning_token_count: (reasoning > 0).then_some(reasoning),
            total_cost: (cost > 0.0).then_some(cost),
        })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelInfoRef {
    pub id: String,
    pub provider: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AgentMessage {
    pub id: String,
    pub role: AgentMessageRole,
    pub content: Vec<AgentMessagePart>,
    /// Unix epoch timestamp in milliseconds.
    pub created_at: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Map<String, Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_info: Option<ModelInfoRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metrics: Option<AgentUsage>,
}

impl AgentMessage {
    pub fn new(role: AgentMessageRole, content: Vec<AgentMessagePart>) -> Self {
        Self {
            id: create_uid("msg"),
            role,
            content,
            created_at: now_millis(),
            metadata: None,
            model_info: None,
            metrics: None,
        }
    }

    pub fn with_metadata(
        role: AgentMessageRole,
        content: Vec<AgentMessagePart>,
        metadata: Map<String, Value>,
    ) -> Self {
        let mut msg = Self::new(role, content);
        if !metadata.is_empty() {
            msg.metadata = Some(metadata);
        }
        msg
    }

    pub fn user(text: impl Into<String>) -> Self {
        Self::new(AgentMessageRole::User, vec![AgentMessagePart::text(text)])
    }

    pub fn tool_result(part: AgentToolResultPart) -> Self {
        Self::new(
            AgentMessageRole::Tool,
            vec![AgentMessagePart::ToolResult(part)],
        )
    }

    /// Concatenation of all text parts in this message.
    pub fn text(&self) -> String {
        self.content
            .iter()
            .filter_map(|p| match p {
                AgentMessagePart::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("")
    }

    /// Concatenation of all non-redacted reasoning parts in this message.
    pub fn reasoning_text(&self) -> String {
        self.content
            .iter()
            .filter_map(|p| match p {
                AgentMessagePart::Reasoning { text, redacted, .. } if redacted != &Some(true) => {
                    Some(text.as_str())
                }
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("")
    }

    pub fn tool_calls(&self) -> impl Iterator<Item = &AgentToolCallPart> {
        self.content.iter().filter_map(|p| match p {
            AgentMessagePart::ToolCall(call) => Some(call),
            _ => None,
        })
    }

    pub fn tool_results(&self) -> impl Iterator<Item = &AgentToolResultPart> {
        self.content.iter().filter_map(|p| match p {
            AgentMessagePart::ToolResult(res) => Some(res),
            _ => None,
        })
    }
}

// =============================================================================
// Run input
// =============================================================================

/// Input for `Agent::run`: a string, a single message, or a list of messages.
#[derive(Debug, Clone)]
pub enum AgentRunInput {
    Text(String),
    Message(AgentMessage),
    Messages(Vec<AgentMessage>),
}

impl AgentRunInput {
    pub(crate) fn into_messages(self) -> Vec<AgentMessage> {
        match self {
            Self::Text(text) => vec![AgentMessage::user(text)],
            Self::Message(m) => vec![m],
            Self::Messages(ms) => ms,
        }
    }
}

impl From<&str> for AgentRunInput {
    fn from(v: &str) -> Self {
        Self::Text(v.to_string())
    }
}
impl From<String> for AgentRunInput {
    fn from(v: String) -> Self {
        Self::Text(v)
    }
}
impl From<AgentMessage> for AgentRunInput {
    fn from(v: AgentMessage) -> Self {
        Self::Message(v)
    }
}
impl From<Vec<AgentMessage>> for AgentRunInput {
    fn from(v: Vec<AgentMessage>) -> Self {
        Self::Messages(v)
    }
}

// =============================================================================
// Runtime state
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AgentRunStatus {
    Idle,
    Running,
    Completed,
    Aborted,
    Failed,
}

#[derive(Debug, Clone)]
pub struct AgentRuntimeStateSnapshot {
    pub agent_id: String,
    pub agent_role: Option<String>,
    pub parent_agent_id: Option<String>,
    pub conversation_id: Option<String>,
    pub run_id: Option<String>,
    pub status: AgentRunStatus,
    pub iteration: u32,
    pub messages: Vec<AgentMessage>,
    pub pending_tool_calls: Vec<String>,
    pub usage: AgentUsage,
    pub last_error: Option<String>,
    pub last_error_class: Option<ProviderErrorClass>,
}

// =============================================================================
// Tools & Completion Policy
// =============================================================================

/// Tool execution mode: sequential or parallel for adjacent calls.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ToolExecutionMode {
    #[default]
    Sequential,
    Parallel,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ToolResultPolicy {
    CacheOversized,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AgentToolLifecycle {
    /// When `true`, a successful call to this tool completes the current run immediately.
    #[serde(default)]
    pub completes_run: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AgentToolDefinition {
    pub name: String,
    pub description: String,
    pub input_schema: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result_policy: Option<ToolResultPolicy>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lifecycle: Option<AgentToolLifecycle>,
}

impl AgentToolDefinition {
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        input_schema: Value,
    ) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            input_schema,
            result_policy: None,
            lifecycle: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AgentToolResult<T = Value> {
    pub output: T,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_error: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Map<String, Value>>,
}

/// Guard callback invoked when the model stops without tool calls.
/// Return `Some(reminder)` if the run should not finish yet.
pub type CompletionGuard = Arc<dyn Fn() -> Option<String> + Send + Sync>;

/// Run completion policy (equivalent to `AgentRuntimeConfig::completionPolicy` in Cline).
#[derive(Clone, Default)]
pub struct CompletionPolicy {
    /// Require the model to call a tool with `lifecycle.completes_run = true`.
    pub require_completion_tool: bool,
    /// Additional guard checked when a turn produces no tool calls.
    pub completion_guard: Option<CompletionGuard>,
}

impl CompletionPolicy {
    pub fn require_tool() -> Self {
        Self {
            require_completion_tool: true,
            completion_guard: None,
        }
    }

    pub fn with_guard<F>(guard: F) -> Self
    where
        F: Fn() -> Option<String> + Send + Sync + 'static,
    {
        Self {
            require_completion_tool: false,
            completion_guard: Some(Arc::new(guard)),
        }
    }
}

// =============================================================================
// Model adapter contract
// =============================================================================

/// A tool executed by the inference provider, not by the local tool registry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelTool {
    WebSearch(WebSearchModelTool),
}

impl ModelTool {
    pub fn name(&self) -> &'static str {
        match self {
            Self::WebSearch(_) => "web_search",
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WebSearchModelTool {
    pub max_uses: Option<u32>,
    pub allowed_domains: Option<Vec<String>>,
    pub blocked_domains: Option<Vec<String>>,
    pub user_location: Option<WebSearchUserLocation>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WebSearchUserLocation {
    pub country: Option<String>,
    pub region: Option<String>,
    pub city: Option<String>,
    pub timezone: Option<String>,
}

pub(crate) const MODEL_TOOL_ACTIVITIES: &str = "modelToolActivities";

#[derive(Debug, Clone, Default)]
pub struct AgentModelRequest {
    pub system_prompt: Option<String>,
    pub messages: Vec<AgentMessage>,
    pub tools: Vec<AgentToolDefinition>,
    pub model_tools: Vec<ModelTool>,
    /// Extra options merged into the request body (e.g. `temperature`).
    pub options: Map<String, Value>,
}

impl AgentModelRequest {
    pub(crate) fn active_model_tools(&self) -> impl Iterator<Item = &ModelTool> {
        self.model_tools
            .iter()
            .filter(|tool| !self.tools.iter().any(|local| local.name == tool.name()))
    }
}

/// Why a model turn stopped producing output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AgentModelFinishReason {
    Unknown,
    Stop,
    ToolCalls,
    PauseTurn,
    MaxTokens,
    ContentFilter,
    Aborted,
    Error,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderErrorClass {
    ContextWindowExceeded,
    Auth,
    Unknown,
}

/// Provider-level event streamed by an [`AgentModel`]. Applications observing
/// agent runs normally consume [`AgentEvent`] instead.
#[derive(Debug, Clone, PartialEq)]
pub enum AgentModelEvent {
    TextDelta {
        text: String,
    },
    ReasoningDelta {
        text: String,
        redacted: Option<bool>,
    },
    ToolCallDelta {
        index: Option<usize>,
        tool_call_id: Option<String>,
        tool_name: Option<String>,
        input_text: Option<String>,
        input: Option<Value>,
        metadata: Option<Value>,
    },
    /// A provider-executed tool call. Never scheduled for local execution.
    ModelToolCall {
        call: AgentToolCallPart,
    },
    /// A result from a provider-executed tool.
    ModelToolResult {
        result: AgentToolResultPart,
    },
    /// Provider-specific replay data or citations to persist on the assistant message.
    MessageMetadata {
        metadata: Map<String, Value>,
    },
    Usage {
        usage: AgentUsage,
    },
    Finish {
        reason: AgentModelFinishReason,
        /// HTTP request ID of the surfaced response, when exposed by the provider.
        request_id: Option<String>,
        error: Option<String>,
        error_class: Option<ProviderErrorClass>,
        /// Whether the underlying provider error was transient and worth retrying.
        /// When `None`, the agent loop classifies retryability from `error`.
        error_retryable: Option<bool>,
    },
}

/// Model adapter: the single contract between the agent loop and an LLM provider.
///
/// Provider errors are not thrown; they are surfaced via a
/// `Finish { reason: Error, .. }` event (matching Cline).
pub trait AgentModel: Send + Sync {
    fn stream(&self, request: AgentModelRequest) -> BoxStream<'static, AgentModelEvent>;
}

// =============================================================================
// Runtime event union
// =============================================================================

/// Runtime event emitted through `Agent::subscribe` and the `on_event` hook.
/// Each variant carries an [`AgentRuntimeStateSnapshot`]. `TurnStarted` and
/// `TurnFinished` refer to loop iterations, not separate user messages.
#[derive(Debug, Clone)]
pub enum AgentEvent {
    RunStarted {
        run_id: String,
        snapshot: AgentRuntimeStateSnapshot,
    },
    MessageAdded {
        message: AgentMessage,
        snapshot: AgentRuntimeStateSnapshot,
    },
    TurnStarted {
        iteration: u32,
        snapshot: AgentRuntimeStateSnapshot,
    },
    AssistantTextDelta {
        iteration: u32,
        text: String,
        accumulated_text: String,
        snapshot: AgentRuntimeStateSnapshot,
    },
    AssistantReasoningDelta {
        iteration: u32,
        text: String,
        accumulated_text: String,
        snapshot: AgentRuntimeStateSnapshot,
    },
    AssistantMessage {
        iteration: u32,
        message: AgentMessage,
        finish_reason: AgentModelFinishReason,
        snapshot: AgentRuntimeStateSnapshot,
    },
    /// Progress signal while the model streams tool-call arguments (throttled to at most 1/sec).
    ToolCallDelta {
        iteration: u32,
        snapshot: AgentRuntimeStateSnapshot,
    },
    ToolStarted {
        iteration: u32,
        tool_call: AgentToolCallPart,
        snapshot: AgentRuntimeStateSnapshot,
    },
    ToolUpdated {
        iteration: u32,
        tool_call: AgentToolCallPart,
        update: Value,
        snapshot: AgentRuntimeStateSnapshot,
    },
    ToolFinished {
        iteration: u32,
        tool_call: AgentToolCallPart,
        message: AgentMessage,
        snapshot: AgentRuntimeStateSnapshot,
    },
    UsageUpdated {
        usage: AgentUsage,
        snapshot: AgentRuntimeStateSnapshot,
    },
    TurnFinished {
        iteration: u32,
        tool_call_count: usize,
        snapshot: AgentRuntimeStateSnapshot,
    },
    StatusNotice {
        message: String,
        metadata: Option<Map<String, Value>>,
        snapshot: AgentRuntimeStateSnapshot,
    },
    RunFinished {
        result: AgentRunResult,
        snapshot: AgentRuntimeStateSnapshot,
    },
    RunFailed {
        error: String,
        error_class: Option<ProviderErrorClass>,
        snapshot: AgentRuntimeStateSnapshot,
    },
}

impl AgentEvent {
    pub fn snapshot(&self) -> &AgentRuntimeStateSnapshot {
        match self {
            Self::RunStarted { snapshot, .. }
            | Self::MessageAdded { snapshot, .. }
            | Self::TurnStarted { snapshot, .. }
            | Self::AssistantTextDelta { snapshot, .. }
            | Self::AssistantReasoningDelta { snapshot, .. }
            | Self::AssistantMessage { snapshot, .. }
            | Self::ToolCallDelta { snapshot, .. }
            | Self::ToolStarted { snapshot, .. }
            | Self::ToolUpdated { snapshot, .. }
            | Self::ToolFinished { snapshot, .. }
            | Self::UsageUpdated { snapshot, .. }
            | Self::TurnFinished { snapshot, .. }
            | Self::StatusNotice { snapshot, .. }
            | Self::RunFinished { snapshot, .. }
            | Self::RunFailed { snapshot, .. } => snapshot,
        }
    }
}

// =============================================================================
// Run result
// =============================================================================

#[derive(Debug, Clone)]
pub struct AgentRunResult {
    pub agent_id: String,
    pub agent_role: Option<String>,
    pub run_id: String,
    /// `Completed`, `Aborted`, or `Failed`.
    pub status: AgentRunStatus,
    pub iterations: u32,
    pub output_text: String,
    pub messages: Vec<AgentMessage>,
    pub usage: AgentUsage,
    pub error: Option<String>,
}

// =============================================================================
// Helpers
// =============================================================================

pub(crate) fn now_millis() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Simple unique ID: `<prefix>_<timestamp-hex><counter-hex>`.
pub(crate) fn create_uid(prefix: &str) -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}_{:x}{:04x}", now_millis(), n & 0xffff)
}
