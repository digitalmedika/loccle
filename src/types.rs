//! Kontrak tipe dasar agent runtime (padanan `@cline/shared/src/agent.ts`).

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use futures::stream::BoxStream;
use serde::{Deserialize, Serialize};
use serde_json::Value;

// =============================================================================
// Message parts
// =============================================================================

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
    },
    #[serde(rename_all = "camelCase")]
    ToolCall {
        tool_call_id: String,
        tool_name: String,
        input: Value,
    },
    #[serde(rename_all = "camelCase")]
    ToolResult {
        tool_call_id: String,
        tool_name: String,
        output: Value,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        is_error: Option<bool>,
    },
}

impl AgentMessagePart {
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text { text: text.into() }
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
    /// Akumulasi usage dari satu request model ke total run.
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
    /// Unix epoch dalam milidetik.
    pub created_at: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_info: Option<ModelInfoRef>,
}

impl AgentMessage {
    pub fn new(role: AgentMessageRole, content: Vec<AgentMessagePart>) -> Self {
        Self {
            id: create_uid("msg"),
            role,
            content,
            created_at: now_millis(),
            model_info: None,
        }
    }

    pub fn user(text: impl Into<String>) -> Self {
        Self::new(AgentMessageRole::User, vec![AgentMessagePart::text(text)])
    }

    /// Gabungan semua part teks dalam pesan.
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

    pub fn tool_calls(&self) -> impl Iterator<Item = &AgentMessagePart> {
        self.content
            .iter()
            .filter(|p| matches!(p, AgentMessagePart::ToolCall { .. }))
    }
}

// =============================================================================
// Run input
// =============================================================================

/// Input untuk `Agent::run`: string, satu pesan, atau beberapa pesan.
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
    pub run_id: Option<String>,
    pub status: AgentRunStatus,
    pub iteration: u32,
    pub messages: Vec<AgentMessage>,
    pub usage: AgentUsage,
    pub last_error: Option<String>,
}

// =============================================================================
// Tools (definisi saja; eksekusi tool masuk Tahap 2)
// =============================================================================

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AgentToolDefinition {
    pub name: String,
    pub description: String,
    pub input_schema: Value,
}

// =============================================================================
// Model adapter contract
// =============================================================================

#[derive(Debug, Clone, Default)]
pub struct AgentModelRequest {
    pub system_prompt: Option<String>,
    pub messages: Vec<AgentMessage>,
    pub tools: Vec<AgentToolDefinition>,
    /// Opsi tambahan yang di-merge ke body request (mis. `temperature`).
    pub options: serde_json::Map<String, Value>,
}

/// Alasan model berhenti menghasilkan output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AgentModelFinishReason {
    Unknown,
    Stop,
    ToolCalls,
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

/// Event yang di-stream oleh `AgentModel`.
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
    },
    Usage {
        usage: AgentUsage,
    },
    Finish {
        reason: AgentModelFinishReason,
        error: Option<String>,
        error_class: Option<ProviderErrorClass>,
    },
}

/// Adapter model: satu-satunya kontrak antara loop agent dan provider LLM.
///
/// Kesalahan provider tidak dilempar, melainkan dilaporkan lewat event
/// `Finish { reason: Error, .. }` (sama seperti cline).
pub trait AgentModel: Send + Sync {
    fn stream(&self, request: AgentModelRequest) -> BoxStream<'static, AgentModelEvent>;
}

// =============================================================================
// Runtime event union
// =============================================================================

#[derive(Debug, Clone)]
pub enum AgentEvent {
    RunStarted {
        run_id: String,
    },
    MessageAdded {
        message: AgentMessage,
    },
    TurnStarted {
        iteration: u32,
    },
    AssistantTextDelta {
        iteration: u32,
        text: String,
        accumulated_text: String,
    },
    AssistantReasoningDelta {
        iteration: u32,
        text: String,
        accumulated_text: String,
    },
    AssistantMessage {
        iteration: u32,
        message: AgentMessage,
        finish_reason: AgentModelFinishReason,
    },
    UsageUpdated {
        usage: AgentUsage,
    },
    TurnFinished {
        iteration: u32,
        tool_call_count: usize,
    },
    RunFinished {
        result: AgentRunResult,
    },
    RunFailed {
        error: String,
        error_class: Option<ProviderErrorClass>,
    },
}

// =============================================================================
// Run result
// =============================================================================

#[derive(Debug, Clone)]
pub struct AgentRunResult {
    pub agent_id: String,
    pub run_id: String,
    /// `Completed`, `Aborted`, atau `Failed`.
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

/// ID unik sederhana: `<prefix>_<timestamp-hex><counter-hex>`.
pub(crate) fn create_uid(prefix: &str) -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}_{:x}{:04x}", now_millis(), n & 0xffff)
}
