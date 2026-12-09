//! Kontrak dan builder tool (padanan `AgentTool`, `createTool`, dan normalisasi
//! schema/JSON di `@cline/shared`).

use std::fmt;
use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::{Map, Value};
use thiserror::Error;
use tokio_util::sync::CancellationToken;

use crate::error::AgentError;
use crate::types::{
    AgentRuntimeStateSnapshot, AgentToolDefinition, AgentToolLifecycle, ToolExecutionMode,
    ToolResultPolicy,
};

/// Kesalahan eksekusi tool yang dilaporkan kembali ke model sebagai `tool-result`
/// dengan `isError: true` (tidak menghentikan run).
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{message}")]
pub struct ToolError {
    pub message: String,
}

impl ToolError {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl From<String> for ToolError {
    fn from(message: String) -> Self {
        Self { message }
    }
}

impl From<&str> for ToolError {
    fn from(message: &str) -> Self {
        Self {
            message: message.to_string(),
        }
    }
}

impl From<serde_json::Error> for ToolError {
    fn from(err: serde_json::Error) -> Self {
        Self {
            message: err.to_string(),
        }
    }
}

impl From<std::io::Error> for ToolError {
    fn from(err: std::io::Error) -> Self {
        Self {
            message: err.to_string(),
        }
    }
}

pub type ToolUpdateEmitter = Arc<dyn Fn(Value) + Send + Sync>;

/// Konteks runtime yang diteruskan ke `AgentTool::execute` (padanan `AgentToolContext` di cline).
#[derive(Clone)]
pub struct AgentToolContext {
    pub session_id: Option<String>,
    pub agent_id: String,
    pub conversation_id: Option<String>,
    pub run_id: String,
    pub iteration: u32,
    pub tool_call_id: String,
    /// Sinyal pembatalan run (padanan `context.signal` di cline).
    pub cancellation_token: CancellationToken,
    pub metadata: Option<Map<String, Value>>,
    pub snapshot: AgentRuntimeStateSnapshot,
    pub cwd: Option<PathBuf>,
    emit_update_fn: Option<ToolUpdateEmitter>,
}

impl fmt::Debug for AgentToolContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AgentToolContext")
            .field("session_id", &self.session_id)
            .field("agent_id", &self.agent_id)
            .field("conversation_id", &self.conversation_id)
            .field("run_id", &self.run_id)
            .field("iteration", &self.iteration)
            .field("tool_call_id", &self.tool_call_id)
            .field("cwd", &self.cwd)
            .finish()
    }
}

impl AgentToolContext {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        session_id: Option<String>,
        agent_id: String,
        conversation_id: Option<String>,
        run_id: String,
        iteration: u32,
        tool_call_id: String,
        cancellation_token: CancellationToken,
        metadata: Option<Map<String, Value>>,
        snapshot: AgentRuntimeStateSnapshot,
        cwd: Option<PathBuf>,
        emit_update_fn: Option<ToolUpdateEmitter>,
    ) -> Self {
        Self {
            session_id,
            agent_id,
            conversation_id,
            run_id,
            iteration,
            tool_call_id,
            cancellation_token,
            metadata,
            snapshot,
            cwd,
            emit_update_fn,
        }
    }

    /// Kirim progres eksekusi tool sebagai event `AgentEvent::ToolUpdated`.
    pub fn emit_update<T: Serialize>(&self, update: T) {
        if let Some(emitter) = &self.emit_update_fn
            && let Ok(val) = serde_json::to_value(update)
        {
            emitter(val);
        }
    }

    /// Apakah run aktif sudah dibatalkan (`abort()`).
    pub fn is_cancelled(&self) -> bool {
        self.cancellation_token.is_cancelled()
    }

    /// Future yang selesai ketika run aktif dibatalkan.
    pub async fn cancelled(&self) {
        self.cancellation_token.cancelled().await;
    }
}

/// Kontrak tool yang dapat dieksekusi oleh `Agent` (padanan `AgentTool` di `@cline/shared`).
///
/// Implementasikan trait ini secara langsung untuk tool dinamis berbasis `serde_json::Value`,
/// atau gunakan [`create_tool`] untuk closure async bertipe kuat (`DeserializeOwned` -> `Serialize`).
#[async_trait]
pub trait AgentTool: Send + Sync {
    /// Definisi schema dan lifecycle tool yang dikirim ke model.
    fn definition(&self) -> AgentToolDefinition;

    /// Nama unik tool.
    fn name(&self) -> &str;

    /// Nama tool delegasi yang pembatasan kebijakan/approval-nya ikut berlaku (Tahap 3).
    fn policy_dependencies(&self) -> &[String] {
        &[]
    }

    /// Konteks tambahan khusus model yang disuntikkan sebagai `<hook_context>` setelah
    /// tool berhasil dijalankan (tidak disuntikkan bila tool gagal/di-skip).
    fn success_context(&self) -> Option<&str> {
        None
    }

    /// Override mode eksekusi runtime (`Sequential` atau `Parallel`).
    fn execution_mode(&self) -> Option<ToolExecutionMode> {
        None
    }

    /// Batas waktu eksekusi per panggilan tool. Bila terlampaui, panggilan menghasilkan error tool.
    fn timeout(&self) -> Option<Duration> {
        None
    }

    /// Penanda apakah tool aman di-retry oleh wrapper/host.
    fn retryable(&self) -> bool {
        true
    }

    /// Batas retry untuk wrapper/host.
    fn max_retries(&self) -> u32 {
        3
    }

    /// Jalankan tool dengan argumen JSON yang sudah dinormalisasi terhadap `input_schema`.
    async fn execute(&self, input: Value, context: AgentToolContext) -> Result<Value, ToolError>;
}

// =============================================================================
// Typed FunctionTool & create_tool (padanan `createTool` di `@cline/shared`)
// =============================================================================

type BoxedToolHandler = Arc<
    dyn Fn(
            Value,
            AgentToolContext,
        ) -> Pin<Box<dyn Future<Output = Result<Value, ToolError>> + Send>>
        + Send
        + Sync,
>;

/// Implementasi `AgentTool` berbasis closure async bertipe kuat yang dibuat lewat [`create_tool`].
#[derive(Clone)]
pub struct FunctionTool {
    definition: AgentToolDefinition,
    policy_dependencies: Vec<String>,
    success_context: Option<String>,
    execution_mode: Option<ToolExecutionMode>,
    timeout: Option<Duration>,
    retryable: bool,
    max_retries: u32,
    handler: BoxedToolHandler,
}

impl FunctionTool {
    /// Tandai apakah keberhasilan panggilan tool ini langsung mengakhiri run.
    pub fn completes_run(mut self, completes_run: bool) -> Self {
        self.definition.lifecycle = Some(AgentToolLifecycle { completes_run });
        self
    }

    pub fn result_policy(mut self, policy: ToolResultPolicy) -> Self {
        self.definition.result_policy = Some(policy);
        self
    }

    pub fn policy_dependencies<I, S>(mut self, deps: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.policy_dependencies = deps.into_iter().map(Into::into).collect();
        self
    }

    pub fn success_context(mut self, context: impl Into<String>) -> Self {
        self.success_context = Some(context.into());
        self
    }

    pub fn execution_mode(mut self, mode: ToolExecutionMode) -> Self {
        self.execution_mode = Some(mode);
        self
    }

    /// Set batas waktu eksekusi panggilan tool ini.
    pub fn timeout(mut self, duration: Duration) -> Self {
        self.timeout = Some(duration);
        self
    }

    /// Matikan batas waktu eksekusi pada tool ini.
    pub fn without_timeout(mut self) -> Self {
        self.timeout = None;
        self
    }

    pub fn retryable(mut self, retryable: bool) -> Self {
        self.retryable = retryable;
        self
    }

    pub fn max_retries(mut self, max_retries: u32) -> Self {
        self.max_retries = max_retries;
        self
    }

    /// Bungkus menjadi `Arc<dyn AgentTool>` siap dimasukkan ke `AgentConfig::tools`.
    pub fn arced(self) -> Arc<dyn AgentTool> {
        Arc::new(self)
    }
}

#[async_trait]
impl AgentTool for FunctionTool {
    fn definition(&self) -> AgentToolDefinition {
        self.definition.clone()
    }

    fn name(&self) -> &str {
        &self.definition.name
    }

    fn policy_dependencies(&self) -> &[String] {
        &self.policy_dependencies
    }

    fn success_context(&self) -> Option<&str> {
        self.success_context.as_deref()
    }

    fn execution_mode(&self) -> Option<ToolExecutionMode> {
        self.execution_mode
    }

    fn timeout(&self) -> Option<Duration> {
        self.timeout
    }

    fn retryable(&self) -> bool {
        self.retryable
    }

    fn max_retries(&self) -> u32 {
        self.max_retries
    }

    async fn execute(&self, input: Value, context: AgentToolContext) -> Result<Value, ToolError> {
        (self.handler)(input, context).await
    }
}

impl From<FunctionTool> for Arc<dyn AgentTool> {
    fn from(tool: FunctionTool) -> Self {
        Arc::new(tool)
    }
}

/// Buat `FunctionTool` dengan input `I` (`DeserializeOwned`) dan output `O` (`Serialize`).
///
/// Sama seperti `createTool` di cline:
/// - menghapus `$schema` di level atas dan menormalisasi `type: "object"` bila perlu
///   (validasi ketat terhadap `oneOf`/`anyOf`/`allOf` juga dijalankan saat registrasi ke `Agent`),
/// - otomatis men-deserialize argumen JSON ke `I` dan men-serialize output `O` ke JSON,
/// - error deserialisasi maupun `Err(e)` dari closure diubah menjadi `ToolError` (yang
///   dikembalikan ke model sebagai `tool-result` dengan `isError: true`).
pub fn create_tool<I, O, E, F, Fut>(
    name: impl Into<String>,
    description: impl Into<String>,
    input_schema: Value,
    handler: F,
) -> FunctionTool
where
    I: DeserializeOwned + Send + 'static,
    O: Serialize + Send + 'static,
    E: fmt::Display + Send + 'static,
    F: Fn(I, AgentToolContext) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = Result<O, E>> + Send + 'static,
{
    let name_str = name.into();
    // Normalisasi ringan langsung diterapkan; bila schema union tidak valid, biarkan apa adanya
    // agar `Agent::new` (atau `try_create_tool`) mengembalikan `AgentError::InvalidConfig`.
    let normalized_schema = normalize_tool_input_schema(&input_schema).unwrap_or(input_schema);
    let handler = Arc::new(handler);
    let tool_name_for_err = name_str.clone();

    let boxed: BoxedToolHandler = Arc::new(move |raw_input: Value, ctx: AgentToolContext| {
        let handler = handler.clone();
        let tool_name = tool_name_for_err.clone();
        Box::pin(async move {
            let typed_input: I = serde_json::from_value(raw_input).map_err(|e| {
                ToolError::new(format!("Invalid arguments for tool '{tool_name}': {e}"))
            })?;
            let output = handler(typed_input, ctx)
                .await
                .map_err(|e| ToolError::new(e.to_string()))?;
            serde_json::to_value(output).map_err(ToolError::from)
        })
    });

    FunctionTool {
        definition: AgentToolDefinition::new(name_str, description, normalized_schema),
        policy_dependencies: Vec::new(),
        success_context: None,
        execution_mode: None,
        timeout: None,
        retryable: true,
        max_retries: 3,
        handler: boxed,
    }
}

/// Varian [`create_tool`] yang langsung memvalidasi `input_schema` saat pembuatan tool.
pub fn try_create_tool<I, O, E, F, Fut>(
    name: impl Into<String>,
    description: impl Into<String>,
    input_schema: Value,
    handler: F,
) -> Result<FunctionTool, AgentError>
where
    I: DeserializeOwned + Send + 'static,
    O: Serialize + Send + 'static,
    E: fmt::Display + Send + 'static,
    F: Fn(I, AgentToolContext) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = Result<O, E>> + Send + 'static,
{
    let normalized = normalize_tool_input_schema(&input_schema)?;
    Ok(create_tool(name, description, normalized, handler))
}

// =============================================================================
// Schema & input normalization (padanan `@cline/shared`)
// =============================================================================

/// Normalisasi dan validasi `inputSchema` tool (padanan `normalizeToolInputSchema` di cline):
/// - hapus meta-key `$schema`
/// - tambahkan `"type": "object"` bila ada `properties` / `required` / `additionalProperties`
/// - pastikan `allOf` / `oneOf` / `anyOf` di level atas mendeskripsikan object
pub fn normalize_tool_input_schema(input_schema: &Value) -> Result<Value, AgentError> {
    let Some(obj) = input_schema.as_object() else {
        return Err(AgentError::InvalidConfig(
            "Tool inputSchema must be a JSON object".into(),
        ));
    };

    let mut schema = obj.clone();
    schema.remove("$schema");

    if schema.get("type").and_then(Value::as_str).is_some() {
        return Ok(Value::Object(schema));
    }

    if schema.contains_key("properties")
        || schema.contains_key("required")
        || schema.contains_key("additionalProperties")
    {
        schema.insert("type".into(), Value::String("object".into()));
        return Ok(Value::Object(schema));
    }

    for key in ["oneOf", "anyOf", "allOf"] {
        let Some(branches) = schema.get(key).and_then(Value::as_array) else {
            continue;
        };
        if branches.is_empty() {
            continue;
        }

        let is_object_branch = |b: &Value| {
            b.as_object()
                .and_then(|o| o.get("type"))
                .and_then(Value::as_str)
                == Some("object")
        };

        if key == "allOf" {
            if branches.iter().any(is_object_branch) {
                schema.insert("type".into(), Value::String("object".into()));
                return Ok(Value::Object(schema));
            }
            return Err(AgentError::InvalidConfig(
                "Tool inputSchema with top-level \"allOf\" must have at least one branch with type \"object\""
                    .into(),
            ));
        }

        if branches.iter().all(is_object_branch) {
            schema.insert("type".into(), Value::String("object".into()));
            return Ok(Value::Object(schema));
        }
        return Err(AgentError::InvalidConfig(format!(
            "Tool inputSchema with top-level \"{key}\" must not include non-object branches"
        )));
    }

    Ok(Value::Object(schema))
}

/// Normalisasi string yang berisi JSON object/array apabila `schema` pada field tersebut
/// memang mengharapkan `object` atau `array` (padanan `normalizeJsonLikeStringsForSchema` di cline).
/// String yang menurut schema memang bertipe `"string"` tidak disentuh.
pub fn normalize_json_like_strings_for_schema(input: &Value, schema: &Value) -> Value {
    let Some(schema_obj) = schema.as_object() else {
        return input.clone();
    };

    let value = parse_json_string_for_schema(input, schema_obj);

    match value {
        Value::Array(arr) => {
            let Some(items_schema) = schema_obj.get("items") else {
                return Value::Array(arr);
            };
            if !items_schema.is_object() {
                return Value::Array(arr);
            }
            let normalized = arr
                .iter()
                .map(|item| normalize_json_like_strings_for_schema(item, items_schema))
                .collect();
            Value::Array(normalized)
        }
        Value::Object(map) => {
            let Some(props) = schema_obj.get("properties").and_then(Value::as_object) else {
                return Value::Object(map);
            };
            let mut out = map;
            for (k, prop_schema) in props {
                if !prop_schema.is_object() {
                    continue;
                }
                if let Some(existing) = out.get(k) {
                    let next = normalize_json_like_strings_for_schema(existing, prop_schema);
                    out.insert(k.clone(), next);
                }
            }
            Value::Object(out)
        }
        other => other,
    }
}

fn schema_types(schema: &Map<String, Value>) -> Vec<&str> {
    match schema.get("type") {
        Some(Value::String(s)) => vec![s.as_str()],
        Some(Value::Array(arr)) => arr.iter().filter_map(Value::as_str).collect(),
        _ => Vec::new(),
    }
}

fn schema_accepts_kind(schema: &Map<String, Value>, kind: &str) -> bool {
    if schema_types(schema).contains(&kind) {
        return true;
    }
    for key in ["anyOf", "oneOf", "allOf"] {
        if let Some(branches) = schema.get(key).and_then(Value::as_array)
            && branches
                .iter()
                .filter_map(Value::as_object)
                .any(|b| schema_accepts_kind(b, kind))
        {
            return true;
        }
    }
    false
}

fn parse_json_string_for_schema(value: &Value, schema: &Map<String, Value>) -> Value {
    let Some(s) = value.as_str() else {
        return value.clone();
    };
    let trimmed = s.trim();
    let expects_array = schema_accepts_kind(schema, "array");
    let expects_object = schema_accepts_kind(schema, "object");
    if (!expects_array || !trimmed.starts_with('['))
        && (!expects_object || !trimmed.starts_with('{'))
    {
        return value.clone();
    }

    match serde_json::from_str::<Value>(trimmed) {
        Ok(Value::Array(arr)) if expects_array => Value::Array(arr),
        Ok(Value::Object(obj)) if expects_object => Value::Object(obj),
        _ => value.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn normalizes_schema_stripping_dollar_schema_and_adding_object_type() {
        let raw = json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "properties": {
                "city": { "type": "string" }
            },
            "required": ["city"]
        });
        let norm = normalize_tool_input_schema(&raw).unwrap();
        assert_eq!(
            norm,
            json!({
                "type": "object",
                "properties": { "city": { "type": "string" } },
                "required": ["city"]
            })
        );
    }

    #[test]
    fn rejects_non_object_one_of_schema() {
        let bad = json!({
            "oneOf": [
                { "type": "object", "properties": { "a": { "type": "string" } } },
                { "type": "string" }
            ]
        });
        assert!(normalize_tool_input_schema(&bad).is_err());
    }

    #[test]
    fn normalizes_json_encoded_arrays_and_preserves_plain_strings() {
        let schema = json!({
            "type": "object",
            "properties": {
                "commands": { "type": "array", "items": { "type": "string" } },
                "raw_json_text": { "type": "string" }
            }
        });
        let input = json!({
            "commands": "[\"cargo fmt\", \"cargo test\"]",
            "raw_json_text": "{\"keep\": \"as string\"}"
        });
        let normalized = normalize_json_like_strings_for_schema(&input, &schema);
        assert_eq!(
            normalized,
            json!({
                "commands": ["cargo fmt", "cargo test"],
                "raw_json_text": "{\"keep\": \"as string\"}"
            })
        );
    }
}
