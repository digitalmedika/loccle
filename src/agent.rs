//! Loop agent stateless (padanan `@cline/agents` `AgentRuntime`).
//!
//! Tahap 2: loop percakapan + tool calling lengkap (eksekusi sequential & parallel,
//! timeout tool, streaming progress `tool-call-delta` / `tool-updated`, penanganan
//! argumen JSON tidak valid tanpa menjatuhkan run, `success_context`, serta
//! `lifecycle.completes_run` & `CompletionPolicy`).

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use futures::StreamExt;
use futures::future::join_all;
use serde_json::{Map, Value, json};
use tokio_util::sync::CancellationToken;

use crate::error::AgentError;
use crate::llms::{self, ProviderConfig};
use crate::tool::{
    AgentTool, AgentToolContext, normalize_json_like_strings_for_schema,
    normalize_tool_input_schema,
};
use crate::types::{
    AgentEvent, AgentMessage, AgentMessagePart, AgentMessageRole, AgentModel, AgentModelEvent,
    AgentModelFinishReason, AgentModelRequest, AgentRunInput, AgentRunResult, AgentRunStatus,
    AgentRuntimeStateSnapshot, AgentToolCallPart, AgentToolDefinition, AgentToolResult,
    AgentToolResultPart, AgentUsage, CompletionPolicy, ModelInfoRef, ProviderErrorClass,
    ToolExecutionMode, create_uid,
};

const CONTENT_FILTER_EMPTY_TURN_MESSAGE: &str =
    "Model response was blocked by the provider's content filter";
const MAX_TOKENS_INCOMPLETE_TURN_MESSAGE: &str =
    "Model response was cut off because it reached the output token limit";
const TOOL_CALL_DELTA_INTERVAL: Duration = Duration::from_secs(1);

pub type AgentEventListener = Arc<dyn Fn(&AgentEvent) + Send + Sync>;

/// Alias `AgentRuntime` seperti di `@cline/agents` (`Agent` === `AgentRuntime`).
pub type AgentRuntime = Agent;

/// Factory function padanan `createAgent` / `createAgentRuntime` di cline.
pub fn create_agent(config: AgentConfig) -> Result<Agent, AgentError> {
    Agent::new(config)
}

/// Konfigurasi `Agent`.
///
/// Dua bentuk, seperti di cline:
/// - **Provider form**: isi `provider_id`, `model_id`, `api_key`, `base_url`.
/// - **Model form** (lanjutan): isi `model` dengan `Arc<dyn AgentModel>` buatan sendiri;
///   field provider diabaikan (kecuali untuk `model_info` pesan).
#[derive(Default, Clone)]
pub struct AgentConfig {
    pub provider_id: String,
    pub model_id: String,
    pub api_key: Option<String>,
    pub base_url: Option<String>,
    pub headers: HashMap<String, String>,
    pub model: Option<Arc<dyn AgentModel>>,

    pub session_id: Option<String>,
    pub agent_id: Option<String>,
    pub conversation_id: Option<String>,
    pub system_prompt: Option<String>,
    /// Opsi tambahan untuk body request model (mis. `temperature`, `max_tokens`).
    pub model_options: Map<String, Value>,
    /// Daftar tool yang dapat dipanggil oleh model.
    pub tools: Vec<Arc<dyn AgentTool>>,
    /// Mode eksekusi default untuk tool yang tidak menentukan `execution_mode` sendiri.
    pub tool_execution: ToolExecutionMode,
    /// Kebijakan penyelesaian run (`require_completion_tool`, `completion_guard`).
    pub completion_policy: Option<CompletionPolicy>,
    /// Metadata tambahan yang diteruskan ke `AgentToolContext::metadata`.
    pub tool_context_metadata: Option<Map<String, Value>>,
    /// Working directory opsional yang diteruskan ke `AgentToolContext::cwd`.
    pub cwd: Option<PathBuf>,
    pub initial_messages: Vec<AgentMessage>,
    /// Batas iterasi per run. `None` = tanpa batas.
    pub max_iterations: Option<u32>,
}

/// Handle untuk membatalkan run yang sedang berjalan dari task lain.
#[derive(Clone, Default)]
pub struct AbortHandle {
    current: Arc<Mutex<Option<CancellationToken>>>,
}

impl AbortHandle {
    /// Batalkan run aktif. Tidak berpengaruh bila tidak ada run.
    pub fn abort(&self) {
        if let Some(token) = self.current.lock().unwrap().as_ref() {
            token.cancel();
        }
    }

    fn start(&self) -> CancellationToken {
        let token = CancellationToken::new();
        *self.current.lock().unwrap() = Some(token.clone());
        token
    }

    fn clear(&self) {
        *self.current.lock().unwrap() = None;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SubscriptionId(u64);

/// Registry tool yang menjaga urutan registrasi (seperti JS `Map` di cline) sekaligus
/// memberi pencarian berdasarkan nama secara langsung.
#[derive(Default)]
struct ToolRegistry {
    order: Vec<String>,
    entries: HashMap<String, (Arc<dyn AgentTool>, AgentToolDefinition)>,
}

impl ToolRegistry {
    fn register(&mut self, tool: Arc<dyn AgentTool>) -> Result<(), AgentError> {
        let mut def = tool.definition();
        def.input_schema = normalize_tool_input_schema(&def.input_schema)?;
        let name = def.name.clone();
        if !self.entries.contains_key(&name) {
            self.order.push(name.clone());
        }
        self.entries.insert(name, (tool, def));
        Ok(())
    }

    fn get(&self, name: &str) -> Option<&Arc<dyn AgentTool>> {
        self.entries.get(name).map(|(t, _)| t)
    }

    fn get_with_def(&self, name: &str) -> Option<(&Arc<dyn AgentTool>, &AgentToolDefinition)> {
        self.entries.get(name).map(|(t, d)| (t, d))
    }

    fn definitions(&self) -> Vec<AgentToolDefinition> {
        self.order
            .iter()
            .filter_map(|name| self.entries.get(name).map(|(_, d)| d.clone()))
            .collect()
    }

    fn terminal_tool_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self
            .entries
            .values()
            .filter(|(_, def)| def.lifecycle.is_some_and(|l| l.completes_run))
            .map(|(_, def)| def.name.clone())
            .collect();
        names.sort();
        names
    }
}

struct State {
    agent_id: String,
    run_id: Option<String>,
    status: AgentRunStatus,
    iteration: u32,
    messages: Vec<AgentMessage>,
    pending_tool_calls: Vec<String>,
    usage: AgentUsage,
    last_error: Option<String>,
    last_error_class: Option<ProviderErrorClass>,
}

/// Penyebab run berhenti sebelum selesai normal.
enum Stop {
    Aborted,
    Failed(String),
}

struct GeneratedTurn {
    message: AgentMessage,
    finish_reason: AgentModelFinishReason,
}

struct PreparedToolExecution {
    tool_call: AgentToolCallPart,
    tool: Option<Arc<dyn AgentTool>>,
    input: Value,
    skip_reason: Option<String>,
}

struct ExecutedToolOutcome {
    message: AgentMessage,
    hook_context: Option<String>,
}

type ListenerEntry = (SubscriptionId, AgentEventListener);

pub struct Agent {
    model: Arc<dyn AgentModel>,
    message_model_info: Option<ModelInfoRef>,
    session_id: Option<String>,
    conversation_id: Option<String>,
    system_prompt: Option<String>,
    model_options: Map<String, Value>,
    tools: ToolRegistry,
    tool_execution: ToolExecutionMode,
    completion_policy: Option<CompletionPolicy>,
    tool_context_metadata: Option<Map<String, Value>>,
    cwd: Option<PathBuf>,
    max_iterations: Option<u32>,
    listeners: Arc<Mutex<Vec<ListenerEntry>>>,
    next_subscription: u64,
    abort: AbortHandle,
    pending_hook_contexts: Vec<String>,
    state: State,
}

impl Agent {
    pub fn new(config: AgentConfig) -> Result<Self, AgentError> {
        let message_model_info = (!config.model_id.trim().is_empty()).then(|| ModelInfoRef {
            id: config.model_id.trim().to_string(),
            provider: config.provider_id.trim().to_string(),
        });

        let model = match config.model {
            Some(model) => model,
            None => llms::create_model(ProviderConfig {
                provider_id: config.provider_id,
                model_id: config.model_id,
                api_key: config.api_key,
                base_url: config.base_url,
                headers: config.headers,
            })?,
        };

        let mut tools = ToolRegistry::default();
        for tool in config.tools {
            tools.register(tool)?;
        }

        let conversation_id = config
            .conversation_id
            .map(|c| c.trim().to_string())
            .filter(|c| !c.is_empty());

        Ok(Self {
            model,
            message_model_info,
            session_id: config.session_id,
            conversation_id,
            system_prompt: config.system_prompt,
            model_options: config.model_options,
            tools,
            tool_execution: config.tool_execution,
            completion_policy: config.completion_policy,
            tool_context_metadata: config.tool_context_metadata,
            cwd: config.cwd,
            max_iterations: config.max_iterations,
            listeners: Arc::new(Mutex::new(Vec::new())),
            next_subscription: 0,
            abort: AbortHandle::default(),
            pending_hook_contexts: Vec::new(),
            state: State {
                agent_id: config.agent_id.unwrap_or_else(|| create_uid("agent")),
                run_id: None,
                status: AgentRunStatus::Idle,
                iteration: 0,
                messages: config.initial_messages,
                pending_tool_calls: Vec::new(),
                usage: AgentUsage::default(),
                last_error: None,
                last_error_class: None,
            },
        })
    }

    pub fn agent_id(&self) -> &str {
        &self.state.agent_id
    }

    /// Daftarkan atau timpa tool setelah `Agent` dibuat.
    pub fn register_tool(&mut self, tool: impl Into<Arc<dyn AgentTool>>) -> Result<(), AgentError> {
        self.tools.register(tool.into())
    }

    /// Jalankan satu run dengan input baru dari user.
    pub async fn run(&mut self, input: impl Into<AgentRunInput>) -> AgentRunResult {
        self.execute(Some(input.into())).await
    }

    /// Lanjutkan percakapan tanpa menambah pesan user baru.
    pub async fn continue_run(&mut self) -> AgentRunResult {
        self.execute(None).await
    }

    /// Daftarkan listener event. Kembalikan id untuk `unsubscribe`.
    pub fn subscribe<F>(&mut self, listener: F) -> SubscriptionId
    where
        F: Fn(&AgentEvent) + Send + Sync + 'static,
    {
        self.next_subscription += 1;
        let id = SubscriptionId(self.next_subscription);
        self.listeners
            .lock()
            .unwrap()
            .push((id, Arc::new(listener)));
        id
    }

    pub fn unsubscribe(&mut self, id: SubscriptionId) {
        self.listeners.lock().unwrap().retain(|(lid, _)| *lid != id);
    }

    /// Handle yang bisa di-clone dan dipakai dari task lain untuk `abort()`.
    pub fn abort_handle(&self) -> AbortHandle {
        self.abort.clone()
    }

    pub fn abort(&self) {
        self.abort.abort();
    }

    pub fn snapshot(&self) -> AgentRuntimeStateSnapshot {
        AgentRuntimeStateSnapshot {
            agent_id: self.state.agent_id.clone(),
            conversation_id: self.conversation_id.clone(),
            run_id: self.state.run_id.clone(),
            status: self.state.status,
            iteration: self.state.iteration,
            messages: self.state.messages.clone(),
            pending_tool_calls: self.state.pending_tool_calls.clone(),
            usage: self.state.usage.clone(),
            last_error: self.state.last_error.clone(),
            last_error_class: self.state.last_error_class,
        }
    }

    pub fn messages(&self) -> &[AgentMessage] {
        &self.state.messages
    }

    /// Ganti percakapan dengan pesan tersimpan; listener, tools, & model dipertahankan.
    pub fn restore(&mut self, messages: Vec<AgentMessage>) {
        self.abort();
        self.state.run_id = None;
        self.state.status = AgentRunStatus::Idle;
        self.state.iteration = 0;
        self.state.pending_tool_calls.clear();
        self.state.usage = AgentUsage::default();
        self.state.last_error = None;
        self.state.last_error_class = None;
        self.pending_hook_contexts.clear();
        self.state.messages = messages;
    }

    // -------------------------------------------------------------------------
    // Run loop
    // -------------------------------------------------------------------------

    async fn execute(&mut self, input: Option<AgentRunInput>) -> AgentRunResult {
        let token = self.abort.start();
        let run_id = create_uid("run");
        self.state.run_id = Some(run_id.clone());
        self.state.status = AgentRunStatus::Running;
        self.state.iteration = 0;
        self.state.pending_tool_calls.clear();
        self.state.usage = AgentUsage::default();
        self.state.last_error = None;
        self.state.last_error_class = None;
        self.pending_hook_contexts.clear();

        self.emit_with(|snapshot| AgentEvent::RunStarted { run_id, snapshot });

        let outcome = self.run_loop(input, &token).await;
        self.abort.clear();
        self.state.pending_tool_calls.clear();

        let result = match outcome {
            Ok(output_override) => {
                self.finish_run(AgentRunStatus::Completed, output_override, None)
            }
            Err(Stop::Aborted) => {
                self.state.last_error = Some("Agent run aborted".into());
                self.finish_run(AgentRunStatus::Aborted, None, None)
            }
            Err(Stop::Failed(error)) => {
                self.state.last_error = Some(error.clone());
                self.finish_run(AgentRunStatus::Failed, None, Some(error))
            }
        };

        if result.status == AgentRunStatus::Failed {
            let err = result.error.clone().unwrap_or_default();
            let err_class = self.state.last_error_class;
            self.emit_with(|snapshot| AgentEvent::RunFailed {
                error: err,
                error_class: err_class,
                snapshot,
            });
        } else {
            let res = result.clone();
            self.emit_with(|snapshot| AgentEvent::RunFinished {
                result: res,
                snapshot,
            });
        }
        result
    }

    /// Mengembalikan `Ok(Some(output_text))` bila run diakhiri oleh terminal completion tool,
    /// atau `Ok(None)` bila diakhiri oleh jawaban teks assistant biasa.
    async fn run_loop(
        &mut self,
        input: Option<AgentRunInput>,
        token: &CancellationToken,
    ) -> Result<Option<String>, Stop> {
        for message in input.map(AgentRunInput::into_messages).unwrap_or_default() {
            self.push_message(message);
        }

        if let Some(reminder) = self.completion_tool_reminder_message() {
            self.add_user_reminder_message(reminder);
        }

        self.flush_pending_hook_contexts();

        while self
            .max_iterations
            .is_none_or(|max| self.state.iteration < max)
        {
            if token.is_cancelled() {
                return Err(Stop::Aborted);
            }
            self.state.iteration += 1;
            let iteration = self.state.iteration;
            self.emit_with(|snapshot| AgentEvent::TurnStarted {
                iteration,
                snapshot,
            });

            // Reset error turn sebelumnya agar tidak bocor ke klasifikasi turn ini.
            self.state.last_error = None;
            self.state.last_error_class = None;

            let GeneratedTurn {
                message,
                finish_reason,
            } = self.generate_assistant_message(token).await?;

            if finish_reason == AgentModelFinishReason::Aborted {
                return Err(Stop::Aborted);
            }
            if message.content.is_empty() {
                match finish_reason {
                    AgentModelFinishReason::Error => {
                        return Err(Stop::Failed(self.last_error_or("Model stream failed")));
                    }
                    AgentModelFinishReason::ContentFilter => {
                        return Err(Stop::Failed(CONTENT_FILTER_EMPTY_TURN_MESSAGE.into()));
                    }
                    AgentModelFinishReason::MaxTokens | AgentModelFinishReason::Unknown => {}
                    _ => return Err(Stop::Failed("Model returned empty response".into())),
                }
            }

            let tool_calls: Vec<AgentToolCallPart> = message.tool_calls().cloned().collect();
            self.record_assistant_message(message, finish_reason);

            if tool_calls.is_empty() {
                match finish_reason {
                    AgentModelFinishReason::Unknown => {
                        return Err(Stop::Failed(
                            "Model ended without a recognized finish reason".into(),
                        ));
                    }
                    AgentModelFinishReason::MaxTokens => {
                        return Err(Stop::Failed(MAX_TOKENS_INCOMPLETE_TURN_MESSAGE.into()));
                    }
                    AgentModelFinishReason::Error => {
                        return Err(Stop::Failed(self.last_error_or("Model stream failed")));
                    }
                    _ => {}
                }

                self.emit_with(|snapshot| AgentEvent::TurnFinished {
                    iteration,
                    tool_call_count: 0,
                    snapshot,
                });

                let reminders = self.completion_reminder_messages();
                if !reminders.is_empty() {
                    for reminder in reminders {
                        self.add_user_reminder_message(reminder);
                    }
                    continue;
                }

                return Ok(None);
            }

            // Ada tool calls pada turn ini.
            self.state.pending_tool_calls =
                tool_calls.iter().map(|c| c.tool_call_id.clone()).collect();

            let tool_messages = self.execute_tool_calls(&tool_calls, token).await;
            self.state.pending_tool_calls.clear();

            for tool_message in &tool_messages {
                self.push_message(tool_message.clone());
            }

            if token.is_cancelled() {
                return Err(Stop::Aborted);
            }

            if finish_reason == AgentModelFinishReason::Unknown
                && !tool_messages
                    .iter()
                    .any(|msg| msg.tool_results().any(|part| part.is_error != Some(true)))
            {
                return Err(Stop::Failed(
                    "Model ended without a recognized finish reason or successful tool work".into(),
                ));
            }

            self.flush_pending_hook_contexts();
            let tool_call_count = tool_calls.len();
            self.emit_with(|snapshot| AgentEvent::TurnFinished {
                iteration,
                tool_call_count,
                snapshot,
            });

            if let Some(terminal_message) =
                self.find_completing_tool_message(&tool_calls, &tool_messages)
            {
                let text = text_from_tool_message(terminal_message);
                return Ok((!text.is_empty()).then_some(text));
            }
        }

        Err(Stop::Failed(format!(
            "Agent runtime exceeded maxIterations ({})",
            self.max_iterations.unwrap_or_default()
        )))
    }

    async fn generate_assistant_message(
        &mut self,
        token: &CancellationToken,
    ) -> Result<GeneratedTurn, Stop> {
        let usage_before = self.state.usage.clone();
        let request = AgentModelRequest {
            system_prompt: self.system_prompt.clone(),
            messages: self.state.messages.clone(),
            tools: self.tools.definitions(),
            options: self.model_options.clone(),
        };
        let mut stream = self.model.stream(request);
        let iteration = self.state.iteration;

        let mut assembler = MessageAssembler::default();
        let mut finish_reason = AgentModelFinishReason::Unknown;
        let mut last_tool_delta_at: Option<Instant> = None;

        loop {
            let event = tokio::select! {
                biased;
                _ = token.cancelled() => return Err(Stop::Aborted),
                ev = stream.next() => ev,
            };
            let Some(event) = event else { break };
            match event {
                AgentModelEvent::TextDelta { text } => {
                    let accumulated_text = assembler.push_text(&text);
                    self.emit_with(|snapshot| AgentEvent::AssistantTextDelta {
                        iteration,
                        text,
                        accumulated_text,
                        snapshot,
                    });
                }
                AgentModelEvent::ReasoningDelta { text, redacted } => {
                    let accumulated_text = assembler.push_reasoning(&text, redacted);
                    self.emit_with(|snapshot| AgentEvent::AssistantReasoningDelta {
                        iteration,
                        text,
                        accumulated_text,
                        snapshot,
                    });
                }
                AgentModelEvent::ToolCallDelta {
                    index,
                    tool_call_id,
                    tool_name,
                    input_text,
                    input,
                    metadata,
                } => {
                    assembler.push_tool_delta(
                        index,
                        tool_call_id,
                        tool_name,
                        input_text,
                        input,
                        metadata,
                    );
                    let now = Instant::now();
                    if last_tool_delta_at
                        .is_none_or(|t| now.duration_since(t) >= TOOL_CALL_DELTA_INTERVAL)
                    {
                        last_tool_delta_at = Some(now);
                        self.emit_with(|snapshot| AgentEvent::ToolCallDelta {
                            iteration,
                            snapshot,
                        });
                    }
                }
                AgentModelEvent::Usage { usage } => {
                    self.state.usage.add(&usage);
                    let total = self.state.usage.clone();
                    self.emit_with(|snapshot| AgentEvent::UsageUpdated {
                        usage: total,
                        snapshot,
                    });
                }
                AgentModelEvent::Finish {
                    reason,
                    error,
                    error_class,
                } => {
                    finish_reason = reason;
                    if error.is_some() {
                        self.state.last_error = error;
                        self.state.last_error_class = error_class;
                    }
                }
            }
        }

        let (parts, metadata) = assembler.finish();
        let mut message = AgentMessage::with_metadata(AgentMessageRole::Assistant, parts, metadata);
        message.metrics = self.state.usage.delta_since(&usage_before);
        message.model_info = self.message_model_info.clone();
        Ok(GeneratedTurn {
            message,
            finish_reason,
        })
    }

    // -------------------------------------------------------------------------
    // Tool preparation & execution (padanan `prepareToolExecution` & `executeToolCalls`)
    // -------------------------------------------------------------------------

    async fn execute_tool_calls(
        &mut self,
        tool_calls: &[AgentToolCallPart],
        token: &CancellationToken,
    ) -> Vec<AgentMessage> {
        self.pending_hook_contexts.clear();
        let prepared: Vec<PreparedToolExecution> = tool_calls
            .iter()
            .map(|call| self.prepare_tool_execution(call))
            .collect();

        let mut messages = Vec::with_capacity(prepared.len());
        let mut hook_contexts = Vec::new();
        let mut index = 0;

        while index < prepared.len() {
            let mode = prepared[index]
                .tool
                .as_ref()
                .and_then(|t| t.execution_mode())
                .unwrap_or(self.tool_execution);

            if mode == ToolExecutionMode::Sequential {
                let outcome = self.execute_prepared_tool(&prepared[index], token).await;
                if let Some(ctx) = outcome.hook_context {
                    hook_contexts.push(ctx);
                }
                messages.push(outcome.message);
                index += 1;
                continue;
            }

            // Hanya tool paralel yang bersebelahan yang berjalan bersamaan; tool sequential
            // di antaranya menjadi pembatas urutan (persis seperti di cline).
            let start = index;
            while index < prepared.len()
                && prepared[index]
                    .tool
                    .as_ref()
                    .and_then(|t| t.execution_mode())
                    .unwrap_or(self.tool_execution)
                    == ToolExecutionMode::Parallel
            {
                index += 1;
            }

            let futures: Vec<_> = prepared[start..index]
                .iter()
                .map(|item| self.execute_prepared_tool(item, token))
                .collect();
            for outcome in join_all(futures).await {
                if let Some(ctx) = outcome.hook_context {
                    hook_contexts.push(ctx);
                }
                messages.push(outcome.message);
            }
        }

        self.pending_hook_contexts.extend(hook_contexts);
        messages
    }

    fn prepare_tool_execution(&self, tool_call: &AgentToolCallPart) -> PreparedToolExecution {
        let entry = self.tools.get_with_def(&tool_call.tool_name);
        let tool = entry.map(|(t, _)| t.clone());
        let mut input = tool_call.input.clone();
        let mut skip_reason: Option<String> = None;

        if let Some(meta_obj) = tool_call.metadata.as_ref().and_then(Value::as_object) {
            if let Some(parse_err) = meta_obj.get("inputParseError").and_then(Value::as_str) {
                skip_reason = Some(parse_err.to_string());
            }
            if let Some(source) = meta_obj.get("toolSource").and_then(Value::as_object)
                && source.get("executionMode").and_then(Value::as_str) == Some("provider")
            {
                let provider_id = source
                    .get("providerId")
                    .and_then(Value::as_str)
                    .unwrap_or("provider");
                skip_reason = Some(format!(
                    "Tool execution is disabled for provider {provider_id}"
                ));
            }
        }

        if let Some((_, def)) = entry
            && skip_reason.is_none()
        {
            input = normalize_json_like_strings_for_schema(&input, &def.input_schema);
        }

        let mut normalized_call = tool_call.clone();
        normalized_call.input = input.clone();

        PreparedToolExecution {
            tool_call: normalized_call,
            tool,
            input,
            skip_reason,
        }
    }

    async fn execute_prepared_tool(
        &self,
        prepared: &PreparedToolExecution,
        token: &CancellationToken,
    ) -> ExecutedToolOutcome {
        let iteration = self.state.iteration;
        let call_for_start = prepared.tool_call.clone();
        self.emit_with(|snapshot| AgentEvent::ToolStarted {
            iteration,
            tool_call: call_for_start,
            snapshot,
        });

        let result: AgentToolResult = if let Some(reason) = &prepared.skip_reason {
            AgentToolResult {
                output: json!({ "error": reason }),
                is_error: Some(true),
                metadata: None,
            }
        } else if let Some(tool) = &prepared.tool {
            let base_snapshot = self.snapshot();
            let listeners = self.listeners.clone();
            let call_for_update = prepared.tool_call.clone();
            let snapshot_for_update = base_snapshot.clone();
            let emit_update: Arc<dyn Fn(Value) + Send + Sync> = Arc::new(move |update: Value| {
                let active = listeners.lock().unwrap().clone();
                if active.is_empty() {
                    return;
                }
                let ev = AgentEvent::ToolUpdated {
                    iteration,
                    tool_call: call_for_update.clone(),
                    update,
                    snapshot: snapshot_for_update.clone(),
                };
                for (_, listener) in &active {
                    listener(&ev);
                }
            });

            let ctx = AgentToolContext::new(
                self.session_id.clone(),
                self.state.agent_id.clone(),
                self.conversation_id.clone(),
                self.state
                    .run_id
                    .clone()
                    .unwrap_or_else(|| create_uid("run")),
                iteration,
                prepared.tool_call.tool_call_id.clone(),
                token.clone(),
                self.tool_context_metadata.clone(),
                base_snapshot,
                self.cwd.clone(),
                Some(emit_update),
            );

            let exec_result = match tool.timeout() {
                Some(dur) => {
                    match tokio::time::timeout(dur, tool.execute(prepared.input.clone(), ctx)).await
                    {
                        Ok(res) => res,
                        Err(_) => Err(crate::tool::ToolError::new(format!(
                            "Tool \"{}\" timed out after {}ms",
                            prepared.tool_call.tool_name,
                            dur.as_millis()
                        ))),
                    }
                }
                None => tool.execute(prepared.input.clone(), ctx).await,
            };

            match exec_result {
                Ok(output) => AgentToolResult {
                    output,
                    is_error: None,
                    metadata: None,
                },
                Err(err) => AgentToolResult {
                    output: json!({ "error": err.message }),
                    is_error: Some(true),
                    metadata: None,
                },
            }
        } else {
            AgentToolResult {
                output: json!({ "error": format!("Unknown tool: {}", prepared.tool_call.tool_name) }),
                is_error: Some(true),
                metadata: None,
            }
        };

        let hook_context = match (&prepared.skip_reason, result.is_error, &prepared.tool) {
            (None, None | Some(false), Some(tool)) => tool
                .success_context()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|s| format_hook_context_block("ToolSuccess", Some(&prepared.tool_call), s)),
            _ => None,
        };

        let message = AgentMessage::tool_result(AgentToolResultPart {
            tool_call_id: prepared.tool_call.tool_call_id.clone(),
            tool_name: prepared.tool_call.tool_name.clone(),
            output: result.output,
            is_error: result.is_error,
        });

        let call_for_finish = prepared.tool_call.clone();
        let msg_for_finish = message.clone();
        self.emit_with(|snapshot| AgentEvent::ToolFinished {
            iteration,
            tool_call: call_for_finish,
            message: msg_for_finish,
            snapshot,
        });

        ExecutedToolOutcome {
            message,
            hook_context,
        }
    }

    fn find_completing_tool_message<'a>(
        &self,
        tool_calls: &[AgentToolCallPart],
        tool_messages: &'a [AgentMessage],
    ) -> Option<&'a AgentMessage> {
        for (idx, call) in tool_calls.iter().enumerate() {
            let completes = self
                .tools
                .get(&call.tool_name)
                .and_then(|t| t.definition().lifecycle)
                .is_some_and(|l| l.completes_run);
            if !completes {
                continue;
            }
            if let Some(msg) = tool_messages.get(idx)
                && msg
                    .tool_results()
                    .any(|r| r.tool_call_id == call.tool_call_id && r.is_error != Some(true))
            {
                return Some(msg);
            }
        }
        None
    }

    // -------------------------------------------------------------------------
    // Completion policy & hook context helpers
    // -------------------------------------------------------------------------

    fn required_completion_tool_names(&self) -> Vec<String> {
        if self
            .completion_policy
            .as_ref()
            .is_none_or(|p| !p.require_completion_tool)
        {
            return Vec::new();
        }
        self.tools.terminal_tool_names()
    }

    fn completion_tool_reminder_message(&self) -> Option<String> {
        let names = self.required_completion_tool_names();
        if names.is_empty() {
            return None;
        }
        Some(format!(
            "[SYSTEM] This run is not complete until you call one of these terminal completion tools: {}. Continue working if requirements are not met. If the task is complete, call the appropriate terminal completion tool now.",
            names.join(", ")
        ))
    }

    fn completion_reminder_messages(&self) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(msg) = self.completion_tool_reminder_message() {
            out.push(msg);
        }
        if let Some(guard) = self
            .completion_policy
            .as_ref()
            .and_then(|p| p.completion_guard.as_ref())
            && let Some(msg) = guard()
            && !msg.is_empty()
        {
            out.push(msg);
        }
        out
    }

    fn add_user_reminder_message(&mut self, text: String) {
        let mut metadata = Map::new();
        metadata.insert("userRunSpan".into(), json!(0));
        let msg = AgentMessage::with_metadata(
            AgentMessageRole::User,
            vec![AgentMessagePart::text(text)],
            metadata,
        );
        self.push_message(msg);
    }

    fn flush_pending_hook_contexts(&mut self) {
        if self.pending_hook_contexts.is_empty() {
            return;
        }
        let text = self.pending_hook_contexts.join("\n\n");
        self.pending_hook_contexts.clear();

        let mut metadata = Map::new();
        metadata.insert("userRunSpan".into(), json!(0));
        metadata.insert("displayRole".into(), json!("system"));
        let message = AgentMessage::with_metadata(
            AgentMessageRole::User,
            vec![AgentMessagePart::text(text)],
            metadata,
        );

        let trailing_tool_call = self.state.messages.last().is_some_and(|m| {
            m.role == AgentMessageRole::Assistant && m.tool_calls().next().is_some()
        });
        if trailing_tool_call {
            let insert_at = self.state.messages.len() - 1;
            self.state.messages.insert(insert_at, message.clone());
        } else {
            self.state.messages.push(message.clone());
        }
        self.emit_with(|snapshot| AgentEvent::MessageAdded { message, snapshot });
    }

    fn record_assistant_message(
        &mut self,
        message: AgentMessage,
        finish_reason: AgentModelFinishReason,
    ) {
        let iteration = self.state.iteration;
        let msg = message.clone();
        self.emit_with(|snapshot| AgentEvent::AssistantMessage {
            iteration,
            message: msg,
            finish_reason,
            snapshot,
        });
        self.push_message(message);
    }

    fn push_message(&mut self, message: AgentMessage) {
        self.state.messages.push(message.clone());
        self.emit_with(|snapshot| AgentEvent::MessageAdded { message, snapshot });
    }

    fn finish_run(
        &mut self,
        status: AgentRunStatus,
        output_override: Option<String>,
        error: Option<String>,
    ) -> AgentRunResult {
        self.state.status = status;
        let output_text = output_override.unwrap_or_else(|| {
            self.state
                .messages
                .iter()
                .rev()
                .find(|m| m.role == AgentMessageRole::Assistant)
                .map(AgentMessage::text)
                .unwrap_or_default()
        });
        AgentRunResult {
            agent_id: self.state.agent_id.clone(),
            run_id: self.state.run_id.clone().unwrap_or_default(),
            status,
            iterations: self.state.iteration,
            output_text,
            messages: self.state.messages.clone(),
            usage: self.state.usage.clone(),
            error,
        }
    }

    fn last_error_or(&self, fallback: &str) -> String {
        self.state
            .last_error
            .clone()
            .unwrap_or_else(|| fallback.to_string())
    }

    fn emit_with(&self, build: impl FnOnce(AgentRuntimeStateSnapshot) -> AgentEvent) {
        let active = self.listeners.lock().unwrap().clone();
        if active.is_empty() {
            return;
        }
        let event = build(self.snapshot());
        for (_, listener) in &active {
            listener(&event);
        }
    }
}

fn text_from_tool_message(message: &AgentMessage) -> String {
    let Some(res) = message.tool_results().next() else {
        return String::new();
    };
    if res.is_error == Some(true) {
        return String::new();
    }
    match &res.output {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

fn sanitize_hook_attribute(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '_' => out.push_str("__"),
            '"' => out.push_str("_q_"),
            '<' => out.push_str("_lt_"),
            '>' => out.push_str("_gt_"),
            other => out.push(other),
        }
    }
    out
}

pub(crate) fn format_hook_context_block(
    source: &str,
    tool_call: Option<&AgentToolCallPart>,
    text: &str,
) -> String {
    let mut attrs = vec![format!("source=\"{source}\"")];
    if let Some(call) = tool_call {
        attrs.push(format!(
            "tool_name=\"{}\"",
            sanitize_hook_attribute(&call.tool_name)
        ));
        attrs.push(format!(
            "tool_call_id=\"{}\"",
            sanitize_hook_attribute(&call.tool_call_id)
        ));
    }
    let body = neutralize_hook_context_tags(text.trim());
    format!(
        "<hook_context {}>\n{body}\n</hook_context>",
        attrs.join(" ")
    )
}

fn neutralize_hook_context_tags(input: &str) -> String {
    // Ganti `<hook_context` dan `</hook_context` (case-insensitive) menjadi `<\hook_context`
    // dan `<\/hook_context` agar output tidak bisa menutup/memalsukan blok `<hook_context>`.
    let lower = input.to_ascii_lowercase();
    let mut out = String::with_capacity(input.len());
    let mut cursor = 0;
    while cursor < input.len() {
        let rest = &lower[cursor..];
        if rest.starts_with("<hook_context") {
            out.push_str("<\\");
            out.push_str(&input[cursor + 1..cursor + "<hook_context".len()]);
            cursor += "<hook_context".len();
        } else if rest.starts_with("</hook_context") {
            out.push_str("<\\/");
            out.push_str(&input[cursor + 2..cursor + "</hook_context".len()]);
            cursor += "</hook_context".len();
        } else {
            let ch = input[cursor..].chars().next().unwrap();
            out.push(ch);
            cursor += ch.len_utf8();
        }
    }
    out
}

// =============================================================================
// Assembly pesan assistant dari event stream
// =============================================================================

enum Slot {
    Part(AgentMessagePart),
    Tool(String),
}

#[derive(Default)]
struct ToolAssembly {
    tool_call_id: String,
    tool_name: Option<String>,
    input_text: String,
    input_value: Option<Value>,
    metadata: Option<Value>,
}

/// Menyusun part pesan sesuai urutan kemunculannya di stream.
#[derive(Default)]
struct MessageAssembler {
    slots: Vec<Slot>,
    tools: HashMap<String, ToolAssembly>,
    /// Pemetaan `tool_call_id` -> key internal agar delta berulang dengan `tool_call_id` yang
    /// sama tetap menyatu walaupun `index` tidak disertakan.
    id_to_key: HashMap<String, String>,
    accumulated_text: String,
    accumulated_reasoning: String,
    next_tool_index: usize,
}

impl MessageAssembler {
    fn push_text(&mut self, text: &str) -> String {
        self.accumulated_text.push_str(text);
        match self.slots.last_mut() {
            Some(Slot::Part(AgentMessagePart::Text { text: t })) => t.push_str(text),
            _ => self.slots.push(Slot::Part(AgentMessagePart::text(text))),
        }
        self.accumulated_text.clone()
    }

    fn push_reasoning(&mut self, text: &str, redacted: Option<bool>) -> String {
        self.accumulated_reasoning.push_str(text);
        match self.slots.last_mut() {
            Some(Slot::Part(AgentMessagePart::Reasoning {
                text: t,
                redacted: r,
                ..
            })) => {
                t.push_str(text);
                if redacted.is_some() {
                    *r = redacted;
                }
            }
            _ => self.slots.push(Slot::Part(AgentMessagePart::Reasoning {
                text: text.to_string(),
                redacted,
                metadata: None,
            })),
        }
        self.accumulated_reasoning.clone()
    }

    fn push_tool_delta(
        &mut self,
        index: Option<usize>,
        tool_call_id: Option<String>,
        tool_name: Option<String>,
        input_text: Option<String>,
        input: Option<Value>,
        metadata: Option<Value>,
    ) {
        let key = if let Some(id) = &tool_call_id
            && let Some(existing_key) = self.id_to_key.get(id)
        {
            existing_key.clone()
        } else {
            match (index, &tool_call_id) {
                (Some(i), _) => format!("idx_{i}"),
                (None, Some(id)) => format!("id_{id}"),
                (None, None) => {
                    self.next_tool_index += 1;
                    format!("seq_{}", self.next_tool_index)
                }
            }
        };

        if let Some(id) = &tool_call_id {
            self.id_to_key.insert(id.clone(), key.clone());
        }

        let assembly = self.tools.entry(key.clone()).or_insert_with(|| {
            self.slots.push(Slot::Tool(key.clone()));
            ToolAssembly {
                tool_call_id: tool_call_id.clone().unwrap_or_else(|| create_uid("tool")),
                ..Default::default()
            }
        });
        if let Some(id) = tool_call_id {
            assembly.tool_call_id = id;
        }
        if let Some(name) = tool_name {
            assembly.tool_name = Some(name);
        }
        if let Some(val) = input {
            assembly.input_value = Some(val);
        }
        if let Some(patch) = metadata {
            assembly.metadata = merge_tool_metadata(assembly.metadata.take(), Some(patch));
        }
        if let Some(incoming) = input_text {
            assembly.input_text = merge_tool_input_text(&assembly.input_text, &incoming);
        }
    }

    fn finish(mut self) -> (Vec<AgentMessagePart>, Map<String, Value>) {
        let mut parts = Vec::with_capacity(self.slots.len());
        let mut invalid_tool_calls = Vec::new();

        for slot in self.slots {
            match slot {
                Slot::Part(part) => parts.push(part),
                Slot::Tool(key) => {
                    let Some(tool) = self.tools.remove(&key) else {
                        continue;
                    };
                    let Some(tool_name) = tool.tool_name.clone() else {
                        invalid_tool_calls.push(json!({
                            "toolCallId": tool.tool_call_id,
                            "input": build_invalid_tool_input(&tool.input_text, None),
                            "reason": "missing_name",
                        }));
                        continue;
                    };

                    let parsed = parse_tool_input(&tool, &tool_name);
                    if let Some(reason) = parsed.reason {
                        invalid_tool_calls.push(json!({
                            "toolCallId": tool.tool_call_id,
                            "toolName": tool_name,
                            "input": parsed.invalid_input,
                            "reason": reason,
                        }));
                    }

                    let metadata = match parsed.parse_error {
                        Some(err) => merge_tool_metadata(
                            tool.metadata,
                            Some(json!({
                                "inputParseError": err,
                                "rawInputText": tool.input_text,
                            })),
                        ),
                        None => tool.metadata,
                    };

                    parts.push(AgentMessagePart::ToolCall(AgentToolCallPart {
                        tool_call_id: tool.tool_call_id,
                        tool_name,
                        input: parsed.input,
                        metadata,
                    }));
                }
            }
        }

        let mut message_metadata = Map::new();
        if !invalid_tool_calls.is_empty() {
            message_metadata.insert("invalidToolCalls".into(), Value::Array(invalid_tool_calls));
        }
        (parts, message_metadata)
    }
}

struct ParsedToolInput {
    input: Value,
    parse_error: Option<String>,
    invalid_input: Value,
    reason: Option<&'static str>,
}

fn parse_tool_input(assembly: &ToolAssembly, tool_name: &str) -> ParsedToolInput {
    if let Some(val) = &assembly.input_value {
        return ParsedToolInput {
            input: val.clone(),
            parse_error: None,
            invalid_input: Value::Object(Map::new()),
            reason: None,
        };
    }
    let trimmed = assembly.input_text.trim();
    if trimmed.is_empty() {
        return ParsedToolInput {
            input: json!({}),
            parse_error: None,
            invalid_input: json!({}),
            reason: None,
        };
    }
    if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
        return ParsedToolInput {
            input: val,
            parse_error: None,
            invalid_input: json!({}),
            reason: None,
        };
    }

    let detail = if !(trimmed.starts_with('{') || trimmed.starts_with('[')) {
        "Tool call arguments must be encoded as a JSON object or array."
    } else {
        "Tool call arguments could not be parsed as JSON. Ensure the outer tool payload is valid JSON and escape embedded quotes/newlines inside string fields."
    };
    let parse_error = format!("Tool call {tool_name} emitted invalid JSON arguments: {detail}");
    ParsedToolInput {
        input: json!({}),
        invalid_input: build_invalid_tool_input(&assembly.input_text, Some(detail)),
        parse_error: Some(parse_error),
        reason: Some("invalid_arguments"),
    }
}

fn build_invalid_tool_input(raw: &str, parse_error: Option<&str>) -> Value {
    if raw.trim().is_empty() {
        return json!({});
    }
    match parse_error {
        Some(err) => json!({ "rawInputText": raw, "parseError": err }),
        None => json!({ "rawInputText": raw }),
    }
}

fn merge_tool_metadata(current: Option<Value>, patch: Option<Value>) -> Option<Value> {
    match (current, patch) {
        (None, p) => p,
        (c, None) => c,
        (Some(Value::Object(mut base)), Some(Value::Object(extra))) => {
            for (k, v) in extra {
                base.insert(k, v);
            }
            Some(Value::Object(base))
        }
        (_, Some(replacement)) => Some(replacement),
    }
}

fn is_complete_json_container(text: &str) -> bool {
    let trimmed = text.trim();
    if !(trimmed.starts_with('{') || trimmed.starts_with('[')) {
        return false;
    }
    matches!(
        serde_json::from_str::<Value>(trimmed),
        Ok(Value::Object(_) | Value::Array(_))
    )
}

/// Gabungkan potongan `input_text` tool call. Apabila `current` sudah berupa snapshot JSON
/// utuh dan provider mengirim ulang snapshot JSON baru (dimulai `{` atau `[`), gantikan
/// snapshot lama; selain itu sambungkan potongan string SSE seperti biasa.
fn merge_tool_input_text(current: &str, incoming: &str) -> String {
    if current.is_empty() {
        return incoming.to_string();
    }
    let trimmed = incoming.trim_start();
    if is_complete_json_container(current) && (trimmed.starts_with('{') || trimmed.starts_with('['))
    {
        return incoming.to_string();
    }
    format!("{current}{incoming}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tool::create_tool;
    use futures::stream::{self, BoxStream};
    use serde::{Deserialize, Serialize};
    use std::convert::Infallible;
    use std::sync::Mutex as StdMutex;

    type ScriptFn = Box<dyn Fn(AgentModelRequest) -> Vec<AgentModelEvent> + Send + Sync>;

    /// Model palsu berbasis skrip atau closure per-turn.
    struct ScriptedModel {
        steps: StdMutex<Vec<ScriptFn>>,
        requests: StdMutex<Vec<AgentModelRequest>>,
    }

    impl ScriptedModel {
        fn new(scripts: Vec<Vec<AgentModelEvent>>) -> Arc<Self> {
            let steps = scripts
                .into_iter()
                .map(|events| -> ScriptFn { Box::new(move |_| events.clone()) })
                .collect();
            Arc::new(Self {
                steps: StdMutex::new(steps),
                requests: StdMutex::new(Vec::new()),
            })
        }

        fn dynamic(steps: Vec<ScriptFn>) -> Arc<Self> {
            Arc::new(Self {
                steps: StdMutex::new(steps),
                requests: StdMutex::new(Vec::new()),
            })
        }
    }

    impl AgentModel for ScriptedModel {
        fn stream(&self, request: AgentModelRequest) -> BoxStream<'static, AgentModelEvent> {
            self.requests.lock().unwrap().push(request.clone());
            let step = self.steps.lock().unwrap().remove(0);
            let events = step(request);
            stream::iter(events).boxed()
        }
    }

    fn text(t: &str) -> AgentModelEvent {
        AgentModelEvent::TextDelta { text: t.into() }
    }

    fn tool_delta(id: &str, name: &str, args: &str) -> AgentModelEvent {
        AgentModelEvent::ToolCallDelta {
            index: Some(0),
            tool_call_id: Some(id.into()),
            tool_name: Some(name.into()),
            input_text: Some(args.into()),
            input: None,
            metadata: None,
        }
    }

    fn finish(reason: AgentModelFinishReason) -> AgentModelEvent {
        AgentModelEvent::Finish {
            reason,
            error: None,
            error_class: None,
        }
    }

    fn agent_with(model: Arc<ScriptedModel>) -> Agent {
        Agent::new(AgentConfig {
            provider_id: "mock".into(),
            model_id: "mock-1".into(),
            model: Some(model),
            system_prompt: Some("sys".into()),
            ..Default::default()
        })
        .unwrap()
    }

    #[tokio::test]
    async fn completes_simple_text_run_and_streams_events() {
        let model = ScriptedModel::new(vec![vec![
            text("Halo"),
            text(", dunia"),
            AgentModelEvent::Usage {
                usage: AgentUsage {
                    input_tokens: 3,
                    output_tokens: 2,
                    ..Default::default()
                },
            },
            finish(AgentModelFinishReason::Stop),
        ]]);
        let mut agent = agent_with(model.clone());
        let events = Arc::new(StdMutex::new(Vec::<String>::new()));
        let sink = events.clone();
        agent.subscribe(move |e| {
            let name = match e {
                AgentEvent::RunStarted { .. } => "run-started".to_string(),
                AgentEvent::MessageAdded { message, .. } => {
                    format!("message-added:{:?}", message.role)
                }
                AgentEvent::TurnStarted { .. } => "turn-started".into(),
                AgentEvent::AssistantTextDelta {
                    accumulated_text, ..
                } => format!("delta:{accumulated_text}"),
                AgentEvent::AssistantReasoningDelta { .. } => "reasoning".into(),
                AgentEvent::AssistantMessage { .. } => "assistant-message".into(),
                AgentEvent::ToolCallDelta { .. } => "tool-call-delta".into(),
                AgentEvent::ToolStarted { tool_call, .. } => {
                    format!("tool-started:{}", tool_call.tool_name)
                }
                AgentEvent::ToolUpdated { .. } => "tool-updated".into(),
                AgentEvent::ToolFinished { tool_call, .. } => {
                    format!("tool-finished:{}", tool_call.tool_name)
                }
                AgentEvent::UsageUpdated { .. } => "usage".into(),
                AgentEvent::TurnFinished { .. } => "turn-finished".into(),
                AgentEvent::RunFinished { .. } => "run-finished".into(),
                AgentEvent::RunFailed { .. } => "run-failed".into(),
            };
            sink.lock().unwrap().push(name);
        });

        let result = agent.run("Hai").await;
        assert_eq!(result.status, AgentRunStatus::Completed);
        assert_eq!(result.output_text, "Halo, dunia");
        assert_eq!(result.iterations, 1);
        assert_eq!(result.usage.input_tokens, 3);
        assert_eq!(result.messages.len(), 2);
        assert_eq!(result.messages[1].metrics.as_ref().unwrap().input_tokens, 3);
        assert_eq!(
            result.messages[1].model_info,
            Some(ModelInfoRef {
                id: "mock-1".into(),
                provider: "mock".into()
            })
        );
        assert_eq!(
            *events.lock().unwrap(),
            vec![
                "run-started",
                "message-added:User",
                "turn-started",
                "delta:Halo",
                "delta:Halo, dunia",
                "usage",
                "assistant-message",
                "message-added:Assistant",
                "turn-finished",
                "run-finished",
            ]
        );
        let req = &model.requests.lock().unwrap()[0];
        assert_eq!(req.system_prompt.as_deref(), Some("sys"));
        assert_eq!(req.messages.len(), 1);
    }

    #[tokio::test]
    async fn executes_tool_call_emits_updates_and_continues_loop() {
        #[derive(Deserialize)]
        struct WeatherIn {
            city: String,
        }
        #[derive(Serialize)]
        struct WeatherOut {
            forecast: String,
        }

        let weather_tool = create_tool(
            "get_weather",
            "Cuaca kota",
            json!({
                "properties": { "city": { "type": "string" } },
                "required": ["city"]
            }),
            |input: WeatherIn, ctx| async move {
                ctx.emit_update(json!({ "stage": "fetching", "city": input.city }));
                Ok::<_, Infallible>(WeatherOut {
                    forecast: format!("cerah di {}", input.city),
                })
            },
        )
        .success_context("Gunakan satuan Celsius bila relevan.")
        .arced();

        let model = ScriptedModel::dynamic(vec![
            Box::new(|req| {
                assert_eq!(req.tools.len(), 1);
                assert_eq!(req.tools[0].name, "get_weather");
                vec![
                    tool_delta("call_w1", "get_weather", "{\"city\":\"Bandung\"}"),
                    finish(AgentModelFinishReason::ToolCalls),
                ]
            }),
            Box::new(|req| {
                // User + Assistant(tool-call) + Tool(tool-result) + User(<hook_context> ToolSuccess)
                assert_eq!(req.messages.len(), 4);
                assert_eq!(req.messages[2].role, AgentMessageRole::Tool);
                let res = req.messages[2].tool_results().next().unwrap();
                assert_eq!(res.output, json!({ "forecast": "cerah di Bandung" }));
                assert!(req.messages[3].text().contains("source=\"ToolSuccess\""));
                assert!(req.messages[3].text().contains("Celsius"));
                vec![
                    text("Cuaca cerah di Bandung."),
                    finish(AgentModelFinishReason::Stop),
                ]
            }),
        ]);

        let mut agent = Agent::new(AgentConfig {
            model: Some(model),
            tools: vec![weather_tool],
            ..Default::default()
        })
        .unwrap();

        let updates = Arc::new(StdMutex::new(Vec::new()));
        let updates_sink = updates.clone();
        let pending_seen = Arc::new(StdMutex::new(Vec::new()));
        let pending_sink = pending_seen.clone();
        agent.subscribe(move |ev| match ev {
            AgentEvent::ToolStarted { snapshot, .. } => {
                *pending_sink.lock().unwrap() = snapshot.pending_tool_calls.clone();
            }
            AgentEvent::ToolUpdated { update, .. } => {
                updates_sink.lock().unwrap().push(update.clone());
            }
            _ => {}
        });

        let result = agent.run("Bagaimana cuaca Bandung?").await;
        assert_eq!(result.status, AgentRunStatus::Completed);
        assert_eq!(result.iterations, 2);
        assert_eq!(result.output_text, "Cuaca cerah di Bandung.");
        assert_eq!(*pending_seen.lock().unwrap(), vec!["call_w1".to_string()]);
        assert_eq!(
            *updates.lock().unwrap(),
            vec![json!({ "stage": "fetching", "city": "Bandung" })]
        );
    }

    #[tokio::test]
    async fn executes_tools_in_parallel_preserving_assistant_order() {
        let log = Arc::new(StdMutex::new(Vec::<String>::new()));
        let log1 = log.clone();
        let slow = create_tool(
            "slow",
            "slow tool",
            json!({ "type": "object" }),
            move |_: Value, _| {
                let log1 = log1.clone();
                async move {
                    log1.lock().unwrap().push("slow-start".into());
                    tokio::time::sleep(Duration::from_millis(40)).await;
                    log1.lock().unwrap().push("slow-finish".into());
                    Ok::<_, Infallible>(json!({ "name": "slow" }))
                }
            },
        )
        .arced();

        let log2 = log.clone();
        let fast = create_tool(
            "fast",
            "fast tool",
            json!({ "type": "object" }),
            move |_: Value, _| {
                let log2 = log2.clone();
                async move {
                    log2.lock().unwrap().push("fast-start".into());
                    tokio::time::sleep(Duration::from_millis(5)).await;
                    log2.lock().unwrap().push("fast-finish".into());
                    Ok::<_, Infallible>(json!({ "name": "fast" }))
                }
            },
        )
        .arced();

        let model = ScriptedModel::new(vec![
            vec![
                AgentModelEvent::ToolCallDelta {
                    index: Some(0),
                    tool_call_id: Some("c_slow".into()),
                    tool_name: Some("slow".into()),
                    input_text: Some("{}".into()),
                    input: None,
                    metadata: None,
                },
                AgentModelEvent::ToolCallDelta {
                    index: Some(1),
                    tool_call_id: Some("c_fast".into()),
                    tool_name: Some("fast".into()),
                    input_text: Some("{}".into()),
                    input: None,
                    metadata: None,
                },
                finish(AgentModelFinishReason::ToolCalls),
            ],
            vec![text("selesai"), finish(AgentModelFinishReason::Stop)],
        ]);

        let mut agent = Agent::new(AgentConfig {
            model: Some(model),
            tools: vec![slow, fast],
            tool_execution: ToolExecutionMode::Parallel,
            ..Default::default()
        })
        .unwrap();

        let result = agent.run("Jalankan paralel").await;
        assert_eq!(result.status, AgentRunStatus::Completed);

        let recorded = log.lock().unwrap().clone();
        // Keduanya mulai sebelum `slow` selesai, dan `fast` selesai lebih dulu.
        let fast_finish_pos = recorded.iter().position(|x| x == "fast-finish").unwrap();
        let slow_finish_pos = recorded.iter().position(|x| x == "slow-finish").unwrap();
        assert!(fast_finish_pos < slow_finish_pos, "{recorded:?}");

        // Namun urutan pesan `tool` di transcript tetap sesuai urutan panggilan assistant (`slow` lalu `fast`).
        let tool_msgs: Vec<_> = result
            .messages
            .iter()
            .filter(|m| m.role == AgentMessageRole::Tool)
            .collect();
        assert_eq!(
            tool_msgs[0].tool_results().next().unwrap().tool_name,
            "slow"
        );
        assert_eq!(
            tool_msgs[1].tool_results().next().unwrap().tool_name,
            "fast"
        );
    }

    #[tokio::test]
    async fn tool_timeout_and_invalid_json_become_tool_errors_and_recover() {
        let sleepy = create_tool(
            "sleepy",
            "tool lambat",
            json!({ "type": "object" }),
            |_: Value, _| async move {
                tokio::time::sleep(Duration::from_millis(100)).await;
                Ok::<_, Infallible>(json!("ok"))
            },
        )
        .timeout(Duration::from_millis(15))
        .arced();

        let echo = create_tool(
            "echo",
            "echo text",
            json!({
                "type": "object",
                "properties": { "text": { "type": "string" } },
                "required": ["text"]
            }),
            |input: Value, _| async move { Ok::<_, Infallible>(input) },
        )
        .arced();

        let model = ScriptedModel::dynamic(vec![
            Box::new(|_| {
                vec![
                    AgentModelEvent::ToolCallDelta {
                        index: Some(0),
                        tool_call_id: Some("c1".into()),
                        tool_name: Some("sleepy".into()),
                        input_text: Some("{}".into()),
                        input: None,
                        metadata: None,
                    },
                    AgentModelEvent::ToolCallDelta {
                        index: Some(1),
                        tool_call_id: Some("c2".into()),
                        tool_name: Some("echo".into()),
                        input_text: Some("{\"text\": bad json}".into()),
                        input: None,
                        metadata: None,
                    },
                    AgentModelEvent::ToolCallDelta {
                        index: Some(2),
                        tool_call_id: Some("c3".into()),
                        tool_name: Some("missing_tool".into()),
                        input_text: Some("{}".into()),
                        input: None,
                        metadata: None,
                    },
                    finish(AgentModelFinishReason::ToolCalls),
                ]
            }),
            Box::new(|req| {
                let tool_msgs: Vec<_> = req
                    .messages
                    .iter()
                    .filter(|m| m.role == AgentMessageRole::Tool)
                    .collect();
                assert_eq!(tool_msgs.len(), 3);
                let err0 = tool_msgs[0].tool_results().next().unwrap();
                assert_eq!(err0.is_error, Some(true));
                assert!(err0.output["error"].as_str().unwrap().contains("timed out"));

                let err1 = tool_msgs[1].tool_results().next().unwrap();
                assert_eq!(err1.is_error, Some(true));
                assert!(
                    err1.output["error"]
                        .as_str()
                        .unwrap()
                        .contains("emitted invalid JSON arguments")
                );

                let err2 = tool_msgs[2].tool_results().next().unwrap();
                assert_eq!(err2.is_error, Some(true));
                assert_eq!(err2.output["error"], "Unknown tool: missing_tool");

                vec![text("pulih"), finish(AgentModelFinishReason::Stop)]
            }),
        ]);

        let mut agent = Agent::new(AgentConfig {
            model: Some(model),
            tools: vec![sleepy, echo],
            ..Default::default()
        })
        .unwrap();

        let result = agent.run("Tes error tool").await;
        assert_eq!(result.status, AgentRunStatus::Completed);
        assert_eq!(result.output_text, "pulih");
    }

    #[tokio::test]
    async fn enforces_completion_tool_and_completes_immediately() {
        #[derive(Deserialize)]
        struct SubmitIn {
            summary: String,
        }

        let submit = create_tool(
            "submit_result",
            "Kirim jawaban akhir",
            json!({
                "properties": { "summary": { "type": "string" } },
                "required": ["summary"]
            }),
            |input: SubmitIn, _| async move {
                Ok::<_, Infallible>(format!("submitted: {}", input.summary))
            },
        )
        .completes_run(true)
        .arced();

        let model = ScriptedModel::dynamic(vec![
            Box::new(|req| {
                // Reminder disuntikkan sebelum turn pertama.
                let last = req.messages.last().unwrap();
                assert!(last.text().contains("submit_result"));
                vec![
                    text("Saya sudah selesai"),
                    finish(AgentModelFinishReason::Stop),
                ]
            }),
            Box::new(|req| {
                // Model mencoba berhenti tanpa memanggil submit_result -> diingatkan lagi.
                let last = req.messages.last().unwrap();
                assert!(last.text().contains("submit_result"));
                vec![
                    tool_delta("c_sub", "submit_result", "{\"summary\":\"beres\"}"),
                    finish(AgentModelFinishReason::ToolCalls),
                ]
            }),
        ]);

        let mut agent = Agent::new(AgentConfig {
            model: Some(model.clone()),
            tools: vec![submit],
            completion_policy: Some(CompletionPolicy::require_tool()),
            ..Default::default()
        })
        .unwrap();

        let result = agent.run("Kerjakan").await;
        assert_eq!(result.status, AgentRunStatus::Completed);
        assert_eq!(result.iterations, 2);
        assert_eq!(result.output_text, "submitted: beres");
        assert_eq!(model.requests.lock().unwrap().len(), 2);
    }

    #[tokio::test]
    async fn fails_when_max_iterations_exceeded() {
        let ping = create_tool(
            "ping",
            "ping",
            json!({ "type": "object" }),
            |_: Value, _| async { Ok::<_, Infallible>(json!("pong")) },
        )
        .arced();

        let model = ScriptedModel::new(vec![
            vec![
                tool_delta("c1", "ping", "{}"),
                finish(AgentModelFinishReason::ToolCalls),
            ],
            vec![
                tool_delta("c2", "ping", "{}"),
                finish(AgentModelFinishReason::ToolCalls),
            ],
        ]);

        let mut agent = Agent::new(AgentConfig {
            model: Some(model),
            tools: vec![ping],
            max_iterations: Some(2),
            ..Default::default()
        })
        .unwrap();

        let result = agent.run("Loop terus").await;
        assert_eq!(result.status, AgentRunStatus::Failed);
        assert_eq!(
            result.error.as_deref(),
            Some("Agent runtime exceeded maxIterations (2)")
        );
    }

    #[tokio::test]
    async fn keeps_history_across_runs() {
        let model = ScriptedModel::new(vec![
            vec![text("A"), finish(AgentModelFinishReason::Stop)],
            vec![text("B"), finish(AgentModelFinishReason::Stop)],
        ]);
        let mut agent = agent_with(model.clone());
        agent.run("1").await;
        let result = agent.run("2").await;
        assert_eq!(result.output_text, "B");
        assert_eq!(result.messages.len(), 4);
        assert_eq!(model.requests.lock().unwrap()[1].messages.len(), 3);
    }

    #[tokio::test]
    async fn provider_error_fails_run() {
        let model = ScriptedModel::new(vec![vec![AgentModelEvent::Finish {
            reason: AgentModelFinishReason::Error,
            error: Some("HTTP 401".into()),
            error_class: Some(ProviderErrorClass::Auth),
        }]]);
        let mut agent = agent_with(model);
        let failed = Arc::new(StdMutex::new(None));
        let sink = failed.clone();
        agent.subscribe(move |e| {
            if let AgentEvent::RunFailed { error_class, .. } = e {
                *sink.lock().unwrap() = *error_class;
            }
        });
        let result = agent.run("x").await;
        assert_eq!(result.status, AgentRunStatus::Failed);
        assert_eq!(result.error.as_deref(), Some("HTTP 401"));
        assert_eq!(*failed.lock().unwrap(), Some(ProviderErrorClass::Auth));
    }

    #[tokio::test]
    async fn missing_finish_reason_fails_run() {
        let model = ScriptedModel::new(vec![vec![text("partial")]]);
        let mut agent = agent_with(model);
        let result = agent.run("x").await;
        assert_eq!(result.status, AgentRunStatus::Failed);
        assert_eq!(result.output_text, "partial");
    }

    #[tokio::test]
    async fn abort_cancels_pending_stream() {
        struct HangingModel;
        impl AgentModel for HangingModel {
            fn stream(&self, _: AgentModelRequest) -> BoxStream<'static, AgentModelEvent> {
                stream::pending().boxed()
            }
        }
        let mut agent = Agent::new(AgentConfig {
            model: Some(Arc::new(HangingModel)),
            ..Default::default()
        })
        .unwrap();
        let handle = agent.abort_handle();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(20)).await;
            handle.abort();
        });
        let result = agent.run("x").await;
        assert_eq!(result.status, AgentRunStatus::Aborted);
        assert_eq!(agent.snapshot().status, AgentRunStatus::Aborted);
    }

    #[test]
    fn assembler_merges_chunks_and_replaces_complete_snapshots() {
        let mut a = MessageAssembler::default();
        a.push_text("cek ");
        a.push_tool_delta(
            Some(0),
            Some("c1".into()),
            Some("f".into()),
            Some("{\"items\":".into()),
            None,
            None,
        );
        // Potongan array `[1,2]}` diawali `[` tetapi `current` belum JSON lengkap -> tetap disambung!
        a.push_tool_delta(Some(0), None, None, Some("[1,2]}".into()), None, None);

        // Tool kedua menerima snapshot penuh lalu snapshot koreksi penuh.
        a.push_tool_delta(
            None,
            Some("c2".into()),
            Some("echo".into()),
            Some("{\"text\":\"oops\"}".into()),
            None,
            None,
        );
        a.push_tool_delta(
            None,
            Some("c2".into()),
            Some("echo".into()),
            Some("{\"text\":\"fixed\"}".into()),
            None,
            None,
        );

        let (parts, meta) = a.finish();
        assert!(meta.is_empty());
        assert_eq!(
            parts,
            vec![
                AgentMessagePart::text("cek "),
                AgentMessagePart::tool_call("c1", "f", json!({ "items": [1, 2] })),
                AgentMessagePart::tool_call("c2", "echo", json!({ "text": "fixed" })),
            ]
        );
    }

    #[test]
    fn unknown_provider_is_rejected() {
        let err = Agent::new(AgentConfig {
            provider_id: "nope".into(),
            model_id: "m".into(),
            ..Default::default()
        })
        .err()
        .unwrap();
        assert!(matches!(err, AgentError::UnknownProvider(_)));
    }

    #[tokio::test]
    async fn sequential_tool_acts_as_ordering_barrier_between_parallel_groups() {
        let log = Arc::new(StdMutex::new(Vec::<String>::new()));
        let make_tool = |name: &'static str, delay_ms: u64, mode: ToolExecutionMode| {
            let log = log.clone();
            create_tool(
                name,
                name,
                json!({ "type": "object" }),
                move |_: Value, _| {
                    let log = log.clone();
                    async move {
                        log.lock().unwrap().push(format!("{name}-start"));
                        tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                        log.lock().unwrap().push(format!("{name}-end"));
                        Ok::<_, Infallible>(json!(name))
                    }
                },
            )
            .execution_mode(mode)
            .arced()
        };

        let p1 = make_tool("p1", 30, ToolExecutionMode::Parallel);
        let p2 = make_tool("p2", 5, ToolExecutionMode::Parallel);
        let seq = make_tool("seq", 10, ToolExecutionMode::Sequential);
        let p3 = make_tool("p3", 5, ToolExecutionMode::Parallel);

        let call = |idx: usize, id: &str, name: &str| AgentModelEvent::ToolCallDelta {
            index: Some(idx),
            tool_call_id: Some(id.into()),
            tool_name: Some(name.into()),
            input_text: Some("{}".into()),
            input: None,
            metadata: None,
        };

        let model = ScriptedModel::new(vec![
            vec![
                call(0, "c1", "p1"),
                call(1, "c2", "p2"),
                call(2, "c3", "seq"),
                call(3, "c4", "p3"),
                finish(AgentModelFinishReason::ToolCalls),
            ],
            vec![text("ok"), finish(AgentModelFinishReason::Stop)],
        ]);

        let mut agent = Agent::new(AgentConfig {
            model: Some(model),
            tools: vec![p1, p2, seq, p3],
            ..Default::default()
        })
        .unwrap();

        let res = agent.run("uji barrier").await;
        assert_eq!(res.status, AgentRunStatus::Completed);

        let events = log.lock().unwrap().clone();
        let pos = |label: &str| events.iter().position(|e| e == label).unwrap();
        // `p1` dan `p2` selesai sebelum `seq` mulai; `seq` selesai sebelum `p3` mulai.
        assert!(pos("p2-end") < pos("p1-end"), "{events:?}");
        assert!(pos("p1-end") < pos("seq-start"), "{events:?}");
        assert!(pos("seq-end") < pos("p3-start"), "{events:?}");
    }

    #[tokio::test]
    async fn normalizes_double_encoded_json_array_in_tool_loop() {
        #[derive(Deserialize)]
        struct CmdIn {
            commands: Vec<String>,
        }

        let cmd_tool = create_tool(
            "run_cmds",
            "Run commands",
            json!({
                "type": "object",
                "properties": {
                    "commands": {
                        "type": "array",
                        "items": { "type": "string" }
                    }
                },
                "required": ["commands"]
            }),
            |input: CmdIn, _| async move {
                Ok::<_, Infallible>(json!({ "joined": input.commands.join(" && ") }))
            },
        )
        .arced();

        let model = ScriptedModel::dynamic(vec![
            Box::new(|_| {
                let double_encoded = json!({
                    "commands": "[\"cargo fmt\", \"cargo test\"]"
                })
                .to_string();
                vec![
                    tool_delta("c_cmd", "run_cmds", &double_encoded),
                    finish(AgentModelFinishReason::ToolCalls),
                ]
            }),
            Box::new(|req| {
                let tool_msg = &req.messages[2];
                let part = tool_msg.tool_results().next().unwrap();
                assert_eq!(part.output, json!({ "joined": "cargo fmt && cargo test" }));
                vec![text("berhasil"), finish(AgentModelFinishReason::Stop)]
            }),
        ]);

        let mut agent = Agent::new(AgentConfig {
            model: Some(model),
            tools: vec![cmd_tool],
            ..Default::default()
        })
        .unwrap();

        let res = agent.run("jalankan").await;
        assert_eq!(res.status, AgentRunStatus::Completed);
        assert_eq!(res.output_text, "berhasil");
    }

    #[tokio::test]
    async fn completion_guard_rejects_premature_stop_until_satisfied() {
        let called = Arc::new(StdMutex::new(false));
        let called_in_tool = called.clone();
        let verify = create_tool(
            "verify",
            "Verifikasi hasil",
            json!({ "type": "object" }),
            move |_: Value, _| {
                let called_in_tool = called_in_tool.clone();
                async move {
                    *called_in_tool.lock().unwrap() = true;
                    Ok::<_, Infallible>(json!("verified"))
                }
            },
        )
        .arced();

        let called_in_guard = called.clone();
        let policy = CompletionPolicy::with_guard(move || {
            if *called_in_guard.lock().unwrap() {
                None
            } else {
                Some("[SYSTEM] Panggil tool verify sebelum selesai.".into())
            }
        });

        let model = ScriptedModel::new(vec![
            vec![text("Sudah selesai"), finish(AgentModelFinishReason::Stop)],
            vec![
                tool_delta("c_v", "verify", "{}"),
                finish(AgentModelFinishReason::ToolCalls),
            ],
            vec![
                text("Sudah diverifikasi dan selesai."),
                finish(AgentModelFinishReason::Stop),
            ],
        ]);

        let mut agent = Agent::new(AgentConfig {
            model: Some(model),
            tools: vec![verify],
            completion_policy: Some(policy),
            ..Default::default()
        })
        .unwrap();

        let res = agent.run("Kerjakan").await;
        assert_eq!(res.status, AgentRunStatus::Completed);
        assert_eq!(res.iterations, 3);
        assert_eq!(res.output_text, "Sudah diverifikasi dan selesai.");
    }

    #[test]
    fn message_part_serde_matches_cline_wire_format() {
        let call = AgentMessagePart::tool_call("tc_1", "get_weather", json!({ "city": "Solo" }));
        let serialized = serde_json::to_value(&call).unwrap();
        assert_eq!(
            serialized,
            json!({
                "type": "tool-call",
                "toolCallId": "tc_1",
                "toolName": "get_weather",
                "input": { "city": "Solo" }
            })
        );
        let roundtrip: AgentMessagePart = serde_json::from_value(serialized).unwrap();
        assert_eq!(roundtrip, call);
    }
}
