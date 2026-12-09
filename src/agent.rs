//! Loop agent stateless (padanan `@cline/agents` `AgentRuntime`).
//!
//! Tahap 1: percakapan teks multi-turn dengan streaming event. Eksekusi tool,
//! hooks, plugin, dan retry menyusul di tahap berikutnya (lihat `PLAN.md`).

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use futures::StreamExt;
use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;

use crate::error::AgentError;
use crate::llms::{self, ProviderConfig};
use crate::types::{
    AgentEvent, AgentMessage, AgentMessagePart, AgentMessageRole, AgentModel, AgentModelEvent,
    AgentModelFinishReason, AgentModelRequest, AgentRunInput, AgentRunResult, AgentRunStatus,
    AgentRuntimeStateSnapshot, AgentUsage, ModelInfoRef, ProviderErrorClass, create_uid,
};

const CONTENT_FILTER_EMPTY_TURN_MESSAGE: &str =
    "Model response was blocked by the provider's content filter";
const MAX_TOKENS_INCOMPLETE_TURN_MESSAGE: &str =
    "Model response was cut off because it reached the output token limit";

pub type AgentEventListener = Arc<dyn Fn(&AgentEvent) + Send + Sync>;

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

    pub agent_id: Option<String>,
    pub system_prompt: Option<String>,
    /// Opsi tambahan untuk body request model (mis. `temperature`, `max_tokens`).
    pub model_options: Map<String, Value>,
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

struct State {
    agent_id: String,
    run_id: Option<String>,
    status: AgentRunStatus,
    iteration: u32,
    messages: Vec<AgentMessage>,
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

pub struct Agent {
    model: Arc<dyn AgentModel>,
    message_model_info: Option<ModelInfoRef>,
    system_prompt: Option<String>,
    model_options: Map<String, Value>,
    max_iterations: Option<u32>,
    listeners: Vec<(SubscriptionId, AgentEventListener)>,
    next_subscription: u64,
    abort: AbortHandle,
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

        Ok(Self {
            model,
            message_model_info,
            system_prompt: config.system_prompt,
            model_options: config.model_options,
            max_iterations: config.max_iterations,
            listeners: Vec::new(),
            next_subscription: 0,
            abort: AbortHandle::default(),
            state: State {
                agent_id: config.agent_id.unwrap_or_else(|| create_uid("agent")),
                run_id: None,
                status: AgentRunStatus::Idle,
                iteration: 0,
                messages: config.initial_messages,
                usage: AgentUsage::default(),
                last_error: None,
                last_error_class: None,
            },
        })
    }

    pub fn agent_id(&self) -> &str {
        &self.state.agent_id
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
        self.listeners.push((id, Arc::new(listener)));
        id
    }

    pub fn unsubscribe(&mut self, id: SubscriptionId) {
        self.listeners.retain(|(lid, _)| *lid != id);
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
            run_id: self.state.run_id.clone(),
            status: self.state.status,
            iteration: self.state.iteration,
            messages: self.state.messages.clone(),
            usage: self.state.usage.clone(),
            last_error: self.state.last_error.clone(),
        }
    }

    pub fn messages(&self) -> &[AgentMessage] {
        &self.state.messages
    }

    /// Ganti percakapan dengan pesan tersimpan; listener & model dipertahankan.
    pub fn restore(&mut self, messages: Vec<AgentMessage>) {
        self.state.run_id = None;
        self.state.status = AgentRunStatus::Idle;
        self.state.iteration = 0;
        self.state.usage = AgentUsage::default();
        self.state.last_error = None;
        self.state.last_error_class = None;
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
        self.state.usage = AgentUsage::default();
        self.state.last_error = None;
        self.state.last_error_class = None;

        self.emit(AgentEvent::RunStarted { run_id });

        let outcome = self.run_loop(input, &token).await;
        self.abort.clear();

        let result = match outcome {
            Ok(()) => self.finish_run(AgentRunStatus::Completed, None),
            Err(Stop::Aborted) => {
                self.state.last_error = Some("Agent run aborted".into());
                self.finish_run(AgentRunStatus::Aborted, None)
            }
            Err(Stop::Failed(error)) => {
                self.state.last_error = Some(error.clone());
                self.finish_run(AgentRunStatus::Failed, Some(error))
            }
        };

        if result.status == AgentRunStatus::Failed {
            self.emit(AgentEvent::RunFailed {
                error: result.error.clone().unwrap_or_default(),
                error_class: self.state.last_error_class,
            });
        } else {
            self.emit(AgentEvent::RunFinished {
                result: result.clone(),
            });
        }
        result
    }

    // Di Tahap 1 setiap iterasi berakhir dengan return; Tahap 2 (tool calls)
    // akan melanjutkan loop setelah hasil tool ditambahkan ke transcript.
    #[allow(clippy::never_loop)]
    async fn run_loop(
        &mut self,
        input: Option<AgentRunInput>,
        token: &CancellationToken,
    ) -> Result<(), Stop> {
        for message in input.map(AgentRunInput::into_messages).unwrap_or_default() {
            self.push_message(message);
        }

        while self
            .max_iterations
            .is_none_or(|max| self.state.iteration < max)
        {
            if token.is_cancelled() {
                return Err(Stop::Aborted);
            }
            self.state.iteration += 1;
            let iteration = self.state.iteration;
            self.emit(AgentEvent::TurnStarted { iteration });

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

            let tool_call_count = message.tool_calls().count();
            self.record_assistant_message(message, finish_reason);

            match finish_reason {
                AgentModelFinishReason::Unknown if tool_call_count == 0 => {
                    return Err(Stop::Failed(
                        "Model ended without a recognized finish reason".into(),
                    ));
                }
                AgentModelFinishReason::MaxTokens if tool_call_count == 0 => {
                    return Err(Stop::Failed(MAX_TOKENS_INCOMPLETE_TURN_MESSAGE.into()));
                }
                AgentModelFinishReason::Error if tool_call_count == 0 => {
                    return Err(Stop::Failed(self.last_error_or("Model stream failed")));
                }
                _ => {}
            }

            if tool_call_count > 0 {
                // Tahap 2 akan mengeksekusi tool di sini lalu melanjutkan loop.
                return Err(Stop::Failed(
                    "Model meminta tool call, tetapi eksekusi tool belum didukung".into(),
                ));
            }

            self.emit(AgentEvent::TurnFinished {
                iteration,
                tool_call_count: 0,
            });
            return Ok(());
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
        let request = AgentModelRequest {
            system_prompt: self.system_prompt.clone(),
            messages: self.state.messages.clone(),
            tools: Vec::new(),
            options: self.model_options.clone(),
        };
        let mut stream = self.model.stream(request);
        let iteration = self.state.iteration;

        let mut assembler = MessageAssembler::default();
        let mut finish_reason = AgentModelFinishReason::Unknown;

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
                    self.emit(AgentEvent::AssistantTextDelta {
                        iteration,
                        text,
                        accumulated_text,
                    });
                }
                AgentModelEvent::ReasoningDelta { text, redacted } => {
                    let accumulated_text = assembler.push_reasoning(&text, redacted);
                    self.emit(AgentEvent::AssistantReasoningDelta {
                        iteration,
                        text,
                        accumulated_text,
                    });
                }
                AgentModelEvent::ToolCallDelta {
                    index,
                    tool_call_id,
                    tool_name,
                    input_text,
                } => assembler.push_tool_delta(index, tool_call_id, tool_name, input_text),
                AgentModelEvent::Usage { usage } => {
                    self.state.usage.add(&usage);
                    self.emit(AgentEvent::UsageUpdated {
                        usage: self.state.usage.clone(),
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

        let mut message = AgentMessage::new(AgentMessageRole::Assistant, assembler.finish());
        message.model_info = self.message_model_info.clone();
        Ok(GeneratedTurn {
            message,
            finish_reason,
        })
    }

    fn record_assistant_message(
        &mut self,
        message: AgentMessage,
        finish_reason: AgentModelFinishReason,
    ) {
        self.emit(AgentEvent::AssistantMessage {
            iteration: self.state.iteration,
            message: message.clone(),
            finish_reason,
        });
        self.push_message(message);
    }

    fn push_message(&mut self, message: AgentMessage) {
        self.state.messages.push(message.clone());
        self.emit(AgentEvent::MessageAdded { message });
    }

    fn finish_run(&mut self, status: AgentRunStatus, error: Option<String>) -> AgentRunResult {
        self.state.status = status;
        let output_text = self
            .state
            .messages
            .iter()
            .rev()
            .find(|m| m.role == AgentMessageRole::Assistant)
            .map(AgentMessage::text)
            .unwrap_or_default();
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

    fn emit(&self, event: AgentEvent) {
        for (_, listener) in &self.listeners {
            listener(&event);
        }
    }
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
    tool_call_id: Option<String>,
    tool_name: Option<String>,
    input_text: String,
}

/// Menyusun part pesan sesuai urutan kemunculannya di stream.
#[derive(Default)]
struct MessageAssembler {
    slots: Vec<Slot>,
    tools: HashMap<String, ToolAssembly>,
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
            })) => {
                t.push_str(text);
                if redacted.is_some() {
                    *r = redacted;
                }
            }
            _ => self.slots.push(Slot::Part(AgentMessagePart::Reasoning {
                text: text.to_string(),
                redacted,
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
    ) {
        // Chunk lanjutan OpenAI hanya membawa `index`, jadi index diutamakan.
        let key = match (index, &tool_call_id) {
            (Some(i), _) => format!("idx_{i}"),
            (None, Some(id)) => format!("id_{id}"),
            (None, None) => {
                self.next_tool_index += 1;
                format!("seq_{}", self.next_tool_index)
            }
        };
        let assembly = self.tools.entry(key.clone()).or_insert_with(|| {
            self.slots.push(Slot::Tool(key.clone()));
            ToolAssembly::default()
        });
        if tool_call_id.is_some() {
            assembly.tool_call_id = tool_call_id;
        }
        if tool_name.is_some() {
            assembly.tool_name = tool_name;
        }
        if let Some(text) = input_text {
            assembly.input_text.push_str(&text);
        }
    }

    fn finish(mut self) -> Vec<AgentMessagePart> {
        let mut parts = Vec::with_capacity(self.slots.len());
        for slot in self.slots {
            match slot {
                Slot::Part(part) => parts.push(part),
                Slot::Tool(key) => {
                    let Some(tool) = self.tools.remove(&key) else {
                        continue;
                    };
                    let raw = tool.input_text.trim();
                    let input = if raw.is_empty() {
                        Value::Object(Map::new())
                    } else {
                        serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.into()))
                    };
                    parts.push(AgentMessagePart::ToolCall {
                        tool_call_id: tool.tool_call_id.unwrap_or_else(|| create_uid("tool")),
                        tool_name: tool.tool_name.unwrap_or_else(|| "unknown".into()),
                        input,
                    });
                }
            }
        }
        parts
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::stream::{self, BoxStream};
    use std::sync::Mutex as StdMutex;

    /// Model palsu: setiap panggilan `stream` mengambil skrip event berikutnya
    /// dan merekam request yang diterima.
    struct ScriptedModel {
        scripts: StdMutex<Vec<Vec<AgentModelEvent>>>,
        requests: StdMutex<Vec<AgentModelRequest>>,
    }

    impl ScriptedModel {
        fn new(scripts: Vec<Vec<AgentModelEvent>>) -> Arc<Self> {
            Arc::new(Self {
                scripts: StdMutex::new(scripts),
                requests: StdMutex::new(Vec::new()),
            })
        }
    }

    impl AgentModel for ScriptedModel {
        fn stream(&self, request: AgentModelRequest) -> BoxStream<'static, AgentModelEvent> {
            self.requests.lock().unwrap().push(request);
            let events = self.scripts.lock().unwrap().remove(0);
            stream::iter(events).boxed()
        }
    }

    fn text(t: &str) -> AgentModelEvent {
        AgentModelEvent::TextDelta { text: t.into() }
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
                AgentEvent::MessageAdded { message } => format!("message-added:{:?}", message.role),
                AgentEvent::TurnStarted { .. } => "turn-started".into(),
                AgentEvent::AssistantTextDelta {
                    accumulated_text, ..
                } => {
                    format!("delta:{accumulated_text}")
                }
                AgentEvent::AssistantReasoningDelta { .. } => "reasoning".into(),
                AgentEvent::AssistantMessage { .. } => "assistant-message".into(),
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
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            handle.abort();
        });
        let result = agent.run("x").await;
        assert_eq!(result.status, AgentRunStatus::Aborted);
        assert_eq!(agent.snapshot().status, AgentRunStatus::Aborted);
    }

    #[test]
    fn assembler_merges_tool_call_chunks_by_index() {
        let mut a = MessageAssembler::default();
        a.push_text("cek ");
        a.push_tool_delta(
            Some(0),
            Some("c1".into()),
            Some("f".into()),
            Some("{\"a\":".into()),
        );
        a.push_tool_delta(Some(0), None, None, Some("1}".into()));
        let parts = a.finish();
        assert_eq!(
            parts,
            vec![
                AgentMessagePart::text("cek "),
                AgentMessagePart::ToolCall {
                    tool_call_id: "c1".into(),
                    tool_name: "f".into(),
                    input: serde_json::json!({ "a": 1 }),
                },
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
}
