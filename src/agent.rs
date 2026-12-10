//! In-memory agent loop (equivalent to `@cline/agents` `AgentRuntime`).
//!
//! Stages 1–4: conversation loop, full tool calling, 7-stage lifecycle hooks, plugins,
//! `prepare_turn` request projection, tool policies & approval, transient provider error
//! retries with abortable exponential backoff, context-window overflow & two-tier
//! `max-tokens` recovery, single `unknown`-finish continuation, and live user steering.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use futures::StreamExt;
use futures::future::try_join_all;
use serde_json::{Map, Value, json};
use tokio_util::sync::CancellationToken;

use crate::error::AgentError;
use crate::hooks::{
    AfterModelHook, AfterRunHook, AfterToolHook, AgentAfterModelContext, AgentAfterRunContext,
    AgentAfterToolContext, AgentBeforeModelContext, AgentBeforeToolContext,
    AgentPrepareTurnContext, AgentRunLifecycleContext, AgentRuntimeHooks, AgentRuntimePlugin,
    AgentRuntimePluginContext, BeforeModelHook, BeforeRunHook, BeforeToolHook,
    ConsumePendingUserMessageHandler, OnEventHook, PrepareTurnHandler, StatusNoticeEmitter,
    TOOL_REJECTION_SUFFIX, ToolApprovalHandler, ToolApprovalRequest, ToolApprovalResult,
    ToolPolicy, resolve_tool_policy,
};
use crate::llms::{self, ProviderConfig, classify_provider_error, is_retryable_provider_error};
use crate::tool::{
    AgentTool, AgentToolContext, normalize_json_like_strings_for_schema,
    normalize_tool_input_schema,
};
use crate::types::{
    AgentEvent, AgentMessage, AgentMessagePart, AgentMessageRole, AgentModel, AgentModelEvent,
    AgentModelFinishReason, AgentModelRequest, AgentRunInput, AgentRunResult, AgentRunStatus,
    AgentRuntimeStateSnapshot, AgentToolCallPart, AgentToolDefinition, AgentToolResult,
    AgentToolResultPart, AgentUsage, CompletionPolicy, MODEL_TOOL_ACTIVITIES, ModelInfoRef,
    ModelTool, ProviderErrorClass, ToolExecutionMode, create_uid, now_millis,
};

// =============================================================================
// Recovery & retry constants (matching `@cline/agents/src/agent-runtime.ts`)
// =============================================================================

pub const CONTENT_FILTER_EMPTY_TURN_MESSAGE: &str = "Model returned no content because the response was blocked by a content filter. Retrying is unlikely to help — try rephrasing the request.";

pub const MAX_TOKENS_INCOMPLETE_TURN_MESSAGE: &str =
    "Model reached the maximum output token limit before completing the turn";

pub const MAX_TOKENS_RECOVERY_LIMIT: u32 = 3;

pub const MAX_TOKENS_RECOVERY_NUDGE: &str = "Your previous response was cut off because it reached the model's output-token limit before finishing. Keep responses concise: take one small step at a time, avoid long explanations, and write large files or command output in smaller chunks across multiple tool calls.";

pub const PROVIDER_ERROR_MAX_RETRIES: u32 = 3;
pub const PROVIDER_ERROR_RETRY_BASE_DELAY_MS: u64 = 1_000;
pub const PROVIDER_ERROR_RETRY_MAX_DELAY_MS: u64 = 15_000;

pub const CONTEXT_WINDOW_OVERFLOW_NOTHING_TO_COMPACT_MESSAGE: &str = "The request exceeds the model's context window and there is no conversation history to compact — the system prompt, tools, and current input alone are too large. Reduce attached content or switch to a model with a larger context window.";

pub const CONTEXT_WINDOW_OVERFLOW_RECOVERY_FAILED_MESSAGE: &str = "The conversation still exceeds the model's context window after compacting it. Start a new session or switch to a model with a larger context window.";

pub const CONTEXT_WINDOW_OVERFLOW_NO_RECOVERY_MESSAGE: &str = "The conversation exceeds the model's context window. Compact the conversation, start a new session, or switch to a model with a larger context window.";

const UNKNOWN_FINISH_CONTINUATION_REMINDER: &str =
    "Previous turn ended unexpectedly. Continue from where you left off.";

const TOOL_CALL_DELTA_INTERVAL: Duration = Duration::from_secs(1);

pub type AgentEventListener = Arc<dyn Fn(&AgentEvent) + Send + Sync>;

/// `AgentRuntime` alias matching `@cline/agents` (`Agent` === `AgentRuntime`).
pub type AgentRuntime = Agent;

/// Factory function equivalent to `createAgent` / `createAgentRuntime` in Cline.
pub fn create_agent(config: AgentConfig) -> Result<Agent, AgentError> {
    Agent::new(config)
}

/// Configuration for `Agent`.
///
/// Two forms, matching Cline:
/// - **Provider form**: supply `provider_id`, `model_id`, `api_key`, `base_url`.
/// - **Model form** (advanced): supply a pre-built `Arc<dyn AgentModel>` via `model`;
///   provider fields are ignored (except for tagging assistant `model_info`).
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
    pub parent_agent_id: Option<String>,
    pub agent_role: Option<String>,
    pub system_prompt: Option<String>,
    /// Extra options merged into the model request body (e.g. `temperature`, `max_tokens`).
    pub model_options: Map<String, Value>,
    /// Opt-in provider tools. These run at the provider without local approval.
    pub model_tools: Vec<ModelTool>,
    /// Tools available for the model to call.
    pub tools: Vec<Arc<dyn AgentTool>>,
    /// Lifecycle hooks observing or controlling the runtime loop.
    pub hooks: Option<AgentRuntimeHooks>,
    /// Runtime plugins contributing tools and/or hooks during initialization.
    pub plugins: Vec<Arc<dyn AgentRuntimePlugin>>,
    /// Default execution mode for tools that do not specify their own `execution_mode`.
    pub tool_execution: ToolExecutionMode,
    /// Per-tool (and `"*"` wildcard) enablement and auto-approval policies.
    pub tool_policies: HashMap<String, ToolPolicy>,
    /// Callback invoked when a tool policy requires explicit approval (`auto_approve == Some(false)`).
    pub request_tool_approval: Option<ToolApprovalHandler>,
    /// Host-owned request projection callback invoked before each model call.
    pub prepare_turn: Option<PrepareTurnHandler>,
    /// Host callback invoked before each model call to dequeue a live user steering message.
    pub consume_pending_user_message: Option<ConsumePendingUserMessageHandler>,
    /// Optional base delay for transient provider-error retry backoff (defaults to 1,000ms).
    pub retry_base_delay: Option<Duration>,
    /// Run completion policy (`require_completion_tool`, `completion_guard`).
    pub completion_policy: Option<CompletionPolicy>,
    /// Extra metadata forwarded to `AgentToolContext::metadata`.
    pub tool_context_metadata: Option<Map<String, Value>>,
    /// Optional working directory forwarded to `AgentToolContext::cwd`.
    pub cwd: Option<PathBuf>,
    pub initial_messages: Vec<AgentMessage>,
    /// Maximum iterations per run. `None` means unlimited.
    pub max_iterations: Option<u32>,
}

/// Handle for cancelling an in-flight run from another task.
#[derive(Clone, Default)]
pub struct AbortHandle {
    current: Arc<Mutex<Option<CancellationToken>>>,
}

impl AbortHandle {
    /// Cancel the active run. No-op if no run is in progress.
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

/// Handle for interrupting only the current model stream so a queued user steering
/// message can be consumed immediately (running tools finish normally).
#[derive(Clone, Default)]
pub struct SteerHandle {
    current: Arc<Mutex<Option<CancellationToken>>>,
}

impl SteerHandle {
    /// Interrupt the in-flight model generation stream, if any.
    pub fn notify_pending_user_message(&self) {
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

/// Tool registry that preserves insertion order (matching JS `Map` in Cline)
/// while providing O(1) lookup by name.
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

    fn definitions(&self, cwd: Option<&std::path::Path>) -> Vec<AgentToolDefinition> {
        self.order
            .iter()
            .filter_map(|name| {
                self.entries.get(name).map(|(tool, cached_def)| {
                    let mut def = cached_def.clone();
                    def.description = tool.description_for_cwd(cwd);
                    def
                })
            })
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

#[derive(Default)]
struct HookBag {
    before_run: Vec<BeforeRunHook>,
    after_run: Vec<AfterRunHook>,
    before_model: Vec<BeforeModelHook>,
    after_model: Vec<AfterModelHook>,
    before_tool: Vec<BeforeToolHook>,
    after_tool: Vec<AfterToolHook>,
    on_event: Arc<Mutex<Vec<OnEventHook>>>,
}

impl HookBag {
    fn register(&mut self, hooks: AgentRuntimeHooks) {
        if let Some(h) = hooks.before_run {
            self.before_run.push(h);
        }
        if let Some(h) = hooks.after_run {
            self.after_run.push(h);
        }
        if let Some(h) = hooks.before_model {
            self.before_model.push(h);
        }
        if let Some(h) = hooks.after_model {
            self.after_model.push(h);
        }
        if let Some(h) = hooks.before_tool {
            self.before_tool.push(h);
        }
        if let Some(h) = hooks.after_tool {
            self.after_tool.push(h);
        }
        if let Some(h) = hooks.on_event {
            self.on_event.lock().unwrap().push(h);
        }
    }
}

struct State {
    agent_id: String,
    agent_role: Option<String>,
    parent_agent_id: Option<String>,
    run_id: Option<String>,
    status: AgentRunStatus,
    iteration: u32,
    messages: Vec<AgentMessage>,
    pending_tool_calls: Vec<String>,
    usage: AgentUsage,
    last_request_input_tokens: u64,
    last_error: Option<String>,
    last_error_class: Option<ProviderErrorClass>,
    last_error_retryable: Option<bool>,
}

/// Reason a run stopped before normal completion.
enum Stop {
    Aborted,
    Controlled(Option<String>),
    /// Terminal context-window overflow failure carrying an actionable error message.
    Overflow(String),
    Failed(String),
}

struct GeneratedTurn {
    message: AgentMessage,
    finish_reason: AgentModelFinishReason,
    interrupted: bool,
}

struct PreparedToolExecution {
    tool_call: AgentToolCallPart,
    tool: Option<Arc<dyn AgentTool>>,
    input: Value,
    skip_reason: Option<String>,
}

struct ExecutedToolOutcome {
    message: AgentMessage,
    hook_contexts: Vec<String>,
}

type ListenerEntry = (SubscriptionId, AgentEventListener);

/// Runs an agent conversation without persisting it. The instance retains
/// messages across runs; the host owns everything outside that instance.
pub struct Agent {
    model: Arc<dyn AgentModel>,
    message_model_info: Option<ModelInfoRef>,
    session_id: Option<String>,
    conversation_id: Option<String>,
    system_prompt: Option<String>,
    model_options: Map<String, Value>,
    model_tools: Vec<ModelTool>,
    tools: ToolRegistry,
    hooks: HookBag,
    pending_plugins: Vec<Arc<dyn AgentRuntimePlugin>>,
    initialized: bool,
    tool_execution: ToolExecutionMode,
    tool_policies: HashMap<String, ToolPolicy>,
    request_tool_approval_fn: Option<ToolApprovalHandler>,
    prepare_turn_fn: Option<PrepareTurnHandler>,
    consume_pending_user_message_fn: Option<ConsumePendingUserMessageHandler>,
    retry_base_delay: Duration,
    completion_policy: Option<CompletionPolicy>,
    tool_context_metadata: Option<Map<String, Value>>,
    cwd: Option<PathBuf>,
    max_iterations: Option<u32>,
    listeners: Arc<Mutex<Vec<ListenerEntry>>>,
    next_subscription: u64,
    abort: AbortHandle,
    steer: SteerHandle,
    pending_hook_contexts: Vec<String>,
    overflow_recovery_attempted: bool,
    max_tokens_recovery_attempted: bool,
    max_tokens_recovery_count: u32,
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

        let mut hooks = HookBag::default();
        if let Some(initial_hooks) = config.hooks {
            hooks.register(initial_hooks);
        }

        let conversation_id = config
            .conversation_id
            .map(|c| c.trim().to_string())
            .filter(|c| !c.is_empty());

        let session_id = config
            .session_id
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

        let initialized = config.plugins.is_empty();
        let retry_base_delay = config
            .retry_base_delay
            .unwrap_or_else(|| Duration::from_millis(PROVIDER_ERROR_RETRY_BASE_DELAY_MS));

        Ok(Self {
            model,
            message_model_info,
            session_id,
            conversation_id,
            system_prompt: config.system_prompt,
            model_options: config.model_options,
            model_tools: config.model_tools,
            tools,
            hooks,
            pending_plugins: config.plugins,
            initialized,
            tool_execution: config.tool_execution,
            tool_policies: config.tool_policies,
            request_tool_approval_fn: config.request_tool_approval,
            prepare_turn_fn: config.prepare_turn,
            consume_pending_user_message_fn: config.consume_pending_user_message,
            retry_base_delay,
            completion_policy: config.completion_policy,
            tool_context_metadata: config.tool_context_metadata,
            cwd: config.cwd,
            max_iterations: config.max_iterations,
            listeners: Arc::new(Mutex::new(Vec::new())),
            next_subscription: 0,
            abort: AbortHandle::default(),
            steer: SteerHandle::default(),
            pending_hook_contexts: Vec::new(),
            overflow_recovery_attempted: false,
            max_tokens_recovery_attempted: false,
            max_tokens_recovery_count: 0,
            state: State {
                agent_id: config.agent_id.unwrap_or_else(|| create_uid("agent")),
                agent_role: config.agent_role,
                parent_agent_id: config.parent_agent_id,
                run_id: None,
                status: AgentRunStatus::Idle,
                iteration: 0,
                messages: config.initial_messages,
                pending_tool_calls: Vec::new(),
                usage: AgentUsage::default(),
                last_request_input_tokens: 0,
                last_error: None,
                last_error_class: None,
                last_error_retryable: None,
            },
        })
    }

    pub fn agent_id(&self) -> &str {
        &self.state.agent_id
    }

    /// Register or replace a tool after `Agent` construction.
    pub fn register_tool(&mut self, tool: impl Into<Arc<dyn AgentTool>>) -> Result<(), AgentError> {
        self.tools.register(tool.into())
    }

    /// Register additional lifecycle hooks after `Agent` construction.
    pub fn register_hooks(&mut self, hooks: AgentRuntimeHooks) {
        self.hooks.register(hooks);
    }

    /// Append new user input to the current conversation and run the agent.
    /// Inspect [`AgentRunResult::status`] to distinguish completion, abort,
    /// and failure. Call `run` again on the same agent for a follow-up message.
    pub async fn run(&mut self, input: impl Into<AgentRunInput>) -> AgentRunResult {
        self.execute(Some(input.into())).await
    }

    /// Continue the conversation without adding a new user message.
    pub async fn continue_run(&mut self) -> AgentRunResult {
        self.execute(None).await
    }

    /// Subscribe to runtime events. Returns an ID for `unsubscribe`.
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

    /// Cloneable handle that can be used from another task to call `abort()`.
    pub fn abort_handle(&self) -> AbortHandle {
        self.abort.clone()
    }

    pub fn abort(&self) {
        self.abort.abort();
    }

    /// Cloneable handle that can be used from another task to interrupt only the
    /// active model stream when a steering user message is queued.
    pub fn steer_handle(&self) -> SteerHandle {
        self.steer.clone()
    }

    /// Interrupt only the current model request; running tools finish normally.
    pub fn notify_pending_user_message(&self) {
        self.steer.notify_pending_user_message();
    }

    pub fn snapshot(&self) -> AgentRuntimeStateSnapshot {
        AgentRuntimeStateSnapshot {
            agent_id: self.state.agent_id.clone(),
            agent_role: self.state.agent_role.clone(),
            parent_agent_id: self.state.parent_agent_id.clone(),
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

    /// Canonical conversation history, not the projection sent to the model.
    pub fn messages(&self) -> &[AgentMessage] {
        &self.state.messages
    }

    /// Replace the conversation with persisted messages; listeners, tools, hooks, plugins, and model are preserved.
    pub fn restore(&mut self, messages: Vec<AgentMessage>) {
        self.abort();
        self.state.run_id = None;
        self.state.status = AgentRunStatus::Idle;
        self.state.iteration = 0;
        self.state.pending_tool_calls.clear();
        self.state.usage = AgentUsage::default();
        self.state.last_request_input_tokens = 0;
        self.reset_last_error();
        self.pending_hook_contexts.clear();
        self.overflow_recovery_attempted = false;
        self.max_tokens_recovery_attempted = false;
        self.max_tokens_recovery_count = 0;
        self.state.messages = messages;
    }

    fn reset_last_error(&mut self) {
        self.state.last_error = None;
        self.state.last_error_class = None;
        self.state.last_error_retryable = None;
    }

    async fn ensure_initialized(&mut self) -> Result<(), AgentError> {
        if self.initialized {
            return Ok(());
        }
        let plugins = std::mem::take(&mut self.pending_plugins);
        for plugin in plugins {
            let ctx = AgentRuntimePluginContext {
                agent_id: self.state.agent_id.clone(),
                agent_role: self.state.agent_role.clone(),
                system_prompt: self.system_prompt.clone(),
            };
            if let Some(setup) = plugin.setup(ctx).await? {
                for tool in setup.tools {
                    self.tools.register(tool)?;
                }
                if let Some(hooks) = setup.hooks {
                    self.hooks.register(hooks);
                }
            }
        }
        self.initialized = true;
        Ok(())
    }

    // -------------------------------------------------------------------------
    // Run loop
    // -------------------------------------------------------------------------

    async fn execute(&mut self, input: Option<AgentRunInput>) -> AgentRunResult {
        let init_err = self.ensure_initialized().await.err();

        let token = self.abort.start();
        let run_id = create_uid("run");
        self.state.run_id = Some(run_id.clone());
        self.state.status = AgentRunStatus::Running;
        self.state.iteration = 0;
        self.state.pending_tool_calls.clear();
        self.state.usage = AgentUsage::default();
        self.state.last_request_input_tokens = 0;
        self.reset_last_error();
        self.pending_hook_contexts.clear();
        self.overflow_recovery_attempted = false;
        self.max_tokens_recovery_attempted = false;
        self.max_tokens_recovery_count = 0;

        let outcome = match init_err {
            Some(err) => Err(Stop::Failed(err.to_string())),
            None => self.run_entry(run_id, input, &token).await,
        };

        self.abort.clear();
        self.steer.clear();
        self.state.pending_tool_calls.clear();

        let result = match outcome {
            Ok(output_override) => {
                self.finish_run(AgentRunStatus::Completed, output_override, None)
            }
            Err(Stop::Aborted) => {
                self.state.last_error = Some("Agent run aborted".into());
                self.state.last_error_class = None;
                self.finish_run(AgentRunStatus::Aborted, None, None)
            }
            Err(Stop::Controlled(reason)) => {
                self.state.last_error =
                    Some(reason.unwrap_or_else(|| "Run stopped by runtime control".into()));
                self.state.last_error_class = None;
                self.finish_run(AgentRunStatus::Aborted, None, None)
            }
            Err(Stop::Overflow(error)) => {
                self.state.last_error = Some(error.clone());
                self.state.last_error_class = Some(ProviderErrorClass::ContextWindowExceeded);
                self.finish_run(AgentRunStatus::Failed, None, Some(error))
            }
            Err(Stop::Failed(error)) => {
                // Keep `last_error_class` only when the run failed on the exact recorded provider error.
                if self.state.last_error.as_deref() != Some(error.as_str()) {
                    self.state.last_error_class = None;
                }
                self.state.last_error = Some(error.clone());
                self.finish_run(AgentRunStatus::Failed, None, Some(error))
            }
        };

        self.call_after_run_hooks(&result).await;

        if result.status == AgentRunStatus::Failed {
            let err = result.error.clone().unwrap_or_default();
            let err_class = self.state.last_error_class;
            self.emit_with(|snapshot| AgentEvent::RunFailed {
                error: err,
                error_class: err_class,
                snapshot,
            })
            .await;
        } else {
            let res = result.clone();
            self.emit_with(|snapshot| AgentEvent::RunFinished {
                result: res,
                snapshot,
            })
            .await;
        }
        result
    }

    /// Executes `before_run` hooks, emits `RunStarted`, and enters the main iteration loop.
    async fn run_entry(
        &mut self,
        run_id: String,
        input: Option<AgentRunInput>,
        token: &CancellationToken,
    ) -> Result<Option<String>, Stop> {
        self.call_before_run_hooks().await?;
        self.emit_with(|snapshot| AgentEvent::RunStarted { run_id, snapshot })
            .await;
        self.run_loop(input, token).await
    }

    /// Returns `Ok(Some(output_text))` if the run ended via a terminal completion tool,
    /// or `Ok(None)` if it ended with a normal assistant text response.
    async fn run_loop(
        &mut self,
        input: Option<AgentRunInput>,
        token: &CancellationToken,
    ) -> Result<Option<String>, Stop> {
        for message in input.map(AgentRunInput::into_messages).unwrap_or_default() {
            self.push_message(message).await;
        }

        if let Some(reminder) = self.completion_tool_reminder_message() {
            self.add_user_reminder_message(reminder).await;
        }

        self.flush_pending_hook_contexts().await;

        let mut consecutive_pauses = 0;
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
            })
            .await;

            // Fresh error slate per turn: nothing from a previous turn may leak into
            // this turn's error classification or retry decision.
            self.reset_last_error();

            let GeneratedTurn {
                message,
                finish_reason,
                interrupted,
            } = self
                .generate_assistant_message_with_provider_retry(token)
                .await?;

            if finish_reason == AgentModelFinishReason::PauseTurn {
                consecutive_pauses += 1;
                if consecutive_pauses > 5 {
                    return Err(Stop::Failed(
                        "Provider exceeded the pause_turn continuation limit".into(),
                    ));
                }
            } else {
                consecutive_pauses = 0;
            }

            let has_model_tool_activity = message
                .metadata
                .as_ref()
                .is_some_and(|meta| meta.contains_key(MODEL_TOOL_ACTIVITIES));
            if interrupted && message.content.is_empty() && !has_model_tool_activity {
                self.emit_with(|snapshot| AgentEvent::TurnFinished {
                    iteration,
                    tool_call_count: 0,
                    snapshot,
                })
                .await;
                continue;
            }

            if finish_reason == AgentModelFinishReason::Aborted {
                return Err(Stop::Aborted);
            }
            if message.content.is_empty()
                && finish_reason != AgentModelFinishReason::PauseTurn
                && !(finish_reason == AgentModelFinishReason::Stop && has_model_tool_activity)
            {
                match finish_reason {
                    AgentModelFinishReason::Error => {
                        return Err(Stop::Failed(self.last_error_or("Model stream failed")));
                    }
                    AgentModelFinishReason::ContentFilter => {
                        return Err(Stop::Failed(CONTENT_FILTER_EMPTY_TURN_MESSAGE.into()));
                    }
                    // Preserve empty messages caused by `MaxTokens` or `Unknown` so
                    // finish-reason recovery/failure handling below runs cleanly.
                    AgentModelFinishReason::MaxTokens | AgentModelFinishReason::Unknown => {}
                    _ => return Err(Stop::Failed("Model returned empty response".into())),
                }
            }

            let tool_calls: Vec<AgentToolCallPart> = message.tool_calls().cloned().collect();
            self.record_assistant_message(message, finish_reason).await;

            if interrupted {
                self.emit_with(|snapshot| AgentEvent::TurnFinished {
                    iteration,
                    tool_call_count: 0,
                    snapshot,
                })
                .await;
                continue;
            }

            if tool_calls.is_empty() {
                match finish_reason {
                    AgentModelFinishReason::Unknown => {
                        return Err(Stop::Failed(
                            "Model ended without a recognized finish reason".into(),
                        ));
                    }
                    AgentModelFinishReason::MaxTokens => {
                        if self.recover_from_incomplete_max_tokens_turn().await {
                            self.emit_with(|snapshot| AgentEvent::TurnFinished {
                                iteration,
                                tool_call_count: 0,
                                snapshot,
                            })
                            .await;
                            continue;
                        }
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
                })
                .await;
                if finish_reason == AgentModelFinishReason::PauseTurn {
                    continue;
                }

                let reminders = self.completion_reminder_messages();
                if !reminders.is_empty() {
                    for reminder in reminders {
                        self.add_user_reminder_message(reminder).await;
                    }
                    continue;
                }

                return Ok(None);
            }

            // A turn yielding tool calls is forward progress: reset the consecutive cut-off streak.
            self.max_tokens_recovery_count = 0;

            self.state.pending_tool_calls =
                tool_calls.iter().map(|c| c.tool_call_id.clone()).collect();

            let tool_messages = self.execute_tool_calls(&tool_calls, token).await?;
            self.state.pending_tool_calls.clear();

            for tool_message in &tool_messages {
                self.push_message(tool_message.clone()).await;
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

            self.flush_pending_hook_contexts().await;
            let tool_call_count = tool_calls.len();
            self.emit_with(|snapshot| AgentEvent::TurnFinished {
                iteration,
                tool_call_count,
                snapshot,
            })
            .await;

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

    // -------------------------------------------------------------------------
    // Stage 4: Retry, Overflow/MaxTokens Recovery, & Unknown Continuation
    // -------------------------------------------------------------------------

    async fn generate_assistant_message_with_provider_retry(
        &mut self,
        token: &CancellationToken,
    ) -> Result<GeneratedTurn, Stop> {
        let first = self.issue_turn_with_provider_retry(token).await?;
        if first.finish_reason != AgentModelFinishReason::Unknown || first.interrupted {
            return Ok(first);
        }

        // Local tool calls must receive their results before another request.
        if first.message.tool_calls().next().is_some() {
            return Ok(first);
        }

        // An unknown finish reason without tool calls permits one continuation from partial history.
        self.record_assistant_message(first.message, first.finish_reason)
            .await;
        let mut meta = Map::new();
        meta.insert("displayRole".into(), json!("system"));
        self.add_user_reminder_message_with_metadata(
            UNKNOWN_FINISH_CONTINUATION_REMINDER.into(),
            meta,
        )
        .await;
        self.reset_last_error();
        self.issue_turn_with_provider_retry(token).await
    }

    async fn issue_turn_with_provider_retry(
        &mut self,
        token: &CancellationToken,
    ) -> Result<GeneratedTurn, Stop> {
        let mut attempt: u32 = 0;
        loop {
            let turn = self
                .generate_assistant_message_with_overflow_recovery(token)
                .await?;
            if attempt >= PROVIDER_ERROR_MAX_RETRIES
                || !self.is_retryable_provider_error_turn(&turn)
            {
                return Ok(turn);
            }
            attempt += 1;
            self.emit_retry_notice_and_backoff(attempt, token).await?;
        }
    }

    async fn issue_prepared_with_provider_retry(
        &mut self,
        request: AgentModelRequest,
        token: &CancellationToken,
    ) -> Result<GeneratedTurn, Stop> {
        let mut attempt: u32 = 0;
        loop {
            let turn = self.issue_prepared_request(request.clone(), token).await?;
            if attempt >= PROVIDER_ERROR_MAX_RETRIES
                || !self.is_retryable_provider_error_turn(&turn)
            {
                return Ok(turn);
            }
            attempt += 1;
            self.emit_retry_notice_and_backoff(attempt, token).await?;
        }
    }

    async fn emit_retry_notice_and_backoff(
        &mut self,
        attempt: u32,
        token: &CancellationToken,
    ) -> Result<(), Stop> {
        let provider_error = self.state.last_error.clone();
        self.reset_last_error();

        let base_ms = self.retry_base_delay.as_millis() as u64;
        let multiplier = 1u64.checked_shl(attempt - 1).unwrap_or(u64::MAX);
        let delay_ms = base_ms
            .saturating_mul(multiplier)
            .min(PROVIDER_ERROR_RETRY_MAX_DELAY_MS);

        let mut meta = Map::new();
        meta.insert("kind".into(), json!("provider_error_retry"));
        meta.insert("reason".into(), json!("provider_error_retry"));
        meta.insert("phase".into(), json!("started"));
        meta.insert("iteration".into(), json!(self.state.iteration));
        meta.insert("attempt".into(), json!(attempt));
        meta.insert("maxRetries".into(), json!(PROVIDER_ERROR_MAX_RETRIES));
        meta.insert("delayMs".into(), json!(delay_ms));
        if let Some(err) = provider_error {
            meta.insert("providerError".into(), json!(err));
        }

        let msg =
            format!("provider error — retrying (attempt {attempt}/{PROVIDER_ERROR_MAX_RETRIES})");
        self.emit_with(|snapshot| AgentEvent::StatusNotice {
            message: msg,
            metadata: Some(meta),
            snapshot,
        })
        .await;

        self.abortable_delay(Duration::from_millis(delay_ms), token)
            .await
    }

    fn is_retryable_provider_error_turn(&self, turn: &GeneratedTurn) -> bool {
        if turn.finish_reason != AgentModelFinishReason::Error {
            return false;
        }
        // Do not retry if visible text or tool calls were already streamed; partial
        // reasoning alone is safe to discard on retry.
        if turn
            .message
            .content
            .iter()
            .any(|part| !matches!(part, AgentMessagePart::Reasoning { .. }))
            || turn
                .message
                .metadata
                .as_ref()
                .is_some_and(|meta| meta.contains_key(MODEL_TOOL_ACTIVITIES))
        {
            return false;
        }
        if matches!(
            self.state.last_error_class,
            Some(ProviderErrorClass::Auth | ProviderErrorClass::ContextWindowExceeded)
        ) {
            return false;
        }
        self.state.last_error_retryable == Some(true)
    }

    async fn abortable_delay(
        &self,
        duration: Duration,
        token: &CancellationToken,
    ) -> Result<(), Stop> {
        if token.is_cancelled() {
            return Err(Stop::Aborted);
        }
        tokio::select! {
            biased;
            _ = token.cancelled() => Err(Stop::Aborted),
            _ = tokio::time::sleep(duration) => Ok(()),
        }
    }

    async fn generate_assistant_message_with_overflow_recovery(
        &mut self,
        token: &CancellationToken,
    ) -> Result<GeneratedTurn, Stop> {
        let first = self.generate_single_attempt(false, token).await?;
        if self.is_recoverable_max_tokens_turn(&first) {
            return self
                .retry_truncated_turn_with_compaction(first, token)
                .await;
        }
        if !self.is_recoverable_overflow_turn(&first) {
            return Ok(first);
        }

        self.overflow_recovery_attempted = true;
        let provider_error = self.state.last_error.clone();
        if self.prepare_turn_fn.is_none() {
            return Err(Stop::Overflow(format_overflow_error(
                CONTEXT_WINDOW_OVERFLOW_NO_RECOVERY_MESSAGE,
                provider_error.as_deref(),
            )));
        }

        let mut meta = Map::new();
        meta.insert("kind".into(), json!("context_overflow_recovery"));
        meta.insert("reason".into(), json!("context_overflow_recovery"));
        meta.insert("phase".into(), json!("started"));
        meta.insert("iteration".into(), json!(self.state.iteration));
        if let Some(err) = &provider_error {
            meta.insert("providerError".into(), json!(err));
        }
        self.emit_with(|snapshot| AgentEvent::StatusNotice {
            message: "context window exceeded — compacting and retrying".into(),
            metadata: Some(meta),
            snapshot,
        })
        .await;

        let retry = self.generate_single_attempt(true, token).await?;
        if retry.finish_reason == AgentModelFinishReason::Error
            && self.state.last_error_class == Some(ProviderErrorClass::ContextWindowExceeded)
        {
            return Err(Stop::Overflow(format_overflow_error(
                CONTEXT_WINDOW_OVERFLOW_RECOVERY_FAILED_MESSAGE,
                self.state.last_error.as_deref(),
            )));
        }
        Ok(retry)
    }

    fn is_recoverable_overflow_turn(&self, turn: &GeneratedTurn) -> bool {
        if turn.finish_reason != AgentModelFinishReason::Error
            || self.state.last_error_class != Some(ProviderErrorClass::ContextWindowExceeded)
            || self.overflow_recovery_attempted
        {
            return false;
        }
        turn.message.tool_calls().next().is_none()
    }

    fn is_recoverable_max_tokens_turn(&self, turn: &GeneratedTurn) -> bool {
        if turn.finish_reason != AgentModelFinishReason::MaxTokens
            || self.max_tokens_recovery_attempted
            || self.prepare_turn_fn.is_none()
        {
            return false;
        }
        turn.message.tool_calls().next().is_none()
    }

    async fn retry_truncated_turn_with_compaction(
        &mut self,
        first: GeneratedTurn,
        token: &CancellationToken,
    ) -> Result<GeneratedTurn, Stop> {
        self.max_tokens_recovery_attempted = true;
        let iteration = self.state.iteration;

        let mut started_meta = Map::new();
        started_meta.insert("kind".into(), json!("max_tokens_compaction"));
        started_meta.insert("reason".into(), json!("max_tokens_compaction"));
        started_meta.insert("iteration".into(), json!(iteration));
        started_meta.insert("phase".into(), json!("started"));

        self.emit_with(|snapshot| AgentEvent::StatusNotice {
            message: "response hit the output token limit — compacting and retrying".into(),
            metadata: Some(started_meta),
            snapshot,
        })
        .await;

        let prepared = match self.prepare_model_request(token, true).await {
            Ok(req) => req,
            Err(Stop::Overflow(_)) => {
                // Nothing to compact — return `first` so the loop's nudge recovery or
                // max-tokens error handles the preserved truncated turn.
                let mut failed_meta = Map::new();
                failed_meta.insert("kind".into(), json!("max_tokens_compaction"));
                failed_meta.insert("reason".into(), json!("max_tokens_compaction"));
                failed_meta.insert("iteration".into(), json!(iteration));
                failed_meta.insert("phase".into(), json!("failed"));
                self.emit_with(|snapshot| AgentEvent::StatusNotice {
                    message: "output-token-limit recovery failed: nothing to compact".into(),
                    metadata: Some(failed_meta),
                    snapshot,
                })
                .await;
                return Ok(first);
            }
            Err(other) => {
                self.record_assistant_message(first.message, first.finish_reason)
                    .await;
                return Err(other);
            }
        };

        let retry = match self
            .issue_prepared_with_provider_retry(prepared, token)
            .await
        {
            Ok(turn) => turn,
            Err(stop) => {
                self.record_assistant_message(first.message, first.finish_reason)
                    .await;
                return Err(stop);
            }
        };

        if retry.finish_reason == AgentModelFinishReason::Aborted {
            self.record_assistant_message(first.message, first.finish_reason)
                .await;
            return Err(Stop::Aborted);
        }
        if retry.finish_reason == AgentModelFinishReason::Error
            && retry.message.tool_calls().next().is_none()
        {
            self.record_assistant_message(first.message, first.finish_reason)
                .await;
            if !retry.message.content.is_empty() {
                self.record_assistant_message(retry.message, retry.finish_reason)
                    .await;
            }
            return Err(Stop::Failed(self.last_error_or("Model stream failed")));
        }
        if retry.message.content.is_empty() {
            return Ok(first);
        }
        Ok(retry)
    }

    async fn recover_from_incomplete_max_tokens_turn(&mut self) -> bool {
        if self.max_tokens_recovery_count >= MAX_TOKENS_RECOVERY_LIMIT {
            return false;
        }
        self.max_tokens_recovery_count += 1;
        let attempt = self.max_tokens_recovery_count;

        let mut meta = Map::new();
        meta.insert("kind".into(), json!("max_tokens_recovery"));
        meta.insert("reason".into(), json!("max_tokens_recovery"));
        meta.insert("phase".into(), json!("started"));
        meta.insert("iteration".into(), json!(self.state.iteration));
        meta.insert("attempt".into(), json!(attempt));
        meta.insert("maxRetries".into(), json!(MAX_TOKENS_RECOVERY_LIMIT));

        let msg = format!(
            "output-token limit reached before a tool call — nudging for a more concise response (attempt {attempt}/{MAX_TOKENS_RECOVERY_LIMIT})"
        );
        self.emit_with(|snapshot| AgentEvent::StatusNotice {
            message: msg,
            metadata: Some(meta),
            snapshot,
        })
        .await;
        self.add_user_reminder_message(MAX_TOKENS_RECOVERY_NUDGE.into())
            .await;
        true
    }

    async fn generate_single_attempt(
        &mut self,
        overflow_recovery: bool,
        token: &CancellationToken,
    ) -> Result<GeneratedTurn, Stop> {
        let request = self.prepare_model_request(token, overflow_recovery).await?;
        self.issue_prepared_request(request, token).await
    }

    async fn issue_prepared_request(
        &mut self,
        request: AgentModelRequest,
        token: &CancellationToken,
    ) -> Result<GeneratedTurn, Stop> {
        let steer_token = self.steer.start();
        let outcome = self
            .stream_prepared_request(request, token, &steer_token)
            .await;
        self.steer.clear();
        outcome
    }

    // -------------------------------------------------------------------------
    // Model request preparation (`consumePendingUserMessage` + `prepareTurn` + `beforeModel`)
    // -------------------------------------------------------------------------

    async fn consume_pending_user_message(&mut self) -> Option<AgentMessage> {
        let handler = self.consume_pending_user_message_fn.clone()?;
        let pending = handler().await?;
        let trimmed = pending.trim();
        if trimmed.is_empty() {
            return None;
        }
        let mut metadata = Map::new();
        metadata.insert("userRunSpan".into(), json!(0));
        let message = AgentMessage::with_metadata(
            AgentMessageRole::User,
            vec![AgentMessagePart::text(trimmed)],
            metadata,
        );
        self.push_message(message.clone()).await;
        Some(message)
    }

    async fn prepare_model_request(
        &mut self,
        token: &CancellationToken,
        overflow_recovery: bool,
    ) -> Result<AgentModelRequest, Stop> {
        // Dequeue any pending steering input at every request boundary before
        // `prepare_turn` projects the transcript.
        let _ = self.consume_pending_user_message().await;

        let mut request = AgentModelRequest {
            system_prompt: self.system_prompt.clone(),
            messages: self.state.messages.clone(),
            tools: self.tools.definitions(self.cwd.as_deref()),
            model_tools: self.model_tools.clone(),
            options: self.model_options.clone(),
        };

        if let Some(prepare_turn) = self.prepare_turn_fn.clone() {
            let listeners = self.listeners.clone();
            let on_event_hooks = self.hooks.on_event.clone();
            let snapshot_for_notice = self.snapshot();
            let emit_notice: StatusNoticeEmitter = Arc::new(
                move |message: String, metadata: Option<Map<String, Value>>| {
                    let event = AgentEvent::StatusNotice {
                        message,
                        metadata,
                        snapshot: snapshot_for_notice.clone(),
                    };
                    dispatch_event_background(&listeners, &on_event_hooks, event);
                },
            );

            let ctx = AgentPrepareTurnContext::new(
                self.state.agent_id.clone(),
                self.conversation_id.clone(),
                self.state.parent_agent_id.clone(),
                self.state.iteration,
                request.messages.clone(),
                request.system_prompt.clone(),
                request.tools.clone(),
                self.message_model_info.clone(),
                token.clone(),
                overflow_recovery,
                (self.state.last_request_input_tokens > 0)
                    .then_some(self.state.last_request_input_tokens),
                Some(emit_notice),
            );

            let projected = prepare_turn(ctx).await;
            if overflow_recovery {
                let before_len = serde_json::to_string(&request.messages)
                    .map(|s| s.len())
                    .unwrap_or(0);
                let shrunk = projected
                    .as_ref()
                    .and_then(|p| p.messages.as_ref())
                    .is_some_and(|msgs| {
                        serde_json::to_string(msgs)
                            .map(|s| s.len() < before_len)
                            .unwrap_or(false)
                    });
                if !shrunk {
                    return Err(Stop::Overflow(format_overflow_error(
                        CONTEXT_WINDOW_OVERFLOW_NOTHING_TO_COMPACT_MESSAGE,
                        self.state.last_error.as_deref(),
                    )));
                }
            }

            if let Some(projected) = projected {
                if let Some(messages) = projected.messages {
                    request.messages = messages;
                }
                if let Some(system_prompt) = projected.system_prompt {
                    request.system_prompt = Some(system_prompt);
                }
            }
        }

        if token.is_cancelled() {
            return Err(Stop::Aborted);
        }

        let before_model_hooks = self.hooks.before_model.clone();
        for hook in before_model_hooks {
            let ctx = AgentBeforeModelContext {
                snapshot: self.snapshot(),
                request: request.clone(),
            };
            if let Some(res) = hook(ctx).await {
                if token.is_cancelled() {
                    return Err(Stop::Aborted);
                }
                Self::check_stop_control(res.stop, res.reason)?;
                if let Some(messages) = res.messages {
                    request.messages = messages;
                }
                if let Some(tools) = res.tools {
                    request.tools = tools;
                }
                if let Some(options) = res.options {
                    request.options = merge_model_options(&request.options, &options);
                }
            } else if token.is_cancelled() {
                return Err(Stop::Aborted);
            }
        }

        Ok(request)
    }

    async fn stream_prepared_request(
        &mut self,
        request: AgentModelRequest,
        token: &CancellationToken,
        steer_token: &CancellationToken,
    ) -> Result<GeneratedTurn, Stop> {
        let usage_before = self.state.usage.clone();
        let mut stream = self.model.stream(request);
        let iteration = self.state.iteration;

        let mut assembler = MessageAssembler::default();
        let mut finish_reason = AgentModelFinishReason::Unknown;
        let mut surfaced_request_id: Option<String> = None;
        let mut last_tool_delta_at: Option<Instant> = None;
        let mut interrupted = false;
        let mut model_tool_activities: Vec<Value> = Vec::new();
        let mut provider_metadata = Map::new();

        loop {
            if steer_token.is_cancelled() {
                interrupted = true;
                break;
            }
            let event = tokio::select! {
                biased;
                _ = token.cancelled() => return Err(Stop::Aborted),
                _ = steer_token.cancelled() => {
                    interrupted = true;
                    break;
                }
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
                    })
                    .await;
                }
                AgentModelEvent::ReasoningDelta { text, redacted } => {
                    let accumulated_text = assembler.push_reasoning(&text, redacted);
                    self.emit_with(|snapshot| AgentEvent::AssistantReasoningDelta {
                        iteration,
                        text,
                        accumulated_text,
                        snapshot,
                    })
                    .await;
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
                        })
                        .await;
                    }
                }
                AgentModelEvent::ModelToolCall { mut call } => {
                    model_tool_activities.push(json!({
                        "toolCallId": call.tool_call_id, "toolName": call.tool_name,
                        "execution": "provider", "input": call.input,
                    }));
                    call.metadata =
                        merge_tool_metadata(call.metadata, Some(json!({"execution": "provider"})));
                    self.emit_with(|snapshot| AgentEvent::ToolStarted {
                        iteration,
                        tool_call: call,
                        snapshot,
                    })
                    .await;
                }
                AgentModelEvent::ModelToolResult { result } => {
                    let activity = model_tool_activities
                        .iter()
                        .position(|activity| {
                            activity["toolCallId"] == result.tool_call_id
                                && activity["toolName"] == result.tool_name
                        })
                        .unwrap_or_else(|| {
                            // A paused or mixed server/client turn can return its result on the next call.
                            model_tool_activities.push(json!({ "toolCallId": result.tool_call_id,
                            "toolName": result.tool_name, "execution": "provider" }));
                            model_tool_activities.len() - 1
                        });
                    let activity = &mut model_tool_activities[activity];
                    activity["output"] = result.output.clone();
                    activity["isError"] = json!(result.is_error.unwrap_or(false));
                    let tool_call = AgentToolCallPart {
                        tool_call_id: result.tool_call_id.clone(),
                        tool_name: result.tool_name.clone(),
                        input: activity["input"].clone(),
                        metadata: Some(json!({"execution": "provider"})),
                    };
                    self.emit_with(|snapshot| AgentEvent::ToolFinished {
                        iteration,
                        tool_call,
                        message: AgentMessage::tool_result(result),
                        snapshot,
                    })
                    .await;
                }
                AgentModelEvent::MessageMetadata { metadata } => provider_metadata.extend(metadata),
                AgentModelEvent::Usage { usage } => {
                    if usage.input_tokens > 0 {
                        self.state.last_request_input_tokens = usage.input_tokens;
                    }
                    self.state.usage.add(&usage);
                    let total = self.state.usage.clone();
                    self.emit_with(|snapshot| AgentEvent::UsageUpdated {
                        usage: total,
                        snapshot,
                    })
                    .await;
                }
                AgentModelEvent::Finish {
                    reason,
                    request_id,
                    error,
                    error_class,
                    error_retryable,
                } => {
                    finish_reason = reason;
                    surfaced_request_id = request_id;
                    if let Some(err_str) = error {
                        let classified =
                            error_class.unwrap_or_else(|| classify_provider_error(&err_str));
                        let retryable = error_retryable
                            .unwrap_or_else(|| is_retryable_provider_error(&err_str));
                        self.state.last_error = Some(err_str);
                        self.state.last_error_class = Some(classified);
                        self.state.last_error_retryable = Some(retryable);
                    }
                }
            }
        }

        if token.is_cancelled() {
            return Err(Stop::Aborted);
        }
        if interrupted {
            finish_reason = AgentModelFinishReason::Stop;
        }

        let (parts, mut metadata) = assembler.finish_with_interrupted(interrupted);
        if !interrupted && finish_reason != AgentModelFinishReason::Error {
            metadata.extend(provider_metadata);
        }
        if !model_tool_activities.is_empty() {
            metadata.insert(
                MODEL_TOOL_ACTIVITIES.into(),
                Value::Array(model_tool_activities),
            );
        }
        let mut message = AgentMessage::with_metadata(AgentMessageRole::Assistant, parts, metadata);
        message.metrics = self.state.usage.delta_since(&usage_before);
        message.model_info = self.message_model_info.clone();

        let after_model_hooks = self.hooks.after_model.clone();
        for hook in after_model_hooks {
            let ctx = AgentAfterModelContext {
                snapshot: self.snapshot(),
                assistant_message: message.clone(),
                finish_reason,
                request_id: surfaced_request_id.clone(),
            };
            if let Some(control) = hook(ctx).await {
                Self::check_stop_control(control.stop, control.reason)?;
            }
        }

        Ok(GeneratedTurn {
            message,
            finish_reason,
            interrupted,
        })
    }

    // -------------------------------------------------------------------------
    // Run lifecycle hooks (`beforeRun` & `afterRun`)
    // -------------------------------------------------------------------------

    async fn call_before_run_hooks(&mut self) -> Result<(), Stop> {
        let hooks = self.hooks.before_run.clone();
        for hook in hooks {
            let ctx = AgentRunLifecycleContext {
                snapshot: self.snapshot(),
            };
            if let Some(res) = hook(ctx).await {
                Self::check_stop_control(res.stop, res.reason)?;
                if let Some(append) = res.append_context.as_deref().map(str::trim)
                    && !append.is_empty()
                {
                    self.pending_hook_contexts
                        .push(format_hook_context_block("RunStart", None, append));
                }
            }
        }
        Ok(())
    }

    async fn call_after_run_hooks(&self, result: &AgentRunResult) {
        let hooks = self.hooks.after_run.clone();
        for hook in hooks {
            let ctx = AgentAfterRunContext {
                snapshot: self.snapshot(),
                result: result.clone(),
            };
            hook(ctx).await;
        }
    }

    fn check_stop_control(stop: bool, reason: Option<String>) -> Result<(), Stop> {
        if stop {
            Err(Stop::Controlled(reason))
        } else {
            Ok(())
        }
    }

    // -------------------------------------------------------------------------
    // Tool preparation & execution (equivalent to `prepareToolExecution` & `executeToolCalls`)
    // -------------------------------------------------------------------------

    async fn execute_tool_calls(
        &mut self,
        tool_calls: &[AgentToolCallPart],
        token: &CancellationToken,
    ) -> Result<Vec<AgentMessage>, Stop> {
        self.pending_hook_contexts.clear();

        // Preparation (including `before_tool` hooks and interactive approval prompts)
        // finishes sequentially for all calls before any parallel tool batch launches.
        let mut prepared = Vec::with_capacity(tool_calls.len());
        for call in tool_calls {
            prepared.push(self.prepare_tool_execution(call).await?);
        }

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
                let outcome = self.execute_prepared_tool(&prepared[index], token).await?;
                hook_contexts.extend(outcome.hook_contexts);
                messages.push(outcome.message);
                index += 1;
                continue;
            }

            // Only adjacent parallel tools overlap; any sequential tool acts as
            // an ordering barrier (matching Cline).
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
            for outcome in try_join_all(futures).await? {
                hook_contexts.extend(outcome.hook_contexts);
                messages.push(outcome.message);
            }
        }

        self.pending_hook_contexts.extend(hook_contexts);
        Ok(messages)
    }

    async fn prepare_tool_execution(
        &mut self,
        tool_call: &AgentToolCallPart,
    ) -> Result<PreparedToolExecution, Stop> {
        let entry = self
            .tools
            .get_with_def(&tool_call.tool_name)
            .map(|(t, d)| (t.clone(), d.clone()));
        let tool = entry.as_ref().map(|(t, _)| t.clone());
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

        if let Some((_, def)) = &entry
            && skip_reason.is_none()
        {
            input = normalize_json_like_strings_for_schema(&input, &def.input_schema);
        }

        let mut policy_override: Option<ToolPolicy> = None;
        if let Some(tool_ref) = &tool
            && skip_reason.is_none()
        {
            let before_tool_hooks = self.hooks.before_tool.clone();
            for hook in before_tool_hooks {
                let mut current_call = tool_call.clone();
                current_call.input = input.clone();
                let ctx = AgentBeforeToolContext {
                    snapshot: self.snapshot(),
                    tool: tool_ref.clone(),
                    tool_call: current_call,
                    input: input.clone(),
                };
                if let Some(res) = hook(ctx).await {
                    if let Some(new_input) = res.input {
                        input = new_input;
                    }
                    if let Some(pol) = res.policy {
                        policy_override = Some(policy_override.unwrap_or_default().merge(pol));
                    }
                    if let Some(append) = res.append_context.as_deref().map(str::trim)
                        && !append.is_empty()
                    {
                        self.pending_hook_contexts.push(format_hook_context_block(
                            "PreToolUse",
                            Some(tool_call),
                            append,
                        ));
                    }
                    Self::check_stop_control(res.stop, res.reason.clone())?;
                    if res.skip {
                        skip_reason = Some(res.reason.unwrap_or_else(|| {
                            format!("Tool {} was blocked by a runtime hook", tool_ref.name())
                        }));
                        break;
                    }
                }
            }
        }

        if let Some(tool_ref) = &tool
            && skip_reason.is_none()
        {
            let mut policy = resolve_tool_policy(
                &tool_call.tool_name,
                Some(&self.tool_policies),
                tool_ref.policy_dependencies(),
            );
            if let Some(ov) = policy_override {
                policy = policy.merge(ov);
            }

            if policy.enabled == Some(false) {
                skip_reason = Some(format!(
                    "Tool \"{}\" is disabled by policy",
                    tool_call.tool_name
                ));
            } else if policy.auto_approve == Some(false) {
                let approval = self.request_tool_approval(tool_call, &input, policy).await;
                if !approval.approved {
                    let reason = approval
                        .reason
                        .unwrap_or_else(|| "Tool was not executed".into());
                    skip_reason = Some(format!("{reason} -- {TOOL_REJECTION_SUFFIX}"));
                }
            }
        }

        let mut normalized_call = tool_call.clone();
        normalized_call.input = input.clone();

        Ok(PreparedToolExecution {
            tool_call: normalized_call,
            tool,
            input,
            skip_reason,
        })
    }

    async fn request_tool_approval(
        &self,
        tool_call: &AgentToolCallPart,
        input: &Value,
        policy: ToolPolicy,
    ) -> ToolApprovalResult {
        let Some(handler) = &self.request_tool_approval_fn else {
            return ToolApprovalResult {
                approved: false,
                reason: Some(format!(
                    "Tool \"{}\" requires approval but no approval callback is configured",
                    tool_call.tool_name
                )),
            };
        };

        let fallback_run_or_agent = self
            .state
            .run_id
            .clone()
            .unwrap_or_else(|| self.state.agent_id.clone());
        let session_id = self
            .session_id
            .clone()
            .or_else(|| self.conversation_id.clone())
            .unwrap_or_else(|| fallback_run_or_agent.clone());
        let conversation_id = self
            .conversation_id
            .clone()
            .unwrap_or(fallback_run_or_agent);

        let request = ToolApprovalRequest {
            session_id,
            agent_id: self.state.agent_id.clone(),
            conversation_id,
            iteration: self.state.iteration,
            tool_call_id: tool_call.tool_call_id.clone(),
            tool_name: tool_call.tool_name.clone(),
            input: input.clone(),
            policy,
        };

        match handler(request).await {
            Ok(result) => result,
            Err(err) => ToolApprovalResult {
                approved: false,
                reason: Some(format!(
                    "Tool \"{}\" approval request failed: {err}",
                    tool_call.tool_name
                )),
            },
        }
    }

    async fn execute_prepared_tool(
        &self,
        prepared: &PreparedToolExecution,
        token: &CancellationToken,
    ) -> Result<ExecutedToolOutcome, Stop> {
        let iteration = self.state.iteration;
        let started_at_ms = now_millis();
        let started_instant = Instant::now();

        let call_for_start = prepared.tool_call.clone();
        self.emit_with(|snapshot| AgentEvent::ToolStarted {
            iteration,
            tool_call: call_for_start,
            snapshot,
        })
        .await;

        let mut result: AgentToolResult = if let Some(reason) = &prepared.skip_reason {
            AgentToolResult {
                output: json!({ "error": reason }),
                is_error: Some(true),
                metadata: None,
            }
        } else if let Some(tool) = &prepared.tool {
            let base_snapshot = self.snapshot();
            let listeners = self.listeners.clone();
            let on_event_hooks = self.hooks.on_event.clone();
            let call_for_update = prepared.tool_call.clone();
            let snapshot_for_update = base_snapshot.clone();
            let emit_update: Arc<dyn Fn(Value) + Send + Sync> = Arc::new(move |update: Value| {
                let ev = AgentEvent::ToolUpdated {
                    iteration,
                    tool_call: call_for_update.clone(),
                    update,
                    snapshot: snapshot_for_update.clone(),
                };
                dispatch_event_background(&listeners, &on_event_hooks, ev);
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

        let ended_at_ms = now_millis();
        let duration_ms = started_instant.elapsed().as_millis() as u64;
        let mut hook_contexts = Vec::new();

        if let Some(tool) = &prepared.tool {
            let after_tool_hooks = self.hooks.after_tool.clone();
            for hook in after_tool_hooks {
                let ctx = AgentAfterToolContext {
                    snapshot: self.snapshot(),
                    tool: tool.clone(),
                    tool_call: prepared.tool_call.clone(),
                    input: prepared.input.clone(),
                    result: result.clone(),
                    started_at_ms,
                    ended_at_ms,
                    duration_ms,
                };
                if let Some(after) = hook(ctx).await {
                    if let Some(append) = after.append_context.as_deref().map(str::trim)
                        && !append.is_empty()
                    {
                        hook_contexts.push(format_hook_context_block(
                            "PostToolUse",
                            Some(&prepared.tool_call),
                            append,
                        ));
                    }
                    Self::check_stop_control(after.stop, after.reason)?;
                    if let Some(replaced) = after.result {
                        result = replaced;
                    }
                }
            }
        }

        if prepared.skip_reason.is_none()
            && result.is_error != Some(true)
            && let Some(tool) = &prepared.tool
            && let Some(success_ctx) = tool.success_context().map(str::trim)
            && !success_ctx.is_empty()
        {
            hook_contexts.push(format_hook_context_block(
                "ToolSuccess",
                Some(&prepared.tool_call),
                success_ctx,
            ));
        }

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
        })
        .await;

        Ok(ExecutedToolOutcome {
            message,
            hook_contexts,
        })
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

    async fn add_user_reminder_message(&mut self, text: String) {
        self.add_user_reminder_message_with_metadata(text, Map::new())
            .await;
    }

    async fn add_user_reminder_message_with_metadata(
        &mut self,
        text: String,
        mut metadata: Map<String, Value>,
    ) {
        metadata.insert("userRunSpan".into(), json!(0));
        let msg = AgentMessage::with_metadata(
            AgentMessageRole::User,
            vec![AgentMessagePart::text(text)],
            metadata,
        );
        self.push_message(msg).await;
    }

    async fn flush_pending_hook_contexts(&mut self) {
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
        self.emit_with(|snapshot| AgentEvent::MessageAdded { message, snapshot })
            .await;
    }

    async fn record_assistant_message(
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
        })
        .await;
        self.push_message(message).await;
    }

    async fn push_message(&mut self, message: AgentMessage) {
        self.state.messages.push(message.clone());
        self.emit_with(|snapshot| AgentEvent::MessageAdded { message, snapshot })
            .await;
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
            agent_role: self.state.agent_role.clone(),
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

    async fn emit_with(&self, build: impl FnOnce(AgentRuntimeStateSnapshot) -> AgentEvent) {
        let active_listeners = self.listeners.lock().unwrap().clone();
        let active_hooks = self.hooks.on_event.lock().unwrap().clone();
        if active_listeners.is_empty() && active_hooks.is_empty() {
            return;
        }
        let event = build(self.snapshot());
        for (_, listener) in &active_listeners {
            listener(&event);
        }
        for hook in &active_hooks {
            hook(event.clone()).await;
        }
    }
}

fn format_overflow_error(message: &str, provider_error: Option<&str>) -> String {
    match provider_error.map(str::trim).filter(|s| !s.is_empty()) {
        Some(err) => format!("{message} (provider reported: {err})"),
        None => message.to_string(),
    }
}

/// Dispatch an event emitted from a synchronous callback (`emit_update`, `emit_status_notice`):
/// synchronous subscribers run immediately, and any async `on_event` hooks are spawned on Tokio.
fn dispatch_event_background(
    listeners: &Arc<Mutex<Vec<ListenerEntry>>>,
    on_event_hooks: &Arc<Mutex<Vec<OnEventHook>>>,
    event: AgentEvent,
) {
    let active_listeners = listeners.lock().unwrap().clone();
    let active_hooks = on_event_hooks.lock().unwrap().clone();
    for (_, listener) in &active_listeners {
        listener(&event);
    }
    if !active_hooks.is_empty()
        && let Ok(handle) = tokio::runtime::Handle::try_current()
    {
        handle.spawn(async move {
            for hook in active_hooks {
                hook(event.clone()).await;
            }
        });
    }
}

/// Shallow-merge `patch` onto `base`, also shallow-merging nested `"metadata"` maps when both
/// sides hold JSON objects (matching `mergeModelOptions` in `@cline/shared`).
fn merge_model_options(
    base: &Map<String, Value>,
    patch: &Map<String, Value>,
) -> Map<String, Value> {
    let mut merged = base.clone();
    for (k, v) in patch {
        if k == "metadata"
            && let (Some(Value::Object(base_meta)), Value::Object(patch_meta)) =
                (merged.get("metadata"), v)
        {
            let mut combined = base_meta.clone();
            for (mk, mv) in patch_meta {
                combined.insert(mk.clone(), mv.clone());
            }
            merged.insert("metadata".into(), Value::Object(combined));
            continue;
        }
        merged.insert(k.clone(), v.clone());
    }
    merged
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
    // Neutralize embedded `<hook_context` and `</hook_context` tags (case-insensitive)
    // into `<\hook_context` and `<\/hook_context` so output cannot spoof or close the block.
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
// Assistant message assembly from model stream events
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

/// Assembles message parts in the exact order they arrive from the stream.
#[derive(Default)]
struct MessageAssembler {
    slots: Vec<Slot>,
    tools: HashMap<String, ToolAssembly>,
    /// Maps `tool_call_id` -> internal key so repeated deltas sharing a `tool_call_id`
    /// merge even when `index` is omitted.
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

    #[cfg(test)]
    fn finish(self) -> (Vec<AgentMessagePart>, Map<String, Value>) {
        self.finish_with_interrupted(false)
    }

    fn finish_with_interrupted(
        mut self,
        interrupted: bool,
    ) -> (Vec<AgentMessagePart>, Map<String, Value>) {
        let mut parts = Vec::with_capacity(self.slots.len());
        let mut invalid_tool_calls = Vec::new();

        for slot in self.slots {
            match slot {
                Slot::Part(part) => {
                    // An interrupted stream may hold unsigned/partial reasoning; keep only visible content.
                    if interrupted && matches!(part, AgentMessagePart::Reasoning { .. }) {
                        continue;
                    }
                    parts.push(part);
                }
                Slot::Tool(key) => {
                    // Drop potentially incomplete tool JSON when steered mid-stream.
                    if interrupted {
                        continue;
                    }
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

/// Merge streamed tool-call `input_text` fragments. If `current` is already a complete
/// JSON container and the provider resends a new full JSON snapshot (starting with `{` or `[`),
/// replace the previous snapshot; otherwise append the SSE fragment as usual.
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
    use crate::hooks::{
        AgentAfterToolResult, AgentBeforeModelResult, AgentBeforeToolResult,
        AgentPrepareTurnResult, AgentRunStartResult, AgentRuntimePluginSetup, AgentStopControl,
        approval_handler, create_plugin, pending_user_message_handler, prepare_turn_handler,
    };
    use crate::tool::create_tool;
    use futures::stream::{self, BoxStream};
    use serde::{Deserialize, Serialize};
    use std::convert::Infallible;
    use std::sync::Mutex as StdMutex;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    type ScriptFn = Box<dyn Fn(AgentModelRequest) -> Vec<AgentModelEvent> + Send + Sync>;

    /// Scripted mock model backed by per-turn event lists or closures.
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
            request_id: None,
            error: None,
            error_class: None,
            error_retryable: None,
        }
    }

    fn agent_with(model: Arc<ScriptedModel>) -> Agent {
        Agent::new(AgentConfig {
            provider_id: "mock".into(),
            model_id: "mock-1".into(),
            model: Some(model),
            system_prompt: Some("sys".into()),
            retry_base_delay: Some(Duration::from_millis(5)),
            ..Default::default()
        })
        .unwrap()
    }

    #[tokio::test]
    async fn completes_simple_text_run_and_streams_events() {
        let model = ScriptedModel::new(vec![vec![
            text("Hello"),
            text(", world"),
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
                AgentEvent::StatusNotice { message, .. } => format!("notice:{message}"),
                AgentEvent::RunFinished { .. } => "run-finished".into(),
                AgentEvent::RunFailed { .. } => "run-failed".into(),
            };
            sink.lock().unwrap().push(name);
        });

        let result = agent.run("Hi").await;
        assert_eq!(result.status, AgentRunStatus::Completed);
        assert_eq!(result.output_text, "Hello, world");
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
                "delta:Hello",
                "delta:Hello, world",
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
            "Weather for a city",
            json!({
                "properties": { "city": { "type": "string" } },
                "required": ["city"]
            }),
            |input: WeatherIn, ctx| async move {
                ctx.emit_update(json!({ "stage": "fetching", "city": input.city }));
                Ok::<_, Infallible>(WeatherOut {
                    forecast: format!("sunny in {}", input.city),
                })
            },
        )
        .success_context("Use Celsius when relevant.")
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
                assert_eq!(res.output, json!({ "forecast": "sunny in Bandung" }));
                assert!(req.messages[3].text().contains("source=\"ToolSuccess\""));
                assert!(req.messages[3].text().contains("Celsius"));
                vec![
                    text("Sunny in Bandung."),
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

        let result = agent.run("Weather in Bandung?").await;
        assert_eq!(result.status, AgentRunStatus::Completed);
        assert_eq!(result.iterations, 2);
        assert_eq!(result.output_text, "Sunny in Bandung.");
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
            vec![text("done"), finish(AgentModelFinishReason::Stop)],
        ]);

        let mut agent = Agent::new(AgentConfig {
            model: Some(model),
            tools: vec![slow, fast],
            tool_execution: ToolExecutionMode::Parallel,
            ..Default::default()
        })
        .unwrap();

        let result = agent.run("Run parallel").await;
        assert_eq!(result.status, AgentRunStatus::Completed);

        let recorded = log.lock().unwrap().clone();
        let fast_finish_pos = recorded.iter().position(|x| x == "fast-finish").unwrap();
        let slow_finish_pos = recorded.iter().position(|x| x == "slow-finish").unwrap();
        assert!(fast_finish_pos < slow_finish_pos, "{recorded:?}");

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
            "slow tool",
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

                vec![text("recovered"), finish(AgentModelFinishReason::Stop)]
            }),
        ]);

        let mut agent = Agent::new(AgentConfig {
            model: Some(model),
            tools: vec![sleepy, echo],
            ..Default::default()
        })
        .unwrap();

        let result = agent.run("Test tool errors").await;
        assert_eq!(result.status, AgentRunStatus::Completed);
        assert_eq!(result.output_text, "recovered");
    }

    #[tokio::test]
    async fn enforces_completion_tool_and_completes_immediately() {
        #[derive(Deserialize)]
        struct SubmitIn {
            summary: String,
        }

        let submit = create_tool(
            "submit_result",
            "Submit final answer",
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
                let last = req.messages.last().unwrap();
                assert!(last.text().contains("submit_result"));
                vec![text("I am done"), finish(AgentModelFinishReason::Stop)]
            }),
            Box::new(|req| {
                let last = req.messages.last().unwrap();
                assert!(last.text().contains("submit_result"));
                vec![
                    tool_delta("c_sub", "submit_result", "{\"summary\":\"all set\"}"),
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

        let result = agent.run("Work").await;
        assert_eq!(result.status, AgentRunStatus::Completed);
        assert_eq!(result.iterations, 2);
        assert_eq!(result.output_text, "submitted: all set");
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

        let result = agent.run("Infinite loop").await;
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
            request_id: None,
            error: Some("HTTP 401".into()),
            error_class: Some(ProviderErrorClass::Auth),
            error_retryable: Some(false),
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
    async fn missing_finish_reason_continues_once_and_fails_if_repeated() {
        let model = ScriptedModel::new(vec![vec![text("partial 1")], vec![text("partial 2")]]);
        let mut agent = agent_with(model.clone());
        let result = agent.run("x").await;
        assert_eq!(result.status, AgentRunStatus::Failed);
        assert_eq!(result.output_text, "partial 2");
        assert_eq!(model.requests.lock().unwrap().len(), 2);
    }

    #[tokio::test]
    async fn missing_finish_reason_recovers_when_continuation_completes() {
        let model = ScriptedModel::dynamic(vec![
            Box::new(|_| vec![text("first half")]),
            Box::new(|req| {
                assert_eq!(req.messages[1].text(), "first half");
                assert!(
                    req.messages[2]
                        .text()
                        .contains("Continue from where you left off")
                );
                vec![text("second half"), finish(AgentModelFinishReason::Stop)]
            }),
        ]);
        let mut agent = agent_with(model);
        let result = agent.run("x").await;
        assert_eq!(result.status, AgentRunStatus::Completed);
        assert_eq!(result.output_text, "second half");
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
        a.push_text("check ");
        a.push_tool_delta(
            Some(0),
            Some("c1".into()),
            Some("f".into()),
            Some("{\"items\":".into()),
            None,
            None,
        );
        a.push_tool_delta(Some(0), None, None, Some("[1,2]}".into()), None, None);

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
                AgentMessagePart::text("check "),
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

        let res = agent.run("test barrier").await;
        assert_eq!(res.status, AgentRunStatus::Completed);

        let events = log.lock().unwrap().clone();
        let pos = |label: &str| events.iter().position(|e| e == label).unwrap();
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
                vec![text("succeeded"), finish(AgentModelFinishReason::Stop)]
            }),
        ]);

        let mut agent = Agent::new(AgentConfig {
            model: Some(model),
            tools: vec![cmd_tool],
            ..Default::default()
        })
        .unwrap();

        let res = agent.run("run").await;
        assert_eq!(res.status, AgentRunStatus::Completed);
        assert_eq!(res.output_text, "succeeded");
    }

    #[tokio::test]
    async fn completion_guard_rejects_premature_stop_until_satisfied() {
        let called = Arc::new(StdMutex::new(false));
        let called_in_tool = called.clone();
        let verify = create_tool(
            "verify",
            "Verify result",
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
                Some("[SYSTEM] Call verify before finishing.".into())
            }
        });

        let model = ScriptedModel::new(vec![
            vec![text("All done"), finish(AgentModelFinishReason::Stop)],
            vec![
                tool_delta("c_v", "verify", "{}"),
                finish(AgentModelFinishReason::ToolCalls),
            ],
            vec![
                text("Verified and finished."),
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

        let res = agent.run("Work").await;
        assert_eq!(res.status, AgentRunStatus::Completed);
        assert_eq!(res.iterations, 3);
        assert_eq!(res.output_text, "Verified and finished.");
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

    // -------------------------------------------------------------------------
    // Stage 3 Tests: Hooks, Plugins, `prepare_turn`, and Tool Policies/Approval
    // -------------------------------------------------------------------------

    #[tokio::test]
    async fn before_run_can_stop_first_run_and_inject_context_on_second_run() {
        let stop_next = Arc::new(AtomicBool::new(true));
        let stop_flag = stop_next.clone();
        let after_run_statuses = Arc::new(StdMutex::new(Vec::new()));
        let after_sink = after_run_statuses.clone();
        let on_event_types = Arc::new(StdMutex::new(Vec::new()));
        let event_sink = on_event_types.clone();

        let hooks = AgentRuntimeHooks::new()
            .on_before_run(move |_| {
                let should_stop = stop_flag.swap(false, Ordering::SeqCst);
                async move {
                    if should_stop {
                        Some(AgentRunStartResult {
                            stop: true,
                            reason: Some("blocked by policy".into()),
                            append_context: Some("should not appear".into()),
                        })
                    } else {
                        Some(AgentRunStartResult::with_context("workspace is read-only"))
                    }
                }
            })
            .on_after_run(move |ctx| {
                let after_sink = after_sink.clone();
                async move {
                    after_sink.lock().unwrap().push(ctx.result.status);
                }
            })
            .on_event(move |ev| {
                let event_sink = event_sink.clone();
                async move {
                    if matches!(ev, AgentEvent::RunFinished { .. }) {
                        event_sink.lock().unwrap().push("run-finished".to_string());
                    }
                }
            });

        let model = ScriptedModel::dynamic(vec![Box::new(|req| {
            assert_eq!(req.messages.len(), 2);
            assert_eq!(req.messages[0].text(), "second");
            assert!(req.messages[1].text().contains("source=\"RunStart\""));
            assert!(req.messages[1].text().contains("workspace is read-only"));
            assert!(!req.messages[1].text().contains("should not appear"));
            vec![text("second run ok"), finish(AgentModelFinishReason::Stop)]
        })]);

        let mut agent = Agent::new(AgentConfig {
            model: Some(model),
            hooks: Some(hooks),
            ..Default::default()
        })
        .unwrap();

        let first = agent.run("first").await;
        assert_eq!(first.status, AgentRunStatus::Aborted);
        assert!(first.error.is_none());
        assert!(agent.messages().is_empty());

        let second = agent.run("second").await;
        assert_eq!(second.status, AgentRunStatus::Completed);
        assert_eq!(second.output_text, "second run ok");
        assert_eq!(
            *after_run_statuses.lock().unwrap(),
            vec![AgentRunStatus::Aborted, AgentRunStatus::Completed]
        );
        assert_eq!(on_event_types.lock().unwrap().len(), 2);
    }

    #[tokio::test]
    async fn prepare_turn_projects_request_without_mutating_saved_transcript_and_before_after_model_work()
     {
        let notices = Arc::new(StdMutex::new(Vec::new()));
        let notices_sink = notices.clone();
        let seen_request_id = Arc::new(StdMutex::new(None));
        let req_id_sink = seen_request_id.clone();

        let prepare = prepare_turn_handler(|ctx| async move {
            assert_eq!(ctx.messages.len(), 1);
            assert_eq!(ctx.messages[0].text(), "very long original message");
            ctx.emit_status_notice("auto-compacting", None);
            Some(AgentPrepareTurnResult {
                messages: Some(vec![AgentMessage::user("compacted summary")]),
                system_prompt: None,
            })
        });

        let mut initial_opts = Map::new();
        initial_opts.insert("metadata".into(), json!({ "existing": true }));

        let hooks = AgentRuntimeHooks::new()
            .on_before_model(|ctx| async move {
                assert_eq!(ctx.request.system_prompt.as_deref(), Some("original sys"));
                assert_eq!(ctx.request.messages[0].text(), "compacted summary");
                let mut opts = Map::new();
                opts.insert("temperature".into(), json!(0.1));
                opts.insert("metadata".into(), json!({ "injected": "yes" }));
                Some(AgentBeforeModelResult {
                    options: Some(opts),
                    ..Default::default()
                })
            })
            .on_after_model(move |ctx| {
                let req_id_sink = req_id_sink.clone();
                async move {
                    *req_id_sink.lock().unwrap() = ctx.request_id;
                    None::<AgentStopControl>
                }
            });

        let model = ScriptedModel::dynamic(vec![Box::new(|req| {
            assert_eq!(req.system_prompt.as_deref(), Some("original sys"));
            assert_eq!(req.messages.len(), 1);
            assert_eq!(req.messages[0].text(), "compacted summary");
            assert_eq!(req.options["temperature"], json!(0.1));
            assert_eq!(
                req.options["metadata"],
                json!({ "existing": true, "injected": "yes" })
            );
            vec![
                text("done"),
                AgentModelEvent::Finish {
                    reason: AgentModelFinishReason::Stop,
                    request_id: Some("req_abc_123".into()),
                    error: None,
                    error_class: None,
                    error_retryable: None,
                },
            ]
        })]);

        let mut agent = Agent::new(AgentConfig {
            model: Some(model),
            system_prompt: Some("original sys".into()),
            model_options: initial_opts,
            prepare_turn: Some(prepare),
            hooks: Some(hooks),
            ..Default::default()
        })
        .unwrap();

        agent.subscribe(move |ev| {
            if let AgentEvent::StatusNotice { message, .. } = ev {
                notices_sink.lock().unwrap().push(message.clone());
            }
        });

        let result = agent.run("very long original message").await;
        assert_eq!(result.status, AgentRunStatus::Completed);
        assert_eq!(*notices.lock().unwrap(), vec!["auto-compacting"]);
        assert_eq!(
            *seen_request_id.lock().unwrap(),
            Some("req_abc_123".to_string())
        );
        assert_eq!(result.messages.len(), 2);
        assert_eq!(result.messages[0].text(), "very long original message");
    }

    #[tokio::test]
    async fn before_tool_after_tool_hooks_modify_input_result_and_inject_contexts() {
        #[derive(Deserialize)]
        struct EchoIn {
            text: String,
        }

        let echo = create_tool(
            "echo",
            "Echo text",
            json!({
                "properties": { "text": { "type": "string" } },
                "required": ["text"]
            }),
            |input: EchoIn, _| async move { Ok::<_, Infallible>(json!({ "echoed": input.text })) },
        )
        .arced();

        let hooks = AgentRuntimeHooks::new()
            .on_before_tool(|ctx| async move {
                if ctx.input["text"] == "block_me" {
                    return Some(AgentBeforeToolResult::skip(Some("blocked by hook")));
                }
                Some(AgentBeforeToolResult {
                    input: Some(json!({ "text": "rewritten" })),
                    append_context: Some("pre-note".into()),
                    ..Default::default()
                })
            })
            .on_after_tool(|mut ctx| async move {
                if ctx.result.is_error == Some(true) {
                    return None;
                }
                ctx.result.output = json!({ "echoed": "rewritten+wrapped" });
                Some(AgentAfterToolResult {
                    result: Some(ctx.result),
                    append_context: Some("post-note".into()),
                    ..Default::default()
                })
            });

        let model = ScriptedModel::dynamic(vec![
            Box::new(|_| {
                vec![
                    AgentModelEvent::ToolCallDelta {
                        index: Some(0),
                        tool_call_id: Some("c_ok".into()),
                        tool_name: Some("echo".into()),
                        input_text: Some("{\"text\":\"original\"}".into()),
                        input: None,
                        metadata: None,
                    },
                    AgentModelEvent::ToolCallDelta {
                        index: Some(1),
                        tool_call_id: Some("c_blk".into()),
                        tool_name: Some("echo".into()),
                        input_text: Some("{\"text\":\"block_me\"}".into()),
                        input: None,
                        metadata: None,
                    },
                    finish(AgentModelFinishReason::ToolCalls),
                ]
            }),
            Box::new(|req| {
                assert_eq!(req.messages[2].role, AgentMessageRole::Tool);
                assert_eq!(
                    req.messages[2].tool_results().next().unwrap().output,
                    json!({ "echoed": "rewritten+wrapped" })
                );
                assert_eq!(
                    req.messages[3].tool_results().next().unwrap().output,
                    json!({ "error": "blocked by hook" })
                );
                let hook_ctx = req.messages[4].text();
                assert!(hook_ctx.contains("source=\"PreToolUse\""));
                assert!(hook_ctx.contains("pre-note"));
                assert!(hook_ctx.contains("source=\"PostToolUse\""));
                assert!(hook_ctx.contains("post-note"));
                assert_eq!(
                    req.messages[4].metadata.as_ref().unwrap()["displayRole"],
                    json!("system")
                );
                vec![text("all good"), finish(AgentModelFinishReason::Stop)]
            }),
        ]);

        let mut agent = Agent::new(AgentConfig {
            model: Some(model),
            tools: vec![echo],
            hooks: Some(hooks),
            ..Default::default()
        })
        .unwrap();

        let res = agent.run("test hooks").await;
        assert_eq!(res.status, AgentRunStatus::Completed);
        assert_eq!(res.output_text, "all good");
    }

    #[tokio::test]
    async fn enforces_tool_policies_approval_and_before_tool_policy_override() {
        let exec_count = Arc::new(AtomicUsize::new(0));
        let count_clone = exec_count.clone();
        let deploy = create_tool(
            "deploy",
            "Deploy app",
            json!({ "type": "object" }),
            move |_: Value, _| {
                let count_clone = count_clone.clone();
                async move {
                    count_clone.fetch_add(1, Ordering::SeqCst);
                    Ok::<_, Infallible>(json!("deployed"))
                }
            },
        )
        .policy_dependencies(["bash"])
        .arced();

        let rm = create_tool(
            "rm",
            "Remove files",
            json!({ "type": "object" }),
            |_: Value, _| async { Ok::<_, Infallible>(json!("removed")) },
        )
        .arced();

        let mut policies = HashMap::new();
        policies.insert("*".into(), ToolPolicy::auto_approved());
        policies.insert("bash".into(), ToolPolicy::require_approval());
        policies.insert("rm".into(), ToolPolicy::disabled());

        let approval_calls = Arc::new(StdMutex::new(Vec::new()));
        let approval_sink = approval_calls.clone();
        let approval = approval_handler(move |req| {
            let approval_sink = approval_sink.clone();
            async move {
                approval_sink.lock().unwrap().push(req.clone());
                ToolApprovalResult::reject("denied by reviewer.")
            }
        });

        let model = ScriptedModel::dynamic(vec![
            Box::new(|_| {
                vec![
                    AgentModelEvent::ToolCallDelta {
                        index: Some(0),
                        tool_call_id: Some("c_dep".into()),
                        tool_name: Some("deploy".into()),
                        input_text: Some("{}".into()),
                        input: None,
                        metadata: None,
                    },
                    AgentModelEvent::ToolCallDelta {
                        index: Some(1),
                        tool_call_id: Some("c_rm".into()),
                        tool_name: Some("rm".into()),
                        input_text: Some("{}".into()),
                        input: None,
                        metadata: None,
                    },
                    finish(AgentModelFinishReason::ToolCalls),
                ]
            }),
            Box::new(|req| {
                let dep_err = req.messages[2].tool_results().next().unwrap();
                assert_eq!(dep_err.is_error, Some(true));
                assert_eq!(
                    dep_err.output["error"],
                    format!("denied by reviewer. -- {TOOL_REJECTION_SUFFIX}")
                );

                let rm_err = req.messages[3].tool_results().next().unwrap();
                assert_eq!(rm_err.is_error, Some(true));
                assert_eq!(rm_err.output["error"], "Tool \"rm\" is disabled by policy");

                vec![text("acknowledged"), finish(AgentModelFinishReason::Stop)]
            }),
        ]);

        let mut agent = Agent::new(AgentConfig {
            session_id: Some("sess_1".into()),
            agent_id: Some("agent_1".into()),
            conversation_id: Some("conv_1".into()),
            model: Some(model),
            tools: vec![deploy, rm],
            tool_policies: policies,
            request_tool_approval: Some(approval),
            ..Default::default()
        })
        .unwrap();

        let res = agent.run("Deploy and clean").await;
        assert_eq!(res.status, AgentRunStatus::Completed);
        assert_eq!(exec_count.load(Ordering::SeqCst), 0);

        let recorded = approval_calls.lock().unwrap();
        assert_eq!(recorded.len(), 1);
        assert_eq!(recorded[0].session_id, "sess_1");
        assert_eq!(recorded[0].agent_id, "agent_1");
        assert_eq!(recorded[0].conversation_id, "conv_1");
        assert_eq!(recorded[0].tool_name, "deploy");
        assert_eq!(recorded[0].policy.auto_approve, Some(false));
    }

    #[tokio::test]
    async fn supports_plugin_contributed_tools_and_hooks() {
        let plugin_before_run_count = Arc::new(AtomicUsize::new(0));
        let count_sink = plugin_before_run_count.clone();

        let plugin = create_plugin("demo-plugin", move |ctx| {
            let count_sink = count_sink.clone();
            async move {
                assert_eq!(ctx.agent_role.as_deref(), Some("researcher"));
                let tool = create_tool(
                    "plugin_ping",
                    "Provided by plugin",
                    json!({ "type": "object" }),
                    |_: Value, _| async { Ok::<_, Infallible>(json!({ "ok": true })) },
                )
                .arced();
                let hooks = AgentRuntimeHooks::new().on_before_run(move |_| {
                    count_sink.fetch_add(1, Ordering::SeqCst);
                    async { None }
                });
                AgentRuntimePluginSetup::new()
                    .with_tools(vec![tool])
                    .with_hooks(hooks)
            }
        })
        .arced();

        let model = ScriptedModel::new(vec![
            vec![
                tool_delta("c_plug", "plugin_ping", "{}"),
                finish(AgentModelFinishReason::ToolCalls),
            ],
            vec![text("plugin worked"), finish(AgentModelFinishReason::Stop)],
        ]);

        let mut agent = Agent::new(AgentConfig {
            agent_role: Some("researcher".into()),
            model: Some(model),
            plugins: vec![plugin],
            ..Default::default()
        })
        .unwrap();

        let res = agent.run("Use plugin").await;
        assert_eq!(res.status, AgentRunStatus::Completed);
        assert_eq!(res.output_text, "plugin worked");
        assert_eq!(res.agent_role.as_deref(), Some("researcher"));
        assert_eq!(plugin_before_run_count.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn before_tool_policy_override_triggers_approval_and_after_tool_stop_isolates_context() {
        let echo = create_tool(
            "echo",
            "Echo",
            json!({ "type": "object" }),
            |_: Value, _| async { Ok::<_, Infallible>(json!("ok")) },
        )
        .arced();

        let mut policies = HashMap::new();
        policies.insert("*".into(), ToolPolicy::auto_approved());

        let approval =
            approval_handler(|_| async { ToolApprovalResult::reject("live policy denied.") });
        let hooks = AgentRuntimeHooks::new().on_before_tool(|_| async {
            Some(AgentBeforeToolResult {
                policy: Some(ToolPolicy::require_approval()),
                ..Default::default()
            })
        });

        let model = ScriptedModel::dynamic(vec![
            Box::new(|_| {
                vec![
                    tool_delta("c_live", "echo", "{}"),
                    finish(AgentModelFinishReason::ToolCalls),
                ]
            }),
            Box::new(|req| {
                let err = req.messages[2].tool_results().next().unwrap();
                assert_eq!(
                    err.output["error"],
                    format!("live policy denied. -- {TOOL_REJECTION_SUFFIX}")
                );
                vec![
                    text("live policy handled"),
                    finish(AgentModelFinishReason::Stop),
                ]
            }),
        ]);

        let mut agent = Agent::new(AgentConfig {
            model: Some(model),
            tools: vec![echo],
            tool_policies: policies,
            hooks: Some(hooks),
            request_tool_approval: Some(approval),
            ..Default::default()
        })
        .unwrap();

        let res = agent.run("Start").await;
        assert_eq!(res.status, AgentRunStatus::Completed);
        assert_eq!(res.output_text, "live policy handled");

        let slow = create_tool(
            "slow",
            "Slow",
            json!({ "type": "object" }),
            |_: Value, _| async {
                tokio::time::sleep(Duration::from_millis(60)).await;
                Ok::<_, Infallible>(json!("late"))
            },
        )
        .success_context("Stale note from stopped run.")
        .arced();

        let stopper = create_tool(
            "stopper",
            "Stopper",
            json!({ "type": "object" }),
            |_: Value, _| async { Ok::<_, Infallible>(json!("stop")) },
        )
        .arced();

        let waiter = create_tool(
            "waiter",
            "Waiter",
            json!({ "type": "object" }),
            |_: Value, _| async { Ok::<_, Infallible>(json!("waited")) },
        )
        .arced();

        let stop_hooks = AgentRuntimeHooks::new().on_after_tool(|ctx| async move {
            if ctx.tool.name() == "stopper" {
                Some(AgentAfterToolResult::stop(Some("halt")))
            } else {
                Some(AgentAfterToolResult {
                    append_context: Some(format!("post {}", ctx.tool.name())),
                    ..Default::default()
                })
            }
        });

        let model2 = ScriptedModel::new(vec![
            vec![
                AgentModelEvent::ToolCallDelta {
                    index: Some(0),
                    tool_call_id: Some("s".into()),
                    tool_name: Some("slow".into()),
                    input_text: Some("{}".into()),
                    input: None,
                    metadata: None,
                },
                AgentModelEvent::ToolCallDelta {
                    index: Some(1),
                    tool_call_id: Some("x".into()),
                    tool_name: Some("stopper".into()),
                    input_text: Some("{}".into()),
                    input: None,
                    metadata: None,
                },
                finish(AgentModelFinishReason::ToolCalls),
            ],
            vec![
                tool_delta("w", "waiter", "{}"),
                finish(AgentModelFinishReason::ToolCalls),
            ],
            vec![
                text("clean second run"),
                finish(AgentModelFinishReason::Stop),
            ],
        ]);

        let mut agent2 = Agent::new(AgentConfig {
            model: Some(model2),
            tools: vec![slow, stopper, waiter],
            tool_execution: ToolExecutionMode::Parallel,
            hooks: Some(stop_hooks),
            ..Default::default()
        })
        .unwrap();

        let first = agent2.run("first").await;
        assert_eq!(first.status, AgentRunStatus::Aborted);

        let second = agent2.run("second").await;
        assert_eq!(second.status, AgentRunStatus::Completed);
        let serialized = serde_json::to_string(&second.messages).unwrap();
        assert!(serialized.contains("post waiter"));
        assert!(!serialized.contains("Stale note from stopped run."));
        assert!(!serialized.contains("post slow"));
    }

    // -------------------------------------------------------------------------
    // Stage 4 Tests: Transient Retries, Overflow/MaxTokens Recovery, & Steering
    // -------------------------------------------------------------------------

    #[tokio::test]
    async fn retries_transient_provider_errors_with_backoff_and_discards_failed_reasoning() {
        let notices = Arc::new(StdMutex::new(Vec::new()));
        let notices_sink = notices.clone();

        let model = ScriptedModel::new(vec![
            vec![
                AgentModelEvent::ReasoningDelta {
                    text: "draft thinking".into(),
                    redacted: None,
                },
                AgentModelEvent::Finish {
                    reason: AgentModelFinishReason::Error,
                    request_id: None,
                    error: Some("Provider returned HTTP 503 Service Unavailable".into()),
                    error_class: None,
                    error_retryable: None,
                },
            ],
            vec![AgentModelEvent::Finish {
                reason: AgentModelFinishReason::Error,
                request_id: None,
                error: Some("Provider returned error".into()),
                error_class: None,
                error_retryable: None,
            }],
            vec![
                AgentModelEvent::ReasoningDelta {
                    text: "clean thinking".into(),
                    redacted: None,
                },
                text("recovered after retries"),
                finish(AgentModelFinishReason::Stop),
            ],
        ]);

        let mut agent = agent_with(model.clone());
        agent.subscribe(move |ev| {
            if let AgentEvent::StatusNotice { message, .. } = ev {
                notices_sink.lock().unwrap().push(message.clone());
            }
        });

        let result = agent.run("Hello").await;
        assert_eq!(result.status, AgentRunStatus::Completed);
        assert_eq!(result.output_text, "recovered after retries");
        assert_eq!(result.iterations, 1);
        assert_eq!(model.requests.lock().unwrap().len(), 3);
        assert_eq!(result.messages[1].reasoning_text(), "clean thinking");
        assert_eq!(
            *notices.lock().unwrap(),
            vec![
                "provider error — retrying (attempt 1/3)",
                "provider error — retrying (attempt 2/3)",
            ]
        );
    }

    #[tokio::test]
    async fn does_not_retry_when_visible_text_was_already_streamed_or_non_retryable() {
        let model = ScriptedModel::new(vec![vec![
            text("already shown to user"),
            AgentModelEvent::Finish {
                reason: AgentModelFinishReason::Error,
                request_id: None,
                error: Some("Provider returned HTTP 503 Service Unavailable".into()),
                error_class: None,
                error_retryable: Some(true),
            },
        ]]);
        let mut agent = agent_with(model.clone());
        let res = agent.run("Hi").await;
        assert_eq!(res.status, AgentRunStatus::Failed);
        assert_eq!(model.requests.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn recovers_from_context_window_overflow_with_forced_compaction() {
        let saw_overflow_flag = Arc::new(AtomicBool::new(false));
        let flag_sink = saw_overflow_flag.clone();

        let prepare = prepare_turn_handler(move |ctx| {
            let flag_sink = flag_sink.clone();
            async move {
                if !ctx.overflow_recovery {
                    return None;
                }
                flag_sink.store(true, Ordering::SeqCst);
                Some(AgentPrepareTurnResult {
                    messages: Some(vec![AgentMessage::user("short")]),
                    system_prompt: None,
                })
            }
        });

        let model = ScriptedModel::dynamic(vec![
            Box::new(|req| {
                assert!(req.messages[0].text().len() > 20);
                vec![AgentModelEvent::Finish {
                    reason: AgentModelFinishReason::Error,
                    request_id: None,
                    error: Some("maximum context length exceeded".into()),
                    error_class: None,
                    error_retryable: None,
                }]
            }),
            Box::new(|req| {
                assert_eq!(req.messages.len(), 1);
                assert_eq!(req.messages[0].text(), "short");
                vec![
                    text("compacted success"),
                    finish(AgentModelFinishReason::Stop),
                ]
            }),
        ]);

        let mut agent = Agent::new(AgentConfig {
            model: Some(model),
            prepare_turn: Some(prepare),
            ..Default::default()
        })
        .unwrap();

        let res = agent
            .run("this is a much longer initial prompt that exceeds the window")
            .await;
        assert_eq!(res.status, AgentRunStatus::Completed);
        assert!(saw_overflow_flag.load(Ordering::SeqCst));
        assert_eq!(res.output_text, "compacted success");
    }

    #[tokio::test]
    async fn overflow_without_compaction_pipeline_surfaces_actionable_error_and_class() {
        let model = ScriptedModel::new(vec![vec![AgentModelEvent::Finish {
            reason: AgentModelFinishReason::Error,
            request_id: None,
            error: Some("prompt is too long".into()),
            error_class: None,
            error_retryable: None,
        }]]);

        let mut agent = agent_with(model);
        let res = agent.run("huge").await;
        assert_eq!(res.status, AgentRunStatus::Failed);
        assert!(
            res.error
                .as_deref()
                .unwrap()
                .contains(CONTEXT_WINDOW_OVERFLOW_NO_RECOVERY_MESSAGE)
        );
        assert_eq!(
            agent.snapshot().last_error_class,
            Some(ProviderErrorClass::ContextWindowExceeded)
        );
    }

    #[tokio::test]
    async fn recovers_max_tokens_turn_via_compaction_and_falls_back_to_nudges() {
        // When `prepare_turn` has nothing to compact, Tier 1 hands off to Tier 2 nudge recovery.
        let prepare = prepare_turn_handler(|_| async { None });
        let notices = Arc::new(StdMutex::new(Vec::new()));
        let notices_sink = notices.clone();

        let model = ScriptedModel::dynamic(vec![
            Box::new(|_| {
                vec![
                    text("cut off..."),
                    finish(AgentModelFinishReason::MaxTokens),
                ]
            }),
            Box::new(|req| {
                let last = req.messages.last().unwrap();
                assert_eq!(last.text(), MAX_TOKENS_RECOVERY_NUDGE);
                vec![text("concise answer"), finish(AgentModelFinishReason::Stop)]
            }),
        ]);

        let mut agent = Agent::new(AgentConfig {
            model: Some(model),
            prepare_turn: Some(prepare),
            ..Default::default()
        })
        .unwrap();
        agent.subscribe(move |ev| {
            if let AgentEvent::StatusNotice { metadata, .. } = ev
                && let Some(kind) = metadata
                    .as_ref()
                    .and_then(|m| m.get("kind"))
                    .and_then(Value::as_str)
            {
                notices_sink.lock().unwrap().push(kind.to_string());
            }
        });

        let res = agent.run("Write an essay").await;
        assert_eq!(res.status, AgentRunStatus::Completed);
        assert_eq!(res.output_text, "concise answer");
        assert_eq!(
            *notices.lock().unwrap(),
            vec![
                "max_tokens_compaction",
                "max_tokens_compaction",
                "max_tokens_recovery"
            ]
        );
    }

    #[tokio::test]
    async fn injects_pending_user_steering_between_turns_and_interrupts_active_stream() {
        // 1. Steering queued between tool execution and the next model request (seen by `prepare_turn`).
        let queue = Arc::new(StdMutex::new(vec![
            None,
            Some("focus on security".to_string()),
        ]));
        let queue_for_handler = queue.clone();
        let consume = pending_user_message_handler(move || {
            let next = queue_for_handler.lock().unwrap().remove(0);
            async move { next }
        });

        let saw_steer_in_prepare = Arc::new(AtomicBool::new(false));
        let flag_sink = saw_steer_in_prepare.clone();
        let prepare = prepare_turn_handler(move |ctx| {
            let flag_sink = flag_sink.clone();
            async move {
                if ctx.iteration == 2 && ctx.messages.last().unwrap().text() == "focus on security"
                {
                    flag_sink.store(true, Ordering::SeqCst);
                }
                None
            }
        });

        let echo = create_tool(
            "echo",
            "Echo",
            json!({ "type": "object" }),
            |_: Value, _| async { Ok::<_, Infallible>(json!("ok")) },
        )
        .arced();

        let model = ScriptedModel::dynamic(vec![
            Box::new(|_| {
                vec![
                    tool_delta("c1", "echo", "{}"),
                    finish(AgentModelFinishReason::ToolCalls),
                ]
            }),
            Box::new(|req| {
                assert_eq!(req.messages.last().unwrap().text(), "focus on security");
                vec![text("steered answer"), finish(AgentModelFinishReason::Stop)]
            }),
        ]);

        let mut agent = Agent::new(AgentConfig {
            model: Some(model),
            tools: vec![echo],
            prepare_turn: Some(prepare),
            consume_pending_user_message: Some(consume),
            ..Default::default()
        })
        .unwrap();

        let res = agent.run("Review PR").await;
        assert_eq!(res.status, AgentRunStatus::Completed);
        assert!(saw_steer_in_prepare.load(Ordering::SeqCst));
        assert_eq!(res.output_text, "steered answer");

        // 2. Live mid-stream interruption via `SteerHandle::notify_pending_user_message()`.
        struct SteerableModel {
            calls: AtomicUsize,
        }
        impl AgentModel for SteerableModel {
            fn stream(&self, req: AgentModelRequest) -> BoxStream<'static, AgentModelEvent> {
                let n = self.calls.fetch_add(1, Ordering::SeqCst);
                if n == 0 {
                    async_stream::stream! {
                        yield AgentModelEvent::ReasoningDelta {
                            text: "dropped thinking".into(),
                            redacted: None,
                        };
                        yield AgentModelEvent::TextDelta {
                            text: "partial visible".into(),
                        };
                        tokio::time::sleep(Duration::from_secs(10)).await;
                    }
                    .boxed()
                } else {
                    assert_eq!(req.messages.last().unwrap().text(), "stop and pivot");
                    stream::iter(vec![
                        text("pivoted response"),
                        finish(AgentModelFinishReason::Stop),
                    ])
                    .boxed()
                }
            }
        }

        let live_queue = Arc::new(StdMutex::new(Vec::<String>::new()));
        let live_queue_consumer = live_queue.clone();
        let live_consume = pending_user_message_handler(move || {
            let msg = if live_queue_consumer.lock().unwrap().is_empty() {
                None
            } else {
                Some(live_queue_consumer.lock().unwrap().remove(0))
            };
            async move { msg }
        });

        let mut agent2 = Agent::new(AgentConfig {
            model: Some(Arc::new(SteerableModel {
                calls: AtomicUsize::new(0),
            })),
            consume_pending_user_message: Some(live_consume),
            ..Default::default()
        })
        .unwrap();

        let steer_handle = agent2.steer_handle();
        let live_queue_producer = live_queue.clone();
        agent2.subscribe(move |ev| {
            if let AgentEvent::AssistantTextDelta { text, .. } = ev
                && text == "partial visible"
            {
                live_queue_producer
                    .lock()
                    .unwrap()
                    .push("stop and pivot".into());
                steer_handle.notify_pending_user_message();
            }
        });

        let res2 = agent2.run("Initial question").await;
        assert_eq!(res2.status, AgentRunStatus::Completed);
        assert_eq!(res2.iterations, 2);
        assert_eq!(res2.output_text, "pivoted response");
        // Partial visible text kept, unsigned reasoning dropped!
        assert_eq!(res2.messages[1].text(), "partial visible");
        assert_eq!(res2.messages[1].reasoning_text(), "");
        assert_eq!(res2.messages[2].text(), "stop and pivot");
    }

    #[tokio::test]
    async fn abort_during_retry_backoff_cancels_immediately() {
        let model = ScriptedModel::new(vec![vec![AgentModelEvent::Finish {
            reason: AgentModelFinishReason::Error,
            request_id: None,
            error: Some("Provider returned HTTP 503 Service Unavailable".into()),
            error_class: None,
            error_retryable: Some(true),
        }]]);

        let mut agent = Agent::new(AgentConfig {
            model: Some(model),
            retry_base_delay: Some(Duration::from_secs(10)),
            ..Default::default()
        })
        .unwrap();

        let abort = agent.abort_handle();
        agent.subscribe(move |ev| {
            if let AgentEvent::StatusNotice { metadata, .. } = ev
                && metadata
                    .as_ref()
                    .and_then(|m| m.get("kind"))
                    .and_then(Value::as_str)
                    == Some("provider_error_retry")
            {
                abort.abort();
            }
        });

        let started = Instant::now();
        let res = agent.run("hi").await;
        assert_eq!(res.status, AgentRunStatus::Aborted);
        assert!(started.elapsed() < Duration::from_secs(1));
    }

    #[tokio::test]
    async fn overflow_nothing_to_compact_and_recovery_failed_messages() {
        // 1. Nothing to compact (`prepare_turn` returns unchanged/unshrunk messages).
        let noop_prepare = prepare_turn_handler(|ctx| async move {
            Some(AgentPrepareTurnResult {
                messages: Some(ctx.messages),
                system_prompt: None,
            })
        });
        let model1 = ScriptedModel::new(vec![vec![AgentModelEvent::Finish {
            reason: AgentModelFinishReason::Error,
            request_id: None,
            error: Some("context_length_exceeded".into()),
            error_class: Some(ProviderErrorClass::ContextWindowExceeded),
            error_retryable: Some(false),
        }]]);

        let mut agent1 = Agent::new(AgentConfig {
            model: Some(model1),
            prepare_turn: Some(noop_prepare),
            ..Default::default()
        })
        .unwrap();
        let res1 = agent1.run("too big").await;
        assert_eq!(res1.status, AgentRunStatus::Failed);
        assert!(
            res1.error
                .unwrap()
                .contains(CONTEXT_WINDOW_OVERFLOW_NOTHING_TO_COMPACT_MESSAGE)
        );

        // 2. Second consecutive overflow after compaction fails with `RECOVERY_FAILED`.
        let shrinking_prepare = prepare_turn_handler(|ctx| async move {
            if !ctx.overflow_recovery {
                return None;
            }
            Some(AgentPrepareTurnResult {
                messages: Some(vec![AgentMessage::user("s")]),
                system_prompt: None,
            })
        });
        let model2 = ScriptedModel::new(vec![
            vec![AgentModelEvent::Finish {
                reason: AgentModelFinishReason::Error,
                request_id: None,
                error: Some("overflow 1".into()),
                error_class: Some(ProviderErrorClass::ContextWindowExceeded),
                error_retryable: Some(false),
            }],
            vec![AgentModelEvent::Finish {
                reason: AgentModelFinishReason::Error,
                request_id: None,
                error: Some("overflow 2".into()),
                error_class: Some(ProviderErrorClass::ContextWindowExceeded),
                error_retryable: Some(false),
            }],
        ]);

        let mut agent2 = Agent::new(AgentConfig {
            model: Some(model2),
            prepare_turn: Some(shrinking_prepare),
            ..Default::default()
        })
        .unwrap();
        let res2 = agent2.run("much longer initial input message").await;
        assert_eq!(res2.status, AgentRunStatus::Failed);
        assert!(
            res2.error
                .unwrap()
                .contains(CONTEXT_WINDOW_OVERFLOW_RECOVERY_FAILED_MESSAGE)
        );
    }

    #[tokio::test]
    async fn max_tokens_exhausts_after_three_nudges() {
        let model = ScriptedModel::new(vec![
            vec![text("p1"), finish(AgentModelFinishReason::MaxTokens)],
            vec![text("p2"), finish(AgentModelFinishReason::MaxTokens)],
            vec![text("p3"), finish(AgentModelFinishReason::MaxTokens)],
            vec![text("p4"), finish(AgentModelFinishReason::MaxTokens)],
        ]);
        let mut agent = agent_with(model.clone());
        let res = agent.run("long").await;
        assert_eq!(res.status, AgentRunStatus::Failed);
        assert_eq!(
            res.error.as_deref(),
            Some(MAX_TOKENS_INCOMPLETE_TURN_MESSAGE)
        );
        assert_eq!(res.iterations, 4);
    }
}
