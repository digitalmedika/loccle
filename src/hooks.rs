//! Lifecycle hooks, plugins, `prepare_turn`, and tool approval/policy contracts
//! (equivalent to `AgentRuntimeHooks`, `AgentRuntimePlugin`, `prepareTurn`, and
//! `ToolPolicy` in `@cline/shared` and `@cline/agents`).

use std::collections::HashMap;
use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;

use crate::error::AgentError;
use crate::tool::AgentTool;
use crate::types::{
    AgentEvent, AgentMessage, AgentModelFinishReason, AgentModelRequest, AgentRunResult,
    AgentRuntimeStateSnapshot, AgentToolCallPart, AgentToolDefinition, AgentToolResult,
    ModelInfoRef,
};

// =============================================================================
// Tool Policy & Approval (equivalent to `@cline/shared/src/llms/tools.ts`)
// =============================================================================

/// Model-facing reason sent when a client/user rejects a tool approval prompt.
pub const USER_REJECTED_TOOL_REASON: &str =
    "This tool call was rejected by the user and not executed.";

/// Guidance appended to every rejected tool approval reason so the model treats
/// the rejection as deliberate rather than retrying it as a tool/system failure.
pub const TOOL_REJECTION_SUFFIX: &str =
    "NOT a tool or system failure. Clarify with user before proceeding.";

/// Execution and approval policy for a tool (or `"*"` wildcard).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolPolicy {
    /// Whether the tool may be executed at all (`true` by default when `None`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    /// Whether the tool may execute without requesting approval (`true` by default when `None`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_approve: Option<bool>,
}

impl ToolPolicy {
    pub fn disabled() -> Self {
        Self {
            enabled: Some(false),
            auto_approve: None,
        }
    }

    pub fn require_approval() -> Self {
        Self {
            enabled: None,
            auto_approve: Some(false),
        }
    }

    pub fn auto_approved() -> Self {
        Self {
            enabled: Some(true),
            auto_approve: Some(true),
        }
    }

    /// Overlay `other` on top of `self` (matching JS object spread `{ ...self, ...other }`).
    pub fn merge(self, other: ToolPolicy) -> Self {
        Self {
            enabled: other.enabled.or(self.enabled),
            auto_approve: other.auto_approve.or(self.auto_approve),
        }
    }
}

/// Resolve the effective `ToolPolicy` for `tool_name`, combining any `"*"` wildcard,
/// tool-specific policy, and `policy_dependencies` restrictions (matching Cline's `resolveToolPolicy`).
pub fn resolve_tool_policy(
    tool_name: &str,
    policies: Option<&HashMap<String, ToolPolicy>>,
    dependencies: &[String],
) -> ToolPolicy {
    let Some(policies) = policies else {
        return ToolPolicy::default();
    };
    let wildcard = policies.get("*").copied().unwrap_or_default();
    let mut policy = wildcard;
    if let Some(specific) = policies.get(tool_name).copied() {
        policy = policy.merge(specific);
    }
    for dep_name in dependencies {
        let mut dep_policy = wildcard;
        if let Some(specific) = policies.get(dep_name.as_str()).copied() {
            dep_policy = dep_policy.merge(specific);
        }
        if dep_policy.enabled == Some(false) {
            policy.enabled = Some(false);
        }
        if dep_policy.auto_approve == Some(false) {
            policy.auto_approve = Some(false);
        }
    }
    policy
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolApprovalRequest {
    pub session_id: String,
    pub agent_id: String,
    pub conversation_id: String,
    pub iteration: u32,
    pub tool_call_id: String,
    pub tool_name: String,
    pub input: Value,
    pub policy: ToolPolicy,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolApprovalResult {
    pub approved: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

impl ToolApprovalResult {
    pub fn approve() -> Self {
        Self {
            approved: true,
            reason: None,
        }
    }

    pub fn reject(reason: impl Into<String>) -> Self {
        Self {
            approved: false,
            reason: Some(reason.into()),
        }
    }
}

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

pub type ToolApprovalHandler = Arc<
    dyn Fn(ToolApprovalRequest) -> BoxFuture<'static, Result<ToolApprovalResult, String>>
        + Send
        + Sync,
>;

/// Build a [`ToolApprovalHandler`] from an async closure returning `ToolApprovalResult`.
pub fn approval_handler<F, Fut>(handler: F) -> ToolApprovalHandler
where
    F: Fn(ToolApprovalRequest) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = ToolApprovalResult> + Send + 'static,
{
    Arc::new(move |req| {
        let fut = handler(req);
        Box::pin(async move { Ok(fut.await) })
    })
}

/// Build a fallible [`ToolApprovalHandler`] from an async closure returning `Result<ToolApprovalResult, E>`.
pub fn try_approval_handler<F, Fut, E>(handler: F) -> ToolApprovalHandler
where
    F: Fn(ToolApprovalRequest) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = Result<ToolApprovalResult, E>> + Send + 'static,
    E: fmt::Display + Send + 'static,
{
    Arc::new(move |req| {
        let fut = handler(req);
        Box::pin(async move { fut.await.map_err(|e| e.to_string()) })
    })
}

// =============================================================================
// Turn preparation (`prepareTurn`)
// =============================================================================

pub type StatusNoticeEmitter = Arc<dyn Fn(String, Option<Map<String, Value>>) + Send + Sync>;

/// Context passed to `prepare_turn` before each model request.
#[derive(Clone)]
pub struct AgentPrepareTurnContext {
    pub agent_id: String,
    pub conversation_id: Option<String>,
    pub parent_agent_id: Option<String>,
    pub iteration: u32,
    pub messages: Vec<AgentMessage>,
    pub system_prompt: Option<String>,
    pub tools: Vec<AgentToolDefinition>,
    pub model: Option<ModelInfoRef>,
    pub cancellation_token: CancellationToken,
    /// Set when the previous model request exceeded the context window (Stage 4).
    pub overflow_recovery: bool,
    /// Provider-reported input token count from the previous request in this run, when available.
    pub previous_request_input_tokens: Option<u64>,
    emit_status_notice_fn: Option<StatusNoticeEmitter>,
}

impl fmt::Debug for AgentPrepareTurnContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AgentPrepareTurnContext")
            .field("agent_id", &self.agent_id)
            .field("conversation_id", &self.conversation_id)
            .field("iteration", &self.iteration)
            .field("overflow_recovery", &self.overflow_recovery)
            .field(
                "previous_request_input_tokens",
                &self.previous_request_input_tokens,
            )
            .finish()
    }
}

impl AgentPrepareTurnContext {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        agent_id: String,
        conversation_id: Option<String>,
        parent_agent_id: Option<String>,
        iteration: u32,
        messages: Vec<AgentMessage>,
        system_prompt: Option<String>,
        tools: Vec<AgentToolDefinition>,
        model: Option<ModelInfoRef>,
        cancellation_token: CancellationToken,
        overflow_recovery: bool,
        previous_request_input_tokens: Option<u64>,
        emit_status_notice_fn: Option<StatusNoticeEmitter>,
    ) -> Self {
        Self {
            agent_id,
            conversation_id,
            parent_agent_id,
            iteration,
            messages,
            system_prompt,
            tools,
            model,
            cancellation_token,
            overflow_recovery,
            previous_request_input_tokens,
            emit_status_notice_fn,
        }
    }

    /// Emit an `AgentEvent::StatusNotice` event (e.g. compaction progress).
    pub fn emit_status_notice(
        &self,
        message: impl Into<String>,
        metadata: Option<Map<String, Value>>,
    ) {
        if let Some(emitter) = &self.emit_status_notice_fn {
            emitter(message.into(), metadata);
        }
    }
}

/// Projected messages and/or system prompt returned by `prepare_turn`.
///
/// Returned fields affect only the current provider request; canonical saved
/// history (`Agent::messages` and `AgentRunResult::messages`) is never overwritten.
#[derive(Debug, Clone, Default)]
pub struct AgentPrepareTurnResult {
    pub messages: Option<Vec<AgentMessage>>,
    pub system_prompt: Option<String>,
}

pub type PrepareTurnHandler = Arc<
    dyn Fn(AgentPrepareTurnContext) -> BoxFuture<'static, Option<AgentPrepareTurnResult>>
        + Send
        + Sync,
>;

/// Wrap an async closure into a [`PrepareTurnHandler`] for `AgentConfig::prepare_turn`.
pub fn prepare_turn_handler<F, Fut>(handler: F) -> PrepareTurnHandler
where
    F: Fn(AgentPrepareTurnContext) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = Option<AgentPrepareTurnResult>> + Send + 'static,
{
    Arc::new(move |ctx| Box::pin(handler(ctx)))
}

// =============================================================================
// User Steering (`consumePendingUserMessage`)
// =============================================================================

pub type ConsumePendingUserMessageHandler =
    Arc<dyn Fn() -> BoxFuture<'static, Option<String>> + Send + Sync>;

/// Wrap an async closure into a [`ConsumePendingUserMessageHandler`] for
/// `AgentConfig::consume_pending_user_message`.
pub fn pending_user_message_handler<F, Fut>(handler: F) -> ConsumePendingUserMessageHandler
where
    F: Fn() -> Fut + Send + Sync + 'static,
    Fut: Future<Output = Option<String>> + Send + 'static,
{
    Arc::new(move || Box::pin(handler()))
}

// =============================================================================
// Runtime Hook Contexts & Results
// =============================================================================

#[derive(Debug, Clone, Default)]
pub struct AgentStopControl {
    pub stop: bool,
    pub reason: Option<String>,
}

impl AgentStopControl {
    pub fn stop(reason: Option<impl Into<String>>) -> Self {
        Self {
            stop: true,
            reason: reason.map(Into::into),
        }
    }
}

#[derive(Debug, Clone)]
pub struct AgentRunLifecycleContext {
    pub snapshot: AgentRuntimeStateSnapshot,
}

#[derive(Debug, Clone, Default)]
pub struct AgentRunStartResult {
    pub stop: bool,
    pub reason: Option<String>,
    /// Context block injected as `<hook_context source="RunStart">` after the run's input messages.
    pub append_context: Option<String>,
}

impl AgentRunStartResult {
    pub fn stop(reason: Option<impl Into<String>>) -> Self {
        Self {
            stop: true,
            reason: reason.map(Into::into),
            append_context: None,
        }
    }

    pub fn with_context(context: impl Into<String>) -> Self {
        Self {
            stop: false,
            reason: None,
            append_context: Some(context.into()),
        }
    }
}

#[derive(Debug, Clone)]
pub struct AgentAfterRunContext {
    pub snapshot: AgentRuntimeStateSnapshot,
    pub result: AgentRunResult,
}

#[derive(Debug, Clone)]
pub struct AgentBeforeModelContext {
    pub snapshot: AgentRuntimeStateSnapshot,
    pub request: AgentModelRequest,
}

#[derive(Debug, Clone, Default)]
pub struct AgentBeforeModelResult {
    pub stop: bool,
    pub reason: Option<String>,
    pub messages: Option<Vec<AgentMessage>>,
    pub tools: Option<Vec<AgentToolDefinition>>,
    pub options: Option<Map<String, Value>>,
}

impl AgentBeforeModelResult {
    pub fn stop(reason: Option<impl Into<String>>) -> Self {
        Self {
            stop: true,
            reason: reason.map(Into::into),
            ..Default::default()
        }
    }
}

#[derive(Debug, Clone)]
pub struct AgentAfterModelContext {
    pub snapshot: AgentRuntimeStateSnapshot,
    pub assistant_message: AgentMessage,
    pub finish_reason: AgentModelFinishReason,
    /// HTTP `X-Request-ID` when exposed by the model adapter.
    pub request_id: Option<String>,
}

#[derive(Clone)]
pub struct AgentBeforeToolContext {
    pub snapshot: AgentRuntimeStateSnapshot,
    pub tool: Arc<dyn AgentTool>,
    pub tool_call: AgentToolCallPart,
    pub input: Value,
}

impl fmt::Debug for AgentBeforeToolContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AgentBeforeToolContext")
            .field("tool", &self.tool.name())
            .field("tool_call", &self.tool_call)
            .field("input", &self.input)
            .finish()
    }
}

#[derive(Debug, Clone, Default)]
pub struct AgentBeforeToolResult {
    pub skip: bool,
    pub stop: bool,
    pub reason: Option<String>,
    pub input: Option<Value>,
    pub policy: Option<ToolPolicy>,
    /// Context block injected as `<hook_context source="PreToolUse" ...>` after this turn's tool results.
    pub append_context: Option<String>,
}

impl AgentBeforeToolResult {
    pub fn skip(reason: Option<impl Into<String>>) -> Self {
        Self {
            skip: true,
            reason: reason.map(Into::into),
            ..Default::default()
        }
    }

    pub fn stop(reason: Option<impl Into<String>>) -> Self {
        Self {
            stop: true,
            reason: reason.map(Into::into),
            ..Default::default()
        }
    }
}

#[derive(Clone)]
pub struct AgentAfterToolContext {
    pub snapshot: AgentRuntimeStateSnapshot,
    pub tool: Arc<dyn AgentTool>,
    pub tool_call: AgentToolCallPart,
    pub input: Value,
    pub result: AgentToolResult,
    /// Start timestamp in Unix epoch milliseconds.
    pub started_at_ms: u64,
    /// End timestamp in Unix epoch milliseconds.
    pub ended_at_ms: u64,
    pub duration_ms: u64,
}

impl fmt::Debug for AgentAfterToolContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AgentAfterToolContext")
            .field("tool", &self.tool.name())
            .field("tool_call", &self.tool_call)
            .field("result", &self.result)
            .field("duration_ms", &self.duration_ms)
            .finish()
    }
}

#[derive(Debug, Clone, Default)]
pub struct AgentAfterToolResult {
    pub stop: bool,
    pub reason: Option<String>,
    pub result: Option<AgentToolResult>,
    /// Context block injected as `<hook_context source="PostToolUse" ...>` after this turn's tool results.
    pub append_context: Option<String>,
}

impl AgentAfterToolResult {
    pub fn stop(reason: Option<impl Into<String>>) -> Self {
        Self {
            stop: true,
            reason: reason.map(Into::into),
            ..Default::default()
        }
    }
}

// =============================================================================
// 7-Callback Hook Bag (`AgentRuntimeHooks`)
// =============================================================================

pub type BeforeRunHook = Arc<
    dyn Fn(AgentRunLifecycleContext) -> BoxFuture<'static, Option<AgentRunStartResult>>
        + Send
        + Sync,
>;
pub type AfterRunHook = Arc<dyn Fn(AgentAfterRunContext) -> BoxFuture<'static, ()> + Send + Sync>;
pub type BeforeModelHook = Arc<
    dyn Fn(AgentBeforeModelContext) -> BoxFuture<'static, Option<AgentBeforeModelResult>>
        + Send
        + Sync,
>;
pub type AfterModelHook = Arc<
    dyn Fn(AgentAfterModelContext) -> BoxFuture<'static, Option<AgentStopControl>> + Send + Sync,
>;
pub type BeforeToolHook = Arc<
    dyn Fn(AgentBeforeToolContext) -> BoxFuture<'static, Option<AgentBeforeToolResult>>
        + Send
        + Sync,
>;
pub type AfterToolHook = Arc<
    dyn Fn(AgentAfterToolContext) -> BoxFuture<'static, Option<AgentAfterToolResult>> + Send + Sync,
>;
pub type OnEventHook = Arc<dyn Fn(AgentEvent) -> BoxFuture<'static, ()> + Send + Sync>;

/// 7-callback lifecycle hook bag consumed by `Agent` (equivalent to `AgentRuntimeHooks` in Cline).
///
/// Any hook returning `stop: true` halts the run cleanly with `AgentRunStatus::Aborted`.
#[derive(Clone, Default)]
pub struct AgentRuntimeHooks {
    pub before_run: Option<BeforeRunHook>,
    pub after_run: Option<AfterRunHook>,
    pub before_model: Option<BeforeModelHook>,
    pub after_model: Option<AfterModelHook>,
    pub before_tool: Option<BeforeToolHook>,
    pub after_tool: Option<AfterToolHook>,
    pub on_event: Option<OnEventHook>,
}

impl AgentRuntimeHooks {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn on_before_run<F, Fut>(mut self, hook: F) -> Self
    where
        F: Fn(AgentRunLifecycleContext) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Option<AgentRunStartResult>> + Send + 'static,
    {
        self.before_run = Some(Arc::new(move |ctx| Box::pin(hook(ctx))));
        self
    }

    pub fn on_after_run<F, Fut>(mut self, hook: F) -> Self
    where
        F: Fn(AgentAfterRunContext) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = ()> + Send + 'static,
    {
        self.after_run = Some(Arc::new(move |ctx| Box::pin(hook(ctx))));
        self
    }

    pub fn on_before_model<F, Fut>(mut self, hook: F) -> Self
    where
        F: Fn(AgentBeforeModelContext) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Option<AgentBeforeModelResult>> + Send + 'static,
    {
        self.before_model = Some(Arc::new(move |ctx| Box::pin(hook(ctx))));
        self
    }

    pub fn on_after_model<F, Fut>(mut self, hook: F) -> Self
    where
        F: Fn(AgentAfterModelContext) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Option<AgentStopControl>> + Send + 'static,
    {
        self.after_model = Some(Arc::new(move |ctx| Box::pin(hook(ctx))));
        self
    }

    pub fn on_before_tool<F, Fut>(mut self, hook: F) -> Self
    where
        F: Fn(AgentBeforeToolContext) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Option<AgentBeforeToolResult>> + Send + 'static,
    {
        self.before_tool = Some(Arc::new(move |ctx| Box::pin(hook(ctx))));
        self
    }

    pub fn on_after_tool<F, Fut>(mut self, hook: F) -> Self
    where
        F: Fn(AgentAfterToolContext) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Option<AgentAfterToolResult>> + Send + 'static,
    {
        self.after_tool = Some(Arc::new(move |ctx| Box::pin(hook(ctx))));
        self
    }

    pub fn on_event<F, Fut>(mut self, hook: F) -> Self
    where
        F: Fn(AgentEvent) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = ()> + Send + 'static,
    {
        self.on_event = Some(Arc::new(move |ev| Box::pin(hook(ev))));
        self
    }
}

// =============================================================================
// Plugins (`AgentRuntimePlugin`)
// =============================================================================

#[derive(Debug, Clone)]
pub struct AgentRuntimePluginContext {
    pub agent_id: String,
    pub agent_role: Option<String>,
    pub system_prompt: Option<String>,
}

#[derive(Clone, Default)]
pub struct AgentRuntimePluginSetup {
    pub tools: Vec<Arc<dyn AgentTool>>,
    pub hooks: Option<AgentRuntimeHooks>,
}

impl AgentRuntimePluginSetup {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_tools(mut self, tools: Vec<Arc<dyn AgentTool>>) -> Self {
        self.tools = tools;
        self
    }

    pub fn with_hooks(mut self, hooks: AgentRuntimeHooks) -> Self {
        self.hooks = Some(hooks);
        self
    }
}

/// Plugin contract contributing tools and/or lifecycle hooks at initialization time
/// (equivalent to `AgentRuntimePlugin` in `@cline/shared`).
#[async_trait]
pub trait AgentRuntimePlugin: Send + Sync {
    fn name(&self) -> &str;

    async fn setup(
        &self,
        context: AgentRuntimePluginContext,
    ) -> Result<Option<AgentRuntimePluginSetup>, AgentError> {
        let _ = context;
        Ok(None)
    }
}

type BoxedPluginSetup = Arc<
    dyn Fn(
            AgentRuntimePluginContext,
        ) -> BoxFuture<'static, Result<Option<AgentRuntimePluginSetup>, AgentError>>
        + Send
        + Sync,
>;

/// Closure-backed [`AgentRuntimePlugin`] created via [`create_plugin`].
#[derive(Clone)]
pub struct FunctionPlugin {
    name: String,
    setup_fn: BoxedPluginSetup,
}

impl FunctionPlugin {
    pub fn arced(self) -> Arc<dyn AgentRuntimePlugin> {
        Arc::new(self)
    }
}

#[async_trait]
impl AgentRuntimePlugin for FunctionPlugin {
    fn name(&self) -> &str {
        &self.name
    }

    async fn setup(
        &self,
        context: AgentRuntimePluginContext,
    ) -> Result<Option<AgentRuntimePluginSetup>, AgentError> {
        (self.setup_fn)(context).await
    }
}

impl From<FunctionPlugin> for Arc<dyn AgentRuntimePlugin> {
    fn from(plugin: FunctionPlugin) -> Self {
        Arc::new(plugin)
    }
}

/// Build an [`AgentRuntimePlugin`] from an async setup closure.
pub fn create_plugin<F, Fut>(name: impl Into<String>, setup: F) -> FunctionPlugin
where
    F: Fn(AgentRuntimePluginContext) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = AgentRuntimePluginSetup> + Send + 'static,
{
    let setup = Arc::new(setup);
    FunctionPlugin {
        name: name.into(),
        setup_fn: Arc::new(move |ctx| {
            let setup = setup.clone();
            Box::pin(async move { Ok(Some(setup(ctx).await)) })
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_wildcard_specific_and_dependency_policies() {
        let mut policies = HashMap::new();
        policies.insert("*".into(), ToolPolicy::auto_approved());
        policies.insert("bash".into(), ToolPolicy::require_approval());
        policies.insert("rm".into(), ToolPolicy::disabled());

        // Wildcard applies to unlisted tools.
        assert_eq!(
            resolve_tool_policy("read_file", Some(&policies), &[]),
            ToolPolicy {
                enabled: Some(true),
                auto_approve: Some(true),
            }
        );

        // Specific tool overrides wildcard.
        assert_eq!(
            resolve_tool_policy("bash", Some(&policies), &[]),
            ToolPolicy {
                enabled: Some(true),
                auto_approve: Some(false),
            }
        );

        // Dependency restriction propagates `auto_approve = false` and `enabled = false`.
        assert_eq!(
            resolve_tool_policy("deploy", Some(&policies), &["bash".into()]),
            ToolPolicy {
                enabled: Some(true),
                auto_approve: Some(false),
            }
        );
        assert_eq!(
            resolve_tool_policy("cleanup", Some(&policies), &["rm".into()]),
            ToolPolicy {
                enabled: Some(false),
                auto_approve: Some(true),
            }
        );
    }
}
