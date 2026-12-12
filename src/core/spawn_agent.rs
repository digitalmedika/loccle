//! One-shot delegation, modeled on Cline's `team/spawn-agent-tool.ts` and
//! `local/spawn-tool.ts`. The child is awaited, not a background teammate.

use super::{
    SessionManifest, SessionManifestStore, SessionStatus, SessionStatusChange, SessionStore,
};
use crate::{
    Agent, AgentConfig, AgentError, AgentEventListener, AgentMessage, AgentRunResult,
    AgentRunStatus, AgentToolContext, FunctionTool, ToolError, ToolExecutionMode, create_tool,
    types::create_uid,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, json};
use std::{io, sync::Arc, time::Duration};

pub const DEFAULT_SPAWN_AGENT_TIMEOUT: Duration = Duration::from_secs(300);

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SpawnAgentInput {
    pub system_prompt: String,
    pub task: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SpawnAgentFinishReason {
    Completed,
    Aborted,
    Error,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SpawnAgentOutput {
    pub text: String,
    pub iterations: u32,
    pub finish_reason: SpawnAgentFinishReason,
    pub usage: SpawnAgentUsage,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SpawnAgentUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
}

#[derive(Debug, Clone)]
pub struct SubAgentStartContext {
    pub sub_agent_id: String,
    pub conversation_id: String,
    pub parent_agent_id: String,
    pub parent_session_id: Option<String>,
    pub input: SpawnAgentInput,
}

#[derive(Debug)]
pub struct SubAgentEndContext<'a> {
    pub start: &'a SubAgentStartContext,
    pub output: Option<&'a SpawnAgentOutput>,
    /// Absent when the child run was dropped on parent cancellation or timeout.
    pub run_result: Option<&'a AgentRunResult>,
    pub error: Option<&'a ToolError>,
}

/// Called once per spawn. The host chooses the model, tools, hooks, policies,
/// and approval handler for the child; none are implicitly copied from the parent.
pub type SpawnAgentConfigProvider = Arc<
    dyn Fn(&SpawnAgentInput, &AgentToolContext) -> Result<AgentConfig, AgentError> + Send + Sync,
>;
pub type SubAgentStartObserver = Arc<dyn Fn(&SubAgentStartContext) + Send + Sync>;
pub type SubAgentEndObserver = Arc<dyn Fn(SubAgentEndContext<'_>) + Send + Sync>;

#[derive(Clone)]
pub struct SpawnAgentOptions {
    pub config_provider: SpawnAgentConfigProvider,
    /// Overrides the child's `AgentConfig::max_iterations` when set.
    pub default_max_iterations: Option<u32>,
    /// Deadline for running the child. Defaults to 300 seconds as in Cline.
    pub timeout: Duration,
    /// Store child transcripts and manifests separately from the parent. The
    /// child conversation ID is also its storage ID. Off by default.
    pub session_store: Option<SessionStore>,
    pub on_sub_agent_event: Option<AgentEventListener>,
    /// Synchronous observer; must not block or panic.
    pub on_sub_agent_start: Option<SubAgentStartObserver>,
    /// Synchronous observer; must not block or panic.
    pub on_sub_agent_end: Option<SubAgentEndObserver>,
}

impl SpawnAgentOptions {
    pub fn new(config: AgentConfig) -> Self {
        Self::with_config_provider(move |_, _| Ok(config.clone()))
    }

    pub fn with_config_provider(
        provider: impl Fn(&SpawnAgentInput, &AgentToolContext) -> Result<AgentConfig, AgentError>
        + Send
        + Sync
        + 'static,
    ) -> Self {
        Self {
            config_provider: Arc::new(provider),
            default_max_iterations: None,
            timeout: DEFAULT_SPAWN_AGENT_TIMEOUT,
            session_store: None,
            on_sub_agent_event: None,
            on_sub_agent_start: None,
            on_sub_agent_end: None,
        }
    }
}

/// Register explicitly on the parent. Each call starts a fresh child conversation
/// with just the delegated task and prompt. Adjacent calls can run concurrently.
/// Child usage is returned in the tool output, not folded into the parent totals.
pub fn spawn_agent_tool(options: SpawnAgentOptions) -> FunctionTool {
    let options = Arc::new(options);
    create_tool(
        "spawn_agent",
        "Spawn a sub-agent with custom instructions for a specialized task. Waits for the sub-agent to finish and returns its result before your next step.",
        json!({
            "type": "object",
            "properties": {
                "systemPrompt": {"type": "string", "description": "System prompt defining the sub-agent's behavior"},
                "task": {"type": "string", "description": "Task for the sub-agent to complete"}
            },
            "required": ["systemPrompt", "task"]
        }),
        move |input, context| {
            let options = options.clone();
            async move { run_child(&options, input, context).await }
        },
    )
    .execution_mode(ToolExecutionMode::Parallel)
    // Enforce the deadline inside the tool so timeout still saves the partial
    // transcript, marks the session terminal, and notifies the end observer.
    .retryable(false)
    .max_retries(0)
    .success_context("Use the sub-agent result to continue the parent task.")
}

async fn run_child(
    options: &SpawnAgentOptions,
    input: SpawnAgentInput,
    context: AgentToolContext,
) -> Result<SpawnAgentOutput, ToolError> {
    if context.is_cancelled() {
        return Err(ToolError::new(
            "Parent run was cancelled before spawning a sub-agent",
        ));
    }
    let mut config = (options.config_provider)(&input, &context).map_err(|e| e.to_string())?;
    let start = SubAgentStartContext {
        sub_agent_id: create_uid("agent"),
        conversation_id: create_uid("conversation"),
        parent_agent_id: context.agent_id.clone(),
        parent_session_id: context.session_id.clone(),
        input,
    };
    config.agent_id = Some(start.sub_agent_id.clone());
    config.conversation_id = Some(start.conversation_id.clone());
    config.parent_agent_id = Some(start.parent_agent_id.clone());
    config.session_id = start.parent_session_id.clone();
    config.agent_role = Some("subagent".into());
    config.system_prompt = Some(start.input.system_prompt.trim().into());
    config.initial_messages.clear();
    config.consume_pending_user_message = None;
    config.cwd = config.cwd.or_else(|| context.cwd.clone());
    config.max_iterations = options.default_max_iterations.or(config.max_iterations);

    let manifest = options
        .session_store
        .as_ref()
        .map(|_| child_manifest(&start, &config));
    let mut child = Agent::new(config).map_err(|e| e.to_string())?;
    if let Some(listener) = &options.on_sub_agent_event {
        let listener = listener.clone();
        child.subscribe(move |event| listener(event));
    }
    let persistence = options
        .session_store
        .as_ref()
        .zip(manifest)
        .map(|(store, manifest)| ChildSession::start(store, manifest))
        .transpose()?;
    if let Some(observer) = &options.on_sub_agent_start {
        observer(&start);
    }

    // The run future lives inside this call. Dropping it stops even a child
    // waiting in a hook or tool that does not listen for cancellation.
    let terminal = tokio::select! {
        biased;
        _ = context.cancelled() => Ok(None),
        _ = tokio::time::sleep(options.timeout) => Err(ToolError::new(format!(
            "Sub-agent timed out after {}ms", options.timeout.as_millis()
        ))),
        result = child.run(start.input.task.as_str()) => Ok(Some(result)),
    };
    if !matches!(terminal, Ok(Some(_))) {
        // Also signal any work started by child tools that uses the run token.
        child.abort();
    }

    let (run_result, mut output) = match terminal {
        Ok(Some(result)) => {
            let output = SpawnAgentOutput {
                text: result.error.as_ref().unwrap_or(&result.output_text).clone(),
                iterations: result.iterations,
                finish_reason: match result.status {
                    AgentRunStatus::Completed => SpawnAgentFinishReason::Completed,
                    AgentRunStatus::Aborted => SpawnAgentFinishReason::Aborted,
                    _ => SpawnAgentFinishReason::Error,
                },
                usage: SpawnAgentUsage {
                    input_tokens: result.usage.input_tokens,
                    output_tokens: result.usage.output_tokens,
                },
            };
            (Some(result), Ok(output))
        }
        Ok(None) => {
            let snapshot = child.snapshot();
            (
                None,
                Ok(SpawnAgentOutput {
                    text: String::new(),
                    iterations: snapshot.iteration,
                    finish_reason: SpawnAgentFinishReason::Aborted,
                    usage: SpawnAgentUsage {
                        input_tokens: snapshot.usage.input_tokens,
                        output_tokens: snapshot.usage.output_tokens,
                    },
                }),
            )
        }
        Err(error) => (None, Err(error)),
    };

    if let Some(session) = persistence {
        let status = match output.as_ref().map(|result| result.finish_reason) {
            Ok(SpawnAgentFinishReason::Completed) => SessionStatus::Completed,
            Ok(SpawnAgentFinishReason::Aborted) => SessionStatus::Cancelled,
            _ => SessionStatus::Failed,
        };
        let saved = session.finish(child.messages(), status);
        if output.is_ok()
            && let Err(error) = saved
        {
            output = Err(ToolError::new(format!(
                "Failed to save sub-agent session: {error}"
            )));
        }
    }
    if let Some(observer) = &options.on_sub_agent_end {
        observer(SubAgentEndContext {
            start: &start,
            output: output.as_ref().ok(),
            run_result: run_result.as_ref(),
            error: output.as_ref().err(),
        });
    }
    output
}

struct ChildSession<'a> {
    store: &'a SessionStore,
    manifests: SessionManifestStore,
    id: String,
}

fn child_manifest(start: &SubAgentStartContext, config: &AgentConfig) -> SessionManifest {
    let id = &start.conversation_id;
    let now = super::now_millis();
    let metadata = Map::from_iter([
        ("prompt".into(), json!(start.input.task)),
        (
            "subagent".into(),
            json!({
                "agentId": start.sub_agent_id,
                "parentAgentId": start.parent_agent_id,
                "parentSessionId": start.parent_session_id,
                "conversationId": id,
            }),
        ),
    ]);
    // No provider credentials or runtime options are persisted.
    SessionManifest {
        version: 1,
        session_id: id.clone(),
        pid: std::process::id(),
        started_at: now,
        ended_at: None,
        exit_code: None,
        status: SessionStatus::Running,
        status_lock: 0,
        provider: (!config.provider_id.is_empty()).then(|| config.provider_id.clone()),
        model: (!config.model_id.is_empty()).then(|| config.model_id.clone()),
        cwd: config.cwd.clone(),
        workspace_root: config.cwd.clone(),
        messages_path: Some(format!("session-{id}.json")),
        metadata,
        updated_at: now,
    }
}

impl<'a> ChildSession<'a> {
    fn start(store: &'a SessionStore, manifest: SessionManifest) -> io::Result<Self> {
        let id = manifest.session_id.clone();
        let manifests = SessionManifestStore::from_store(store);
        store.create(&id)?;
        if let Err(error) = manifests.create(manifest) {
            let _ = store.delete(&id);
            return Err(error);
        }
        Ok(Self {
            store,
            manifests,
            id,
        })
    }

    fn finish(self, messages: &[AgentMessage], status: SessionStatus) -> io::Result<()> {
        let saved = self.store.save(&self.id, messages);
        let status = if saved.is_err() {
            SessionStatus::Failed
        } else {
            status
        };
        let change = SessionStatusChange::new(status)
            .with_ended_at(super::now_millis())
            .with_exit_code(i32::from(status != SessionStatus::Completed));
        let updated = self.manifests.update(&self.id, 0, change);
        saved?;
        if !updated?.updated {
            return Err(io::Error::other(
                "sub-agent session changed during delegated run",
            ));
        }
        Ok(())
    }
}
