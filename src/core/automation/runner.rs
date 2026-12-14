//! Headless trigger-agnostic automation runner (`CronRunner`, equivalent to `cron/runner/cron-runner.ts`).
//!
//! Polls `CronStore`, renews active leases before claiming new work (sleep-safe),
//! materializes due specs, enforces concurrency limits, executes runs via
//! [`AutomationRuntimeHandler`], and writes derived Markdown reports.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use serde_json::{Map, Value, json};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use crate::agent::{Agent, AgentConfig};
use crate::core::{ManagedSession, SessionManifestStore, SessionStatusChange, SessionStore};
use crate::hooks::{AgentRuntimeHooks, ToolPolicy};
use crate::types::{AgentEvent, AgentMessagePart, AgentRunStatus, AgentUsage, CompletionPolicy};

use super::materializer::CronMaterializer;
use super::report_writer::{CronRunReportData, CronRunReportToolCall, write_cron_run_report};
use super::store::CronStore;
use super::types::{
    AutomationError, AutomationResult, AutomationRunStatus, AutomationRunTriggerKind,
    ClaimRunsOptions, ClaimedCronRun, CronEventLogRecord, CronRunRecord, CronSpecMode,
    CronSpecRecord, CronSpecsLocation, generate_id, millis_to_iso, now_epoch_ms, now_iso,
};

pub const DEFAULT_POLL_INTERVAL_MS: u64 = 15_000;
pub const MIN_POLL_INTERVAL_MS: u64 = 2_000;
pub const DEFAULT_CLAIM_LEASE_SECONDS: u64 = 90;
pub const MIN_CLAIM_LEASE_SECONDS: u64 = 5;
pub const DEFAULT_GLOBAL_MAX_CONCURRENCY: usize = 10;

/// Session metadata keys written onto automation sessions so clients can group
/// runs by schedule (mirrors `RUN_SESSION_METADATA_KEYS` in Cline's `cron-runner.ts`).
pub const SESSION_META_SCHEDULE_ID: &str = "scheduleId";
pub const SESSION_META_SCHEDULE_NAME: &str = "scheduleName";
pub const SESSION_META_SCHEDULE_EXECUTION_ID: &str = "scheduleExecutionId";
pub const SESSION_META_SCHEDULE_RUN_NUMBER: &str = "scheduleRunNumber";
pub const SESSION_META_HISTORY_ORIGIN: &str = "sessionHistoryOrigin";

/// Build the session provenance metadata attached to an automation run's session.
pub fn build_run_session_metadata(
    spec: &CronSpecRecord,
    run: &CronRunRecord,
    run_number: Option<u64>,
) -> Map<String, Value> {
    let mut map = Map::new();
    map.insert(
        SESSION_META_SCHEDULE_ID.into(),
        Value::String(spec.external_id.clone()),
    );
    map.insert(
        SESSION_META_SCHEDULE_NAME.into(),
        Value::String(spec.title.clone()),
    );
    map.insert(
        SESSION_META_SCHEDULE_EXECUTION_ID.into(),
        Value::String(run.run_id.clone()),
    );
    if let Some(num) = run_number {
        map.insert(SESSION_META_SCHEDULE_RUN_NUMBER.into(), json!(num));
    }
    map.insert(
        SESSION_META_HISTORY_ORIGIN.into(),
        json!({
            "mode": "automation",
            "trigger": spec.source.as_deref().unwrap_or("user"),
        }),
    );
    map
}

/// Build headless `ToolPolicy` map for an automation run (matches `buildToolPolicies` in Cline):
/// - `auto_approve = true` for permitted tools
/// - If `spec.tools` is specified, disables `"*"` wildcard and enables only the listed tools
/// - Always disables interactive `ask_question` / `ask_followup_question`
/// - Enables `submit_and_exit` in `yolo` mode
pub fn build_headless_tool_policies(
    spec: &CronSpecRecord,
    mode: CronSpecMode,
) -> HashMap<String, ToolPolicy> {
    let mut policies = HashMap::new();
    match &spec.tools {
        None => {
            policies.insert(
                "*".into(),
                ToolPolicy {
                    enabled: None,
                    auto_approve: Some(true),
                },
            );
        }
        Some(tools) => {
            policies.insert(
                "*".into(),
                ToolPolicy {
                    enabled: Some(false),
                    auto_approve: Some(true),
                },
            );
            for tool in tools {
                policies.insert(tool.clone(), ToolPolicy::auto_approved());
            }
        }
    }
    // Scheduled runs are headless and cannot wait for human clarification.
    let disabled_ask = ToolPolicy {
        enabled: Some(false),
        auto_approve: Some(true),
    };
    policies.insert("ask_question".into(), disabled_ask);
    policies.insert("ask_followup_question".into(), disabled_ask);

    if mode == CronSpecMode::Yolo {
        policies.insert("submit_and_exit".into(), ToolPolicy::auto_approved());
    }
    policies
}

/// Build optional `# Notes Directory` system prompt guidance matching Cline's `buildNotesSystemPromptSection`.
pub fn build_notes_system_prompt_section(notes_directory: Option<&str>) -> Option<String> {
    let trimmed = notes_directory.map(str::trim).filter(|s| !s.is_empty())?;
    Some(format!(
        "# Notes Directory\nUse {trimmed} for durable notes related to this automation.\nBefore starting, inspect relevant existing notes there when useful. During or after the run, write concise notes there when they would help future runs continue with context."
    ))
}

/// Assemble the prompt passed to the agent, appending structured `<trigger_event>` context
/// when triggered by an automation event.
pub fn build_automation_prompt(
    spec: &CronSpecRecord,
    trigger_event: Option<&CronEventLogRecord>,
) -> String {
    let base = spec.prompt.as_deref().unwrap_or("").trim().to_string();
    let Some(ev) = trigger_event else {
        return base;
    };
    let ev_json = serde_json::to_string_pretty(&json!({
        "eventId": ev.event_id,
        "eventType": ev.event_type,
        "source": ev.source,
        "subject": ev.subject,
        "occurredAt": ev.occurred_at,
        "workspaceRoot": ev.workspace_root,
        "dedupeKey": ev.dedupe_key,
        "attributes": ev.attributes,
        "payload": ev.payload,
    }))
    .unwrap_or_default();
    format!("{base}\n\n<trigger_event>\n{ev_json}\n</trigger_event>")
}

/// Context passed into [`AutomationRuntimeHandler::execute_run`].
#[derive(Debug, Clone)]
pub struct AutomationRunRequest {
    pub spec: CronSpecRecord,
    pub run: CronRunRecord,
    pub workspace_root: PathBuf,
    pub prompt: String,
    pub system_prompt: Option<String>,
    pub mode: CronSpecMode,
    pub tool_policies: HashMap<String, ToolPolicy>,
    pub session_metadata: Map<String, Value>,
    pub trigger_event: Option<CronEventLogRecord>,
}

/// Result returned by [`AutomationRuntimeHandler::execute_run`].
#[derive(Debug, Clone, Default)]
pub struct AutomationRunTurnResult {
    pub session_id: String,
    pub output_text: String,
    pub usage: Option<AgentUsage>,
    pub tool_calls: Vec<CronRunReportToolCall>,
    pub error: Option<String>,
}

/// Host execution callback invoked by [`CronRunner`] for each claimed run.
#[async_trait]
pub trait AutomationRuntimeHandler: Send + Sync {
    async fn execute_run(
        &self,
        request: AutomationRunRequest,
        cancel: CancellationToken,
    ) -> Result<AutomationRunTurnResult, String>;
}

/// Function type that constructs an [`AgentConfig`] for an automation run.
pub type AgentConfigFactory =
    Arc<dyn Fn(&AutomationRunRequest) -> Result<AgentConfig, String> + Send + Sync>;

/// Built-in local in-process [`AutomationRuntimeHandler`] backed by Loccle's `Agent` / `ManagedSession`.
#[derive(Clone)]
pub struct LocalAutomationRuntimeHandler {
    config_factory: AgentConfigFactory,
    session_store: Option<SessionStore>,
}

impl LocalAutomationRuntimeHandler {
    /// Execute each automation run with an [`AgentConfig`] built by `config_factory`.
    /// When `session_store` is supplied, each run is persisted via [`ManagedSession`] with
    /// schedule provenance metadata stamped into its manifest.
    pub fn new(
        config_factory: impl Fn(&AutomationRunRequest) -> Result<AgentConfig, String>
        + Send
        + Sync
        + 'static,
        session_store: Option<SessionStore>,
    ) -> Self {
        Self {
            config_factory: Arc::new(config_factory),
            session_store,
        }
    }

    /// Execute each automation run by cloning a base [`AgentConfig`] template.
    pub fn from_config(base: AgentConfig, session_store: Option<SessionStore>) -> Self {
        Self::new(move |_| Ok(base.clone()), session_store)
    }
}

#[async_trait]
impl AutomationRuntimeHandler for LocalAutomationRuntimeHandler {
    async fn execute_run(
        &self,
        request: AutomationRunRequest,
        cancel: CancellationToken,
    ) -> Result<AutomationRunTurnResult, String> {
        let mut config = (self.config_factory)(&request)?;
        if config.cwd.is_none() {
            config.cwd = Some(request.workspace_root.clone());
        }
        if let Some(provider_id) = &request.spec.provider_id {
            if config.model.is_none() {
                config.provider_id = provider_id.clone();
            }
        }
        if let Some(model_id) = &request.spec.model_id {
            if config.model.is_none() {
                config.model_id = model_id.clone();
            }
        }
        if let Some(max_iters) = request.spec.max_iterations {
            config.max_iterations = Some(max_iters);
        }
        if let Some(sp) = &request.system_prompt {
            config.system_prompt = Some(match &config.system_prompt {
                Some(existing) if !existing.trim().is_empty() => format!("{existing}\n\n{sp}"),
                _ => sp.clone(),
            });
        }
        for (k, v) in &request.tool_policies {
            config.tool_policies.insert(k.clone(), *v);
        }

        // If `submit_and_exit` is registered and mode is yolo, ensure completion policy matches.
        if request.mode == CronSpecMode::Yolo
            && config.completion_policy.is_none()
            && config.tools.iter().any(|t| t.name() == "submit_and_exit")
        {
            config.completion_policy = Some(CompletionPolicy::require_tool());
        }

        let session_id = generate_id("asess");
        let tool_calls: Arc<Mutex<Vec<CronRunReportToolCall>>> = Arc::new(Mutex::new(Vec::new()));
        let tool_calls_listener = tool_calls.clone();

        let existing_on_event = config.hooks.as_ref().and_then(|h| h.on_event.clone());
        let hooks = config.hooks.get_or_insert_with(AgentRuntimeHooks::default);
        hooks.on_event = Some(Arc::new(move |event: AgentEvent| {
            let tool_calls_listener = tool_calls_listener.clone();
            let existing_on_event = existing_on_event.clone();
            Box::pin(async move {
                if let AgentEvent::ToolFinished {
                    ref tool_call,
                    ref message,
                    ..
                } = event
                {
                    let error = message.content.iter().find_map(|part| match part {
                        AgentMessagePart::ToolResult(res) if res.is_error == Some(true) => {
                            Some(res.output.to_string())
                        }
                        _ => None,
                    });
                    if let Ok(mut guard) = tool_calls_listener.lock() {
                        guard.push(CronRunReportToolCall {
                            name: tool_call.tool_name.clone(),
                            error,
                            duration_ms: None,
                        });
                    }
                }
                if let Some(prev) = existing_on_event {
                    prev(event).await;
                }
            })
        }));

        let attach_abort = |agent: &Agent| {
            let abort_handle = agent.abort_handle();
            let cancel_clone = cancel.clone();
            tokio::spawn(async move {
                cancel_clone.cancelled().await;
                abort_handle.abort();
            })
        };

        let run_result = if let Some(store) = &self.session_store {
            let mut session = ManagedSession::create(store.clone(), &session_id, config)
                .map_err(|e| e.to_string())?;
            let manifests = SessionManifestStore::from_store(store);
            if let Ok(Some(manifest)) = manifests.read(&session_id) {
                let mut meta = manifest.metadata;
                for (k, v) in &request.session_metadata {
                    meta.insert(k.clone(), v.clone());
                }
                let _ = manifests.update(
                    &session_id,
                    manifest.status_lock,
                    SessionStatusChange {
                        metadata: Some(meta),
                        ..Default::default()
                    },
                );
            }
            let abort_task = attach_abort(session.agent());
            let res = match session.run(request.prompt.clone()).await {
                Ok(r) => r,
                Err(save_err) => *save_err.result,
            };
            abort_task.abort();
            res
        } else {
            config.conversation_id = Some(session_id.clone());
            let mut agent = Agent::new(config).map_err(|e| e.to_string())?;
            let abort_task = attach_abort(&agent);
            let res = agent.run(request.prompt.clone()).await;
            abort_task.abort();
            res
        };

        let recorded_tools = tool_calls.lock().map(|g| g.clone()).unwrap_or_default();
        let error = match run_result.status {
            AgentRunStatus::Completed => None,
            AgentRunStatus::Aborted => Some(
                run_result
                    .error
                    .unwrap_or_else(|| "automation run aborted".into()),
            ),
            AgentRunStatus::Failed | AgentRunStatus::Idle | AgentRunStatus::Running => Some(
                run_result
                    .error
                    .unwrap_or_else(|| "agent turn ended with an error".into()),
            ),
        };

        Ok(AutomationRunTurnResult {
            session_id,
            output_text: run_result.output_text,
            usage: Some(run_result.usage),
            tool_calls: recorded_tools,
            error,
        })
    }
}

/// Configuration for [`CronRunner`].
#[derive(Clone)]
pub struct CronRunnerOptions {
    pub store: Arc<dyn CronStore>,
    pub materializer: CronMaterializer,
    pub runtime_handler: Arc<dyn AutomationRuntimeHandler>,
    pub workspace_root: PathBuf,
    pub specs: CronSpecsLocation,
    pub poll_interval_ms: Option<u64>,
    pub claim_lease_seconds: Option<u64>,
    pub global_max_concurrency: Option<usize>,
}

struct ActiveRunEntry {
    claim_token: String,
    cancel: CancellationToken,
}

struct RunnerInner {
    started: bool,
    stopping: bool,
    disposed: bool,
    loop_cancel: Option<CancellationToken>,
    loop_handle: Option<JoinHandle<()>>,
    active_runs: HashMap<String, ActiveRunEntry>,
    execution_handles: Vec<JoinHandle<()>>,
}

/// Trigger-agnostic background execution engine for queued automation runs.
#[derive(Clone)]
pub struct CronRunner {
    store: Arc<dyn CronStore>,
    materializer: CronMaterializer,
    runtime_handler: Arc<dyn AutomationRuntimeHandler>,
    workspace_root: PathBuf,
    specs: CronSpecsLocation,
    poll_interval: Duration,
    claim_lease_ms: u64,
    global_max_concurrency: usize,
    tick_lock: Arc<tokio::sync::Mutex<()>>,
    inner: Arc<Mutex<RunnerInner>>,
}

impl CronRunner {
    pub fn new(options: CronRunnerOptions) -> Self {
        let poll_ms = options
            .poll_interval_ms
            .unwrap_or(DEFAULT_POLL_INTERVAL_MS)
            .max(MIN_POLL_INTERVAL_MS);
        let lease_ms = options
            .claim_lease_seconds
            .unwrap_or(DEFAULT_CLAIM_LEASE_SECONDS)
            .max(MIN_CLAIM_LEASE_SECONDS)
            .saturating_mul(1_000);
        Self {
            store: options.store,
            materializer: options.materializer,
            runtime_handler: options.runtime_handler,
            workspace_root: options.workspace_root,
            specs: options.specs,
            poll_interval: Duration::from_millis(poll_ms),
            claim_lease_ms: lease_ms,
            global_max_concurrency: options
                .global_max_concurrency
                .unwrap_or(DEFAULT_GLOBAL_MAX_CONCURRENCY)
                .max(1),
            tick_lock: Arc::new(tokio::sync::Mutex::new(())),
            inner: Arc::new(Mutex::new(RunnerInner {
                started: false,
                stopping: false,
                disposed: false,
                loop_cancel: None,
                loop_handle: None,
                active_runs: HashMap::new(),
                execution_handles: Vec::new(),
            })),
        }
    }

    pub async fn start(&self) -> AutomationResult<()> {
        let loop_cancel = {
            let mut inner = self
                .inner
                .lock()
                .map_err(|_| AutomationError::Runtime("CronRunner lock poisoned".into()))?;
            if inner.disposed {
                return Err(AutomationError::Disposed);
            }
            if inner.started {
                return Ok(());
            }
            inner.started = true;
            inner.stopping = false;
            let token = CancellationToken::new();
            inner.loop_cancel = Some(token.clone());
            token
        };

        let runner = self.clone();
        let handle = tokio::spawn(async move {
            // Immediate initial tick, then periodic polling.
            runner.tick().await;
            let mut interval = tokio::time::interval(runner.poll_interval);
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            // Consume the first immediate tick of tokio::time::interval.
            interval.tick().await;
            loop {
                tokio::select! {
                    _ = loop_cancel.cancelled() => break,
                    _ = interval.tick() => {
                        runner.tick().await;
                    }
                }
            }
        });

        if let Ok(mut inner) = self.inner.lock() {
            inner.loop_handle = Some(handle);
        }
        Ok(())
    }

    pub async fn stop(&self) {
        let (loop_handle, exec_handles) = {
            let Ok(mut inner) = self.inner.lock() else {
                return;
            };
            inner.started = false;
            inner.stopping = true;
            if let Some(cancel) = inner.loop_cancel.take() {
                cancel.cancel();
            }
            for entry in inner.active_runs.values() {
                entry.cancel.cancel();
            }
            let lh = inner.loop_handle.take();
            let eh = std::mem::take(&mut inner.execution_handles);
            (lh, eh)
        };

        if let Some(handle) = loop_handle {
            let _ = handle.await;
        }
        for handle in exec_handles {
            let _ = handle.await;
        }
    }

    pub async fn dispose(&self) {
        if let Ok(mut inner) = self.inner.lock() {
            inner.disposed = true;
        }
        self.stop().await;
    }

    /// Execute one non-blocking dispatch tick:
    /// 1. Renew leases for locally active runs (sleep-safe) before checking expired leases.
    /// 2. Materialize due `one_off` / `schedule` runs and cancel superseded schedule slots.
    /// 3. Claim due runs respecting concurrency limits and spawn execution tasks.
    pub async fn tick(&self) {
        let Ok(_guard) = self.tick_lock.try_lock() else {
            return;
        };
        self.run_tick_locked().await;
    }

    async fn run_tick_locked(&self) {
        let active_snapshot: Vec<(String, String, CancellationToken)> = {
            let Ok(mut inner) = self.inner.lock() else {
                return;
            };
            if inner.stopping || inner.disposed {
                return;
            }
            // Prune finished handles so memory stays bounded.
            inner.execution_handles.retain(|h| !h.is_finished());
            inner
                .active_runs
                .iter()
                .map(|(id, e)| (id.clone(), e.claim_token.clone(), e.cancel.clone()))
                .collect()
        };

        let lease_until_iso = millis_to_iso(now_epoch_ms() + self.claim_lease_ms as i64);
        for (run_id, claim_token, cancel) in active_snapshot {
            match self.store.renew_claim(&run_id, &claim_token, &lease_until_iso) {
                Ok(true) => {}
                _ => cancel.cancel(),
            }
        }

        let _ = self.materializer.materialize_all();
        let _ = self.store.cancel_superseded_schedule_runs();

        let claims = self
            .store
            .claim_due_runs(&ClaimRunsOptions {
                now_iso: now_iso(),
                lease_ms: self.claim_lease_ms,
                max_concurrency: self.global_max_concurrency,
                limit: self.global_max_concurrency,
            })
            .unwrap_or_default();

        for claim in claims {
            let runner = self.clone();
            let handle = tokio::spawn(async move {
                runner.execute_claim(claim).await;
            });
            if let Ok(mut inner) = self.inner.lock() {
                inner.execution_handles.push(handle);
            }
        }
    }

    /// Trigger a serialized tick and await all spawned executions (handy for deterministic tests).
    pub async fn tick_and_drain(&self) {
        let _guard = self.tick_lock.lock().await;
        self.run_tick_locked().await;
        let handles = {
            let Ok(mut inner) = self.inner.lock() else {
                return;
            };
            std::mem::take(&mut inner.execution_handles)
        };
        drop(_guard);
        for handle in handles {
            let _ = handle.await;
        }
    }

    async fn execute_claim(&self, claim: ClaimedCronRun) {
        let run = claim.run;
        let Some(spec) = self.store.get_spec(&run.spec_id).ok().flatten() else {
            let _ = self
                .store
                .fail_run(&run.run_id, &claim.claim_token, "spec not found", None);
            return;
        };
        if !spec.enabled || spec.removed {
            let _ = self.store.cancel_run(
                &run.run_id,
                Some(&claim.claim_token),
                Some("spec disabled or removed"),
            );
            return;
        }

        let cancel = CancellationToken::new();
        {
            let Ok(mut inner) = self.inner.lock() else {
                return;
            };
            if inner.stopping || inner.disposed {
                let _ = self.store.cancel_run(
                    &run.run_id,
                    Some(&claim.claim_token),
                    Some("runner stopped before execution"),
                );
                return;
            }
            inner.active_runs.insert(
                run.run_id.clone(),
                ActiveRunEntry {
                    claim_token: claim.claim_token.clone(),
                    cancel: cancel.clone(),
                },
            );
        }

        let start = Instant::now();
        let trigger_event = run
            .trigger_event_id
            .as_deref()
            .and_then(|id| self.store.get_event_log(id).ok().flatten());
        let run_number = self.store.get_run_ordinal(&run.run_id).ok().flatten();

        // Spawn periodic lease heartbeat every lease / 3.
        let hb_cancel = cancel.clone();
        let hb_store = self.store.clone();
        let hb_run_id = run.run_id.clone();
        let hb_token = claim.claim_token.clone();
        let hb_lease_ms = self.claim_lease_ms;
        let hb_interval = Duration::from_millis((hb_lease_ms / 3).max(1_000));
        let heartbeat = tokio::spawn(async move {
            let mut ticker = tokio::time::interval(hb_interval);
            ticker.tick().await;
            loop {
                tokio::select! {
                    _ = hb_cancel.cancelled() => break,
                    _ = ticker.tick() => {
                        let until = millis_to_iso(now_epoch_ms() + hb_lease_ms as i64);
                        if !matches!(hb_store.renew_claim(&hb_run_id, &hb_token, &until), Ok(true)) {
                            hb_cancel.cancel();
                            break;
                        }
                    }
                }
            }
        });

        let mode = spec.mode.unwrap_or(CronSpecMode::Yolo);
        let workspace_root = spec
            .workspace_root
            .as_deref()
            .map(PathBuf::from)
            .unwrap_or_else(|| self.workspace_root.clone());

        let mut system_prompt_parts = Vec::new();
        if let Some(sp) = spec
            .system_prompt
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            system_prompt_parts.push(sp.to_string());
        }
        if let Some(notes) = build_notes_system_prompt_section(spec.notes_directory.as_deref()) {
            system_prompt_parts.push(notes);
        }
        let system_prompt =
            (!system_prompt_parts.is_empty()).then(|| system_prompt_parts.join("\n\n"));

        let request = AutomationRunRequest {
            spec: spec.clone(),
            run: run.clone(),
            workspace_root,
            prompt: build_automation_prompt(&spec, trigger_event.as_ref()),
            system_prompt,
            mode,
            tool_policies: build_headless_tool_policies(&spec, mode),
            session_metadata: build_run_session_metadata(&spec, &run, run_number),
            trigger_event: trigger_event.clone(),
        };

        let exec_future = self.runtime_handler.execute_run(request, cancel.clone());
        let outcome: Result<AutomationRunTurnResult, (String, &'static str)> =
            if let Some(timeout_secs) = spec.timeout_seconds.filter(|&s| s > 0) {
                match tokio::time::timeout(Duration::from_secs(timeout_secs), exec_future).await {
                    Ok(Ok(turn)) => Ok(turn),
                    Ok(Err(err)) => Err((err, "Failed while executing the agent turn:")),
                    Err(_) => {
                        cancel.cancel();
                        Err((
                            format!("cron run timed out after {timeout_secs}s"),
                            "The run exceeded its configured timeout:",
                        ))
                    }
                }
            } else {
                exec_future
                    .await
                    .map_err(|err| (err, "Failed while executing the agent turn:"))
            };

        heartbeat.abort();
        if let Ok(mut inner) = self.inner.lock() {
            inner.active_runs.remove(&run.run_id);
        }

        let duration_ms = start.elapsed().as_millis() as u64;
        let was_stopped = self
            .inner
            .lock()
            .map(|i| i.stopping || i.disposed)
            .unwrap_or(false);

        match outcome {
            Ok(turn) if turn.error.is_none() => {
                if !turn.session_id.is_empty() {
                    let _ = self.store.attach_run_session(
                        &run.run_id,
                        &claim.claim_token,
                        &turn.session_id,
                    );
                }
                let mut report_run = run.clone();
                report_run.status = AutomationRunStatus::Done;
                report_run.session_id = (!turn.session_id.is_empty()).then_some(turn.session_id);
                report_run.completed_at = Some(now_iso());

                let report_path = write_cron_run_report(
                    &self.specs,
                    &report_run,
                    &spec,
                    &CronRunReportData {
                        final_text: Some(turn.output_text),
                        usage: turn.usage,
                        tool_calls: turn.tool_calls,
                        duration_ms: Some(duration_ms),
                        error: None,
                        error_context: None,
                        trigger_event,
                    },
                )
                .ok()
                .map(|p| p.to_string_lossy().to_string());

                let completed = self
                    .store
                    .complete_run(&run.run_id, &claim.claim_token, report_path.as_deref())
                    .unwrap_or(false);
                if completed && run.trigger_kind == AutomationRunTriggerKind::OneOff {
                    let _ = self.store.update_spec_next_run_at(&spec.spec_id, None);
                }
            }
            Ok(turn) => {
                let err_msg = turn
                    .error
                    .unwrap_or_else(|| "agent turn ended with an error".into());
                if !turn.session_id.is_empty() {
                    let _ = self.store.attach_run_session(
                        &run.run_id,
                        &claim.claim_token,
                        &turn.session_id,
                    );
                }
                if was_stopped {
                    let _ = self.store.cancel_run(
                        &run.run_id,
                        Some(&claim.claim_token),
                        Some("runner stopped before completion"),
                    );
                    return;
                }
                let mut report_run = run.clone();
                report_run.status = AutomationRunStatus::Failed;
                report_run.session_id = (!turn.session_id.is_empty()).then_some(turn.session_id);
                report_run.completed_at = Some(now_iso());
                report_run.error = Some(err_msg.clone());

                let report_path = write_cron_run_report(
                    &self.specs,
                    &report_run,
                    &spec,
                    &CronRunReportData {
                        final_text: (!turn.output_text.is_empty()).then_some(turn.output_text),
                        usage: turn.usage,
                        tool_calls: turn.tool_calls,
                        duration_ms: Some(duration_ms),
                        error: Some(err_msg.clone()),
                        error_context: Some("The agent turn ended with an error:".into()),
                        trigger_event,
                    },
                )
                .ok()
                .map(|p| p.to_string_lossy().to_string());

                let _ = self.store.fail_run(
                    &run.run_id,
                    &claim.claim_token,
                    &err_msg,
                    report_path.as_deref(),
                );
            }
            Err((err_msg, err_ctx)) => {
                if was_stopped {
                    let _ = self.store.cancel_run(
                        &run.run_id,
                        Some(&claim.claim_token),
                        Some("runner stopped before completion"),
                    );
                    return;
                }
                let mut report_run = run.clone();
                report_run.status = AutomationRunStatus::Failed;
                report_run.completed_at = Some(now_iso());
                report_run.error = Some(err_msg.clone());

                let report_path = write_cron_run_report(
                    &self.specs,
                    &report_run,
                    &spec,
                    &CronRunReportData {
                        final_text: None,
                        usage: None,
                        tool_calls: Vec::new(),
                        duration_ms: Some(duration_ms),
                        error: Some(err_msg.clone()),
                        error_context: Some(err_ctx.into()),
                        trigger_event,
                    },
                )
                .ok()
                .map(|p| p.to_string_lossy().to_string());

                let _ = self.store.fail_run(
                    &run.run_id,
                    &claim.claim_token,
                    &err_msg,
                    report_path.as_deref(),
                );
            }
        }
    }
}
