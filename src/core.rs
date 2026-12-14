//! Stateful services that are independent of the model provider.
//!
//! Available with the `core` Cargo feature (enabled by default). Use
//! [`ManagedSession`] for a runtime with automatic transcript persistence, or
//! [`SessionStore`] for direct access to persisted history without a running agent.
//! Use [`SessionStore::read_messages`] for replay and
//! [`SessionStore::read_display_messages`] for UI presentation.
//!
//! Register the local reader explicitly. For a vision-capable model, enable
//! image input through tool-context metadata (off by default):
//! ```
//! use loccle::{AgentConfig, core::read_files_tool};
//! let config = AgentConfig {
//!     cwd: Some(std::env::current_dir().unwrap()),
//!     tools: vec![read_files_tool().arced()],
//!     tool_context_metadata: Some(serde_json::Map::from_iter([
//!         ("modelSupportsImages".into(), true.into()),
//!     ])),
//!     ..Default::default()
//! };
//! ```
//! Example tool input: `{"files":[{"path":"src/lib.rs","start_line":1,"end_line":20},{"path":"diagram.png"}]}`.
//! Successful image reads put the file bytes in the transcript and send them
//! to the configured model, so only enable this tool for appropriate workspaces.

//! For writing, register **one** editing interface, as in Cline: `editor_tool()`
//! for exact replacements and line insertions, or `apply_patch_tool()` for
//! contextual multi-file changes. Neither is registered by default.
//! ```
//! use loccle::{AgentConfig, core::editor_tool};
//! let config = AgentConfig { tools: vec![editor_tool().arced()], ..Default::default() };
//! ```
//! Both accept workspace-relative paths and absolute paths under `cwd`.
//! They reject symbolic links below the workspace root. Use tool approval for
//! edits that require user review; `cwd` is not a security sandbox.
//!
//! Register `fetch_web_content_tool()` for batched HTTP/HTTPS retrieval with
//! HTML-to-text conversion, JSON pretty-printing, and per-request failure isolation,
//! `skills_tool()` to discover and execute `SKILL.md` instructions dynamically,
//! and `ask_question_tool(...)` to prompt the user with a clarifying question and
//! 2–5 selectable options without timing out:
//! ```
//! use loccle::{
//!     AgentConfig,
//!     core::{ask_question_tool, fetch_web_content_tool, skills_tool},
//! };
//! let ask = ask_question_tool(|_question, options, _ctx| async move { options[0].clone() });
//! let config = AgentConfig {
//!     cwd: Some(std::env::current_dir().unwrap()),
//!     tools: vec![
//!         fetch_web_content_tool().arced(),
//!         skills_tool().arced(),
//!         ask.arced(),
//!     ],
//!     ..Default::default()
//! };
//! ```
//!
//! For autonomous / non-interactive runs, register `submit_and_exit_tool()` instead of
//! `ask_question_tool(...)` (matching Cline's `createDefaultTools`) and pair it with
//! [`crate::CompletionPolicy::require_tool()`] so the run only finishes after an explicit
//! `submit_and_exit` call:
//! ```
//! use loccle::{AgentConfig, CompletionPolicy, core::submit_and_exit_tool};
//! let config = AgentConfig {
//!     tools: vec![submit_and_exit_tool().arced()],
//!     completion_policy: Some(CompletionPolicy::require_tool()),
//!     ..Default::default()
//! };
//! ```

//! Sessions, persistence, and local history follow Cline's `ClineCore`
//! (`readMessages`, `readLiveMessages`, `listHistory`, session search):
//! ```
//! use loccle::{
//!     AgentMessage,
//!     core::{SessionSearchInput, SessionStore},
//! };
//! let dir = tempfile::tempdir().unwrap();
//! let store = SessionStore::new(dir.path());
//! store.save("chat", &[AgentMessage::user("read_files src/lib.rs")]).unwrap();
//! assert_eq!(store.read_message_page("chat", 0, 10).unwrap().total, 1);
//! let hits = store.search_messages(&SessionSearchInput::new("read_files")).unwrap();
//! assert_eq!(hits[0].session_id, "chat");
//! assert_eq!(hits[0].snippet, "[read_files] src/lib.rs");
//! ```

//! Sessions also carry a [`SessionManifest`]: the durable runtime record
//! with the owning PID, status, and turn checkpoints, mirroring Cline's
//! `session-manifest.ts`. Sessions left running by a dead process are
//! reconciled to `failed` on resume, and [`checkpoint_hooks`] snapshots
//! the workspace once per user turn:
//! ```
//! use loccle::core::{CheckpointOptions, SessionManifestStore, checkpoint_hooks};
//! let dir = tempfile::tempdir().unwrap();
//! let hooks = checkpoint_hooks(CheckpointOptions::new(
//!     std::env::current_dir().unwrap(),
//!     "chat",
//!     SessionManifestStore::new(dir.path()),
//! ));
//! # let _ = hooks;
//! ```

use crate::{Agent, AgentMessage};
use serde::{Deserialize, Serialize};
use std::{fs, io, path::Path};

/// Clock for persisted session and checkpoint timestamps.
fn now_millis() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

pub mod automation;
pub use automation::{
    ALLOWED_AUTOMATION_TOOL_NAMES, AgentConfigFactory, AutomationConfig, AutomationController,
    AutomationError, AutomationEventEmitter, AutomationEventEnvelope, AutomationEventIngressResult,
    AutomationEventProcessingStatus, AutomationOptions, AutomationResult, AutomationRunRequest,
    AutomationRunStatus, AutomationRunTriggerKind, AutomationRunTurnResult,
    AutomationRuntimeHandler, AutomationSpecParseStatus, AutomationTriggerKind, ClaimRunsOptions,
    ClaimedCronRun, CronEventIngress, CronEventLogRecord, CronEventSuppression,
    CronEventSuppressionReason, CronEventTx, CronMaterializer, CronReconciler, CronRunRecord,
    CronRunReportData, CronRunReportToolCall, CronRunner, CronRunnerOptions, CronScope,
    CronService, CronServiceOptions, CronSpec, CronSpecCommonFields, CronSpecExtensionKind,
    CronSpecMode, CronSpecModelSelection, CronSpecParseResult, CronSpecRecord, CronSpecsLocation,
    CronStore, CronWatcher, DEFAULT_CLAIM_LEASE_SECONDS, DEFAULT_GLOBAL_MAX_CONCURRENCY,
    DEFAULT_POLL_INTERVAL_MS, DEFAULT_WATCHER_DEBOUNCE_MS, EnqueueRunInput,
    EventLogProcessingUpdate, FileCronStore, InsertEventLogResult, ListEventLogsOptions,
    ListRunsOptions, ListSchedulesOptions, ListSpecsOptions, LocalAutomationRuntimeHandler,
    LoccleCore, LoccleCoreOptions, MANAGED_SCHEDULE_PATH_PREFIX, MANAGED_SCHEDULE_SOURCE,
    MIN_CLAIM_LEASE_SECONDS, MIN_POLL_INTERVAL_MS, MaterializeScheduleRunResult,
    MaterializeSummary, ONE_TIME_SCHEDULE_CRON_PATTERN, ONE_TIME_SCHEDULE_RUN_AT_METADATA_KEY,
    ParsedCron, ReconcileChange, ReconcileSummary, SCHEDULED_TASK_SUCCESS_CONTEXT,
    SCHEDULED_TASK_TOOL_NAME, SESSION_META_HISTORY_ORIGIN, SESSION_META_SCHEDULE_EXECUTION_ID,
    SESSION_META_SCHEDULE_ID, SESSION_META_SCHEDULE_NAME, SESSION_META_SCHEDULE_RUN_NUMBER,
    ScheduleCreateInput, ScheduleRecord, ScheduleService, ScheduleUpdateInput, ScheduledTaskTool,
    UpsertSpecInput, UpsertSpecResult, automation_event_matches_filters, build_automation_prompt,
    build_headless_tool_policies, build_notes_system_prompt_section, build_run_session_metadata,
    compute_content_hash, get_next_cron_time, infer_trigger_kind_from_path, parse_cron,
    parse_cron_spec_file, resolve_cron_events_dir, resolve_cron_reports_dir,
    resolve_cron_specs_dir, scheduled_task_tool, split_frontmatter, validate_cron_pattern,
    validate_cron_schedule, validate_timezone, write_cron_run_report,
};
#[cfg(feature = "sqlite")]
pub use automation::SqliteCronStore;
mod apply_patch;
mod ask_question;
pub use ask_question::{
    ASK_QUESTION_DESCRIPTION, ASK_QUESTION_EMPTY_ANSWER_ERROR, ASK_QUESTION_SUCCESS_CONTEXT,
    AskQuestionAnswer, AskQuestionContentPart, AskQuestionExecutor, AskQuestionInput,
    ask_question_tool, ask_question_tool_with_executor, try_ask_question_tool,
    validate_ask_question_answer,
};
mod edit_fs;
mod editor;
mod patch_parser;
pub use apply_patch::{apply_patch_tool, apply_patch_tool_with_options};
pub use edit_fs::{FsToolOptions, PathScope};
pub use editor::{editor_tool, editor_tool_with_options};
mod agentic;
mod basic;
mod command_capture;
mod run_commands;
pub use run_commands::run_commands_tool;
pub mod mcp;
pub use mcp::{
    AgentPluginMcpEnvValue, AgentPluginMcpServer, CreateMcpAppsRuntimeOptions,
    CreateMcpToolsOptions, DEFAULT_HTTP_MCP_CONNECT_TIMEOUT_MS, DEFAULT_MCP_CONNECT_TIMEOUT_MS,
    DEFAULT_MCP_SETTINGS_FILE_NAME, DEFAULT_MCP_TIMEOUT_SECONDS, DEFAULT_MCP_TOOLS_CACHE_TTL_MS,
    DefaultMcpServerClientFactoryOptions, InMemoryMcpManager, LoadMcpToolsOptions,
    LoadedMcpRuntime, MAX_MCP_TIMEOUT_SECONDS, MCP_APP_MIME_TYPE, MCP_APP_RESOURCE_URI_SCHEME,
    MCP_APPS_EXTENSION_ID, MIN_MCP_TIMEOUT_SECONDS, McpAppResourceReadRequest, McpAppToolBinding,
    McpAppToolCallRequest, McpAppToolMeta, McpAppToolVisibility, McpAppsRuntime,
    McpClientResourceReadRequest, McpClientToolCallRequest, McpConnectionStatus, McpError,
    McpManager, McpManagerOptions, McpResourceContents, McpResourceReadRequest,
    McpResourceReadResult, McpServerClient, McpServerClientFactory, McpServerOAuthClientConfig,
    McpServerOAuthState, McpServerOAuthStatus, McpServerRegistration, McpServerSnapshot,
    McpServerTransportConfig, McpSseTransportConfig, McpStdioTransportConfig,
    McpStreamableHttpTransportConfig, McpToolAnnotations, McpToolCallRequest, McpToolCallResult,
    McpToolDescriptor, McpToolEnabledCheck, McpToolNameTransform, McpToolProvider,
    PluginMcpServerResolution, SseMcpClient, StdioMcpClient, StreamableHttpMcpClient,
    clamp_mcp_timeout_seconds, create_default_mcp_server_client_factory,
    create_disabled_mcp_tool_policies, create_disabled_mcp_tool_policy,
    create_mcp_apps_client_capabilities, create_mcp_apps_runtime, create_mcp_tools,
    create_mcp_tools_from_descriptors, default_mcp_tool_name_transform,
    format_mcp_timeout_error_message, get_mcp_app_tool_meta, get_mcp_server_oauth_status,
    has_mcp_settings_file, is_mcp_app_resource_uri, is_mcp_timeout_configured,
    is_mcp_tool_visible_to_app, is_mcp_tool_visible_to_model, list_mcp_server_oauth_statuses,
    load_mcp_settings_file, load_mcp_tools, load_mcp_tools_from_settings_file, mcp_plugin,
    normalize_mcp_tool_annotations, normalize_plugin_mcp_server_registration,
    parse_mcp_server_registration, register_mcp_servers_from_settings_file,
    resolve_mcp_remote_proxy_transport, resolve_mcp_request_timeout,
    resolve_mcp_request_timeout_ms, resolve_mcp_server_registration,
    resolve_mcp_server_registrations, resolve_mcp_timeout_seconds, resolve_native_mcp_transport,
    resolve_plugin_mcp_server_registrations, set_mcp_server_disabled, sync_mcp_client_factory,
};
mod merge;
mod read_file;
mod read_image;
mod search;
pub use search::search_codebase_tool;
mod skills;
pub use skills::{
    AgentPluginSkillSource, AgentSkillMetadata, ConfiguredSkill, ParsedAgentSkill,
    SKILLS_BASE_DESCRIPTION, SkillConfig, SkillsOptions, SkillsTool, discover_configured_skills,
    format_skill_invocation, format_skill_root, parse_agent_skill_markdown,
    parse_skill_config_from_markdown, resolve_skills_search_paths, skills_tool,
    skills_tool_for_workspace, skills_tool_with_options, strip_skill_roots,
};
mod spawn_agent;
pub use spawn_agent::{
    DEFAULT_SPAWN_AGENT_TIMEOUT, SpawnAgentConfigProvider, SpawnAgentFinishReason, SpawnAgentInput,
    SpawnAgentOptions, SpawnAgentOutput, SpawnAgentUsage, SubAgentEndContext, SubAgentEndObserver,
    SubAgentStartContext, SubAgentStartObserver, spawn_agent_tool,
};
mod submit_and_exit;
pub use submit_and_exit::{
    SUBMIT_AND_EXIT_DESCRIPTION, SubmitAndExitOptions, SubmitInput, VerifySubmitExecutor,
    submit_and_exit_tool, submit_and_exit_tool_with_handler, submit_and_exit_tool_with_options,
    try_submit_and_exit_tool,
};
mod web_fetch;
pub use web_fetch::{WebFetchOptions, fetch_web_content_tool, fetch_web_content_tool_with_options};
mod checkpoint;
mod checkpoint_git;
mod display_messages;
mod history;
mod managed_session;
mod message_history;
mod session;
mod session_catalog;
pub use session_catalog::RecentSession;
mod session_graph;
mod session_live;
mod session_manifest;
mod session_persistence;
mod session_store;
#[cfg(feature = "sqlite")]
mod sqlite_session_persistence;
pub use checkpoint::{
    CheckpointEntry, CheckpointError, CheckpointKind, CheckpointMetadata, CheckpointOptions,
    CheckpointRequest, CreateCheckpointHandler, checkpoint_hooks, count_user_runs,
    delete_checkpoint_refs, find_checkpoint_for_run, read_checkpoint_history,
    read_checkpoint_metadata, restored_checkpoint_metadata, retain_checkpoint_refs,
    trim_messages_before_user_run, trim_messages_to_checkpoint, upsert_checkpoint_history,
    user_run_span,
};
pub use display_messages::{
    ModelToolExecution, SessionDisplayMessage, SessionDisplayMessageOrigin,
    project_session_messages_for_display,
};
pub use history::{SessionHistoryMetadata, SessionHistoryRecord};
pub use managed_session::*;
pub use message_history::*;
pub use session_graph::{
    ForkSessionInput, ForkSessionMetadata, SessionForkError, SessionGraph, SessionGraphEdge,
    create_fork_session_metadata,
};
pub use session_live::SessionLiveHistory;
pub use session_manifest::{
    MAX_STATUS_ATTEMPTS, STALE_REASON, STALE_SOURCE, SessionManifest, SessionManifestStore,
    SessionStatus, SessionStatusChange, StaleSession, StatusUpdate, is_pid_alive,
};
pub use session_persistence::SessionPersistenceAdapter;
pub use session_store::*;
#[cfg(feature = "sqlite")]
pub use sqlite_session_persistence::SqliteSessionPersistence;
#[cfg(test)]
mod session_fixture_tests;
pub use agentic::agentic_compaction;
pub use basic::{auto_basic_compaction, basic_compaction};
pub use read_file::{read_files_tool, read_files_tool_with_options};
pub use session::persisted_compaction;

/// Alternative, non-Cline policy. Build an opt-in request projection for `AgentConfig::prepare_turn`.
/// Keep the latest `keep_turns` user messages (at least one) and everything
/// following the oldest retained user. On overflow keep only the latest turn.
/// This is a sliding window, not a token budget or a summary: a single large
/// turn may still exceed the provider limit. The stored transcript is untouched.
///
/// ```
/// use loccle::{AgentConfig, core::sliding_window_compaction};
/// let config = AgentConfig {
///     prepare_turn: Some(sliding_window_compaction(8)),
///     ..Default::default()
/// };
/// ```
pub fn sliding_window_compaction(keep_turns: usize) -> crate::PrepareTurnHandler {
    crate::prepare_turn_handler(move |ctx| async move {
        let keep = if ctx.overflow_recovery {
            1
        } else {
            keep_turns.max(1)
        };
        compact_window(ctx.messages, keep).map(|messages| crate::AgentPrepareTurnResult {
            messages: Some(messages),
            system_prompt: None,
        })
    })
}

fn compact_window(mut messages: Vec<AgentMessage>, keep: usize) -> Option<Vec<AgentMessage>> {
    let (start, _) = messages
        .iter()
        .enumerate()
        .rev()
        .filter(|(_, m)| m.role == crate::AgentMessageRole::User)
        .nth(keep - 1)?;
    (start > 0).then(|| messages.split_off(start))
}

#[derive(Serialize, Deserialize)]
struct Transcript {
    version: u32,
    messages: Vec<AgentMessage>,
}

/// Save only the conversation, not credentials, tools, or runtime configuration.
/// The parent directory must exist. Replace the previous file only after writing succeeds.
pub fn save_transcript(path: &Path, messages: &[AgentMessage]) -> io::Result<()> {
    write_json_atomic(path, &serde_json::json!({"version":1,"messages":messages}))
}

fn write_json_atomic(path: &Path, value: &impl Serialize) -> io::Result<()> {
    if path.file_name().is_none() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected a file path",
        ));
    }
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let mut builder = tempfile::Builder::new();
    builder.prefix(".transcript_");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        builder.permissions(fs::Permissions::from_mode(0o600));
    }
    let mut tmp = builder.tempfile_in(parent)?;
    {
        let mut writer = io::BufWriter::new(tmp.as_file_mut());
        serde_json::to_writer(&mut writer, value)?;
        io::Write::flush(&mut writer)?;
    }
    tmp.persist(path)?;
    Ok(())
}

/// Read a local transcript. Malformed or unsupported files are not treated as empty sessions.
pub fn load_transcript(path: &Path) -> io::Result<Vec<AgentMessage>> {
    let transcript: Transcript =
        serde_json::from_reader(io::BufReader::new(fs::File::open(path)?))?;
    if transcript.version != 1 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unsupported transcript version",
        ));
    }
    Ok(transcript.messages)
}

/// Replace the agent's conversation only after loading succeeds.
pub fn restore_transcript(agent: &mut Agent, path: &Path) -> io::Result<()> {
    agent.restore(load_transcript(path)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_keeps_whole_recent_exchanges() {
        use crate::AgentMessageRole::{Assistant, Tool};
        let messages = vec![
            AgentMessage::user("old"),
            AgentMessage::new(Assistant, vec![]),
            AgentMessage::new(Tool, vec![]),
            AgentMessage::user("recent"),
            AgentMessage::new(Assistant, vec![]),
            AgentMessage::new(Tool, vec![]),
            AgentMessage::user("latest"),
        ];
        assert!(compact_window(messages.clone(), 3).is_none());
        assert_eq!(compact_window(messages.clone(), 2).unwrap(), messages[3..]);
        assert_eq!(compact_window(messages.clone(), 1).unwrap(), messages[6..]);
    }
    #[test]
    fn transcript_round_trip_and_version_check() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("session.json");
        let message = AgentMessage::user("halo");
        save_transcript(&path, &[]).unwrap();
        save_transcript(&path, std::slice::from_ref(&message)).unwrap();
        let loaded = load_transcript(&path).unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].id, message.id);
        assert_eq!(loaded[0].text(), "halo");
        fs::write(&path, r#"{"version":2,"messages":[]}"#).unwrap();
        assert_eq!(
            load_transcript(&path).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
    }
}
