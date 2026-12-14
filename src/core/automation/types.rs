//! Shared automation and scheduler contracts (modeled after `@cline/shared/src/automation`,
//! `@cline/shared/src/cron`, and `@cline/core/src/cline-core/types.ts`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use chrono::{DateTime, SecondsFormat, TimeZone, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use thiserror::Error;

/// Canonical source marker for managed/programmatic schedules stored in `CronStore`
/// without a backing markdown file on disk (mirrors Cline's `hub-schedule`).
pub const MANAGED_SCHEDULE_SOURCE: &str = "hub-schedule";

/// Virtual path prefix for managed/programmatic schedules.
pub const MANAGED_SCHEDULE_PATH_PREFIX: &str = "hub/schedules/";

/// Placeholder cron expression used on one-time programmatic schedules (mirrors Cline).
pub const ONE_TIME_SCHEDULE_CRON_PATTERN: &str = "0 0 1 1 *";

/// Metadata key storing the ISO timestamp for one-time programmatic schedules.
pub const ONE_TIME_SCHEDULE_RUN_AT_METADATA_KEY: &str = "__oneTimeRunAt";

/// Errors returned by automation/scheduler operations.
#[derive(Debug, Error)]
pub enum AutomationError {
    #[error("automation is not enabled: {0}")]
    NotEnabled(String),
    #[error("automation service has been disposed")]
    Disposed,
    #[error("invalid automation configuration: {0}")]
    InvalidConfig(String),
    #[error("invalid cron expression or timezone: {0}")]
    InvalidSchedule(String),
    #[error("invalid automation event: {0}")]
    InvalidEvent(String),
    #[error("storage error: {0}")]
    Storage(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("runtime error: {0}")]
    Runtime(String),
}

pub type AutomationResult<T> = Result<T, AutomationError>;

/// Trigger kind of an automation spec.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AutomationTriggerKind {
    OneOff,
    Schedule,
    Event,
}

impl AutomationTriggerKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::OneOff => "one_off",
            Self::Schedule => "schedule",
            Self::Event => "event",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "one_off" => Some(Self::OneOff),
            "schedule" => Some(Self::Schedule),
            "event" => Some(Self::Event),
            _ => None,
        }
    }
}

/// Source trigger kind persisted on each `cron_runs` record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AutomationRunTriggerKind {
    OneOff,
    Schedule,
    Event,
    Manual,
    Retry,
}

impl AutomationRunTriggerKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::OneOff => "one_off",
            Self::Schedule => "schedule",
            Self::Event => "event",
            Self::Manual => "manual",
            Self::Retry => "retry",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "one_off" => Some(Self::OneOff),
            "schedule" => Some(Self::Schedule),
            "event" => Some(Self::Event),
            "manual" => Some(Self::Manual),
            "retry" => Some(Self::Retry),
            _ => None,
        }
    }
}

/// Lifecycle status of a run row in `cron_runs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AutomationRunStatus {
    Queued,
    Running,
    Done,
    Failed,
    Cancelled,
}

impl AutomationRunStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Running => "running",
            Self::Done => "done",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "queued" => Some(Self::Queued),
            "running" => Some(Self::Running),
            "done" => Some(Self::Done),
            "failed" => Some(Self::Failed),
            "cancelled" => Some(Self::Cancelled),
            _ => None,
        }
    }
}

/// Parse status persisted on a `cron_specs` record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AutomationSpecParseStatus {
    Valid,
    Invalid,
}

impl AutomationSpecParseStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Valid => "valid",
            Self::Invalid => "invalid",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "valid" => Some(Self::Valid),
            "invalid" => Some(Self::Invalid),
            _ => None,
        }
    }
}

/// Processing status of a persisted automation event log entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AutomationEventProcessingStatus {
    Received,
    Unmatched,
    Queued,
    Suppressed,
    Failed,
}

impl AutomationEventProcessingStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Received => "received",
            Self::Unmatched => "unmatched",
            Self::Queued => "queued",
            Self::Suppressed => "suppressed",
            Self::Failed => "failed",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "received" => Some(Self::Received),
            "unmatched" => Some(Self::Unmatched),
            "queued" => Some(Self::Queued),
            "suppressed" => Some(Self::Suppressed),
            "failed" => Some(Self::Failed),
            _ => None,
        }
    }
}

/// Agent mode supported in automation specs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CronSpecMode {
    Act,
    Plan,
    Yolo,
}

impl CronSpecMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Act => "act",
            Self::Plan => "plan",
            Self::Yolo => "yolo",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "act" => Some(Self::Act),
            "plan" => Some(Self::Plan),
            "yolo" => Some(Self::Yolo),
            _ => None,
        }
    }
}

/// Extension kinds configurable in automation specs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CronSpecExtensionKind {
    Rules,
    Skills,
    Plugins,
}

impl CronSpecExtensionKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Rules => "rules",
            Self::Skills => "skills",
            Self::Plugins => "plugins",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "rules" => Some(Self::Rules),
            "skills" => Some(Self::Skills),
            "plugins" => Some(Self::Plugins),
            _ => None,
        }
    }
}

/// Optional provider/model override in an automation spec.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CronSpecModelSelection {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
}

/// Common fields shared across all parsed automation spec variants.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CronSpecCommonFields {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workspace_root: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<CronSpecMode>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_prompt: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_selection: Option<CronSpecModelSelection>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_iterations: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_seconds: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes_directory: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extensions: Option<Vec<CronSpecExtensionKind>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tags: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Map<String, Value>>,
}

/// Parsed automation spec discriminated by trigger kind.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "triggerKind", rename_all = "snake_case")]
pub enum CronSpec {
    OneOff {
        #[serde(flatten)]
        common: CronSpecCommonFields,
    },
    Schedule {
        #[serde(flatten)]
        common: CronSpecCommonFields,
        schedule: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        timezone: Option<String>,
    },
    Event {
        #[serde(flatten)]
        common: CronSpecCommonFields,
        event: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        filters: Option<Map<String, Value>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        debounce_seconds: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        dedupe_window_seconds: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cooldown_seconds: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_parallel: Option<u32>,
    },
}

impl CronSpec {
    pub fn trigger_kind(&self) -> AutomationTriggerKind {
        match self {
            Self::OneOff { .. } => AutomationTriggerKind::OneOff,
            Self::Schedule { .. } => AutomationTriggerKind::Schedule,
            Self::Event { .. } => AutomationTriggerKind::Event,
        }
    }

    pub fn common(&self) -> &CronSpecCommonFields {
        match self {
            Self::OneOff { common }
            | Self::Schedule { common, .. }
            | Self::Event { common, .. } => common,
        }
    }
}

/// Result of parsing a single markdown automation spec file.
/// Never fails fatally — invalid files carry `error: Some(...)` so the store
/// records `parse_status = Invalid` durably.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CronSpecParseResult {
    pub external_id: String,
    pub relative_path: String,
    pub trigger_kind: AutomationTriggerKind,
    pub body: String,
    pub content_hash: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spec: Option<CronSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Normalized automation event envelope accepted by `ingest_event`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AutomationEventEnvelope {
    pub event_id: String,
    pub event_type: String,
    pub source: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subject: Option<String>,
    pub occurred_at: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workspace_root: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub payload: Option<Map<String, Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attributes: Option<Map<String, Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dedupe_key: Option<String>,
}

/// Persisted `cron_specs` record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CronSpecRecord {
    pub spec_id: String,
    pub external_id: String,
    pub source_path: String,
    pub trigger_kind: AutomationTriggerKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_mtime_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_hash: Option<String>,
    pub parse_status: AutomationSpecParseStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parse_error: Option<String>,
    pub enabled: bool,
    pub removed: bool,
    pub title: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workspace_root: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schedule_expr: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timezone: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub event_type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filters: Option<Map<String, Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub debounce_seconds: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dedupe_window_seconds: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cooldown_seconds: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<CronSpecMode>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_prompt: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_iterations: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_seconds: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_parallel: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes_directory: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extensions: Option<Vec<CronSpecExtensionKind>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tags: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Map<String, Value>>,
    pub revision: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_materialized_run_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_run_at: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_run_at: Option<String>,
    pub created_at: String,
    pub updated_at: String,
}

impl CronSpecRecord {
    /// Returns true if this spec is a managed/programmatic schedule without a file on disk.
    pub fn is_managed_schedule(&self) -> bool {
        self.source.as_deref() == Some(MANAGED_SCHEDULE_SOURCE)
            || self.source_path.starts_with(MANAGED_SCHEDULE_PATH_PREFIX)
    }
}

/// Persisted `cron_runs` record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CronRunRecord {
    pub run_id: String,
    pub spec_id: String,
    pub spec_revision: u64,
    pub trigger_kind: AutomationRunTriggerKind,
    pub status: AutomationRunStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub claim_token: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub claim_started_at: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub claim_until_at: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scheduled_for: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trigger_event_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub started_at: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completed_at: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub report_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub attempt_count: u32,
    pub created_at: String,
    pub updated_at: String,
    /// Stable monotonic insertion sequence used for ordinal calculation.
    #[serde(default)]
    pub seq: u64,
}

/// Persisted `cron_event_log` record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CronEventLogRecord {
    pub event_id: String,
    pub event_type: String,
    pub source: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subject: Option<String>,
    pub occurred_at: String,
    pub received_at: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workspace_root: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dedupe_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub payload: Option<Map<String, Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attributes: Option<Map<String, Value>>,
    pub processing_status: AutomationEventProcessingStatus,
    pub matched_spec_count: u32,
    pub queued_run_count: u32,
    pub suppressed_count: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub created_at: String,
    pub updated_at: String,
}

/// Claimed run bundle returned by `CronStore::claim_due_runs`.
#[derive(Debug, Clone, PartialEq)]
pub struct ClaimedCronRun {
    pub run: CronRunRecord,
    pub spec: CronSpecRecord,
    pub claim_token: String,
}

/// Input to `CronStore::upsert_spec`.
#[derive(Debug, Clone)]
pub struct UpsertSpecInput {
    pub external_id: String,
    pub source_path: String,
    pub trigger_kind: AutomationTriggerKind,
    pub source_mtime_ms: Option<u64>,
    pub source_hash: Option<String>,
    pub parse_status: AutomationSpecParseStatus,
    pub parse_error: Option<String>,
    pub spec: Option<CronSpec>,
    pub max_parallel: Option<u32>,
}

/// Result of `CronStore::upsert_spec`.
#[derive(Debug, Clone)]
pub struct UpsertSpecResult {
    pub record: CronSpecRecord,
    pub created: bool,
    pub revision_bumped: bool,
}

/// Input to `CronStore::enqueue_run`.
#[derive(Debug, Clone)]
pub struct EnqueueRunInput {
    pub spec_id: String,
    pub spec_revision: u64,
    pub trigger_kind: AutomationRunTriggerKind,
    pub scheduled_for: Option<String>,
    pub trigger_event_id: Option<String>,
}

/// Result of `CronStore::materialize_due_schedule_run`.
#[derive(Debug, Clone)]
pub struct MaterializeScheduleRunResult {
    pub queued: bool,
    pub run: Option<CronRunRecord>,
    pub next_run_at: Option<String>,
}

/// Options for `CronStore::claim_due_runs`.
#[derive(Debug, Clone)]
pub struct ClaimRunsOptions {
    pub now_iso: String,
    pub lease_ms: u64,
    pub max_concurrency: usize,
    pub limit: usize,
}

/// Filter options for listing automation specs.
#[derive(Debug, Clone, Default)]
pub struct ListSpecsOptions {
    pub trigger_kind: Option<AutomationTriggerKind>,
    pub enabled: Option<bool>,
    pub parse_status: Option<AutomationSpecParseStatus>,
    pub include_removed: bool,
    pub limit: Option<usize>,
}

/// Filter options for listing automation runs.
#[derive(Debug, Clone, Default)]
pub struct ListRunsOptions {
    pub spec_id: Option<String>,
    pub statuses: Option<Vec<AutomationRunStatus>>,
    pub limit: Option<usize>,
}

/// Filter options for listing automation event logs.
#[derive(Debug, Clone, Default)]
pub struct ListEventLogsOptions {
    pub event_type: Option<String>,
    pub source: Option<String>,
    pub processing_status: Option<AutomationEventProcessingStatus>,
    pub limit: Option<usize>,
}

/// Reason an incoming automation event was suppressed for a spec (or globally).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CronEventSuppressionReason {
    DuplicateEvent,
    FilterMismatch,
    DedupeWindow,
    Cooldown,
}

/// Details of a single suppression produced during `ingest_event`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CronEventSuppression {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spec_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub external_id: Option<String>,
    pub reason: CronEventSuppressionReason,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dedupe_key: Option<String>,
}

/// Result returned by `CronEventIngress::ingest_event` / `AutomationController::ingest_event`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AutomationEventIngressResult {
    pub event: CronEventLogRecord,
    pub duplicate: bool,
    pub matched_spec_ids: Vec<String>,
    pub queued_runs: Vec<CronRunRecord>,
    pub suppressions: Vec<CronEventSuppression>,
}

/// Cron spec directory scope (mirrors `ClineCoreAutomationOptions["cronScope"]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CronScope {
    Global,
    /// Alias for `Global` (matches Cline's `"user"` scope).
    User,
    Workspace,
}

impl CronScope {
    pub fn normalized(self) -> Self {
        match self {
            Self::User => Self::Global,
            other => other,
        }
    }
}

/// Spec directory resolution options (mirrors `ResolveCronSpecsDirOptions`).
#[derive(Debug, Clone, Default)]
pub struct CronSpecsLocation {
    pub cron_specs_dir: Option<PathBuf>,
    pub scope: Option<CronScope>,
    pub workspace_root: Option<PathBuf>,
}

/// Resolve the cron specs directory matching Cline's `resolveCronSpecsDir`.
pub fn resolve_cron_specs_dir(location: &CronSpecsLocation) -> AutomationResult<PathBuf> {
    if let Some(dir) = &location.cron_specs_dir {
        if !dir.as_os_str().is_empty() {
            return Ok(dir.clone());
        }
    }
    if matches!(location.scope.map(CronScope::normalized), Some(CronScope::Workspace)) {
        let ws = location
            .workspace_root
            .as_ref()
            .filter(|p| !p.as_os_str().is_empty())
            .ok_or_else(|| {
                AutomationError::InvalidConfig(
                    "workspace_root is required for workspace cron scope".into(),
                )
            })?;
        return Ok(ws.join(".cline").join("cron"));
    }
    Ok(resolve_global_cline_dir()?.join("cron"))
}

/// Resolve the derived reports directory `<cron_specs_dir>/reports`.
pub fn resolve_cron_reports_dir(location: &CronSpecsLocation) -> AutomationResult<PathBuf> {
    Ok(resolve_cron_specs_dir(location)?.join("reports"))
}

/// Resolve the event specs directory `<cron_specs_dir>/events`.
pub fn resolve_cron_events_dir(location: &CronSpecsLocation) -> AutomationResult<PathBuf> {
    Ok(resolve_cron_specs_dir(location)?.join("events"))
}

/// Resolve `$CLINE_DIR` or `~/.cline` (consistent with `skills.rs`).
pub fn resolve_global_cline_dir() -> AutomationResult<PathBuf> {
    if let Some(custom) = std::env::var_os("CLINE_DIR") {
        let path = PathBuf::from(custom);
        if !path.as_os_str().is_empty() {
            return Ok(path);
        }
    }
    let home = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .filter(|p| !p.as_os_str().is_empty() && p != Path::new("~"))
        .ok_or_else(|| {
            AutomationError::InvalidConfig("unable to resolve home directory for ~/.cline".into())
        })?;
    Ok(home.join(".cline"))
}

/// Current UTC time formatted as RFC3339 millisecond ISO string (e.g. `2026-12-14T01:23:45.678Z`).
pub fn now_iso() -> String {
    millis_to_iso(now_epoch_ms())
}

/// Current epoch milliseconds.
pub fn now_epoch_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
}

/// Convert epoch milliseconds to RFC3339 UTC string with millisecond precision.
pub fn millis_to_iso(ms: i64) -> String {
    Utc.timestamp_millis_opt(ms)
        .single()
        .unwrap_or_else(Utc::now)
        .to_rfc3339_opts(SecondsFormat::Millis, true)
}

/// Parse an RFC3339 ISO string to epoch milliseconds.
pub fn parse_iso_millis(iso: &str) -> Option<i64> {
    DateTime::parse_from_rfc3339(iso.trim())
        .ok()
        .map(|dt| dt.timestamp_millis())
}

/// Generate a unique, URL-safe prefixed ID without external UUID crates.
pub fn generate_id(prefix: &str) -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(1);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let pid = std::process::id();
    format!("{prefix}_{nanos:x}_{pid:x}_{seq:x}")
}

/// Canonical deterministic JSON serialization (sorted object keys) used for SHA-256 content hashing.
pub fn stable_json_stringify(value: &Value) -> String {
    match value {
        Value::Null => "null".into(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => serde_json::to_string(s).unwrap_or_else(|_| "\"\"".into()),
        Value::Array(items) => {
            let parts: Vec<String> = items.iter().map(stable_json_stringify).collect();
            format!("[{}]", parts.join(","))
        }
        Value::Object(map) => {
            let sorted: BTreeMap<&String, &Value> = map.iter().collect();
            let parts: Vec<String> = sorted
                .into_iter()
                .map(|(k, v)| {
                    let key_json = serde_json::to_string(k).unwrap_or_else(|_| "\"\"".into());
                    format!("{key_json}:{}", stable_json_stringify(v))
                })
                .collect();
            format!("{{{}}}", parts.join(","))
        }
    }
}
