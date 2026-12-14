//! Automation & Scheduler subsystem modeled after Cline's `ClineCore` automation,
//! `@cline/shared/src/{automation,cron}`, and `@cline/core/src/cron/*`.
//!
//! Provides file-based markdown specs (`*.md`, `*.cron.md`, `events/*.event.md`),
//! timezone-aware 5-field cron evaluation, durable operational storage (atomic JSON
//! default + optional SQLite WAL under feature `sqlite`), disk reconciliation and
//! recursive watching, durable event ingress, headless agent execution with derived
//! Markdown reports, programmatic `ScheduleService` + opt-in `scheduled_task_tool`,
//! and the top-level [`LoccleCore`] / [`AutomationController`] façade.

mod core_facade;
mod event_ingress;
mod materializer;
mod reconciler;
mod report_writer;
mod runner;
mod schedule_service;
mod schedule_tool;
mod scheduler;
mod service;
mod spec_parser;
#[cfg(feature = "sqlite")]
mod sqlite_store;
mod store;
mod types;
mod watcher;

pub use core_facade::{
    AutomationConfig, AutomationController, AutomationEventEmitter, AutomationOptions, LoccleCore,
    LoccleCoreOptions,
};
pub use event_ingress::{CronEventIngress, automation_event_matches_filters};
pub use materializer::{CronMaterializer, MaterializeSummary};
pub use reconciler::{CronReconciler, ReconcileChange, ReconcileSummary};
pub use report_writer::{CronRunReportData, CronRunReportToolCall, write_cron_run_report};
pub use runner::{
    AgentConfigFactory, AutomationRunRequest, AutomationRunTurnResult, AutomationRuntimeHandler,
    CronRunner, CronRunnerOptions, DEFAULT_CLAIM_LEASE_SECONDS, DEFAULT_GLOBAL_MAX_CONCURRENCY,
    DEFAULT_POLL_INTERVAL_MS, LocalAutomationRuntimeHandler, MIN_CLAIM_LEASE_SECONDS,
    MIN_POLL_INTERVAL_MS, SESSION_META_HISTORY_ORIGIN, SESSION_META_SCHEDULE_EXECUTION_ID,
    SESSION_META_SCHEDULE_ID, SESSION_META_SCHEDULE_NAME, SESSION_META_SCHEDULE_RUN_NUMBER,
    build_automation_prompt, build_headless_tool_policies, build_notes_system_prompt_section,
    build_run_session_metadata,
};
pub use schedule_service::{
    ListSchedulesOptions, ScheduleCreateInput, ScheduleRecord, ScheduleService, ScheduleUpdateInput,
};
pub use schedule_tool::{
    SCHEDULED_TASK_SUCCESS_CONTEXT, SCHEDULED_TASK_TOOL_NAME, ScheduledTaskTool,
    scheduled_task_tool,
};
pub use scheduler::{
    ParsedCron, get_next_cron_time, parse_cron, validate_cron_pattern, validate_cron_schedule,
    validate_timezone,
};
pub use service::{CronService, CronServiceOptions};
pub use spec_parser::{
    ALLOWED_AUTOMATION_TOOL_NAMES, compute_content_hash, infer_trigger_kind_from_path,
    parse_cron_spec_file, split_frontmatter,
};
#[cfg(feature = "sqlite")]
pub use sqlite_store::SqliteCronStore;
pub use store::{
    CronEventTx, CronStore, EventLogProcessingUpdate, FileCronStore, InsertEventLogResult,
};
pub use types::{
    AutomationError, AutomationEventEnvelope, AutomationEventIngressResult,
    AutomationEventProcessingStatus, AutomationResult, AutomationRunStatus,
    AutomationRunTriggerKind, AutomationSpecParseStatus, AutomationTriggerKind, ClaimRunsOptions,
    ClaimedCronRun, CronEventLogRecord, CronEventSuppression, CronEventSuppressionReason,
    CronRunRecord, CronScope, CronSpec, CronSpecCommonFields, CronSpecExtensionKind, CronSpecMode,
    CronSpecModelSelection, CronSpecParseResult, CronSpecRecord, CronSpecsLocation,
    EnqueueRunInput, ListEventLogsOptions, ListRunsOptions, ListSpecsOptions,
    MANAGED_SCHEDULE_PATH_PREFIX, MANAGED_SCHEDULE_SOURCE, MaterializeScheduleRunResult,
    ONE_TIME_SCHEDULE_CRON_PATTERN, ONE_TIME_SCHEDULE_RUN_AT_METADATA_KEY, UpsertSpecInput,
    UpsertSpecResult, generate_id, millis_to_iso, now_epoch_ms, now_iso, parse_iso_millis,
    resolve_cron_events_dir, resolve_cron_reports_dir, resolve_cron_specs_dir,
    resolve_global_cline_dir, stable_json_stringify,
};
pub use watcher::{CronWatcher, DEFAULT_WATCHER_DEBOUNCE_MS};
