//! Durable operational store abstraction (`CronStore`) plus default atomic JSON-file
//! backend (`FileCronStore`) for `cron_specs`, `cron_runs`, and `cron_event_log`.
//!
//! Mirrors the invariants of `cron/store/sqlite-cron-store.ts` in `@cline/core`.
//! For multi-process atomic SQLite WAL coordination, enable Cargo feature `sqlite`
//! and use [`super::sqlite_store::SqliteCronStore`].

use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use serde::{Deserialize, Serialize};

use super::scheduler::get_next_cron_time;
use super::types::{
    AutomationError, AutomationEventEnvelope, AutomationEventProcessingStatus, AutomationResult,
    AutomationRunStatus, AutomationRunTriggerKind, AutomationSpecParseStatus,
    AutomationTriggerKind, ClaimRunsOptions, ClaimedCronRun, CronEventLogRecord, CronRunRecord,
    CronSpec, CronSpecRecord, EnqueueRunInput, ListEventLogsOptions, ListRunsOptions,
    ListSpecsOptions, MaterializeScheduleRunResult, UpsertSpecInput, UpsertSpecResult,
    generate_id, millis_to_iso, now_iso, parse_iso_millis,
};

/// Result of inserting a normalized event log entry.
#[derive(Debug, Clone)]
pub struct InsertEventLogResult {
    pub record: CronEventLogRecord,
    pub created: bool,
}

/// Processing summary update for a persisted event log entry.
#[derive(Debug, Clone)]
pub struct EventLogProcessingUpdate {
    pub status: AutomationEventProcessingStatus,
    pub matched_spec_count: u32,
    pub queued_run_count: u32,
    pub suppressed_count: u32,
    pub error: Option<String>,
}

/// Transactional operations exposed inside [`CronStore::with_event_tx`].
/// If the closure returns `Err`, all writes inside the transaction are rolled back.
pub trait CronEventTx {
    fn insert_event_log(
        &mut self,
        event: &AutomationEventEnvelope,
        received_at_iso: &str,
    ) -> AutomationResult<InsertEventLogResult>;

    fn list_event_specs_for_type(&self, event_type: &str) -> AutomationResult<Vec<CronSpecRecord>>;

    fn find_queued_event_run_for_dedupe(
        &self,
        spec_id: &str,
        dedupe_key: &str,
    ) -> AutomationResult<Option<CronRunRecord>>;

    fn update_queued_event_run_for_debounce(
        &mut self,
        run_id: &str,
        trigger_event_id: &str,
        scheduled_for: &str,
    ) -> AutomationResult<Option<CronRunRecord>>;

    fn has_recent_event_run_for_dedupe(
        &self,
        spec_id: &str,
        dedupe_key: &str,
        since_iso: &str,
    ) -> AutomationResult<bool>;

    fn has_recent_event_run_for_spec(
        &self,
        spec_id: &str,
        since_iso: &str,
    ) -> AutomationResult<bool>;

    fn enqueue_event_run(&mut self, input: EnqueueRunInput) -> AutomationResult<CronRunRecord>;

    fn update_event_log_processing(
        &mut self,
        event_id: &str,
        update: EventLogProcessingUpdate,
    ) -> AutomationResult<()>;

    fn get_event_log(&self, event_id: &str) -> AutomationResult<Option<CronEventLogRecord>>;
}

/// Operational storage contract for specs, runs, and event logs.
pub trait CronStore: Send + Sync {
    fn upsert_spec(&self, input: UpsertSpecInput) -> AutomationResult<UpsertSpecResult>;
    fn get_spec(&self, spec_id: &str) -> AutomationResult<Option<CronSpecRecord>>;
    fn get_spec_by_source_path(&self, source_path: &str)
    -> AutomationResult<Option<CronSpecRecord>>;
    fn get_spec_by_external_id(&self, external_id: &str)
    -> AutomationResult<Option<CronSpecRecord>>;
    fn list_specs(&self, options: &ListSpecsOptions) -> AutomationResult<Vec<CronSpecRecord>>;
    fn mark_spec_removed(&self, spec_id: &str) -> AutomationResult<bool>;
    fn delete_spec(&self, spec_id: &str) -> AutomationResult<bool>;
    fn update_spec_next_run_at(
        &self,
        spec_id: &str,
        next_run_at: Option<&str>,
    ) -> AutomationResult<()>;

    fn has_consumed_one_off_revision(
        &self,
        spec_id: &str,
        spec_revision: u64,
    ) -> AutomationResult<bool>;
    fn enqueue_run(&self, input: EnqueueRunInput) -> AutomationResult<CronRunRecord>;
    fn materialize_due_schedule_run(
        &self,
        spec_id: &str,
        now_ms: i64,
    ) -> AutomationResult<MaterializeScheduleRunResult>;

    fn get_run(&self, run_id: &str) -> AutomationResult<Option<CronRunRecord>>;
    fn list_runs(&self, options: &ListRunsOptions) -> AutomationResult<Vec<CronRunRecord>>;
    fn get_run_ordinal(&self, run_id: &str) -> AutomationResult<Option<u64>>;
    fn cancel_queued_runs_for_spec(&self, spec_id: &str) -> AutomationResult<usize>;
    fn cancel_superseded_schedule_runs(&self) -> AutomationResult<usize>;

    fn claim_due_runs(&self, options: &ClaimRunsOptions) -> AutomationResult<Vec<ClaimedCronRun>>;
    fn renew_claim(
        &self,
        run_id: &str,
        claim_token: &str,
        lease_until_iso: &str,
    ) -> AutomationResult<bool>;
    fn attach_run_session(
        &self,
        run_id: &str,
        claim_token: &str,
        session_id: &str,
    ) -> AutomationResult<bool>;
    fn complete_run(
        &self,
        run_id: &str,
        claim_token: &str,
        report_path: Option<&str>,
    ) -> AutomationResult<bool>;
    fn fail_run(
        &self,
        run_id: &str,
        claim_token: &str,
        error: &str,
        report_path: Option<&str>,
    ) -> AutomationResult<bool>;
    fn cancel_run(
        &self,
        run_id: &str,
        claim_token: Option<&str>,
        error: Option<&str>,
    ) -> AutomationResult<bool>;

    fn get_event_log(&self, event_id: &str) -> AutomationResult<Option<CronEventLogRecord>>;
    fn list_event_logs(
        &self,
        options: &ListEventLogsOptions,
    ) -> AutomationResult<Vec<CronEventLogRecord>>;

    /// Execute an atomic event acceptance + fan-out transaction.
    fn run_event_tx(
        &self,
        work: &mut dyn FnMut(&mut dyn CronEventTx) -> AutomationResult<()>,
    ) -> AutomationResult<()>;
}

/// Apply parsed `CronSpec` fields onto a `CronSpecRecord` (shared between backends).
pub(crate) fn apply_spec_fields(record: &mut CronSpecRecord, spec: &CronSpec) {
    let common = spec.common();
    record.title = common
        .title
        .clone()
        .unwrap_or_else(|| record.external_id.clone());
    record.prompt = common.prompt.clone();
    record.workspace_root = common.workspace_root.clone();
    record.mode = common.mode;
    record.system_prompt = common.system_prompt.clone();
    record.provider_id = common
        .model_selection
        .as_ref()
        .and_then(|m| m.provider_id.clone());
    record.model_id = common
        .model_selection
        .as_ref()
        .and_then(|m| m.model_id.clone());
    record.max_iterations = common.max_iterations;
    record.timeout_seconds = common.timeout_seconds;
    record.tools = common.tools.clone();
    record.notes_directory = common.notes_directory.clone();
    record.extensions = common.extensions.clone();
    record.source = common.source.clone();
    record.tags = common.tags.clone();
    record.enabled = common.enabled.unwrap_or(true);
    record.metadata = common.metadata.clone();

    match spec {
        CronSpec::OneOff { .. } => {
            record.schedule_expr = None;
            record.timezone = None;
            record.event_type = None;
            record.filters = None;
            record.debounce_seconds = None;
            record.dedupe_window_seconds = None;
            record.cooldown_seconds = None;
        }
        CronSpec::Schedule {
            schedule, timezone, ..
        } => {
            record.schedule_expr = Some(schedule.clone());
            record.timezone = timezone.clone();
            record.event_type = None;
            record.filters = None;
            record.debounce_seconds = None;
            record.dedupe_window_seconds = None;
            record.cooldown_seconds = None;
        }
        CronSpec::Event {
            event,
            filters,
            debounce_seconds,
            dedupe_window_seconds,
            cooldown_seconds,
            max_parallel,
            ..
        } => {
            record.schedule_expr = None;
            record.timezone = None;
            record.event_type = Some(event.clone());
            record.filters = filters.clone();
            record.debounce_seconds = *debounce_seconds;
            record.dedupe_window_seconds = *dedupe_window_seconds;
            record.cooldown_seconds = *cooldown_seconds;
            record.max_parallel = *max_parallel;
        }
    }
}

// =============================================================================
// Default Atomic JSON File Store (`FileCronStore`)
// =============================================================================

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct FileCronState {
    version: u32,
    next_run_seq: u64,
    specs: HashMap<String, CronSpecRecord>,
    runs: HashMap<String, CronRunRecord>,
    events: HashMap<String, CronEventLogRecord>,
}

/// Default single-process durable [`CronStore`] persisted atomically to a JSON file.
///
/// Format is specific to Loccle SDK (not compatible with Cline's `cron.db`).
/// When multi-process coordination is required, enable the `sqlite` Cargo feature
/// and use [`super::sqlite_store::SqliteCronStore`].
#[derive(Debug)]
pub struct FileCronStore {
    path: PathBuf,
    state: Mutex<FileCronState>,
}

impl FileCronStore {
    /// Open or create a file-backed cron store at `path`. Parent directories are created.
    pub fn open(path: impl AsRef<Path>) -> AutomationResult<Self> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let state = if path.exists() {
            let bytes = fs::read(&path)?;
            if bytes.is_empty() {
                FileCronState {
                    version: 1,
                    next_run_seq: 1,
                    ..Default::default()
                }
            } else {
                let parsed: FileCronState = serde_json::from_slice(&bytes).map_err(|e| {
                    AutomationError::Storage(format!("corrupt cron store file: {e}"))
                })?;
                if parsed.version != 1 {
                    return Err(AutomationError::Storage(format!(
                        "unsupported cron store version: {}",
                        parsed.version
                    )));
                }
                parsed
            }
        } else {
            FileCronState {
                version: 1,
                next_run_seq: 1,
                ..Default::default()
            }
        };
        Ok(Self {
            path,
            state: Mutex::new(state),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    fn persist_state(&self, state: &FileCronState) -> AutomationResult<()> {
        let parent = self
            .path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent)?;
        let mut builder = tempfile::Builder::new();
        builder.prefix(".cron_store_");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            builder.permissions(fs::Permissions::from_mode(0o600));
        }
        let mut tmp = builder.tempfile_in(parent)?;
        serde_json::to_writer(&mut tmp, state)
            .map_err(|e| AutomationError::Storage(e.to_string()))?;
        tmp.flush()?;
        tmp.as_file().sync_all()?;
        tmp.persist(&self.path)
            .map_err(|e| AutomationError::Io(e.error))?;
        Ok(())
    }

    fn lock_state(&self) -> AutomationResult<std::sync::MutexGuard<'_, FileCronState>> {
        self.state
            .lock()
            .map_err(|_| AutomationError::Storage("FileCronStore lock poisoned".into()))
    }
}

struct FileEventTx<'a> {
    state: &'a mut FileCronState,
}

impl CronEventTx for FileEventTx<'_> {
    fn insert_event_log(
        &mut self,
        event: &AutomationEventEnvelope,
        received_at_iso: &str,
    ) -> AutomationResult<InsertEventLogResult> {
        let event_id = event.event_id.trim();
        if event_id.is_empty() {
            return Err(AutomationError::InvalidEvent(
                "automation event requires eventId".into(),
            ));
        }
        let event_type = event.event_type.trim();
        if event_type.is_empty() {
            return Err(AutomationError::InvalidEvent(
                "automation event requires eventType".into(),
            ));
        }
        let source = event.source.trim();
        if source.is_empty() {
            return Err(AutomationError::InvalidEvent(
                "automation event requires source".into(),
            ));
        }
        if let Some(existing) = self.state.events.get(event_id) {
            return Ok(InsertEventLogResult {
                record: existing.clone(),
                created: false,
            });
        }
        let now = now_iso();
        let occurred = if event.occurred_at.trim().is_empty() {
            received_at_iso.to_string()
        } else {
            event.occurred_at.trim().to_string()
        };
        let record = CronEventLogRecord {
            event_id: event_id.to_string(),
            event_type: event_type.to_string(),
            source: source.to_string(),
            subject: event.subject.clone(),
            occurred_at: occurred,
            received_at: received_at_iso.to_string(),
            workspace_root: event.workspace_root.clone(),
            dedupe_key: event.dedupe_key.clone(),
            payload: event.payload.clone(),
            attributes: event.attributes.clone(),
            processing_status: AutomationEventProcessingStatus::Received,
            matched_spec_count: 0,
            queued_run_count: 0,
            suppressed_count: 0,
            error: None,
            created_at: now.clone(),
            updated_at: now,
        };
        self.state
            .events
            .insert(record.event_id.clone(), record.clone());
        Ok(InsertEventLogResult {
            record,
            created: true,
        })
    }

    fn list_event_specs_for_type(&self, event_type: &str) -> AutomationResult<Vec<CronSpecRecord>> {
        let mut specs: Vec<CronSpecRecord> = self
            .state
            .specs
            .values()
            .filter(|s| {
                s.trigger_kind == AutomationTriggerKind::Event
                    && s.enabled
                    && !s.removed
                    && s.parse_status == AutomationSpecParseStatus::Valid
                    && s.event_type.as_deref() == Some(event_type)
            })
            .cloned()
            .collect();
        specs.sort_by(|a, b| a.spec_id.cmp(&b.spec_id));
        Ok(specs)
    }

    fn find_queued_event_run_for_dedupe(
        &self,
        spec_id: &str,
        dedupe_key: &str,
    ) -> AutomationResult<Option<CronRunRecord>> {
        let mut candidates: Vec<&CronRunRecord> = self
            .state
            .runs
            .values()
            .filter(|r| {
                if r.spec_id != spec_id
                    || r.trigger_kind != AutomationRunTriggerKind::Event
                    || r.status != AutomationRunStatus::Queued
                {
                    return false;
                }
                let Some(ev_id) = r.trigger_event_id.as_deref() else {
                    return false;
                };
                self.state
                    .events
                    .get(ev_id)
                    .and_then(|ev| ev.dedupe_key.as_deref())
                    == Some(dedupe_key)
            })
            .collect();
        candidates.sort_by(|a, b| b.seq.cmp(&a.seq));
        Ok(candidates.first().map(|r| (*r).clone()))
    }

    fn update_queued_event_run_for_debounce(
        &mut self,
        run_id: &str,
        trigger_event_id: &str,
        scheduled_for: &str,
    ) -> AutomationResult<Option<CronRunRecord>> {
        let Some(run) = self.state.runs.get_mut(run_id) else {
            return Ok(None);
        };
        if run.status != AutomationRunStatus::Queued {
            return Ok(None);
        }
        run.trigger_event_id = Some(trigger_event_id.to_string());
        run.scheduled_for = Some(scheduled_for.to_string());
        run.updated_at = now_iso();
        Ok(Some(run.clone()))
    }

    fn has_recent_event_run_for_dedupe(
        &self,
        spec_id: &str,
        dedupe_key: &str,
        since_iso: &str,
    ) -> AutomationResult<bool> {
        let since_ms = parse_iso_millis(since_iso).unwrap_or(0);
        Ok(self.state.runs.values().any(|r| {
            if r.spec_id != spec_id
                || r.trigger_kind != AutomationRunTriggerKind::Event
                || r.status == AutomationRunStatus::Cancelled
            {
                return false;
            }
            let created_ms = parse_iso_millis(&r.created_at).unwrap_or(0);
            if created_ms < since_ms {
                return false;
            }
            let Some(ev_id) = r.trigger_event_id.as_deref() else {
                return false;
            };
            self.state
                .events
                .get(ev_id)
                .and_then(|ev| ev.dedupe_key.as_deref())
                == Some(dedupe_key)
        }))
    }

    fn has_recent_event_run_for_spec(
        &self,
        spec_id: &str,
        since_iso: &str,
    ) -> AutomationResult<bool> {
        let since_ms = parse_iso_millis(since_iso).unwrap_or(0);
        Ok(self.state.runs.values().any(|r| {
            r.spec_id == spec_id
                && r.trigger_kind == AutomationRunTriggerKind::Event
                && r.status != AutomationRunStatus::Cancelled
                && parse_iso_millis(&r.created_at).unwrap_or(0) >= since_ms
        }))
    }

    fn enqueue_event_run(&mut self, input: EnqueueRunInput) -> AutomationResult<CronRunRecord> {
        enqueue_run_in_memory(self.state, input)
    }

    fn update_event_log_processing(
        &mut self,
        event_id: &str,
        update: EventLogProcessingUpdate,
    ) -> AutomationResult<()> {
        if let Some(ev) = self.state.events.get_mut(event_id) {
            ev.processing_status = update.status;
            ev.matched_spec_count = update.matched_spec_count;
            ev.queued_run_count = update.queued_run_count;
            ev.suppressed_count = update.suppressed_count;
            ev.error = update.error;
            ev.updated_at = now_iso();
        }
        Ok(())
    }

    fn get_event_log(&self, event_id: &str) -> AutomationResult<Option<CronEventLogRecord>> {
        Ok(self.state.events.get(event_id).cloned())
    }
}

fn enqueue_run_in_memory(
    state: &mut FileCronState,
    input: EnqueueRunInput,
) -> AutomationResult<CronRunRecord> {
    if !state.specs.contains_key(&input.spec_id) {
        return Err(AutomationError::Storage(format!(
            "spec '{}' not found",
            input.spec_id
        )));
    }
    if input.trigger_kind == AutomationRunTriggerKind::OneOff {
        let already = state.runs.values().any(|r| {
            r.spec_id == input.spec_id
                && r.spec_revision == input.spec_revision
                && r.trigger_kind == AutomationRunTriggerKind::OneOff
        });
        if already {
            return Err(AutomationError::Storage(format!(
                "one_off run already exists for spec '{}' revision {}",
                input.spec_id, input.spec_revision
            )));
        }
    }
    let now = now_iso();
    let seq = state.next_run_seq;
    state.next_run_seq = state.next_run_seq.saturating_add(1);
    let run = CronRunRecord {
        run_id: generate_id("crun"),
        spec_id: input.spec_id,
        spec_revision: input.spec_revision,
        trigger_kind: input.trigger_kind,
        status: AutomationRunStatus::Queued,
        claim_token: None,
        claim_started_at: None,
        claim_until_at: None,
        scheduled_for: input.scheduled_for,
        trigger_event_id: input.trigger_event_id,
        started_at: None,
        completed_at: None,
        session_id: None,
        report_path: None,
        error: None,
        attempt_count: 0,
        created_at: now.clone(),
        updated_at: now,
        seq,
    };
    state.runs.insert(run.run_id.clone(), run.clone());
    Ok(run)
}

impl CronStore for FileCronStore {
    fn upsert_spec(&self, input: UpsertSpecInput) -> AutomationResult<UpsertSpecResult> {
        let mut state = self.lock_state()?;
        let now = now_iso();

        let existing_id = state
            .specs
            .values()
            .find(|s| s.source_path == input.source_path)
            .map(|s| s.spec_id.clone());

        let (record, created, revision_bumped) = if let Some(spec_id) = existing_id {
            let mut rec = state.specs.get(&spec_id).unwrap().clone();
            let hash_changed = rec.source_hash != input.source_hash;
            let revived = rec.removed;
            let became_valid = rec.parse_status != AutomationSpecParseStatus::Valid
                && input.parse_status == AutomationSpecParseStatus::Valid;
            let revision_bumped = hash_changed || revived || became_valid;
            if revision_bumped {
                rec.revision = rec.revision.saturating_add(1);
            }
            rec.external_id = input.external_id;
            rec.trigger_kind = input.trigger_kind;
            rec.source_mtime_ms = input.source_mtime_ms;
            rec.source_hash = input.source_hash;
            rec.parse_status = input.parse_status;
            rec.parse_error = input.parse_error;
            rec.removed = false;
            if let Some(spec) = &input.spec {
                apply_spec_fields(&mut rec, spec);
            } else {
                rec.enabled = false;
            }
            if let Some(mp) = input.max_parallel {
                rec.max_parallel = Some(mp);
            }
            if !rec.enabled || rec.parse_status == AutomationSpecParseStatus::Invalid {
                rec.next_run_at = None;
            }
            rec.updated_at = now.clone();

            if rec.trigger_kind == AutomationTriggerKind::OneOff
                && (revision_bumped
                    || !rec.enabled
                    || rec.parse_status == AutomationSpecParseStatus::Invalid)
            {
                for run in state.runs.values_mut() {
                    if run.spec_id == rec.spec_id
                        && run.trigger_kind == AutomationRunTriggerKind::OneOff
                        && run.status == AutomationRunStatus::Queued
                    {
                        run.status = AutomationRunStatus::Cancelled;
                        run.updated_at = now.clone();
                    }
                }
            }

            state.specs.insert(rec.spec_id.clone(), rec.clone());
            (rec, false, revision_bumped)
        } else {
            let mut rec = CronSpecRecord {
                spec_id: generate_id("cspec"),
                external_id: input.external_id.clone(),
                source_path: input.source_path,
                trigger_kind: input.trigger_kind,
                source_mtime_ms: input.source_mtime_ms,
                source_hash: input.source_hash,
                parse_status: input.parse_status,
                parse_error: input.parse_error,
                enabled: input.spec.is_some(),
                removed: false,
                title: input.external_id,
                prompt: None,
                workspace_root: None,
                schedule_expr: None,
                timezone: None,
                event_type: None,
                filters: None,
                debounce_seconds: None,
                dedupe_window_seconds: None,
                cooldown_seconds: None,
                mode: None,
                system_prompt: None,
                provider_id: None,
                model_id: None,
                max_iterations: None,
                timeout_seconds: None,
                max_parallel: input.max_parallel,
                tools: None,
                notes_directory: None,
                extensions: None,
                source: None,
                tags: None,
                metadata: None,
                revision: 1,
                last_materialized_run_id: None,
                last_run_at: None,
                next_run_at: None,
                created_at: now.clone(),
                updated_at: now,
            };
            if let Some(spec) = &input.spec {
                apply_spec_fields(&mut rec, spec);
            }
            if let Some(mp) = input.max_parallel {
                rec.max_parallel = Some(mp);
            }
            state.specs.insert(rec.spec_id.clone(), rec.clone());
            (rec, true, false)
        };

        self.persist_state(&state)?;
        Ok(UpsertSpecResult {
            record,
            created,
            revision_bumped,
        })
    }

    fn get_spec(&self, spec_id: &str) -> AutomationResult<Option<CronSpecRecord>> {
        Ok(self.lock_state()?.specs.get(spec_id).cloned())
    }

    fn get_spec_by_source_path(
        &self,
        source_path: &str,
    ) -> AutomationResult<Option<CronSpecRecord>> {
        Ok(self
            .lock_state()?
            .specs
            .values()
            .find(|s| s.source_path == source_path)
            .cloned())
    }

    fn get_spec_by_external_id(
        &self,
        external_id: &str,
    ) -> AutomationResult<Option<CronSpecRecord>> {
        Ok(self
            .lock_state()?
            .specs
            .values()
            .find(|s| s.external_id == external_id && !s.removed)
            .cloned())
    }

    fn list_specs(&self, options: &ListSpecsOptions) -> AutomationResult<Vec<CronSpecRecord>> {
        let state = self.lock_state()?;
        let mut specs: Vec<CronSpecRecord> = state
            .specs
            .values()
            .filter(|s| {
                if !options.include_removed && s.removed {
                    return false;
                }
                if let Some(kind) = options.trigger_kind {
                    if s.trigger_kind != kind {
                        return false;
                    }
                }
                if let Some(enabled) = options.enabled {
                    if s.enabled != enabled {
                        return false;
                    }
                }
                if let Some(parse_status) = options.parse_status {
                    if s.parse_status != parse_status {
                        return false;
                    }
                }
                true
            })
            .cloned()
            .collect();
        specs.sort_by(|a, b| b.updated_at.cmp(&a.updated_at).then(a.spec_id.cmp(&b.spec_id)));
        if let Some(limit) = options.limit {
            specs.truncate(limit);
        }
        Ok(specs)
    }

    fn mark_spec_removed(&self, spec_id: &str) -> AutomationResult<bool> {
        let mut state = self.lock_state()?;
        let Some(spec) = state.specs.get_mut(spec_id) else {
            return Ok(false);
        };
        spec.removed = true;
        spec.enabled = false;
        spec.next_run_at = None;
        spec.updated_at = now_iso();
        self.persist_state(&state)?;
        Ok(true)
    }

    fn delete_spec(&self, spec_id: &str) -> AutomationResult<bool> {
        let mut state = self.lock_state()?;
        let removed = state.specs.remove(spec_id).is_some();
        if removed {
            state.runs.retain(|_, r| r.spec_id != spec_id);
            self.persist_state(&state)?;
        }
        Ok(removed)
    }

    fn update_spec_next_run_at(
        &self,
        spec_id: &str,
        next_run_at: Option<&str>,
    ) -> AutomationResult<()> {
        let mut state = self.lock_state()?;
        if let Some(spec) = state.specs.get_mut(spec_id) {
            spec.next_run_at = next_run_at.map(ToString::to_string);
            spec.updated_at = now_iso();
            self.persist_state(&state)?;
        }
        Ok(())
    }

    fn has_consumed_one_off_revision(
        &self,
        spec_id: &str,
        spec_revision: u64,
    ) -> AutomationResult<bool> {
        let state = self.lock_state()?;
        Ok(state.runs.values().any(|r| {
            r.spec_id == spec_id
                && r.spec_revision == spec_revision
                && r.trigger_kind == AutomationRunTriggerKind::OneOff
        }))
    }

    fn enqueue_run(&self, input: EnqueueRunInput) -> AutomationResult<CronRunRecord> {
        let mut state = self.lock_state()?;
        let run = enqueue_run_in_memory(&mut state, input)?;
        self.persist_state(&state)?;
        Ok(run)
    }

    fn materialize_due_schedule_run(
        &self,
        spec_id: &str,
        now_ms: i64,
    ) -> AutomationResult<MaterializeScheduleRunResult> {
        let mut state = self.lock_state()?;
        let now_str = millis_to_iso(now_ms);
        let Some(spec) = state.specs.get(spec_id).cloned() else {
            return Ok(MaterializeScheduleRunResult {
                queued: false,
                run: None,
                next_run_at: None,
            });
        };
        if spec.trigger_kind != AutomationTriggerKind::Schedule
            || !spec.enabled
            || spec.removed
            || spec.parse_status != AutomationSpecParseStatus::Valid
        {
            return Ok(MaterializeScheduleRunResult {
                queued: false,
                run: None,
                next_run_at: None,
            });
        }
        let Some(schedule_expr) = spec.schedule_expr.as_deref() else {
            return Ok(MaterializeScheduleRunResult {
                queued: false,
                run: None,
                next_run_at: None,
            });
        };

        let Some(due_at) = spec.next_run_at.clone() else {
            let initialized = millis_to_iso(get_next_cron_time(
                schedule_expr,
                now_ms,
                spec.timezone.as_deref(),
            )?);
            if let Some(s) = state.specs.get_mut(spec_id) {
                s.next_run_at = Some(initialized.clone());
                s.updated_at = now_str;
            }
            self.persist_state(&state)?;
            return Ok(MaterializeScheduleRunResult {
                queued: false,
                run: None,
                next_run_at: Some(initialized),
            });
        };

        let due_ms = parse_iso_millis(&due_at).unwrap_or(i64::MAX);
        if due_ms > now_ms {
            return Ok(MaterializeScheduleRunResult {
                queued: false,
                run: None,
                next_run_at: Some(due_at),
            });
        }

        let next_run_at = get_next_cron_time(schedule_expr, now_ms, spec.timezone.as_deref())
            .ok()
            .map(millis_to_iso);

        let run = enqueue_run_in_memory(
            &mut state,
            EnqueueRunInput {
                spec_id: spec.spec_id.clone(),
                spec_revision: spec.revision,
                trigger_kind: AutomationRunTriggerKind::Schedule,
                scheduled_for: Some(due_at),
                trigger_event_id: None,
            },
        )?;

        if let Some(s) = state.specs.get_mut(&spec.spec_id) {
            s.last_materialized_run_id = Some(run.run_id.clone());
            s.last_run_at = Some(now_str.clone());
            s.next_run_at = next_run_at.clone();
            s.updated_at = now_str;
        }
        self.persist_state(&state)?;
        Ok(MaterializeScheduleRunResult {
            queued: true,
            run: Some(run),
            next_run_at,
        })
    }

    fn get_run(&self, run_id: &str) -> AutomationResult<Option<CronRunRecord>> {
        Ok(self.lock_state()?.runs.get(run_id).cloned())
    }

    fn list_runs(&self, options: &ListRunsOptions) -> AutomationResult<Vec<CronRunRecord>> {
        let state = self.lock_state()?;
        let mut runs: Vec<CronRunRecord> = state
            .runs
            .values()
            .filter(|r| {
                if let Some(spec_id) = &options.spec_id {
                    if &r.spec_id != spec_id {
                        return false;
                    }
                }
                if let Some(statuses) = &options.statuses {
                    if !statuses.contains(&r.status) {
                        return false;
                    }
                }
                true
            })
            .cloned()
            .collect();
        runs.sort_by(|a, b| b.created_at.cmp(&a.created_at).then(b.seq.cmp(&a.seq)));
        if let Some(limit) = options.limit {
            runs.truncate(limit);
        }
        Ok(runs)
    }

    fn get_run_ordinal(&self, run_id: &str) -> AutomationResult<Option<u64>> {
        let state = self.lock_state()?;
        let Some(target) = state.runs.get(run_id) else {
            return Ok(None);
        };
        let count = state
            .runs
            .values()
            .filter(|r| {
                r.spec_id == target.spec_id
                    && (r.created_at < target.created_at
                        || (r.created_at == target.created_at && r.seq <= target.seq))
            })
            .count() as u64;
        Ok((count > 0).then_some(count))
    }

    fn cancel_queued_runs_for_spec(&self, spec_id: &str) -> AutomationResult<usize> {
        let mut state = self.lock_state()?;
        let now = now_iso();
        let mut count = 0usize;
        for run in state.runs.values_mut() {
            if run.spec_id == spec_id && run.status == AutomationRunStatus::Queued {
                run.status = AutomationRunStatus::Cancelled;
                run.completed_at = Some(now.clone());
                run.updated_at = now.clone();
                count += 1;
            }
        }
        if count > 0 {
            self.persist_state(&state)?;
        }
        Ok(count)
    }

    fn cancel_superseded_schedule_runs(&self) -> AutomationResult<usize> {
        let mut state = self.lock_state()?;
        let now = now_iso();

        let mut max_scheduled: HashMap<String, String> = HashMap::new();
        for run in state.runs.values() {
            if run.status == AutomationRunStatus::Queued
                && run.trigger_kind == AutomationRunTriggerKind::Schedule
            {
                if let Some(sf) = &run.scheduled_for {
                    max_scheduled
                        .entry(run.spec_id.clone())
                        .and_modify(|cur| {
                            if sf > cur {
                                *cur = sf.clone();
                            }
                        })
                        .or_insert_with(|| sf.clone());
                }
            }
        }

        let mut cancelled = 0usize;
        for run in state.runs.values_mut() {
            if run.status == AutomationRunStatus::Queued
                && run.trigger_kind == AutomationRunTriggerKind::Schedule
            {
                if let (Some(sf), Some(latest)) =
                    (&run.scheduled_for, max_scheduled.get(&run.spec_id))
                {
                    if sf < latest {
                        run.status = AutomationRunStatus::Cancelled;
                        run.error = Some("Skipped: superseded by a newer scheduled run".into());
                        run.completed_at = Some(now.clone());
                        run.updated_at = now.clone();
                        cancelled += 1;
                    }
                }
            }
        }
        if cancelled > 0 {
            self.persist_state(&state)?;
        }
        Ok(cancelled)
    }

    fn claim_due_runs(&self, options: &ClaimRunsOptions) -> AutomationResult<Vec<ClaimedCronRun>> {
        let mut state = self.lock_state()?;
        let now_ms = parse_iso_millis(&options.now_iso).unwrap_or_else(super::types::now_epoch_ms);
        let bounded_lease = options.lease_ms.max(1_000) as i64;
        let lease_until_iso = millis_to_iso(now_ms + bounded_lease);
        let max_concurrency = options.max_concurrency.max(1);
        let limit = options.limit.max(1);

        let mut claimed = Vec::new();
        while claimed.len() < limit {
            let active_global = state
                .runs
                .values()
                .filter(|r| {
                    r.status == AutomationRunStatus::Running
                        && r.claim_until_at
                            .as_deref()
                            .is_some_and(|u| u > options.now_iso.as_str())
                })
                .count();
            if active_global >= max_concurrency {
                break;
            }

            // Pick the earliest eligible due run that respects per-spec max_parallel.
            let mut candidates: Vec<&CronRunRecord> = state
                .runs
                .values()
                .filter(|r| {
                    let claimable_status = r.status == AutomationRunStatus::Queued
                        || (r.status == AutomationRunStatus::Running
                            && r.completed_at.is_none()
                            && r.claim_until_at
                                .as_deref()
                                .is_some_and(|u| u <= options.now_iso.as_str()));
                    if !claimable_status {
                        return false;
                    }
                    let due = r
                        .scheduled_for
                        .as_deref()
                        .is_none_or(|sf| sf <= options.now_iso.as_str());
                    if !due {
                        return false;
                    }
                    let spec_max_parallel = state
                        .specs
                        .get(&r.spec_id)
                        .and_then(|s| s.max_parallel)
                        .unwrap_or(1)
                        .max(1) as usize;
                    let active_for_spec = state
                        .runs
                        .values()
                        .filter(|active| {
                            active.spec_id == r.spec_id
                                && active.status == AutomationRunStatus::Running
                                && active
                                    .claim_until_at
                                    .as_deref()
                                    .is_some_and(|u| u > options.now_iso.as_str())
                        })
                        .count();
                    active_for_spec < spec_max_parallel
                })
                .collect();

            candidates.sort_by(|a, b| {
                let ka = a.scheduled_for.as_deref().unwrap_or(a.created_at.as_str());
                let kb = b.scheduled_for.as_deref().unwrap_or(b.created_at.as_str());
                ka.cmp(kb).then(a.seq.cmp(&b.seq))
            });

            let Some(next_id) = candidates.first().map(|r| r.run_id.clone()) else {
                break;
            };

            let claim_token = generate_id("clm");
            let spec_id = {
                let run = state.runs.get_mut(&next_id).unwrap();
                run.status = AutomationRunStatus::Running;
                run.claim_token = Some(claim_token.clone());
                run.claim_started_at = Some(options.now_iso.clone());
                run.claim_until_at = Some(lease_until_iso.clone());
                if run.started_at.is_none() {
                    run.started_at = Some(options.now_iso.clone());
                }
                run.attempt_count = run.attempt_count.saturating_add(1);
                run.updated_at = options.now_iso.clone();
                run.spec_id.clone()
            };

            if let (Some(run), Some(spec)) = (
                state.runs.get(&next_id).cloned(),
                state.specs.get(&spec_id).cloned(),
            ) {
                claimed.push(ClaimedCronRun {
                    run,
                    spec,
                    claim_token,
                });
            }
        }

        if !claimed.is_empty() {
            self.persist_state(&state)?;
        }
        Ok(claimed)
    }

    fn renew_claim(
        &self,
        run_id: &str,
        claim_token: &str,
        lease_until_iso: &str,
    ) -> AutomationResult<bool> {
        let mut state = self.lock_state()?;
        let Some(run) = state.runs.get_mut(run_id) else {
            return Ok(false);
        };
        if run.status != AutomationRunStatus::Running
            || run.claim_token.as_deref() != Some(claim_token)
        {
            return Ok(false);
        }
        run.claim_until_at = Some(lease_until_iso.to_string());
        run.updated_at = now_iso();
        self.persist_state(&state)?;
        Ok(true)
    }

    fn attach_run_session(
        &self,
        run_id: &str,
        claim_token: &str,
        session_id: &str,
    ) -> AutomationResult<bool> {
        let mut state = self.lock_state()?;
        let Some(run) = state.runs.get_mut(run_id) else {
            return Ok(false);
        };
        if run.status != AutomationRunStatus::Running
            || run.claim_token.as_deref() != Some(claim_token)
        {
            return Ok(false);
        }
        run.session_id = Some(session_id.to_string());
        run.updated_at = now_iso();
        self.persist_state(&state)?;
        Ok(true)
    }

    fn complete_run(
        &self,
        run_id: &str,
        claim_token: &str,
        report_path: Option<&str>,
    ) -> AutomationResult<bool> {
        let mut state = self.lock_state()?;
        let Some(run) = state.runs.get_mut(run_id) else {
            return Ok(false);
        };
        if run.status != AutomationRunStatus::Running
            || run.claim_token.as_deref() != Some(claim_token)
        {
            return Ok(false);
        }
        let now = now_iso();
        run.status = AutomationRunStatus::Done;
        run.completed_at = Some(now.clone());
        if let Some(rp) = report_path {
            run.report_path = Some(rp.to_string());
        }
        run.error = None;
        run.updated_at = now;
        self.persist_state(&state)?;
        Ok(true)
    }

    fn fail_run(
        &self,
        run_id: &str,
        claim_token: &str,
        error: &str,
        report_path: Option<&str>,
    ) -> AutomationResult<bool> {
        let mut state = self.lock_state()?;
        let Some(run) = state.runs.get_mut(run_id) else {
            return Ok(false);
        };
        if run.status != AutomationRunStatus::Running
            || run.claim_token.as_deref() != Some(claim_token)
        {
            return Ok(false);
        }
        let now = now_iso();
        run.status = AutomationRunStatus::Failed;
        run.completed_at = Some(now.clone());
        run.error = Some(error.to_string());
        if let Some(rp) = report_path {
            run.report_path = Some(rp.to_string());
        }
        run.updated_at = now;
        self.persist_state(&state)?;
        Ok(true)
    }

    fn cancel_run(
        &self,
        run_id: &str,
        claim_token: Option<&str>,
        error: Option<&str>,
    ) -> AutomationResult<bool> {
        let mut state = self.lock_state()?;
        let Some(run) = state.runs.get_mut(run_id) else {
            return Ok(false);
        };
        if let Some(token) = claim_token {
            if run.claim_token.as_deref() != Some(token) {
                return Ok(false);
            }
        }
        if matches!(
            run.status,
            AutomationRunStatus::Done
                | AutomationRunStatus::Failed
                | AutomationRunStatus::Cancelled
        ) {
            return Ok(false);
        }
        let now = now_iso();
        run.status = AutomationRunStatus::Cancelled;
        run.completed_at = Some(now.clone());
        if let Some(err) = error {
            run.error = Some(err.to_string());
        }
        run.updated_at = now;
        self.persist_state(&state)?;
        Ok(true)
    }

    fn get_event_log(&self, event_id: &str) -> AutomationResult<Option<CronEventLogRecord>> {
        Ok(self.lock_state()?.events.get(event_id).cloned())
    }

    fn list_event_logs(
        &self,
        options: &ListEventLogsOptions,
    ) -> AutomationResult<Vec<CronEventLogRecord>> {
        let state = self.lock_state()?;
        let mut events: Vec<CronEventLogRecord> = state
            .events
            .values()
            .filter(|ev| {
                if let Some(et) = &options.event_type {
                    if &ev.event_type != et {
                        return false;
                    }
                }
                if let Some(src) = &options.source {
                    if &ev.source != src {
                        return false;
                    }
                }
                if let Some(status) = options.processing_status {
                    if ev.processing_status != status {
                        return false;
                    }
                }
                true
            })
            .cloned()
            .collect();
        events.sort_by(|a, b| b.received_at.cmp(&a.received_at).then(b.event_id.cmp(&a.event_id)));
        if let Some(limit) = options.limit {
            events.truncate(limit);
        }
        Ok(events)
    }

    fn run_event_tx(
        &self,
        work: &mut dyn FnMut(&mut dyn CronEventTx) -> AutomationResult<()>,
    ) -> AutomationResult<()> {
        let mut state = self.lock_state()?;
        // Clone working copy so any error rolls back cleanly.
        let mut working = state.clone();
        let mut tx = FileEventTx {
            state: &mut working,
        };
        work(&mut tx)?;
        self.persist_state(&working)?;
        *state = working;
        Ok(())
    }
}
