//! SQLite-backed [`CronStore`] (`SqliteCronStore`, gated behind Cargo feature `sqlite`).
//!
//! Mirrors Cline's `cron/store/cron-schema.ts` and `sqlite-cron-store.ts` with
//! WAL mode, `busy_timeout = 5000`, `foreign_keys = ON`, and `BEGIN IMMEDIATE`
//! atomic transactions for multi-process safe lease claiming and event ingress.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Duration;

use rusqlite::{Connection, OptionalExtension, Row, params};
use serde_json::{Map, Value};

use super::scheduler::get_next_cron_time;
use super::store::{
    CronEventTx, CronStore, EventLogProcessingUpdate, InsertEventLogResult, apply_spec_fields,
};
use super::types::{
    AutomationError, AutomationEventEnvelope, AutomationEventProcessingStatus, AutomationResult,
    AutomationRunStatus, AutomationRunTriggerKind, AutomationSpecParseStatus,
    AutomationTriggerKind, ClaimRunsOptions, ClaimedCronRun, CronEventLogRecord, CronRunRecord,
    CronSpecExtensionKind, CronSpecMode, CronSpecRecord, EnqueueRunInput, ListEventLogsOptions,
    ListRunsOptions, ListSpecsOptions, MaterializeScheduleRunResult, UpsertSpecInput,
    UpsertSpecResult, generate_id, millis_to_iso, now_epoch_ms, now_iso, parse_iso_millis,
};

const CRON_SCHEMA_SQL: &str = r#"
PRAGMA journal_mode = WAL;
PRAGMA busy_timeout = 5000;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS cron_specs (
    spec_id TEXT PRIMARY KEY,
    external_id TEXT NOT NULL,
    source_path TEXT NOT NULL UNIQUE,
    trigger_kind TEXT NOT NULL CHECK (trigger_kind IN ('one_off', 'schedule', 'event')),
    source_mtime_ms INTEGER,
    source_hash TEXT,
    parse_status TEXT NOT NULL CHECK (parse_status IN ('valid', 'invalid')),
    parse_error TEXT,
    enabled INTEGER NOT NULL DEFAULT 1,
    removed INTEGER NOT NULL DEFAULT 0,
    title TEXT NOT NULL,
    prompt TEXT,
    workspace_root TEXT,
    schedule_expr TEXT,
    timezone TEXT,
    event_type TEXT,
    filters_json TEXT,
    debounce_seconds INTEGER,
    dedupe_window_seconds INTEGER,
    cooldown_seconds INTEGER,
    mode TEXT,
    system_prompt TEXT,
    provider_id TEXT,
    model_id TEXT,
    max_iterations INTEGER,
    timeout_seconds INTEGER,
    max_parallel INTEGER,
    tools_json TEXT,
    notes_directory TEXT,
    extensions_json TEXT,
    source TEXT,
    tags_json TEXT,
    metadata_json TEXT,
    revision INTEGER NOT NULL DEFAULT 1,
    last_materialized_run_id TEXT,
    last_run_at TEXT,
    next_run_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS cron_runs (
    run_id TEXT PRIMARY KEY,
    spec_id TEXT NOT NULL REFERENCES cron_specs(spec_id) ON DELETE CASCADE,
    spec_revision INTEGER NOT NULL,
    trigger_kind TEXT NOT NULL CHECK (trigger_kind IN ('one_off', 'schedule', 'event', 'manual', 'retry')),
    status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'done', 'failed', 'cancelled')),
    claim_token TEXT,
    claim_started_at TEXT,
    claim_until_at TEXT,
    scheduled_for TEXT,
    trigger_event_id TEXT,
    started_at TEXT,
    completed_at TEXT,
    session_id TEXT,
    report_path TEXT,
    error TEXT,
    attempt_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS cron_event_log (
    event_id TEXT PRIMARY KEY,
    event_type TEXT NOT NULL,
    source TEXT NOT NULL,
    subject TEXT,
    occurred_at TEXT NOT NULL,
    received_at TEXT NOT NULL,
    workspace_root TEXT,
    dedupe_key TEXT,
    payload_json TEXT,
    attributes_json TEXT,
    processing_status TEXT NOT NULL DEFAULT 'received'
        CHECK (processing_status IN ('received', 'unmatched', 'queued', 'suppressed', 'failed')),
    matched_spec_count INTEGER NOT NULL DEFAULT 0,
    queued_run_count INTEGER NOT NULL DEFAULT 0,
    suppressed_count INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE UNIQUE INDEX IF NOT EXISTS cron_runs_one_off_active_idx
    ON cron_runs(spec_id, spec_revision)
    WHERE trigger_kind = 'one_off';
CREATE INDEX IF NOT EXISTS cron_runs_claimable_idx
    ON cron_runs(status, scheduled_for, claim_until_at);
CREATE INDEX IF NOT EXISTS cron_runs_spec_idx
    ON cron_runs(spec_id, created_at DESC);
CREATE INDEX IF NOT EXISTS cron_runs_trigger_event_idx
    ON cron_runs(trigger_event_id);
CREATE INDEX IF NOT EXISTS cron_runs_event_spec_status_idx
    ON cron_runs(spec_id, trigger_kind, status, scheduled_for);
CREATE INDEX IF NOT EXISTS cron_event_log_type_idx
    ON cron_event_log(event_type, received_at DESC);
CREATE INDEX IF NOT EXISTS cron_event_log_received_idx
    ON cron_event_log(received_at DESC);
CREATE INDEX IF NOT EXISTS cron_event_log_dedupe_idx
    ON cron_event_log(event_type, source, dedupe_key, received_at DESC);
CREATE INDEX IF NOT EXISTS cron_specs_next_run_idx
    ON cron_specs(trigger_kind, enabled, next_run_at);
CREATE INDEX IF NOT EXISTS cron_specs_event_match_idx
    ON cron_specs(trigger_kind, event_type, enabled);
CREATE INDEX IF NOT EXISTS cron_specs_parse_status_idx
    ON cron_specs(parse_status, updated_at DESC);
CREATE INDEX IF NOT EXISTS cron_specs_source_path_idx
    ON cron_specs(source_path);
"#;

fn sql_err(err: rusqlite::Error) -> AutomationError {
    AutomationError::Storage(err.to_string())
}

fn opt_json_str<T: serde::Serialize>(val: &Option<T>) -> AutomationResult<Option<String>> {
    val.as_ref()
        .map(serde_json::to_string)
        .transpose()
        .map_err(|e| AutomationError::Storage(e.to_string()))
}

fn parse_opt_map(s: Option<String>) -> Option<Map<String, Value>> {
    s.and_then(|raw| serde_json::from_str::<Map<String, Value>>(&raw).ok())
}

fn parse_opt_vec_string(s: Option<String>) -> Option<Vec<String>> {
    s.and_then(|raw| serde_json::from_str::<Vec<String>>(&raw).ok())
}

fn parse_opt_extensions(s: Option<String>) -> Option<Vec<CronSpecExtensionKind>> {
    s.and_then(|raw| serde_json::from_str::<Vec<CronSpecExtensionKind>>(&raw).ok())
}

fn row_to_spec(row: &Row<'_>) -> rusqlite::Result<CronSpecRecord> {
    let trigger_raw: String = row.get("trigger_kind")?;
    let parse_raw: String = row.get("parse_status")?;
    let mode_raw: Option<String> = row.get("mode")?;
    Ok(CronSpecRecord {
        spec_id: row.get("spec_id")?,
        external_id: row.get("external_id")?,
        source_path: row.get("source_path")?,
        trigger_kind: AutomationTriggerKind::parse(&trigger_raw)
            .unwrap_or(AutomationTriggerKind::OneOff),
        source_mtime_ms: row.get::<_, Option<i64>>("source_mtime_ms")?.map(|v| v as u64),
        source_hash: row.get("source_hash")?,
        parse_status: AutomationSpecParseStatus::parse(&parse_raw)
            .unwrap_or(AutomationSpecParseStatus::Invalid),
        parse_error: row.get("parse_error")?,
        enabled: row.get::<_, i64>("enabled")? != 0,
        removed: row.get::<_, i64>("removed")? != 0,
        title: row.get("title")?,
        prompt: row.get("prompt")?,
        workspace_root: row.get("workspace_root")?,
        schedule_expr: row.get("schedule_expr")?,
        timezone: row.get("timezone")?,
        event_type: row.get("event_type")?,
        filters: parse_opt_map(row.get("filters_json")?),
        debounce_seconds: row.get::<_, Option<i64>>("debounce_seconds")?.map(|v| v as u64),
        dedupe_window_seconds: row
            .get::<_, Option<i64>>("dedupe_window_seconds")?
            .map(|v| v as u64),
        cooldown_seconds: row.get::<_, Option<i64>>("cooldown_seconds")?.map(|v| v as u64),
        mode: mode_raw.as_deref().and_then(CronSpecMode::parse),
        system_prompt: row.get("system_prompt")?,
        provider_id: row.get("provider_id")?,
        model_id: row.get("model_id")?,
        max_iterations: row.get::<_, Option<i64>>("max_iterations")?.map(|v| v as u32),
        timeout_seconds: row.get::<_, Option<i64>>("timeout_seconds")?.map(|v| v as u64),
        max_parallel: row.get::<_, Option<i64>>("max_parallel")?.map(|v| v as u32),
        tools: parse_opt_vec_string(row.get("tools_json")?),
        notes_directory: row.get("notes_directory")?,
        extensions: parse_opt_extensions(row.get("extensions_json")?),
        source: row.get("source")?,
        tags: parse_opt_vec_string(row.get("tags_json")?),
        metadata: parse_opt_map(row.get("metadata_json")?),
        revision: row.get::<_, i64>("revision")? as u64,
        last_materialized_run_id: row.get("last_materialized_run_id")?,
        last_run_at: row.get("last_run_at")?,
        next_run_at: row.get("next_run_at")?,
        created_at: row.get("created_at")?,
        updated_at: row.get("updated_at")?,
    })
}

fn row_to_run(row: &Row<'_>) -> rusqlite::Result<CronRunRecord> {
    let trigger_raw: String = row.get("trigger_kind")?;
    let status_raw: String = row.get("status")?;
    Ok(CronRunRecord {
        run_id: row.get("run_id")?,
        spec_id: row.get("spec_id")?,
        spec_revision: row.get::<_, i64>("spec_revision")? as u64,
        trigger_kind: AutomationRunTriggerKind::parse(&trigger_raw)
            .unwrap_or(AutomationRunTriggerKind::OneOff),
        status: AutomationRunStatus::parse(&status_raw).unwrap_or(AutomationRunStatus::Queued),
        claim_token: row.get("claim_token")?,
        claim_started_at: row.get("claim_started_at")?,
        claim_until_at: row.get("claim_until_at")?,
        scheduled_for: row.get("scheduled_for")?,
        trigger_event_id: row.get("trigger_event_id")?,
        started_at: row.get("started_at")?,
        completed_at: row.get("completed_at")?,
        session_id: row.get("session_id")?,
        report_path: row.get("report_path")?,
        error: row.get("error")?,
        attempt_count: row.get::<_, i64>("attempt_count")? as u32,
        created_at: row.get("created_at")?,
        updated_at: row.get("updated_at")?,
        seq: row.get::<_, i64>("rowid").unwrap_or(0) as u64,
    })
}

fn row_to_event(row: &Row<'_>) -> rusqlite::Result<CronEventLogRecord> {
    let status_raw: String = row.get("processing_status")?;
    Ok(CronEventLogRecord {
        event_id: row.get("event_id")?,
        event_type: row.get("event_type")?,
        source: row.get("source")?,
        subject: row.get("subject")?,
        occurred_at: row.get("occurred_at")?,
        received_at: row.get("received_at")?,
        workspace_root: row.get("workspace_root")?,
        dedupe_key: row.get("dedupe_key")?,
        payload: parse_opt_map(row.get("payload_json")?),
        attributes: parse_opt_map(row.get("attributes_json")?),
        processing_status: AutomationEventProcessingStatus::parse(&status_raw)
            .unwrap_or(AutomationEventProcessingStatus::Received),
        matched_spec_count: row.get::<_, i64>("matched_spec_count")? as u32,
        queued_run_count: row.get::<_, i64>("queued_run_count")? as u32,
        suppressed_count: row.get::<_, i64>("suppressed_count")? as u32,
        error: row.get("error")?,
        created_at: row.get("created_at")?,
        updated_at: row.get("updated_at")?,
    })
}

/// SQLite operational store for Loccle automation specs, runs, and events.
#[derive(Debug)]
pub struct SqliteCronStore {
    path: PathBuf,
    db: Mutex<Connection>,
}

impl SqliteCronStore {
    /// Open or create a SQLite cron database at `path` (creates parent directories).
    pub fn open(path: impl AsRef<Path>) -> AutomationResult<Self> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let conn = Connection::open(&path).map_err(sql_err)?;
        conn.busy_timeout(Duration::from_secs(5)).map_err(sql_err)?;
        conn.execute_batch(CRON_SCHEMA_SQL).map_err(sql_err)?;
        Ok(Self {
            path,
            db: Mutex::new(conn),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    fn conn(&self) -> AutomationResult<std::sync::MutexGuard<'_, Connection>> {
        self.db
            .lock()
            .map_err(|_| AutomationError::Storage("SqliteCronStore lock poisoned".into()))
    }
}

fn get_run_by_id(conn: &Connection, run_id: &str) -> AutomationResult<Option<CronRunRecord>> {
    conn.query_row(
        "SELECT rowid, * FROM cron_runs WHERE run_id = ?1",
        [run_id],
        row_to_run,
    )
    .optional()
    .map_err(sql_err)
}

fn get_spec_by_id(conn: &Connection, spec_id: &str) -> AutomationResult<Option<CronSpecRecord>> {
    conn.query_row(
        "SELECT * FROM cron_specs WHERE spec_id = ?1",
        [spec_id],
        row_to_spec,
    )
    .optional()
    .map_err(sql_err)
}

fn insert_run_row(conn: &Connection, input: EnqueueRunInput) -> AutomationResult<CronRunRecord> {
    let run_id = generate_id("crun");
    let now = now_iso();
    conn.execute(
        "INSERT INTO cron_runs (
            run_id, spec_id, spec_revision, trigger_kind, status,
            scheduled_for, trigger_event_id, attempt_count, created_at, updated_at
        ) VALUES (?1, ?2, ?3, ?4, 'queued', ?5, ?6, 0, ?7, ?8)",
        params![
            run_id,
            input.spec_id,
            input.spec_revision as i64,
            input.trigger_kind.as_str(),
            input.scheduled_for,
            input.trigger_event_id,
            now,
            now,
        ],
    )
    .map_err(sql_err)?;
    get_run_by_id(conn, &run_id)?
        .ok_or_else(|| AutomationError::Storage("inserted run missing".into()))
}

struct SqliteEventTx<'a> {
    conn: &'a Connection,
}

impl CronEventTx for SqliteEventTx<'_> {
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
        if let Some(existing) = self.get_event_log(event_id)? {
            return Ok(InsertEventLogResult {
                record: existing,
                created: false,
            });
        }
        let now = now_iso();
        let occurred = if event.occurred_at.trim().is_empty() {
            received_at_iso.to_string()
        } else {
            event.occurred_at.trim().to_string()
        };
        let payload_json = opt_json_str(&event.payload)?;
        let attributes_json = opt_json_str(&event.attributes)?;
        self.conn
            .execute(
                "INSERT INTO cron_event_log (
                    event_id, event_type, source, subject, occurred_at, received_at,
                    workspace_root, dedupe_key, payload_json, attributes_json,
                    processing_status, matched_spec_count, queued_run_count, suppressed_count,
                    created_at, updated_at
                ) VALUES (?1,?2,?3,?4,?5,?6, ?7,?8,?9,?10, 'received',0,0,0, ?11,?12)",
                params![
                    event_id,
                    event_type,
                    source,
                    event.subject,
                    occurred,
                    received_at_iso,
                    event.workspace_root,
                    event.dedupe_key,
                    payload_json,
                    attributes_json,
                    now,
                    now,
                ],
            )
            .map_err(sql_err)?;
        let record = self
            .get_event_log(event_id)?
            .ok_or_else(|| AutomationError::Storage("inserted event log missing".into()))?;
        Ok(InsertEventLogResult {
            record,
            created: true,
        })
    }

    fn list_event_specs_for_type(&self, event_type: &str) -> AutomationResult<Vec<CronSpecRecord>> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT * FROM cron_specs
                 WHERE trigger_kind = 'event' AND event_type = ?1
                   AND enabled = 1 AND removed = 0 AND parse_status = 'valid'
                 ORDER BY spec_id ASC",
            )
            .map_err(sql_err)?;
        let rows = stmt
            .query_map([event_type], row_to_spec)
            .map_err(sql_err)?;
        rows.collect::<Result<Vec<_>, _>>().map_err(sql_err)
    }

    fn find_queued_event_run_for_dedupe(
        &self,
        spec_id: &str,
        dedupe_key: &str,
    ) -> AutomationResult<Option<CronRunRecord>> {
        self.conn
            .query_row(
                "SELECT r.rowid, r.* FROM cron_runs r
                 INNER JOIN cron_event_log e ON e.event_id = r.trigger_event_id
                 WHERE r.spec_id = ?1 AND r.trigger_kind = 'event'
                   AND r.status = 'queued' AND e.dedupe_key = ?2
                 ORDER BY r.rowid DESC LIMIT 1",
                params![spec_id, dedupe_key],
                row_to_run,
            )
            .optional()
            .map_err(sql_err)
    }

    fn update_queued_event_run_for_debounce(
        &mut self,
        run_id: &str,
        trigger_event_id: &str,
        scheduled_for: &str,
    ) -> AutomationResult<Option<CronRunRecord>> {
        let now = now_iso();
        let changed = self
            .conn
            .execute(
                "UPDATE cron_runs
                 SET trigger_event_id = ?1, scheduled_for = ?2, updated_at = ?3
                 WHERE run_id = ?4 AND status = 'queued'",
                params![trigger_event_id, scheduled_for, now, run_id],
            )
            .map_err(sql_err)?;
        if changed == 0 {
            return Ok(None);
        }
        get_run_by_id(self.conn, run_id)
    }

    fn has_recent_event_run_for_dedupe(
        &self,
        spec_id: &str,
        dedupe_key: &str,
        since_iso: &str,
    ) -> AutomationResult<bool> {
        let count: i64 = self
            .conn
            .query_row(
                "SELECT COUNT(*) FROM cron_runs r
                 INNER JOIN cron_event_log e ON e.event_id = r.trigger_event_id
                 WHERE r.spec_id = ?1 AND r.trigger_kind = 'event'
                   AND r.status != 'cancelled' AND e.dedupe_key = ?2
                   AND r.created_at >= ?3",
                params![spec_id, dedupe_key, since_iso],
                |row| row.get(0),
            )
            .map_err(sql_err)?;
        Ok(count > 0)
    }

    fn has_recent_event_run_for_spec(
        &self,
        spec_id: &str,
        since_iso: &str,
    ) -> AutomationResult<bool> {
        let count: i64 = self
            .conn
            .query_row(
                "SELECT COUNT(*) FROM cron_runs
                 WHERE spec_id = ?1 AND trigger_kind = 'event'
                   AND status != 'cancelled' AND created_at >= ?2",
                params![spec_id, since_iso],
                |row| row.get(0),
            )
            .map_err(sql_err)?;
        Ok(count > 0)
    }

    fn enqueue_event_run(&mut self, input: EnqueueRunInput) -> AutomationResult<CronRunRecord> {
        insert_run_row(self.conn, input)
    }

    fn update_event_log_processing(
        &mut self,
        event_id: &str,
        update: EventLogProcessingUpdate,
    ) -> AutomationResult<()> {
        let now = now_iso();
        self.conn
            .execute(
                "UPDATE cron_event_log
                 SET processing_status = ?1, matched_spec_count = ?2,
                     queued_run_count = ?3, suppressed_count = ?4,
                     error = ?5, updated_at = ?6
                 WHERE event_id = ?7",
                params![
                    update.status.as_str(),
                    update.matched_spec_count as i64,
                    update.queued_run_count as i64,
                    update.suppressed_count as i64,
                    update.error,
                    now,
                    event_id,
                ],
            )
            .map_err(sql_err)?;
        Ok(())
    }

    fn get_event_log(&self, event_id: &str) -> AutomationResult<Option<CronEventLogRecord>> {
        self.conn
            .query_row(
                "SELECT * FROM cron_event_log WHERE event_id = ?1",
                [event_id],
                row_to_event,
            )
            .optional()
            .map_err(sql_err)
    }
}

impl CronStore for SqliteCronStore {
    fn upsert_spec(&self, input: UpsertSpecInput) -> AutomationResult<UpsertSpecResult> {
        let conn = self.conn()?;
        let now = now_iso();
        conn.execute_batch("BEGIN IMMEDIATE;").map_err(sql_err)?;
        let res = (|| -> AutomationResult<UpsertSpecResult> {
            let existing: Option<CronSpecRecord> = conn
                .query_row(
                    "SELECT * FROM cron_specs WHERE source_path = ?1",
                    [&input.source_path],
                    row_to_spec,
                )
                .optional()
                .map_err(sql_err)?;

            let (mut rec, created, revision_bumped) = if let Some(mut old) = existing {
                let hash_changed = old.source_hash != input.source_hash;
                let revived = old.removed;
                let became_valid = old.parse_status != AutomationSpecParseStatus::Valid
                    && input.parse_status == AutomationSpecParseStatus::Valid;
                let revision_bumped = hash_changed || revived || became_valid;
                if revision_bumped {
                    old.revision = old.revision.saturating_add(1);
                }
                old.external_id = input.external_id;
                old.trigger_kind = input.trigger_kind;
                old.source_mtime_ms = input.source_mtime_ms;
                old.source_hash = input.source_hash;
                old.parse_status = input.parse_status;
                old.parse_error = input.parse_error;
                old.removed = false;
                if let Some(spec) = &input.spec {
                    apply_spec_fields(&mut old, spec);
                } else {
                    old.enabled = false;
                }
                if let Some(mp) = input.max_parallel {
                    old.max_parallel = Some(mp);
                }
                if !old.enabled || old.parse_status == AutomationSpecParseStatus::Invalid {
                    old.next_run_at = None;
                }
                old.updated_at = now.clone();
                (old, false, revision_bumped)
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
                    updated_at: now.clone(),
                };
                if let Some(spec) = &input.spec {
                    apply_spec_fields(&mut rec, spec);
                }
                if let Some(mp) = input.max_parallel {
                    rec.max_parallel = Some(mp);
                }
                (rec, true, false)
            };

            let filters_json = opt_json_str(&rec.filters)?;
            let tools_json = opt_json_str(&rec.tools)?;
            let extensions_json = opt_json_str(&rec.extensions)?;
            let tags_json = opt_json_str(&rec.tags)?;
            let metadata_json = opt_json_str(&rec.metadata)?;

            if created {
                conn.execute(
                    "INSERT INTO cron_specs (
                        spec_id, external_id, source_path, trigger_kind, source_mtime_ms, source_hash,
                        parse_status, parse_error, enabled, removed, title, prompt, workspace_root,
                        schedule_expr, timezone, event_type, filters_json, debounce_seconds,
                        dedupe_window_seconds, cooldown_seconds, mode, system_prompt, provider_id,
                        model_id, max_iterations, timeout_seconds, max_parallel, tools_json,
                        notes_directory, extensions_json, source, tags_json, metadata_json,
                        revision, last_materialized_run_id, last_run_at, next_run_at, created_at, updated_at
                    ) VALUES (
                        ?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,
                        ?14,?15,?16,?17,?18,?19,?20,?21,?22,?23,
                        ?24,?25,?26,?27,?28,?29,?30,?31,?32,?33,
                        ?34,?35,?36,?37,?38,?39
                    )",
                    params![
                        rec.spec_id,
                        rec.external_id,
                        rec.source_path,
                        rec.trigger_kind.as_str(),
                        rec.source_mtime_ms.map(|v| v as i64),
                        rec.source_hash,
                        rec.parse_status.as_str(),
                        rec.parse_error,
                        if rec.enabled { 1 } else { 0 },
                        if rec.removed { 1 } else { 0 },
                        rec.title,
                        rec.prompt,
                        rec.workspace_root,
                        rec.schedule_expr,
                        rec.timezone,
                        rec.event_type,
                        filters_json,
                        rec.debounce_seconds.map(|v| v as i64),
                        rec.dedupe_window_seconds.map(|v| v as i64),
                        rec.cooldown_seconds.map(|v| v as i64),
                        rec.mode.map(CronSpecMode::as_str),
                        rec.system_prompt,
                        rec.provider_id,
                        rec.model_id,
                        rec.max_iterations.map(|v| v as i64),
                        rec.timeout_seconds.map(|v| v as i64),
                        rec.max_parallel.map(|v| v as i64),
                        tools_json,
                        rec.notes_directory,
                        extensions_json,
                        rec.source,
                        tags_json,
                        metadata_json,
                        rec.revision as i64,
                        rec.last_materialized_run_id,
                        rec.last_run_at,
                        rec.next_run_at,
                        rec.created_at,
                        rec.updated_at,
                    ],
                )
                .map_err(sql_err)?;
            } else {
                conn.execute(
                    "UPDATE cron_specs SET
                        external_id = ?1, trigger_kind = ?2, source_mtime_ms = ?3, source_hash = ?4,
                        parse_status = ?5, parse_error = ?6, enabled = ?7, removed = ?8, title = ?9,
                        prompt = ?10, workspace_root = ?11, schedule_expr = ?12, timezone = ?13,
                        event_type = ?14, filters_json = ?15, debounce_seconds = ?16,
                        dedupe_window_seconds = ?17, cooldown_seconds = ?18, mode = ?19,
                        system_prompt = ?20, provider_id = ?21, model_id = ?22,
                        max_iterations = ?23, timeout_seconds = ?24, max_parallel = ?25,
                        tools_json = ?26, notes_directory = ?27, extensions_json = ?28,
                        source = ?29, tags_json = ?30, metadata_json = ?31,
                        revision = ?32, next_run_at = ?33, updated_at = ?34
                     WHERE spec_id = ?35",
                    params![
                        rec.external_id,
                        rec.trigger_kind.as_str(),
                        rec.source_mtime_ms.map(|v| v as i64),
                        rec.source_hash,
                        rec.parse_status.as_str(),
                        rec.parse_error,
                        if rec.enabled { 1 } else { 0 },
                        if rec.removed { 1 } else { 0 },
                        rec.title,
                        rec.prompt,
                        rec.workspace_root,
                        rec.schedule_expr,
                        rec.timezone,
                        rec.event_type,
                        filters_json,
                        rec.debounce_seconds.map(|v| v as i64),
                        rec.dedupe_window_seconds.map(|v| v as i64),
                        rec.cooldown_seconds.map(|v| v as i64),
                        rec.mode.map(CronSpecMode::as_str),
                        rec.system_prompt,
                        rec.provider_id,
                        rec.model_id,
                        rec.max_iterations.map(|v| v as i64),
                        rec.timeout_seconds.map(|v| v as i64),
                        rec.max_parallel.map(|v| v as i64),
                        tools_json,
                        rec.notes_directory,
                        extensions_json,
                        rec.source,
                        tags_json,
                        metadata_json,
                        rec.revision as i64,
                        rec.next_run_at,
                        rec.updated_at,
                        rec.spec_id,
                    ],
                )
                .map_err(sql_err)?;

                if rec.trigger_kind == AutomationTriggerKind::OneOff
                    && (revision_bumped
                        || !rec.enabled
                        || rec.parse_status == AutomationSpecParseStatus::Invalid)
                {
                    conn.execute(
                        "UPDATE cron_runs SET status = 'cancelled', updated_at = ?1
                         WHERE spec_id = ?2 AND trigger_kind = 'one_off' AND status = 'queued'",
                        params![now, rec.spec_id],
                    )
                    .map_err(sql_err)?;
                }
            }

            // Refresh from DB to ensure canonical state.
            rec = get_spec_by_id(&conn, &rec.spec_id)?.unwrap_or(rec);
            Ok(UpsertSpecResult {
                record: rec,
                created,
                revision_bumped,
            })
        })();

        match res {
            Ok(val) => {
                conn.execute_batch("COMMIT;").map_err(sql_err)?;
                Ok(val)
            }
            Err(err) => {
                let _ = conn.execute_batch("ROLLBACK;");
                Err(err)
            }
        }
    }

    fn get_spec(&self, spec_id: &str) -> AutomationResult<Option<CronSpecRecord>> {
        let conn = self.conn()?;
        get_spec_by_id(&conn, spec_id)
    }

    fn get_spec_by_source_path(
        &self,
        source_path: &str,
    ) -> AutomationResult<Option<CronSpecRecord>> {
        let conn = self.conn()?;
        conn.query_row(
            "SELECT * FROM cron_specs WHERE source_path = ?1",
            [source_path],
            row_to_spec,
        )
        .optional()
        .map_err(sql_err)
    }

    fn get_spec_by_external_id(
        &self,
        external_id: &str,
    ) -> AutomationResult<Option<CronSpecRecord>> {
        let conn = self.conn()?;
        conn.query_row(
            "SELECT * FROM cron_specs WHERE external_id = ?1 AND removed = 0 LIMIT 1",
            [external_id],
            row_to_spec,
        )
        .optional()
        .map_err(sql_err)
    }

    fn list_specs(&self, options: &ListSpecsOptions) -> AutomationResult<Vec<CronSpecRecord>> {
        let conn = self.conn()?;
        let mut stmt = conn
            .prepare("SELECT * FROM cron_specs ORDER BY updated_at DESC, spec_id ASC")
            .map_err(sql_err)?;
        let rows = stmt.query_map([], row_to_spec).map_err(sql_err)?;
        let mut specs = Vec::new();
        for row in rows {
            let s = row.map_err(sql_err)?;
            if !options.include_removed && s.removed {
                continue;
            }
            if let Some(kind) = options.trigger_kind {
                if s.trigger_kind != kind {
                    continue;
                }
            }
            if let Some(enabled) = options.enabled {
                if s.enabled != enabled {
                    continue;
                }
            }
            if let Some(ps) = options.parse_status {
                if s.parse_status != ps {
                    continue;
                }
            }
            specs.push(s);
            if let Some(limit) = options.limit {
                if specs.len() >= limit {
                    break;
                }
            }
        }
        Ok(specs)
    }

    fn mark_spec_removed(&self, spec_id: &str) -> AutomationResult<bool> {
        let conn = self.conn()?;
        let changed = conn
            .execute(
                "UPDATE cron_specs SET removed = 1, enabled = 0, next_run_at = NULL, updated_at = ?1
                 WHERE spec_id = ?2",
                params![now_iso(), spec_id],
            )
            .map_err(sql_err)?;
        Ok(changed > 0)
    }

    fn delete_spec(&self, spec_id: &str) -> AutomationResult<bool> {
        let conn = self.conn()?;
        let changed = conn
            .execute("DELETE FROM cron_specs WHERE spec_id = ?1", [spec_id])
            .map_err(sql_err)?;
        Ok(changed > 0)
    }

    fn update_spec_next_run_at(
        &self,
        spec_id: &str,
        next_run_at: Option<&str>,
    ) -> AutomationResult<()> {
        let conn = self.conn()?;
        conn.execute(
            "UPDATE cron_specs SET next_run_at = ?1, updated_at = ?2 WHERE spec_id = ?3",
            params![next_run_at, now_iso(), spec_id],
        )
        .map_err(sql_err)?;
        Ok(())
    }

    fn has_consumed_one_off_revision(
        &self,
        spec_id: &str,
        spec_revision: u64,
    ) -> AutomationResult<bool> {
        let conn = self.conn()?;
        let count: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM cron_runs
                 WHERE spec_id = ?1 AND spec_revision = ?2 AND trigger_kind = 'one_off'",
                params![spec_id, spec_revision as i64],
                |row| row.get(0),
            )
            .map_err(sql_err)?;
        Ok(count > 0)
    }

    fn enqueue_run(&self, input: EnqueueRunInput) -> AutomationResult<CronRunRecord> {
        let conn = self.conn()?;
        insert_run_row(&conn, input)
    }

    fn materialize_due_schedule_run(
        &self,
        spec_id: &str,
        now_ms: i64,
    ) -> AutomationResult<MaterializeScheduleRunResult> {
        let conn = self.conn()?;
        let now_str = millis_to_iso(now_ms);
        conn.execute_batch("BEGIN IMMEDIATE;").map_err(sql_err)?;
        let res = (|| -> AutomationResult<MaterializeScheduleRunResult> {
            let Some(spec) = get_spec_by_id(&conn, spec_id)? else {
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
            let Some(expr) = spec.schedule_expr.as_deref() else {
                return Ok(MaterializeScheduleRunResult {
                    queued: false,
                    run: None,
                    next_run_at: None,
                });
            };

            let Some(due_at) = spec.next_run_at.clone() else {
                let initialized =
                    millis_to_iso(get_next_cron_time(expr, now_ms, spec.timezone.as_deref())?);
                conn.execute(
                    "UPDATE cron_specs SET next_run_at = ?1, updated_at = ?2 WHERE spec_id = ?3",
                    params![initialized, now_str, spec.spec_id],
                )
                .map_err(sql_err)?;
                return Ok(MaterializeScheduleRunResult {
                    queued: false,
                    run: None,
                    next_run_at: Some(initialized),
                });
            };

            if parse_iso_millis(&due_at).unwrap_or(i64::MAX) > now_ms {
                return Ok(MaterializeScheduleRunResult {
                    queued: false,
                    run: None,
                    next_run_at: Some(due_at),
                });
            }

            let next_run_at = get_next_cron_time(expr, now_ms, spec.timezone.as_deref())
                .ok()
                .map(millis_to_iso);

            let run = insert_run_row(
                &conn,
                EnqueueRunInput {
                    spec_id: spec.spec_id.clone(),
                    spec_revision: spec.revision,
                    trigger_kind: AutomationRunTriggerKind::Schedule,
                    scheduled_for: Some(due_at),
                    trigger_event_id: None,
                },
            )?;

            conn.execute(
                "UPDATE cron_specs
                 SET last_materialized_run_id = ?1, last_run_at = ?2, next_run_at = ?3, updated_at = ?4
                 WHERE spec_id = ?5",
                params![run.run_id, now_str, next_run_at, now_str, spec.spec_id],
            )
            .map_err(sql_err)?;

            Ok(MaterializeScheduleRunResult {
                queued: true,
                run: Some(run),
                next_run_at,
            })
        })();

        match res {
            Ok(val) => {
                conn.execute_batch("COMMIT;").map_err(sql_err)?;
                Ok(val)
            }
            Err(err) => {
                let _ = conn.execute_batch("ROLLBACK;");
                Err(err)
            }
        }
    }

    fn get_run(&self, run_id: &str) -> AutomationResult<Option<CronRunRecord>> {
        let conn = self.conn()?;
        get_run_by_id(&conn, run_id)
    }

    fn list_runs(&self, options: &ListRunsOptions) -> AutomationResult<Vec<CronRunRecord>> {
        let conn = self.conn()?;
        let mut stmt = conn
            .prepare("SELECT rowid, * FROM cron_runs ORDER BY created_at DESC, rowid DESC")
            .map_err(sql_err)?;
        let rows = stmt.query_map([], row_to_run).map_err(sql_err)?;
        let mut runs = Vec::new();
        for row in rows {
            let r = row.map_err(sql_err)?;
            if let Some(spec_id) = &options.spec_id {
                if &r.spec_id != spec_id {
                    continue;
                }
            }
            if let Some(statuses) = &options.statuses {
                if !statuses.contains(&r.status) {
                    continue;
                }
            }
            runs.push(r);
            if let Some(limit) = options.limit {
                if runs.len() >= limit {
                    break;
                }
            }
        }
        Ok(runs)
    }

    fn get_run_ordinal(&self, run_id: &str) -> AutomationResult<Option<u64>> {
        let conn = self.conn()?;
        let count: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM cron_runs r
                 INNER JOIN cron_runs target ON target.run_id = ?1
                 WHERE r.spec_id = target.spec_id
                   AND (
                       r.created_at < target.created_at
                       OR (r.created_at = target.created_at AND r.rowid <= target.rowid)
                   )",
                [run_id],
                |row| row.get(0),
            )
            .map_err(sql_err)?;
        Ok((count > 0).then_some(count as u64))
    }

    fn cancel_queued_runs_for_spec(&self, spec_id: &str) -> AutomationResult<usize> {
        let conn = self.conn()?;
        let now = now_iso();
        let changed = conn
            .execute(
                "UPDATE cron_runs SET status = 'cancelled', completed_at = ?1, updated_at = ?2
                 WHERE spec_id = ?3 AND status = 'queued'",
                params![now, now, spec_id],
            )
            .map_err(sql_err)?;
        Ok(changed)
    }

    fn cancel_superseded_schedule_runs(&self) -> AutomationResult<usize> {
        let conn = self.conn()?;
        let now = now_iso();
        let changed = conn
            .execute(
                "UPDATE cron_runs SET status = 'cancelled', error = ?1, completed_at = ?2, updated_at = ?3
                 WHERE status = 'queued' AND trigger_kind = 'schedule'
                   AND scheduled_for IS NOT NULL
                   AND EXISTS (
                       SELECT 1 FROM cron_runs newer
                       WHERE newer.spec_id = cron_runs.spec_id
                         AND newer.status = 'queued'
                         AND newer.trigger_kind = 'schedule'
                         AND newer.scheduled_for > cron_runs.scheduled_for
                   )",
                params!["Skipped: superseded by a newer scheduled run", now, now],
            )
            .map_err(sql_err)?;
        Ok(changed)
    }

    fn claim_due_runs(&self, options: &ClaimRunsOptions) -> AutomationResult<Vec<ClaimedCronRun>> {
        let conn = self.conn()?;
        let now_ms = parse_iso_millis(&options.now_iso).unwrap_or_else(now_epoch_ms);
        let bounded_lease = options.lease_ms.max(1_000) as i64;
        let lease_until_iso = millis_to_iso(now_ms + bounded_lease);
        let max_concurrency = options.max_concurrency.max(1) as i64;
        let limit = options.limit.max(1);

        conn.execute_batch("BEGIN IMMEDIATE;").map_err(sql_err)?;
        let res = (|| -> AutomationResult<Vec<ClaimedCronRun>> {
            let mut claimed = Vec::new();
            let mut select_stmt = conn
                .prepare(
                    "SELECT rowid, * FROM cron_runs
                     WHERE (
                         status = 'queued'
                         OR (status = 'running' AND claim_until_at <= ?1 AND completed_at IS NULL)
                     )
                     AND (scheduled_for IS NULL OR scheduled_for <= ?2)
                     AND (
                         SELECT COUNT(*) FROM cron_runs active
                         WHERE active.status = 'running' AND active.claim_until_at > ?3
                     ) < ?4
                     AND (
                         SELECT COUNT(*) FROM cron_runs active
                         WHERE active.spec_id = cron_runs.spec_id
                           AND active.status = 'running' AND active.claim_until_at > ?5
                     ) < COALESCE((
                         SELECT MAX(1, max_parallel) FROM cron_specs WHERE spec_id = cron_runs.spec_id
                     ), 1)
                     ORDER BY COALESCE(scheduled_for, created_at) ASC, rowid ASC
                     LIMIT 1",
                )
                .map_err(sql_err)?;

            while claimed.len() < limit {
                let candidate: Option<CronRunRecord> = select_stmt
                    .query_row(
                        params![
                            options.now_iso,
                            options.now_iso,
                            options.now_iso,
                            max_concurrency,
                            options.now_iso,
                        ],
                        row_to_run,
                    )
                    .optional()
                    .map_err(sql_err)?;
                let Some(run) = candidate else {
                    break;
                };
                let claim_token = generate_id("clm");
                conn.execute(
                    "UPDATE cron_runs SET
                        status = 'running',
                        claim_token = ?1,
                        claim_started_at = ?2,
                        claim_until_at = ?3,
                        started_at = COALESCE(started_at, ?4),
                        attempt_count = attempt_count + 1,
                        updated_at = ?5
                     WHERE run_id = ?6",
                    params![
                        claim_token,
                        options.now_iso,
                        lease_until_iso,
                        options.now_iso,
                        options.now_iso,
                        run.run_id,
                    ],
                )
                .map_err(sql_err)?;

                if let (Some(updated_run), Some(spec)) = (
                    get_run_by_id(&conn, &run.run_id)?,
                    get_spec_by_id(&conn, &run.spec_id)?,
                ) {
                    claimed.push(ClaimedCronRun {
                        run: updated_run,
                        spec,
                        claim_token,
                    });
                }
            }
            Ok(claimed)
        })();

        match res {
            Ok(val) => {
                conn.execute_batch("COMMIT;").map_err(sql_err)?;
                Ok(val)
            }
            Err(err) => {
                let _ = conn.execute_batch("ROLLBACK;");
                Err(err)
            }
        }
    }

    fn renew_claim(
        &self,
        run_id: &str,
        claim_token: &str,
        lease_until_iso: &str,
    ) -> AutomationResult<bool> {
        let conn = self.conn()?;
        let changed = conn
            .execute(
                "UPDATE cron_runs SET claim_until_at = ?1, updated_at = ?2
                 WHERE run_id = ?3 AND status = 'running' AND claim_token = ?4",
                params![lease_until_iso, now_iso(), run_id, claim_token],
            )
            .map_err(sql_err)?;
        Ok(changed > 0)
    }

    fn attach_run_session(
        &self,
        run_id: &str,
        claim_token: &str,
        session_id: &str,
    ) -> AutomationResult<bool> {
        let conn = self.conn()?;
        let changed = conn
            .execute(
                "UPDATE cron_runs SET session_id = ?1, updated_at = ?2
                 WHERE run_id = ?3 AND status = 'running' AND claim_token = ?4",
                params![session_id, now_iso(), run_id, claim_token],
            )
            .map_err(sql_err)?;
        Ok(changed > 0)
    }

    fn complete_run(
        &self,
        run_id: &str,
        claim_token: &str,
        report_path: Option<&str>,
    ) -> AutomationResult<bool> {
        let conn = self.conn()?;
        let now = now_iso();
        let changed = conn
            .execute(
                "UPDATE cron_runs
                 SET status = 'done', completed_at = ?1, report_path = COALESCE(?2, report_path),
                     error = NULL, updated_at = ?3
                 WHERE run_id = ?4 AND status = 'running' AND claim_token = ?5",
                params![now, report_path, now, run_id, claim_token],
            )
            .map_err(sql_err)?;
        Ok(changed > 0)
    }

    fn fail_run(
        &self,
        run_id: &str,
        claim_token: &str,
        error: &str,
        report_path: Option<&str>,
    ) -> AutomationResult<bool> {
        let conn = self.conn()?;
        let now = now_iso();
        let changed = conn
            .execute(
                "UPDATE cron_runs
                 SET status = 'failed', completed_at = ?1, error = ?2,
                     report_path = COALESCE(?3, report_path), updated_at = ?4
                 WHERE run_id = ?5 AND status = 'running' AND claim_token = ?6",
                params![now, error, report_path, now, run_id, claim_token],
            )
            .map_err(sql_err)?;
        Ok(changed > 0)
    }

    fn cancel_run(
        &self,
        run_id: &str,
        claim_token: Option<&str>,
        error: Option<&str>,
    ) -> AutomationResult<bool> {
        let conn = self.conn()?;
        let now = now_iso();
        let changed = if let Some(token) = claim_token {
            conn.execute(
                "UPDATE cron_runs
                 SET status = 'cancelled', completed_at = ?1, error = COALESCE(?2, error), updated_at = ?3
                 WHERE run_id = ?4 AND claim_token = ?5 AND status IN ('queued', 'running')",
                params![now, error, now, run_id, token],
            )
            .map_err(sql_err)?
        } else {
            conn.execute(
                "UPDATE cron_runs
                 SET status = 'cancelled', completed_at = ?1, error = COALESCE(?2, error), updated_at = ?3
                 WHERE run_id = ?4 AND status IN ('queued', 'running')",
                params![now, error, now, run_id],
            )
            .map_err(sql_err)?
        };
        Ok(changed > 0)
    }

    fn get_event_log(&self, event_id: &str) -> AutomationResult<Option<CronEventLogRecord>> {
        let conn = self.conn()?;
        conn.query_row(
            "SELECT * FROM cron_event_log WHERE event_id = ?1",
            [event_id],
            row_to_event,
        )
        .optional()
        .map_err(sql_err)
    }

    fn list_event_logs(
        &self,
        options: &ListEventLogsOptions,
    ) -> AutomationResult<Vec<CronEventLogRecord>> {
        let conn = self.conn()?;
        let mut stmt = conn
            .prepare("SELECT * FROM cron_event_log ORDER BY received_at DESC, event_id DESC")
            .map_err(sql_err)?;
        let rows = stmt.query_map([], row_to_event).map_err(sql_err)?;
        let mut events = Vec::new();
        for row in rows {
            let ev = row.map_err(sql_err)?;
            if let Some(et) = &options.event_type {
                if &ev.event_type != et {
                    continue;
                }
            }
            if let Some(src) = &options.source {
                if &ev.source != src {
                    continue;
                }
            }
            if let Some(st) = options.processing_status {
                if ev.processing_status != st {
                    continue;
                }
            }
            events.push(ev);
            if let Some(limit) = options.limit {
                if events.len() >= limit {
                    break;
                }
            }
        }
        Ok(events)
    }

    fn run_event_tx(
        &self,
        work: &mut dyn FnMut(&mut dyn CronEventTx) -> AutomationResult<()>,
    ) -> AutomationResult<()> {
        let conn = self.conn()?;
        conn.execute_batch("BEGIN IMMEDIATE;").map_err(sql_err)?;
        let mut tx = SqliteEventTx { conn: &conn };
        match work(&mut tx) {
            Ok(()) => {
                conn.execute_batch("COMMIT;").map_err(sql_err)?;
                Ok(())
            }
            Err(err) => {
                let _ = conn.execute_batch("ROLLBACK;");
                Err(err)
            }
        }
    }
}
