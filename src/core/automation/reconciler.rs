//! Disk-to-store spec reconciler (`CronReconciler`, equivalent to `cron/specs/cron-reconciler.ts`).

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::UNIX_EPOCH;

use super::scheduler::get_next_cron_time;
use super::spec_parser::parse_cron_spec_file;
use super::store::CronStore;
use super::types::{
    AutomationResult, AutomationSpecParseStatus, AutomationTriggerKind, CronSpecParseResult,
    CronSpecRecord, CronSpecsLocation, ListSpecsOptions, UpsertSpecInput, UpsertSpecResult,
    millis_to_iso, now_epoch_ms, parse_iso_millis, resolve_cron_specs_dir,
};

/// Single reconciled spec file change.
#[derive(Debug, Clone)]
pub struct ReconcileChange {
    pub relative_path: String,
    pub result: UpsertSpecResult,
    pub parse: CronSpecParseResult,
}

/// Summary returned by [`CronReconciler::reconcile_all`].
#[derive(Debug, Clone, Default)]
pub struct ReconcileSummary {
    pub scanned: usize,
    pub upserted: usize,
    pub invalid_parses: usize,
    pub removed: usize,
    pub changes: Vec<ReconcileChange>,
}

fn to_posix_relative(from_dir: &Path, abs: &Path) -> String {
    let rel = abs.strip_prefix(from_dir).unwrap_or(abs);
    rel.to_string_lossy().replace('\\', "/")
}

fn walk_spec_files(root: &Path) -> Vec<PathBuf> {
    if !root.exists() {
        return Vec::new();
    }
    let mut result = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_dir() {
                if entry.file_name() == "reports" {
                    continue;
                }
                stack.push(path);
                continue;
            }
            if ft.is_file() && path.extension().and_then(|e| e.to_str()) == Some("md") {
                result.push(path);
            }
        }
    }
    result.sort();
    result
}

/// Scans the configured cron specs directory, parses every markdown spec, and
/// reconciles spec state into [`CronStore`].
#[derive(Clone)]
pub struct CronReconciler {
    store: Arc<dyn CronStore>,
    cron_dir: PathBuf,
}

impl CronReconciler {
    pub fn new(store: Arc<dyn CronStore>, location: &CronSpecsLocation) -> AutomationResult<Self> {
        let cron_dir = resolve_cron_specs_dir(location)?;
        Ok(Self { store, cron_dir })
    }

    pub fn from_dir(store: Arc<dyn CronStore>, cron_dir: PathBuf) -> Self {
        Self { store, cron_dir }
    }

    pub fn cron_dir(&self) -> &Path {
        &self.cron_dir
    }

    /// Reconcile every markdown file under the cron specs directory into the store
    /// and mark specs whose files disappeared as `removed = true`.
    pub fn reconcile_all(&self) -> AutomationResult<ReconcileSummary> {
        let mut summary = ReconcileSummary::default();
        let files = walk_spec_files(&self.cron_dir);
        let mut seen_paths = HashSet::new();

        for abs in files {
            let rel = to_posix_relative(&self.cron_dir, &abs);
            seen_paths.insert(rel.clone());
            summary.scanned += 1;
            if let Some(change) = self.reconcile_file(&rel, &abs)? {
                if change.parse.error.is_some() {
                    summary.invalid_parses += 1;
                }
                summary.upserted += 1;
                summary.changes.push(change);
            }
        }

        let existing = self.store.list_specs(&ListSpecsOptions {
            include_removed: false,
            limit: Some(10_000),
            ..Default::default()
        })?;
        for spec in existing {
            if spec.is_managed_schedule() {
                continue;
            }
            if !seen_paths.contains(&spec.source_path) {
                self.handle_file_deleted(&spec)?;
                summary.removed += 1;
            }
        }

        self.refresh_schedule_next_run_at()?;
        Ok(summary)
    }

    /// Reconcile a single file into the store. Returns `Ok(None)` if the file vanished mid-read.
    pub fn reconcile_file(
        &self,
        relative_path: &str,
        absolute_path: &Path,
    ) -> AutomationResult<Option<ReconcileChange>> {
        let rel = relative_path.replace('\\', "/");
        let existing = self.store.get_spec_by_source_path(&rel)?;
        let raw = match fs::read_to_string(absolute_path) {
            Ok(content) => content,
            Err(_) => return Ok(None),
        };
        let mtime_ms = fs::metadata(absolute_path)
            .ok()
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_millis() as u64);

        let parse = parse_cron_spec_file(&rel, &raw);
        let parse_status = if parse.error.is_some() {
            AutomationSpecParseStatus::Invalid
        } else {
            AutomationSpecParseStatus::Valid
        };
        let result = self.store.upsert_spec(UpsertSpecInput {
            external_id: parse.external_id.clone(),
            source_path: rel.clone(),
            trigger_kind: parse.trigger_kind,
            source_mtime_ms: mtime_ms,
            source_hash: Some(parse.content_hash.clone()),
            parse_status,
            parse_error: parse.error.clone(),
            spec: parse.spec.clone(),
            max_parallel: None,
        })?;

        if parse.error.is_none()
            && parse.trigger_kind == AutomationTriggerKind::Schedule
            && result.record.enabled
        {
            let force_reset = match &existing {
                None => true,
                Some(old) => {
                    old.removed
                        || !old.enabled
                        || old.schedule_expr != result.record.schedule_expr
                        || old.timezone != result.record.timezone
                }
            };
            self.apply_schedule_next_run_at(&result.record, force_reset)?;
        }

        Ok(Some(ReconcileChange {
            relative_path: rel,
            result,
            parse,
        }))
    }

    /// Mark a disappeared spec as removed and cancel any queued runs for it.
    pub fn handle_file_deleted(&self, spec: &CronSpecRecord) -> AutomationResult<()> {
        self.store.mark_spec_removed(&spec.spec_id)?;
        self.store.cancel_queued_runs_for_spec(&spec.spec_id)?;
        Ok(())
    }

    /// Initialize missing `next_run_at` on enabled valid schedule specs (preserving overdue
    /// `next_run_at` so startup catch-up can run once before advancing).
    pub fn refresh_schedule_next_run_at(&self) -> AutomationResult<()> {
        let schedules = self.store.list_specs(&ListSpecsOptions {
            trigger_kind: Some(AutomationTriggerKind::Schedule),
            enabled: Some(true),
            parse_status: Some(AutomationSpecParseStatus::Valid),
            include_removed: false,
            limit: None,
        })?;
        for spec in schedules {
            self.apply_schedule_next_run_at(&spec, false)?;
        }
        Ok(())
    }

    fn apply_schedule_next_run_at(
        &self,
        spec: &CronSpecRecord,
        force_reset: bool,
    ) -> AutomationResult<()> {
        let Some(expr) = spec.schedule_expr.as_deref() else {
            return Ok(());
        };
        if !force_reset && spec.next_run_at.is_some() {
            return Ok(());
        }
        let now = now_epoch_ms();
        let base = spec
            .last_run_at
            .as_deref()
            .and_then(parse_iso_millis)
            .map_or(now, |last| now.max(last));
        if let Ok(next_ms) = get_next_cron_time(expr, base, spec.timezone.as_deref()) {
            let next_iso = millis_to_iso(next_ms);
            if spec.next_run_at.as_deref() != Some(next_iso.as_str()) {
                self.store
                    .update_spec_next_run_at(&spec.spec_id, Some(&next_iso))?;
            }
        }
        Ok(())
    }
}
