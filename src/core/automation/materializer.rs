//! Queue materializer (`CronMaterializer`, equivalent to `cron/runner/cron-materializer.ts`).
//!
//! Separates *when to enqueue a run* from *how to execute a run*.

use std::sync::Arc;

use super::store::CronStore;
use super::types::{
    AutomationResult, AutomationRunTriggerKind, AutomationSpecParseStatus, AutomationTriggerKind,
    CronSpecRecord, EnqueueRunInput, ListSpecsOptions, millis_to_iso, now_epoch_ms,
};

/// Summary returned by [`CronMaterializer::materialize_all`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MaterializeSummary {
    pub one_off_queued: usize,
    pub schedule_queued: usize,
}

type ClockFn = Arc<dyn Fn() -> i64 + Send + Sync>;

/// Decides when enabled valid specs should materialize `queued` rows in `cron_runs`.
#[derive(Clone)]
pub struct CronMaterializer {
    store: Arc<dyn CronStore>,
    now_fn: ClockFn,
}

impl CronMaterializer {
    pub fn new(store: Arc<dyn CronStore>) -> Self {
        Self {
            store,
            now_fn: Arc::new(now_epoch_ms),
        }
    }

    pub fn with_clock(
        store: Arc<dyn CronStore>,
        now_fn: impl Fn() -> i64 + Send + Sync + 'static,
    ) -> Self {
        Self {
            store,
            now_fn: Arc::new(now_fn),
        }
    }

    /// Materialize all valid enabled `one_off` and `schedule` specs.
    pub fn materialize_all(&self) -> AutomationResult<MaterializeSummary> {
        let mut summary = MaterializeSummary::default();

        let one_offs = self.store.list_specs(&ListSpecsOptions {
            trigger_kind: Some(AutomationTriggerKind::OneOff),
            enabled: Some(true),
            parse_status: Some(AutomationSpecParseStatus::Valid),
            include_removed: false,
            limit: None,
        })?;
        for spec in one_offs {
            if self.materialize_one_off(&spec)? {
                summary.one_off_queued += 1;
            }
        }

        let schedules = self.store.list_specs(&ListSpecsOptions {
            trigger_kind: Some(AutomationTriggerKind::Schedule),
            enabled: Some(true),
            parse_status: Some(AutomationSpecParseStatus::Valid),
            include_removed: false,
            limit: None,
        })?;
        for spec in schedules {
            // Keep one stale/invalid persisted schedule from blocking other specs.
            if let Ok(true) = self.materialize_schedule(&spec) {
                summary.schedule_queued += 1;
            }
        }

        Ok(summary)
    }

    /// Ensure a `one_off` spec has at most one `one_off` run per `revision`.
    pub fn materialize_one_off(&self, spec: &CronSpecRecord) -> AutomationResult<bool> {
        if spec.trigger_kind != AutomationTriggerKind::OneOff
            || !spec.enabled
            || spec.removed
            || spec.parse_status != AutomationSpecParseStatus::Valid
        {
            return Ok(false);
        }
        if self
            .store
            .has_consumed_one_off_revision(&spec.spec_id, spec.revision)?
        {
            return Ok(false);
        }
        let scheduled_for = spec
            .next_run_at
            .clone()
            .unwrap_or_else(|| millis_to_iso((self.now_fn)()));
        self.store.enqueue_run(EnqueueRunInput {
            spec_id: spec.spec_id.clone(),
            spec_revision: spec.revision,
            trigger_kind: AutomationRunTriggerKind::OneOff,
            scheduled_for: Some(scheduled_for),
            trigger_event_id: None,
        })?;
        Ok(true)
    }

    /// Materialize a `schedule` spec implementing Cline's
    /// *"one overdue catch-up on startup, then advance"* policy.
    pub fn materialize_schedule(&self, spec: &CronSpecRecord) -> AutomationResult<bool> {
        if spec.trigger_kind != AutomationTriggerKind::Schedule
            || !spec.enabled
            || spec.removed
            || spec.parse_status != AutomationSpecParseStatus::Valid
            || spec.schedule_expr.is_none()
        {
            return Ok(false);
        }
        let res = self
            .store
            .materialize_due_schedule_run(&spec.spec_id, (self.now_fn)())?;
        Ok(res.queued)
    }
}
