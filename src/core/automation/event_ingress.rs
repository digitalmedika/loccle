//! Durable event ingress (`CronEventIngress`, equivalent to `cron/events/cron-event-ingress.ts`).
//!
//! Atomically persists incoming [`AutomationEventEnvelope`] records to `cron_event_log`
//! and materializes queued `event` runs for matching specs with dot-path filter matching,
//! debouncing, deduplication windows, and per-spec cooldowns.

use std::sync::Arc;

use serde_json::{Map, Value};

use super::store::{CronEventTx, CronStore, EventLogProcessingUpdate};
use super::types::{
    AutomationError, AutomationEventEnvelope, AutomationEventIngressResult,
    AutomationEventProcessingStatus, AutomationResult, AutomationRunTriggerKind, CronEventSuppression,
    CronEventSuppressionReason, CronRunRecord, CronSpecRecord, EnqueueRunInput, millis_to_iso,
    now_epoch_ms, parse_iso_millis,
};

type ClockFn = Arc<dyn Fn() -> i64 + Send + Sync>;

fn trim_non_empty(value: Option<&str>) -> Option<String> {
    value
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
}

fn normalize_iso(value: &str, fallback: &str) -> String {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return fallback.to_string();
    }
    match parse_iso_millis(trimmed) {
        Some(ms) => millis_to_iso(ms),
        None => fallback.to_string(),
    }
}

fn add_seconds_iso(iso: &str, seconds: u64) -> String {
    let base_ms = parse_iso_millis(iso).unwrap_or_else(now_epoch_ms);
    let delta_ms = (seconds as i64).saturating_mul(1_000);
    millis_to_iso(base_ms.saturating_add(delta_ms))
}

fn subtract_seconds_iso(iso: &str, seconds: u64) -> String {
    let base_ms = parse_iso_millis(iso).unwrap_or_else(now_epoch_ms);
    let delta_ms = (seconds as i64).saturating_mul(1_000);
    millis_to_iso(base_ms.saturating_sub(delta_ms))
}

fn max_iso(a: Option<&str>, b: &str) -> String {
    let Some(a_str) = a else {
        return b.to_string();
    };
    let a_ms = parse_iso_millis(a_str).unwrap_or(i64::MIN);
    let b_ms = parse_iso_millis(b).unwrap_or(i64::MIN);
    if a_ms >= b_ms {
        a_str.to_string()
    } else {
        b.to_string()
    }
}

fn normalize_event(event: &AutomationEventEnvelope, received_at: &str) -> AutomationEventEnvelope {
    let event_id = event.event_id.trim().to_string();
    let event_type = event.event_type.trim().to_string();
    let source = event.source.trim().to_string();
    let subject = trim_non_empty(event.subject.as_deref());
    let dedupe_key = trim_non_empty(event.dedupe_key.as_deref()).unwrap_or_else(|| {
        let key_subject = subject.as_deref().unwrap_or(event_id.as_str());
        format!("{event_type}:{source}:{key_subject}")
    });
    AutomationEventEnvelope {
        event_id,
        event_type,
        source,
        subject,
        occurred_at: normalize_iso(&event.occurred_at, received_at),
        workspace_root: trim_non_empty(event.workspace_root.as_deref()),
        payload: event.payload.clone(),
        attributes: event.attributes.clone(),
        dedupe_key: Some(dedupe_key),
    }
}

fn get_path<'a>(value: &'a Value, path: &str) -> Option<&'a Value> {
    if path.is_empty() {
        return None;
    }
    let mut current = value;
    for part in path.split('.') {
        current = current.as_object()?.get(part)?;
    }
    Some(current)
}

fn resolve_filter_value(event: &AutomationEventEnvelope, filter_key: &str) -> Option<Value> {
    if let Some(attrs) = &event.attributes {
        if let Some(v) = attrs.get(filter_key) {
            return Some(v.clone());
        }
    }
    if let Some(payload) = &event.payload {
        if let Some(v) = payload.get(filter_key) {
            return Some(v.clone());
        }
    }
    if let Ok(envelope_val) = serde_json::to_value(event) {
        if let Some(v) = get_path(&envelope_val, filter_key) {
            return Some(v.clone());
        }
    }
    if let Some(attrs) = &event.attributes {
        let attrs_val = Value::Object(attrs.clone());
        if let Some(v) = get_path(&attrs_val, filter_key) {
            return Some(v.clone());
        }
    }
    if let Some(payload) = &event.payload {
        let payload_val = Value::Object(payload.clone());
        if let Some(v) = get_path(&payload_val, filter_key) {
            return Some(v.clone());
        }
    }
    None
}

fn matches_expected(actual: Option<&Value>, expected: &Value) -> bool {
    if let Value::Array(expected_items) = expected {
        return expected_items
            .iter()
            .any(|item| matches_expected(actual, item));
    }
    let Some(actual) = actual else {
        return false;
    };
    if let Value::Array(actual_items) = actual {
        return actual_items
            .iter()
            .any(|item| matches_expected(Some(item), expected));
    }
    if let Value::Object(expected_map) = expected {
        let Some(actual_map) = actual.as_object() else {
            return false;
        };
        return expected_map
            .iter()
            .all(|(k, v)| matches_expected(actual_map.get(k), v));
    }
    actual == expected
}

/// Evaluate whether `event` satisfies all entries in `filters` (dot-path, array `any`, nested objects).
pub fn automation_event_matches_filters(
    event: &AutomationEventEnvelope,
    filters: Option<&Map<String, Value>>,
) -> bool {
    let Some(filters) = filters else {
        return true;
    };
    if filters.is_empty() {
        return true;
    }
    filters.iter().all(|(key, expected)| {
        let actual = resolve_filter_value(event, key);
        matches_expected(actual.as_ref(), expected)
    })
}

/// Durable transactional ingress for normalized automation events.
#[derive(Clone)]
pub struct CronEventIngress {
    store: Arc<dyn CronStore>,
    now_fn: ClockFn,
}

impl CronEventIngress {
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

    /// Atomically accept `event`, record it in `cron_event_log`, and enqueue runs for matching specs.
    pub fn ingest_event(
        &self,
        event: AutomationEventEnvelope,
    ) -> AutomationResult<AutomationEventIngressResult> {
        let received_at = millis_to_iso((self.now_fn)());
        let normalized = normalize_event(&event, &received_at);
        let mut output: Option<AutomationEventIngressResult> = None;

        self.store.run_event_tx(&mut |tx| {
            let res = materialize_event_tx(tx, &normalized, &received_at)?;
            output = Some(res);
            Ok(())
        })?;

        output.ok_or_else(|| {
            AutomationError::Storage("event transaction completed without result".into())
        })
    }
}

fn materialize_event_tx(
    tx: &mut dyn CronEventTx,
    normalized: &AutomationEventEnvelope,
    received_at: &str,
) -> AutomationResult<AutomationEventIngressResult> {
    let inserted = tx.insert_event_log(normalized, received_at)?;
    if !inserted.created {
        return Ok(AutomationEventIngressResult {
            event: inserted.record.clone(),
            duplicate: true,
            matched_spec_ids: Vec::new(),
            queued_runs: Vec::new(),
            suppressions: vec![CronEventSuppression {
                spec_id: None,
                external_id: None,
                reason: CronEventSuppressionReason::DuplicateEvent,
                dedupe_key: inserted.record.dedupe_key,
            }],
        });
    }

    let candidates = tx.list_event_specs_for_type(&normalized.event_type)?;
    let mut suppressions = Vec::new();
    let mut matched_spec_ids = Vec::new();
    let mut queued_runs = Vec::new();

    for spec in &candidates {
        if !automation_event_matches_filters(normalized, spec.filters.as_ref()) {
            suppressions.push(CronEventSuppression {
                spec_id: Some(spec.spec_id.clone()),
                external_id: Some(spec.external_id.clone()),
                reason: CronEventSuppressionReason::FilterMismatch,
                dedupe_key: normalized.dedupe_key.clone(),
            });
            continue;
        }
        matched_spec_ids.push(spec.spec_id.clone());
        match materialize_for_spec(tx, spec, normalized, &inserted.record.received_at)? {
            SpecEventOutcome::Queued(run) => queued_runs.push(run),
            SpecEventOutcome::Suppressed(reason) => suppressions.push(CronEventSuppression {
                spec_id: Some(spec.spec_id.clone()),
                external_id: Some(spec.external_id.clone()),
                reason,
                dedupe_key: normalized.dedupe_key.clone(),
            }),
        }
    }

    let status = if matched_spec_ids.is_empty() {
        AutomationEventProcessingStatus::Unmatched
    } else if !queued_runs.is_empty() {
        AutomationEventProcessingStatus::Queued
    } else {
        AutomationEventProcessingStatus::Suppressed
    };

    let suppressed_count = suppressions
        .iter()
        .filter(|s| s.reason != CronEventSuppressionReason::FilterMismatch)
        .count() as u32;

    tx.update_event_log_processing(
        &inserted.record.event_id,
        EventLogProcessingUpdate {
            status,
            matched_spec_count: matched_spec_ids.len() as u32,
            queued_run_count: queued_runs.len() as u32,
            suppressed_count,
            error: None,
        },
    )?;

    let updated = tx
        .get_event_log(&inserted.record.event_id)?
        .unwrap_or(inserted.record);

    Ok(AutomationEventIngressResult {
        event: updated,
        duplicate: false,
        matched_spec_ids,
        queued_runs,
        suppressions,
    })
}

enum SpecEventOutcome {
    Queued(CronRunRecord),
    Suppressed(CronEventSuppressionReason),
}

fn materialize_for_spec(
    tx: &mut dyn CronEventTx,
    spec: &CronSpecRecord,
    event: &AutomationEventEnvelope,
    received_at: &str,
) -> AutomationResult<SpecEventOutcome> {
    let dedupe_key = event
        .dedupe_key
        .as_deref()
        .unwrap_or(event.event_id.as_str());

    let debounce_seconds = spec.debounce_seconds.unwrap_or(0);
    if debounce_seconds > 0 {
        if let Some(existing) = tx.find_queued_event_run_for_dedupe(&spec.spec_id, dedupe_key)? {
            let scheduled_for = max_iso(
                existing.scheduled_for.as_deref(),
                &add_seconds_iso(received_at, debounce_seconds),
            );
            if let Some(updated) = tx.update_queued_event_run_for_debounce(
                &existing.run_id,
                &event.event_id,
                &scheduled_for,
            )? {
                return Ok(SpecEventOutcome::Queued(updated));
            }
        }
    }

    let dedupe_window_seconds = spec.dedupe_window_seconds.unwrap_or(0);
    if dedupe_window_seconds > 0 {
        let since = subtract_seconds_iso(received_at, dedupe_window_seconds);
        if tx.has_recent_event_run_for_dedupe(&spec.spec_id, dedupe_key, &since)? {
            return Ok(SpecEventOutcome::Suppressed(
                CronEventSuppressionReason::DedupeWindow,
            ));
        }
    }

    let cooldown_seconds = spec.cooldown_seconds.unwrap_or(0);
    if cooldown_seconds > 0 {
        let since = subtract_seconds_iso(received_at, cooldown_seconds);
        if tx.has_recent_event_run_for_spec(&spec.spec_id, &since)? {
            return Ok(SpecEventOutcome::Suppressed(
                CronEventSuppressionReason::Cooldown,
            ));
        }
    }

    let scheduled_for = if debounce_seconds > 0 {
        add_seconds_iso(received_at, debounce_seconds)
    } else {
        received_at.to_string()
    };
    let run = tx.enqueue_event_run(EnqueueRunInput {
        spec_id: spec.spec_id.clone(),
        spec_revision: spec.revision,
        trigger_kind: AutomationRunTriggerKind::Event,
        scheduled_for: Some(scheduled_for),
        trigger_event_id: Some(event.event_id.clone()),
    })?;
    Ok(SpecEventOutcome::Queued(run))
}
