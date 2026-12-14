//! Programmatic schedule management service (`ScheduleService`, equivalent to
//! `cron/service/schedule-service.ts` in `@cline/core`).
//!
//! Stores managed schedules in the same [`CronStore`] using virtual source paths
//! (`hub/schedules/<id>.cron.md` / `.md`) and `source = "hub-schedule"` so
//! [`super::reconciler::CronReconciler`] never marks them as deleted files.

use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::scheduler::{get_next_cron_time, validate_cron_pattern, validate_timezone};
use super::store::CronStore;
use super::types::{
    AutomationError, AutomationResult, AutomationRunTriggerKind, AutomationSpecParseStatus,
    AutomationTriggerKind, CronRunRecord, CronSpec, CronSpecCommonFields, CronSpecMode,
    CronSpecModelSelection, CronSpecRecord, EnqueueRunInput, ListSpecsOptions,
    MANAGED_SCHEDULE_PATH_PREFIX, MANAGED_SCHEDULE_SOURCE, ONE_TIME_SCHEDULE_CRON_PATTERN,
    ONE_TIME_SCHEDULE_RUN_AT_METADATA_KEY, UpsertSpecInput, generate_id, millis_to_iso,
    now_epoch_ms, now_iso, parse_iso_millis,
};

/// Public view of a programmatic/managed schedule (mirrors `ScheduleRecord` in `@cline/shared`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ScheduleRecord {
    pub schedule_id: String,
    pub spec_id: String,
    pub name: String,
    pub schedule_type: String,
    pub cron_pattern: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timezone: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_at: Option<String>,
    pub prompt: String,
    pub workspace_root: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_selection: Option<CronSpecModelSelection>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<CronSpecMode>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_prompt: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_iterations: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_seconds: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_parallel: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tags: Option<Vec<String>>,
    pub enabled: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_run_at: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_run_at: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Map<String, Value>>,
    pub created_at: String,
    pub updated_at: String,
}

/// Input to [`ScheduleService::create_schedule`].
#[derive(Debug, Clone, Default)]
pub struct ScheduleCreateInput {
    pub schedule_id: Option<String>,
    pub name: String,
    pub prompt: String,
    pub workspace_root: String,
    /// When `Some(...)`, creates a one-time schedule firing at this RFC3339 timestamp.
    pub run_at: Option<String>,
    /// Required for recurring schedules (5-field cron expression).
    pub cron_pattern: Option<String>,
    pub timezone: Option<String>,
    pub enabled: Option<bool>,
    pub mode: Option<CronSpecMode>,
    pub system_prompt: Option<String>,
    pub model_selection: Option<CronSpecModelSelection>,
    pub max_iterations: Option<u32>,
    pub timeout_seconds: Option<u64>,
    pub max_parallel: Option<u32>,
    pub tags: Option<Vec<String>>,
    pub metadata: Option<Map<String, Value>>,
}

/// Input to [`ScheduleService::update_schedule`].
#[derive(Debug, Clone, Default)]
pub struct ScheduleUpdateInput {
    pub name: Option<String>,
    pub prompt: Option<String>,
    pub run_at: Option<String>,
    pub cron_pattern: Option<String>,
    /// `None` = preserve existing, `Some(None)` = clear to local timezone, `Some(Some(tz))` = set.
    pub timezone: Option<Option<String>>,
    pub enabled: Option<bool>,
    pub mode: Option<CronSpecMode>,
    pub system_prompt: Option<Option<String>>,
    pub model_selection: Option<CronSpecModelSelection>,
    pub max_iterations: Option<Option<u32>>,
    pub timeout_seconds: Option<Option<u64>>,
    pub max_parallel: Option<u32>,
    pub tags: Option<Vec<String>>,
    pub metadata: Option<Map<String, Value>>,
}

/// Filter options for [`ScheduleService::list_schedules`].
#[derive(Debug, Clone, Default)]
pub struct ListSchedulesOptions {
    pub enabled: Option<bool>,
    pub limit: Option<usize>,
    pub tags: Option<Vec<String>>,
    pub workspace_root: Option<String>,
}

fn spec_to_schedule(spec: CronSpecRecord) -> ScheduleRecord {
    let run_at = spec
        .metadata
        .as_ref()
        .and_then(|m| m.get(ONE_TIME_SCHEDULE_RUN_AT_METADATA_KEY))
        .and_then(Value::as_str)
        .map(ToString::to_string)
        .or_else(|| {
            if spec.trigger_kind == AutomationTriggerKind::OneOff {
                spec.next_run_at.clone()
            } else {
                None
            }
        });

    let schedule_type = if spec.trigger_kind == AutomationTriggerKind::OneOff {
        "once".to_string()
    } else {
        "recurring".to_string()
    };
    let cron_pattern = if spec.trigger_kind == AutomationTriggerKind::OneOff {
        ONE_TIME_SCHEDULE_CRON_PATTERN.to_string()
    } else {
        spec.schedule_expr.clone().unwrap_or_default()
    };
    let model_selection = if spec.provider_id.is_some() || spec.model_id.is_some() {
        Some(CronSpecModelSelection {
            provider_id: spec.provider_id.clone(),
            model_id: spec.model_id.clone(),
        })
    } else {
        None
    };

    ScheduleRecord {
        schedule_id: spec.external_id,
        spec_id: spec.spec_id,
        name: spec.title,
        schedule_type,
        cron_pattern,
        timezone: (spec.trigger_kind == AutomationTriggerKind::Schedule)
            .then_some(spec.timezone)
            .flatten(),
        run_at,
        prompt: spec.prompt.unwrap_or_default(),
        workspace_root: spec.workspace_root.unwrap_or_default(),
        model_selection,
        mode: spec.mode,
        system_prompt: spec.system_prompt,
        max_iterations: spec.max_iterations,
        timeout_seconds: spec.timeout_seconds,
        max_parallel: spec.max_parallel,
        tags: spec.tags,
        enabled: spec.enabled,
        next_run_at: spec.next_run_at,
        last_run_at: spec.last_run_at,
        metadata: spec.metadata,
        created_at: spec.created_at,
        updated_at: spec.updated_at,
    }
}

/// Programmatic CRUD service for managed schedules over [`CronStore`].
#[derive(Clone)]
pub struct ScheduleService {
    store: Arc<dyn CronStore>,
}

impl ScheduleService {
    pub fn new(store: Arc<dyn CronStore>) -> Self {
        Self { store }
    }

    pub fn create_schedule(&self, input: ScheduleCreateInput) -> AutomationResult<ScheduleRecord> {
        let name = input.name.trim().to_string();
        if name.is_empty() {
            return Err(AutomationError::InvalidConfig(
                "schedule name is required".into(),
            ));
        }
        let prompt = input.prompt.trim().to_string();
        if prompt.is_empty() {
            return Err(AutomationError::InvalidConfig(
                "schedule prompt is required".into(),
            ));
        }
        let workspace_root = input.workspace_root.trim().to_string();
        if workspace_root.is_empty() {
            return Err(AutomationError::InvalidConfig(
                "schedule workspace_root is required".into(),
            ));
        }

        let schedule_id = input
            .schedule_id
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| generate_id("sched"));
        let enabled = input.enabled.unwrap_or(true);

        let is_one_time = input
            .run_at
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty());

        let mut metadata = input.metadata.unwrap_or_default();

        let (trigger_kind, source_path, spec, initial_next_run_at) = if is_one_time {
            let run_at_raw = input.run_at.as_deref().unwrap().trim();
            let run_at_ms = parse_iso_millis(run_at_raw).ok_or_else(|| {
                AutomationError::InvalidSchedule(format!(
                    "Invalid RFC3339 run_at timestamp \"{run_at_raw}\""
                ))
            })?;
            let run_at_iso = millis_to_iso(run_at_ms);
            metadata.insert(
                ONE_TIME_SCHEDULE_RUN_AT_METADATA_KEY.into(),
                Value::String(run_at_iso.clone()),
            );
            let common = CronSpecCommonFields {
                id: Some(schedule_id.clone()),
                title: Some(name),
                prompt: Some(prompt),
                workspace_root: Some(workspace_root),
                mode: Some(input.mode.unwrap_or(CronSpecMode::Yolo)),
                system_prompt: input.system_prompt,
                model_selection: input.model_selection,
                max_iterations: input.max_iterations,
                timeout_seconds: input.timeout_seconds,
                tools: None,
                notes_directory: None,
                extensions: None,
                source: Some(MANAGED_SCHEDULE_SOURCE.into()),
                tags: input.tags,
                enabled: Some(enabled),
                metadata: Some(metadata),
            };
            (
                AutomationTriggerKind::OneOff,
                format!("{MANAGED_SCHEDULE_PATH_PREFIX}{schedule_id}.md"),
                CronSpec::OneOff { common },
                enabled.then_some(run_at_iso),
            )
        } else {
            let cron_pattern = input
                .cron_pattern
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    AutomationError::InvalidSchedule(
                        "cron_pattern is required for recurring schedules".into(),
                    )
                })?
                .to_string();
            validate_cron_pattern(&cron_pattern)?;
            let timezone = input
                .timezone
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string);
            validate_timezone(timezone.as_deref())?;
            let next_ms = get_next_cron_time(&cron_pattern, now_epoch_ms(), timezone.as_deref())?;
            let next_iso = millis_to_iso(next_ms);
            let common = CronSpecCommonFields {
                id: Some(schedule_id.clone()),
                title: Some(name),
                prompt: Some(prompt),
                workspace_root: Some(workspace_root),
                mode: Some(input.mode.unwrap_or(CronSpecMode::Yolo)),
                system_prompt: input.system_prompt,
                model_selection: input.model_selection,
                max_iterations: input.max_iterations,
                timeout_seconds: input.timeout_seconds,
                tools: None,
                notes_directory: None,
                extensions: None,
                source: Some(MANAGED_SCHEDULE_SOURCE.into()),
                tags: input.tags,
                enabled: Some(enabled),
                metadata: (!metadata.is_empty()).then_some(metadata),
            };
            (
                AutomationTriggerKind::Schedule,
                format!("{MANAGED_SCHEDULE_PATH_PREFIX}{schedule_id}.cron.md"),
                CronSpec::Schedule {
                    common,
                    schedule: cron_pattern,
                    timezone,
                },
                enabled.then_some(next_iso),
            )
        };

        let upserted = self.store.upsert_spec(UpsertSpecInput {
            external_id: schedule_id,
            source_path,
            trigger_kind,
            source_mtime_ms: None,
            source_hash: Some(generate_id("mhash")),
            parse_status: AutomationSpecParseStatus::Valid,
            parse_error: None,
            spec: Some(spec),
            max_parallel: input.max_parallel,
        })?;

        self.store.update_spec_next_run_at(
            &upserted.record.spec_id,
            initial_next_run_at.as_deref(),
        )?;

        let refreshed = self
            .store
            .get_spec(&upserted.record.spec_id)?
            .unwrap_or(upserted.record);
        Ok(spec_to_schedule(refreshed))
    }

    pub fn get_schedule(&self, schedule_id: &str) -> AutomationResult<Option<ScheduleRecord>> {
        let spec = self.find_managed_spec(schedule_id)?;
        Ok(spec.map(spec_to_schedule))
    }

    pub fn list_schedules(
        &self,
        options: &ListSchedulesOptions,
    ) -> AutomationResult<Vec<ScheduleRecord>> {
        let all = self.store.list_specs(&ListSpecsOptions {
            enabled: options.enabled,
            parse_status: Some(AutomationSpecParseStatus::Valid),
            include_removed: false,
            limit: None,
            ..Default::default()
        })?;

        let mut records: Vec<ScheduleRecord> = all
            .into_iter()
            .filter(|s| s.trigger_kind != AutomationTriggerKind::Event)
            .filter(|s| {
                if let Some(ws) = &options.workspace_root {
                    if s.workspace_root.as_deref() != Some(ws.as_str()) {
                        return false;
                    }
                }
                if let Some(req_tags) = &options.tags {
                    if !req_tags.is_empty() {
                        let spec_tags = s.tags.as_deref().unwrap_or(&[]);
                        if !req_tags.iter().all(|t| spec_tags.contains(t)) {
                            return false;
                        }
                    }
                }
                true
            })
            .map(spec_to_schedule)
            .collect();

        if let Some(limit) = options.limit {
            records.truncate(limit);
        }
        Ok(records)
    }

    pub fn update_schedule(
        &self,
        schedule_id: &str,
        updates: ScheduleUpdateInput,
    ) -> AutomationResult<Option<ScheduleRecord>> {
        let Some(existing) = self.find_managed_spec(schedule_id)? else {
            return Ok(None);
        };

        let title = updates
            .name
            .map(|n| n.trim().to_string())
            .filter(|n| !n.is_empty())
            .unwrap_or_else(|| existing.title.clone());
        let prompt = updates
            .prompt
            .map(|p| p.trim().to_string())
            .filter(|p| !p.is_empty())
            .or_else(|| existing.prompt.clone())
            .ok_or_else(|| AutomationError::InvalidConfig("prompt cannot be empty".into()))?;
        let enabled = updates.enabled.unwrap_or(existing.enabled);
        let mode = updates.mode.or(existing.mode).or(Some(CronSpecMode::Yolo));
        let system_prompt = match updates.system_prompt {
            Some(v) => v,
            None => existing.system_prompt.clone(),
        };
        let model_selection = updates.model_selection.or_else(|| {
            if existing.provider_id.is_some() || existing.model_id.is_some() {
                Some(CronSpecModelSelection {
                    provider_id: existing.provider_id.clone(),
                    model_id: existing.model_id.clone(),
                })
            } else {
                None
            }
        });
        let max_iterations = match updates.max_iterations {
            Some(v) => v,
            None => existing.max_iterations,
        };
        let timeout_seconds = match updates.timeout_seconds {
            Some(v) => v,
            None => existing.timeout_seconds,
        };
        let max_parallel = updates.max_parallel.or(existing.max_parallel);
        let tags = updates.tags.or_else(|| existing.tags.clone());
        let mut metadata = updates
            .metadata
            .or_else(|| existing.metadata.clone())
            .unwrap_or_default();

        let (spec, next_run_at) = if existing.trigger_kind == AutomationTriggerKind::OneOff {
            let run_at_iso = if let Some(new_run_at) = updates.run_at {
                let ms = parse_iso_millis(new_run_at.trim()).ok_or_else(|| {
                    AutomationError::InvalidSchedule(format!(
                        "Invalid RFC3339 run_at timestamp \"{new_run_at}\""
                    ))
                })?;
                let iso = millis_to_iso(ms);
                metadata.insert(
                    ONE_TIME_SCHEDULE_RUN_AT_METADATA_KEY.into(),
                    Value::String(iso.clone()),
                );
                Some(iso)
            } else {
                metadata
                    .get(ONE_TIME_SCHEDULE_RUN_AT_METADATA_KEY)
                    .and_then(Value::as_str)
                    .map(ToString::to_string)
                    .or_else(|| existing.next_run_at.clone())
            };
            let common = CronSpecCommonFields {
                id: Some(existing.external_id.clone()),
                title: Some(title),
                prompt: Some(prompt),
                workspace_root: existing.workspace_root.clone(),
                mode,
                system_prompt,
                model_selection,
                max_iterations,
                timeout_seconds,
                tools: existing.tools.clone(),
                notes_directory: existing.notes_directory.clone(),
                extensions: existing.extensions.clone(),
                source: existing
                    .source
                    .clone()
                    .or_else(|| Some(MANAGED_SCHEDULE_SOURCE.into())),
                tags,
                enabled: Some(enabled),
                metadata: (!metadata.is_empty()).then_some(metadata),
            };
            (
                CronSpec::OneOff { common },
                if enabled { run_at_iso } else { None },
            )
        } else {
            let cron_pattern = updates
                .cron_pattern
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
                .or_else(|| existing.schedule_expr.clone())
                .ok_or_else(|| {
                    AutomationError::InvalidSchedule("cron_pattern is required".into())
                })?;
            validate_cron_pattern(&cron_pattern)?;
            let timezone = match updates.timezone {
                Some(explicit) => explicit
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string),
                None => existing.timezone.clone(),
            };
            validate_timezone(timezone.as_deref())?;
            let next_run_at = if enabled {
                Some(millis_to_iso(get_next_cron_time(
                    &cron_pattern,
                    now_epoch_ms(),
                    timezone.as_deref(),
                )?))
            } else {
                None
            };
            let common = CronSpecCommonFields {
                id: Some(existing.external_id.clone()),
                title: Some(title),
                prompt: Some(prompt),
                workspace_root: existing.workspace_root.clone(),
                mode,
                system_prompt,
                model_selection,
                max_iterations,
                timeout_seconds,
                tools: existing.tools.clone(),
                notes_directory: existing.notes_directory.clone(),
                extensions: existing.extensions.clone(),
                source: existing
                    .source
                    .clone()
                    .or_else(|| Some(MANAGED_SCHEDULE_SOURCE.into())),
                tags,
                enabled: Some(enabled),
                metadata: (!metadata.is_empty()).then_some(metadata),
            };
            (
                CronSpec::Schedule {
                    common,
                    schedule: cron_pattern,
                    timezone,
                },
                next_run_at,
            )
        };

        let upserted = self.store.upsert_spec(UpsertSpecInput {
            external_id: existing.external_id,
            source_path: existing.source_path,
            trigger_kind: existing.trigger_kind,
            source_mtime_ms: existing.source_mtime_ms,
            source_hash: Some(generate_id("mhash")),
            parse_status: AutomationSpecParseStatus::Valid,
            parse_error: None,
            spec: Some(spec),
            max_parallel,
        })?;

        self.store
            .update_spec_next_run_at(&upserted.record.spec_id, next_run_at.as_deref())?;
        if !enabled {
            self.store
                .cancel_queued_runs_for_spec(&upserted.record.spec_id)?;
        }

        let refreshed = self
            .store
            .get_spec(&upserted.record.spec_id)?
            .unwrap_or(upserted.record);
        Ok(Some(spec_to_schedule(refreshed)))
    }

    pub fn pause_schedule(&self, schedule_id: &str) -> AutomationResult<Option<ScheduleRecord>> {
        self.update_schedule(
            schedule_id,
            ScheduleUpdateInput {
                enabled: Some(false),
                ..Default::default()
            },
        )
    }

    pub fn resume_schedule(&self, schedule_id: &str) -> AutomationResult<Option<ScheduleRecord>> {
        self.update_schedule(
            schedule_id,
            ScheduleUpdateInput {
                enabled: Some(true),
                ..Default::default()
            },
        )
    }

    pub fn delete_schedule(&self, schedule_id: &str) -> AutomationResult<bool> {
        let Some(existing) = self.find_managed_spec(schedule_id)? else {
            return Ok(false);
        };
        self.store.delete_spec(&existing.spec_id)
    }

    /// Enqueue an immediate manual run for `schedule_id`.
    pub fn trigger_schedule_now(
        &self,
        schedule_id: &str,
    ) -> AutomationResult<Option<CronRunRecord>> {
        let Some(existing) = self.find_managed_spec(schedule_id)? else {
            return Ok(None);
        };
        let run = self.store.enqueue_run(EnqueueRunInput {
            spec_id: existing.spec_id,
            spec_revision: existing.revision,
            trigger_kind: AutomationRunTriggerKind::Manual,
            scheduled_for: Some(now_iso()),
            trigger_event_id: None,
        })?;
        Ok(Some(run))
    }

    fn find_managed_spec(&self, id: &str) -> AutomationResult<Option<CronSpecRecord>> {
        if let Some(spec) = self.store.get_spec(id)? {
            if !spec.removed {
                return Ok(Some(spec));
            }
        }
        self.store.get_spec_by_external_id(id)
    }
}
