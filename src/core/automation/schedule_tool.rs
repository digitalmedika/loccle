//! Opt-in `scheduled_task` host tool (equivalent to `cron/service/schedule-tool.ts` in `@cline/core`).
//!
//! Follows Loccle host tool conventions (`AGENTS.md`): opt-in, no retry on failure,
//! and injects `<hook_context source="ToolSuccess">` on success.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::tool::{AgentTool, AgentToolContext, ToolError};
use crate::types::AgentToolDefinition;

use super::schedule_service::{
    ListSchedulesOptions, ScheduleCreateInput, ScheduleService, ScheduleUpdateInput,
};
use super::types::{CronSpecMode, CronSpecModelSelection};

pub const SCHEDULED_TASK_TOOL_NAME: &str = "scheduled_task";

pub const SCHEDULED_TASK_SUCCESS_CONTEXT: &str =
    "The scheduled task operation succeeded. Summarize the resulting schedule state concisely for the user.";

#[derive(Debug, Deserialize)]
struct ModelSelectionArg {
    provider_id: String,
    #[serde(default)]
    model_id: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ScheduledTaskInput {
    operation: String,
    #[serde(default)]
    schedule_id: Option<String>,
    #[serde(default)]
    schedule_type: Option<String>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    run_at: Option<String>,
    #[serde(default)]
    cron_pattern: Option<String>,
    #[serde(default)]
    timezone: Option<Value>,
    #[serde(default)]
    enabled: Option<bool>,
    #[serde(default)]
    mode: Option<String>,
    #[serde(default)]
    system_prompt: Option<Value>,
    #[serde(default)]
    max_iterations: Option<Value>,
    #[serde(default)]
    timeout_seconds: Option<Value>,
    #[serde(default)]
    max_parallel: Option<u32>,
    #[serde(default)]
    tags: Option<Vec<String>>,
    #[serde(default)]
    model_selection: Option<ModelSelectionArg>,
    #[serde(default)]
    limit: Option<usize>,
}

/// Opt-in host tool allowing an agent to manage scheduled tasks (`create`, `update`, `list`,
/// `get`, `pause`, `resume`, `delete`, `run_now`).
#[derive(Clone)]
pub struct ScheduledTaskTool {
    schedules: Arc<ScheduleService>,
    default_workspace_root: Option<PathBuf>,
}

impl ScheduledTaskTool {
    pub fn new(schedules: Arc<ScheduleService>, default_workspace_root: Option<PathBuf>) -> Self {
        Self {
            schedules,
            default_workspace_root,
        }
    }

    pub fn arced(self) -> Arc<dyn AgentTool> {
        Arc::new(self)
    }
}

/// Create the opt-in `scheduled_task` host tool backed by [`ScheduleService`].
pub fn scheduled_task_tool(
    schedules: Arc<ScheduleService>,
    default_workspace_root: Option<PathBuf>,
) -> ScheduledTaskTool {
    ScheduledTaskTool::new(schedules, default_workspace_root)
}

impl From<ScheduledTaskTool> for Arc<dyn AgentTool> {
    fn from(tool: ScheduledTaskTool) -> Self {
        Arc::new(tool)
    }
}

fn parse_nullable_string(val: Option<Value>) -> Option<Option<String>> {
    match val {
        None => None,
        Some(Value::Null) => Some(None),
        Some(Value::String(s)) => Some(Some(s)),
        Some(_) => None,
    }
}

fn parse_nullable_u32(val: Option<Value>) -> Option<Option<u32>> {
    match val {
        None => None,
        Some(Value::Null) => Some(None),
        Some(v) => v.as_u64().and_then(|n| u32::try_from(n).ok()).map(Some),
    }
}

fn parse_nullable_u64(val: Option<Value>) -> Option<Option<u64>> {
    match val {
        None => None,
        Some(Value::Null) => Some(None),
        Some(v) => v.as_u64().map(Some),
    }
}

#[async_trait]
impl AgentTool for ScheduledTaskTool {
    fn definition(&self) -> AgentToolDefinition {
        let schema = json!({
            "type": "object",
            "properties": {
                "operation": {
                    "type": "string",
                    "enum": ["create", "update", "list", "get", "pause", "resume", "delete", "run_now"],
                    "description": "Scheduled task operation to execute."
                },
                "schedule_id": { "type": "string", "minLength": 1 },
                "schedule_type": { "type": "string", "enum": ["once", "recurring"] },
                "name": { "type": "string", "minLength": 1 },
                "prompt": { "type": "string", "minLength": 1 },
                "run_at": { "type": "string", "description": "RFC3339 timestamp with offset for one-time schedules." },
                "cron_pattern": { "type": "string", "description": "5-field cron expression for recurring schedules." },
                "timezone": { "type": ["string", "null"], "description": "Optional IANA timezone for recurring schedules." },
                "enabled": { "type": "boolean" },
                "mode": { "type": "string", "enum": ["act", "plan", "yolo"] },
                "system_prompt": { "type": ["string", "null"] },
                "max_iterations": { "type": ["integer", "null"], "minimum": 1 },
                "timeout_seconds": { "type": ["integer", "null"], "minimum": 1 },
                "max_parallel": { "type": "integer", "minimum": 1, "maximum": 32 },
                "tags": { "type": "array", "items": { "type": "string", "minLength": 1 } },
                "model_selection": {
                    "type": "object",
                    "properties": {
                        "provider_id": { "type": "string", "minLength": 1 },
                        "model_id": { "type": "string", "minLength": 1 }
                    },
                    "required": ["provider_id"]
                },
                "limit": { "type": "integer", "minimum": 1, "maximum": 200 }
            },
            "required": ["operation"]
        });
        AgentToolDefinition::new(
            SCHEDULED_TASK_TOOL_NAME,
            "Create, inspect, update, pause, resume, delete, or trigger scheduled automation tasks.",
            schema,
        )
    }

    fn name(&self) -> &str {
        SCHEDULED_TASK_TOOL_NAME
    }

    fn timeout(&self) -> Option<Duration> {
        Some(Duration::from_secs(15))
    }

    fn retryable(&self) -> bool {
        false
    }

    fn max_retries(&self) -> u32 {
        0
    }

    fn success_context(&self) -> Option<&str> {
        Some(SCHEDULED_TASK_SUCCESS_CONTEXT)
    }

    async fn execute(&self, input: Value, context: AgentToolContext) -> Result<Value, ToolError> {
        let parsed: ScheduledTaskInput = serde_json::from_value(input).map_err(|e| {
            ToolError::new(format!(
                "Invalid arguments for tool '{SCHEDULED_TASK_TOOL_NAME}': {e}"
            ))
        })?;

        let workspace_root = context
            .cwd
            .as_ref()
            .or(self.default_workspace_root.as_ref())
            .map(|p| p.to_string_lossy().to_string())
            .or_else(|| {
                std::env::current_dir()
                    .ok()
                    .map(|p| p.to_string_lossy().to_string())
            })
            .unwrap_or_default();

        let mode = match parsed.mode.as_deref() {
            None => None,
            Some(m) => Some(CronSpecMode::parse(m).ok_or_else(|| {
                ToolError::new(format!("Invalid mode '{m}': expected act, plan, or yolo"))
            })?),
        };

        let model_selection = parsed.model_selection.map(|m| CronSpecModelSelection {
            provider_id: Some(m.provider_id),
            model_id: m.model_id,
        });

        match parsed.operation.as_str() {
            "create" => {
                let name = parsed
                    .name
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| ToolError::new("name is required for create"))?;
                let prompt = parsed
                    .prompt
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| ToolError::new("prompt is required for create"))?;
                if parsed.schedule_type.as_deref() == Some("once") && parsed.run_at.is_none() {
                    return Err(ToolError::new("run_at is required when schedule_type is 'once'"));
                }
                if parsed.schedule_type.as_deref() == Some("recurring")
                    && parsed.cron_pattern.is_none()
                {
                    return Err(ToolError::new(
                        "cron_pattern is required when schedule_type is 'recurring'",
                    ));
                }
                let timezone = parse_nullable_string(parsed.timezone).flatten();
                let system_prompt = parse_nullable_string(parsed.system_prompt).flatten();
                let max_iterations = parse_nullable_u32(parsed.max_iterations).flatten();
                let timeout_seconds = parse_nullable_u64(parsed.timeout_seconds).flatten();

                let record = self
                    .schedules
                    .create_schedule(ScheduleCreateInput {
                        schedule_id: parsed.schedule_id,
                        name,
                        prompt,
                        workspace_root,
                        run_at: parsed.run_at,
                        cron_pattern: parsed.cron_pattern,
                        timezone,
                        enabled: parsed.enabled,
                        mode,
                        system_prompt,
                        model_selection,
                        max_iterations,
                        timeout_seconds,
                        max_parallel: parsed.max_parallel,
                        tags: parsed.tags,
                        metadata: None,
                    })
                    .map_err(|e| ToolError::new(e.to_string()))?;

                Ok(json!({
                    "ok": true,
                    "operation": "create",
                    "schedule": record,
                }))
            }
            "list" => {
                let records = self
                    .schedules
                    .list_schedules(&ListSchedulesOptions {
                        enabled: parsed.enabled,
                        limit: parsed.limit.map(|l| l.min(200)),
                        tags: parsed.tags,
                        workspace_root: None,
                    })
                    .map_err(|e| ToolError::new(e.to_string()))?;
                Ok(json!({
                    "ok": true,
                    "operation": "list",
                    "schedules": records,
                }))
            }
            "get" => {
                let id = parsed
                    .schedule_id
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| ToolError::new("schedule_id is required for get"))?;
                let record = self
                    .schedules
                    .get_schedule(&id)
                    .map_err(|e| ToolError::new(e.to_string()))?
                    .ok_or_else(|| ToolError::new(format!("schedule '{id}' not found")))?;
                Ok(json!({
                    "ok": true,
                    "operation": "get",
                    "schedule": record,
                }))
            }
            "update" => {
                let id = parsed
                    .schedule_id
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| ToolError::new("schedule_id is required for update"))?;
                let record = self
                    .schedules
                    .update_schedule(
                        &id,
                        ScheduleUpdateInput {
                            name: parsed.name,
                            prompt: parsed.prompt,
                            run_at: parsed.run_at,
                            cron_pattern: parsed.cron_pattern,
                            timezone: parse_nullable_string(parsed.timezone),
                            enabled: parsed.enabled,
                            mode,
                            system_prompt: parse_nullable_string(parsed.system_prompt),
                            model_selection,
                            max_iterations: parse_nullable_u32(parsed.max_iterations),
                            timeout_seconds: parse_nullable_u64(parsed.timeout_seconds),
                            max_parallel: parsed.max_parallel,
                            tags: parsed.tags,
                            metadata: None,
                        },
                    )
                    .map_err(|e| ToolError::new(e.to_string()))?
                    .ok_or_else(|| ToolError::new(format!("schedule '{id}' not found")))?;
                Ok(json!({
                    "ok": true,
                    "operation": "update",
                    "schedule": record,
                }))
            }
            "pause" => {
                let id = parsed
                    .schedule_id
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| ToolError::new("schedule_id is required for pause"))?;
                let record = self
                    .schedules
                    .pause_schedule(&id)
                    .map_err(|e| ToolError::new(e.to_string()))?
                    .ok_or_else(|| ToolError::new(format!("schedule '{id}' not found")))?;
                Ok(json!({
                    "ok": true,
                    "operation": "pause",
                    "schedule": record,
                }))
            }
            "resume" => {
                let id = parsed
                    .schedule_id
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| ToolError::new("schedule_id is required for resume"))?;
                let record = self
                    .schedules
                    .resume_schedule(&id)
                    .map_err(|e| ToolError::new(e.to_string()))?
                    .ok_or_else(|| ToolError::new(format!("schedule '{id}' not found")))?;
                Ok(json!({
                    "ok": true,
                    "operation": "resume",
                    "schedule": record,
                }))
            }
            "delete" => {
                let id = parsed
                    .schedule_id
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| ToolError::new("schedule_id is required for delete"))?;
                let deleted = self
                    .schedules
                    .delete_schedule(&id)
                    .map_err(|e| ToolError::new(e.to_string()))?;
                Ok(json!({
                    "ok": true,
                    "operation": "delete",
                    "deleted": deleted,
                }))
            }
            "run_now" => {
                let id = parsed
                    .schedule_id
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| ToolError::new("schedule_id is required for run_now"))?;
                let run = self
                    .schedules
                    .trigger_schedule_now(&id)
                    .map_err(|e| ToolError::new(e.to_string()))?
                    .ok_or_else(|| ToolError::new(format!("schedule '{id}' not found")))?;
                Ok(json!({
                    "ok": true,
                    "operation": "run_now",
                    "execution": run,
                }))
            }
            other => Err(ToolError::new(format!(
                "Unsupported scheduled_task operation '{other}'"
            ))),
        }
    }
}
