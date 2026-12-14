//! Derived Markdown report writer for completed or failed automation runs
//! (equivalent to `cron/reports/cron-report-writer.ts` in `@cline/core`).
//!
//! Reports are written to `<cron_specs_dir>/reports/<run_id>.md`.

use std::fs;
use std::path::{Path, PathBuf};

use crate::types::AgentUsage;

use super::types::{
    AutomationResult, AutomationRunStatus, AutomationRunTriggerKind, AutomationTriggerKind,
    CronEventLogRecord, CronRunRecord, CronSpecRecord, CronSpecsLocation,
    resolve_cron_reports_dir, resolve_cron_specs_dir,
};

/// Single tool invocation summary included in a run report.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CronRunReportToolCall {
    pub name: String,
    pub error: Option<String>,
    pub duration_ms: Option<u64>,
}

/// Execution telemetry and output data written into a Markdown run report.
#[derive(Debug, Clone, Default)]
pub struct CronRunReportData {
    pub final_text: Option<String>,
    pub usage: Option<AgentUsage>,
    pub tool_calls: Vec<CronRunReportToolCall>,
    pub duration_ms: Option<u64>,
    pub error: Option<String>,
    pub error_context: Option<String>,
    pub trigger_event: Option<CronEventLogRecord>,
}

fn escape_yaml_string(value: &str) -> String {
    if value.contains(':') || value.contains('#') || value.contains('\n') || value.contains('"') {
        serde_json::to_string(value).unwrap_or_else(|_| format!("\"{value}\""))
    } else {
        value.to_string()
    }
}

fn yaml_entry(key: &str, value: Option<&str>) -> Option<String> {
    value.map(|v| format!("{key}: {}", escape_yaml_string(v)))
}

fn fenced_code_block(content: &str) -> String {
    let mut longest = 0usize;
    let mut current = 0usize;
    for ch in content.chars() {
        if ch == '`' {
            current += 1;
            longest = longest.max(current);
        } else {
            current = 0;
        }
    }
    let fence = "`".repeat((longest + 1).max(3));
    format!("{fence}\n{content}\n{fence}")
}

fn escape_markdown_inline(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for ch in value.chars() {
        if matches!(ch, '\r' | '\n' | '\u{2028}' | '\u{2029}') {
            out.push(' ');
        } else if matches!(
            ch,
            '\\' | '`'
                | '*'
                | '_'
                | '['
                | ']'
                | '{'
                | '}'
                | '('
                | ')'
                | '#'
                | '+'
                | '-'
                | '.'
                | '!'
                | '<'
                | '>'
                | '|'
        ) {
            out.push('\\');
            out.push(ch);
        } else {
            out.push(ch);
        }
    }
    out
}

fn format_duration(ms: u64) -> String {
    if ms < 1_000 {
        format!("{ms}ms")
    } else if ms < 60_000 {
        format!("{:.1}s", ms as f64 / 1_000.0)
    } else {
        let total_secs = (ms + 500) / 1_000;
        format!("{}m {}s", total_secs / 60, total_secs % 60)
    }
}

fn format_schedule(spec: &CronSpecRecord) -> Option<String> {
    if spec.trigger_kind == AutomationTriggerKind::OneOff {
        return Some("one-time run".into());
    }
    if let Some(expr) = &spec.schedule_expr {
        return Some(match &spec.timezone {
            Some(tz) => format!("`{expr}` ({tz})"),
            None => format!("`{expr}`"),
        });
    }
    spec.event_type
        .as_ref()
        .map(|ev| format!("on event `{ev}`"))
}

struct DefinitionSource {
    kind: &'static str,
    path: Option<String>,
    label: String,
}

fn describe_definition_source(
    spec: &CronSpecRecord,
    location: &CronSpecsLocation,
) -> DefinitionSource {
    if spec.is_managed_schedule() {
        return DefinitionSource {
            kind: "database",
            path: None,
            label: format!(
                "managed schedule `{}` stored in cron store (edit via schedule tools/API, not a file)",
                spec.external_id
            ),
        };
    }
    let resolved = if Path::new(&spec.source_path).is_absolute() {
        spec.source_path.clone()
    } else {
        resolve_cron_specs_dir(location)
            .map(|dir| dir.join(&spec.source_path).to_string_lossy().to_string())
            .unwrap_or_else(|_| spec.source_path.clone())
    };
    DefinitionSource {
        kind: "file",
        path: Some(resolved.clone()),
        label: resolved,
    }
}

fn build_frontmatter(
    run: &CronRunRecord,
    spec: &CronSpecRecord,
    definition: &DefinitionSource,
    trigger_event: Option<&CronEventLogRecord>,
) -> String {
    let mut entries = vec![
        format!("runId: {}", escape_yaml_string(&run.run_id)),
        format!("specId: {}", escape_yaml_string(&spec.spec_id)),
        format!("scheduleId: {}", escape_yaml_string(&spec.external_id)),
        format!("title: {}", escape_yaml_string(&spec.title)),
        format!("triggerKind: {}", escape_yaml_string(run.trigger_kind.as_str())),
        format!("status: {}", escape_yaml_string(run.status.as_str())),
        format!("definitionSource: {}", escape_yaml_string(definition.kind)),
    ];

    let model_label = match (&spec.provider_id, &spec.model_id) {
        (Some(p), Some(m)) => Some(format!("{p}/{m}")),
        (Some(p), None) => Some(p.clone()),
        (None, Some(m)) => Some(m.clone()),
        (None, None) => None,
    };

    let optionals = [
        yaml_entry("sourcePath", definition.path.as_deref()),
        yaml_entry("workspaceRoot", spec.workspace_root.as_deref()),
        yaml_entry("schedule", spec.schedule_expr.as_deref()),
        yaml_entry("timezone", spec.timezone.as_deref()),
        yaml_entry("model", model_label.as_deref()),
        yaml_entry("sessionId", run.session_id.as_deref()),
        yaml_entry("startedAt", run.started_at.as_deref()),
        yaml_entry("completedAt", run.completed_at.as_deref()),
        yaml_entry("triggerEventId", run.trigger_event_id.as_deref()),
        yaml_entry(
            "triggerEventType",
            trigger_event.map(|e| e.event_type.as_str()),
        ),
        yaml_entry(
            "triggerEventSource",
            trigger_event.map(|e| e.source.as_str()),
        ),
        yaml_entry(
            "triggerEventSubject",
            trigger_event.and_then(|e| e.subject.as_deref()),
        ),
    ];
    for entry in optionals.into_iter().flatten() {
        entries.push(entry);
    }
    format!("---\n{}\n---\n", entries.join("\n"))
}

fn build_header(
    run: &CronRunRecord,
    spec: &CronSpecRecord,
    definition: &DefinitionSource,
    data: &CronRunReportData,
) -> String {
    let title = escape_markdown_inline(&spec.title);
    let status_word = match run.status {
        AutomationRunStatus::Done => "completed",
        AutomationRunStatus::Failed => "FAILED",
        other => other.as_str(),
    };
    let trigger = match run.trigger_kind {
        AutomationRunTriggerKind::Manual => "triggered manually",
        AutomationRunTriggerKind::Event => "triggered by an event",
        AutomationRunTriggerKind::OneOff => "one-time run",
        AutomationRunTriggerKind::Retry => "triggered by retry",
        AutomationRunTriggerKind::Schedule => "triggered by its schedule",
    };
    let when = run
        .started_at
        .as_deref()
        .map(|s| format!(" at {s}"))
        .unwrap_or_default();
    let duration = data
        .duration_ms
        .map(|ms| format!(" in {}", format_duration(ms)))
        .unwrap_or_default();

    let mut lines = vec![
        format!("# {title} — {status_word}"),
        String::new(),
        format!("Run of schedule **{title}** ({trigger}){when}, {status_word}{duration}."),
        String::new(),
        "## Job".into(),
        String::new(),
        format!("- **Definition**: {}", definition.label),
    ];
    if let Some(ws) = &spec.workspace_root {
        lines.push(format!("- **Workspace**: {ws}"));
    }
    if let Some(sched) = format_schedule(spec) {
        lines.push(format!("- **Schedule**: {sched}"));
    }
    if spec.provider_id.is_some() || spec.model_id.is_some() {
        let parts: Vec<&str> = [spec.provider_id.as_deref(), spec.model_id.as_deref()]
            .into_iter()
            .flatten()
            .collect();
        lines.push(format!("- **Model**: {}", parts.join("/")));
    }
    if let Some(sid) = &run.session_id {
        lines.push(format!("- **Session**: {sid}"));
    }
    lines.push(String::new());

    if let Some(prompt) = spec.prompt.as_deref().map(str::trim).filter(|p| !p.is_empty()) {
        lines.push("### Prompt".into());
        lines.push(String::new());
        lines.push(fenced_code_block(prompt));
        lines.push(String::new());
    }
    lines.join("\n")
}

fn build_body(data: &CronRunReportData) -> String {
    let mut sections = Vec::new();

    if let Some(ev) = &data.trigger_event {
        let mut lines = vec![
            format!("- eventId: {}", ev.event_id),
            format!("- eventType: {}", ev.event_type),
            format!("- source: {}", ev.source),
        ];
        if let Some(subj) = &ev.subject {
            lines.push(format!("- subject: {subj}"));
        }
        lines.push(format!("- occurredAt: {}", ev.occurred_at));
        if let Some(dk) = &ev.dedupe_key {
            lines.push(format!("- dedupeKey: {dk}"));
        }
        if let Some(attrs) = &ev.attributes {
            if let Ok(json) = serde_json::to_string(attrs) {
                lines.push(format!("- attributes: {json}"));
            }
        }
        sections.push(format!("## Trigger Event\n\n{}\n", lines.join("\n")));
    }

    if let Some(err) = &data.error {
        let context = data
            .error_context
            .as_deref()
            .unwrap_or("The run failed with the following error:");
        sections.push(format!(
            "## Error\n\n{context}\n\n{}\n",
            fenced_code_block(err)
        ));
    }

    if let Some(text) = data.final_text.as_deref().map(str::trim).filter(|t| !t.is_empty()) {
        sections.push(format!("## Summary\n\n{text}\n"));
    }

    if let Some(u) = &data.usage {
        let mut lines = Vec::new();
        if u.input_tokens > 0 {
            lines.push(format!("- Input tokens: {}", u.input_tokens));
        }
        if u.output_tokens > 0 {
            lines.push(format!("- Output tokens: {}", u.output_tokens));
        }
        if u.cache_read_tokens > 0 {
            lines.push(format!("- Cache read tokens: {}", u.cache_read_tokens));
        }
        if u.cache_write_tokens > 0 {
            lines.push(format!("- Cache write tokens: {}", u.cache_write_tokens));
        }
        if let Some(v) = u.total_cost {
            lines.push(format!("- Total cost: ${v:.2}"));
        }
        if let Some(ms) = data.duration_ms {
            lines.push(format!("- Duration: {}", format_duration(ms)));
        }
        if !lines.is_empty() {
            sections.push(format!("## Usage\n\n{}\n", lines.join("\n")));
        }
    }

    if !data.tool_calls.is_empty() {
        let bullets: Vec<String> = data
            .tool_calls
            .iter()
            .map(|call| {
                let mut parts = vec![format!("- {}", call.name)];
                if let Some(ms) = call.duration_ms {
                    parts.push(format!("({})", format_duration(ms)));
                }
                if let Some(err) = &call.error {
                    parts.push(format!("error: {err}"));
                }
                parts.join(" ")
            })
            .collect();
        sections.push(format!("## Tool Calls\n\n{}\n", bullets.join("\n")));
    }

    sections.join("\n")
}

/// Write a Markdown report for `run` under `<cron_specs_dir>/reports/<run_id>.md`.
pub fn write_cron_run_report(
    location: &CronSpecsLocation,
    run: &CronRunRecord,
    spec: &CronSpecRecord,
    data: &CronRunReportData,
) -> AutomationResult<PathBuf> {
    let dir = resolve_cron_reports_dir(location)?;
    fs::create_dir_all(&dir)?;
    let path = dir.join(format!("{}.md", run.run_id));
    let definition = describe_definition_source(spec, location);
    let content = format!(
        "{}\n{}\n{}",
        build_frontmatter(run, spec, &definition, data.trigger_event.as_ref()),
        build_header(run, spec, &definition, data),
        build_body(data),
    );
    fs::write(&path, content)?;
    Ok(path)
}
