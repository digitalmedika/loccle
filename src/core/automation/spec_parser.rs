//! Markdown frontmatter parser for `.cline/cron/*.md` automation specs
//! (equivalent to `cron/specs/cron-spec-parser.ts` in `@cline/core`).
//!
//! Never panics or aborts on a single bad file — returns [`CronSpecParseResult`]
//! with `error: Some(...)` so [`super::reconciler::CronReconciler`] can record
//! `parse_status = Invalid` durably.

use std::collections::HashSet;

use aws_lc_rs::digest::{SHA256, digest};
use serde_json::{Map, Value};

use super::scheduler::validate_cron_schedule;
use super::types::{
    AutomationTriggerKind, CronSpec, CronSpecCommonFields, CronSpecExtensionKind, CronSpecMode,
    CronSpecModelSelection, CronSpecParseResult, stable_json_stringify,
};

const SCHEDULE_ONLY_FIELDS: &[&str] = &["schedule", "timezone"];
const EVENT_ONLY_FIELDS: &[&str] = &[
    "event",
    "filters",
    "debounceSeconds",
    "dedupeWindowSeconds",
    "cooldownSeconds",
    "maxParallel",
];
const REMOVED_FIELDS: &[&str] = &["cwd"];

/// Known built-in host tools (includes both Loccle's host tool names and Cline's default tool names
/// so specs authored for either runtime parse seamlessly).
pub const ALLOWED_AUTOMATION_TOOL_NAMES: &[&str] = &[
    // Loccle host tools
    "read_files",
    "search_codebase",
    "run_commands",
    "apply_patch",
    "editor",
    "fetch_web_content",
    "skills",
    "ask_question",
    "submit_and_exit",
    "spawn_agent",
    "scheduled_task",
    // Cline default tool names
    "read_file",
    "write_to_file",
    "replace_in_file",
    "execute_command",
    "search_files",
    "list_files",
    "list_code_definition_names",
    "browser_action",
    "use_mcp_tool",
    "access_mcp_resource",
    "ask_followup_question",
    "attempt_completion",
    "new_task",
    "plan_mode_respond",
    "act_mode_respond",
    "load_mcp_documentation",
    "web_fetch",
    "web_search",
    "use_skill",
    "manage_scheduled_task",
];

/// Infer the trigger kind from the spec's POSIX-normalized relative path inside `.cline/cron/`.
/// - `events/*.event.md` -> `Event`
/// - `*.cron.md` -> `Schedule`
/// - anything else (`*.md`) -> `OneOff`
pub fn infer_trigger_kind_from_path(relative_path: &str) -> AutomationTriggerKind {
    let normalized = relative_path.replace('\\', "/");
    if normalized.starts_with("events/") && normalized.ends_with(".event.md") {
        AutomationTriggerKind::Event
    } else if normalized.ends_with(".cron.md") {
        AutomationTriggerKind::Schedule
    } else {
        AutomationTriggerKind::OneOff
    }
}

/// Split optional YAML frontmatter (`---\n...\n---`) from the markdown body.
/// Strips UTF-8 BOM and normalizes CRLF to LF before scanning fences.
pub fn split_frontmatter(raw: &str) -> (Option<String>, String) {
    let stripped = raw.strip_prefix('\u{feff}').unwrap_or(raw);
    let normalized = stripped.replace("\r\n", "\n");
    let Some(after_open) = normalized.strip_prefix("---\n") else {
        return (None, raw.to_string());
    };
    let Some(close_idx) = after_open.find("\n---") else {
        return (None, raw.to_string());
    };
    let frontmatter = after_open[..close_idx].to_string();
    let mut rest = &after_open[close_idx + 4..];
    if let Some(stripped_nl) = rest.strip_prefix('\n') {
        rest = stripped_nl;
    }
    (Some(frontmatter), rest.to_string())
}

/// Compute a deterministic SHA-256 hex content hash over canonical frontmatter JSON + `\n` + body.
pub fn compute_content_hash(frontmatter: &Value, body: &str) -> String {
    let mut input = stable_json_stringify(frontmatter).into_bytes();
    input.push(b'\n');
    input.extend_from_slice(body.as_bytes());
    let d = digest(&SHA256, &input);
    let mut hex = String::with_capacity(d.as_ref().len() * 2);
    for byte in d.as_ref() {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    hex
}

fn filename_stem(relative_path: &str) -> String {
    let base = relative_path.rsplit('/').next().unwrap_or(relative_path);
    base.strip_suffix(".event.md")
        .or_else(|| base.strip_suffix(".cron.md"))
        .or_else(|| base.strip_suffix(".md"))
        .unwrap_or(base)
        .to_string()
}

fn trim_non_empty(value: Option<&Value>) -> Option<String> {
    value
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
}

fn as_positive_u32(value: Option<&Value>) -> Option<u32> {
    let v = value?;
    if let Some(u) = v.as_u64() {
        if u > 0 {
            return u32::try_from(u).ok();
        }
        return None;
    }
    if let Some(f) = v.as_f64() {
        if f.is_finite() && f >= 1.0 {
            let floored = f.floor() as u64;
            return u32::try_from(floored).ok();
        }
    }
    None
}

fn as_positive_u64(value: Option<&Value>) -> Option<u64> {
    let v = value?;
    if let Some(u) = v.as_u64() {
        return (u > 0).then_some(u);
    }
    if let Some(f) = v.as_f64() {
        if f.is_finite() && f >= 1.0 {
            return Some(f.floor() as u64);
        }
    }
    None
}

fn as_non_negative_u64(value: Option<&Value>) -> Option<u64> {
    let v = value?;
    if let Some(u) = v.as_u64() {
        return Some(u);
    }
    if let Some(f) = v.as_f64() {
        if f.is_finite() && f >= 0.0 {
            return Some(f.floor() as u64);
        }
    }
    None
}

fn normalize_tags(value: Option<&Value>) -> Option<Vec<String>> {
    let arr = value.and_then(Value::as_array)?;
    let tags: Vec<String> = arr
        .iter()
        .filter_map(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .collect();
    (!tags.is_empty()).then_some(tags)
}

fn normalize_string_list(value: Option<&Value>, preserve_empty_array: bool) -> Option<Vec<String>> {
    let v = value?;
    let (is_array, raw_items): (bool, Vec<String>) = match v {
        Value::Array(items) => (
            true,
            items
                .iter()
                .filter_map(Value::as_str)
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect(),
        ),
        Value::String(s) => (
            false,
            s.split(',')
                .map(|item| item.trim().to_string())
                .filter(|item| !item.is_empty())
                .collect(),
        ),
        _ => return None,
    };
    let mut seen = HashSet::new();
    let mut deduped = Vec::new();
    for item in raw_items {
        if seen.insert(item.clone()) {
            deduped.push(item);
        }
    }
    if is_array && preserve_empty_array {
        return Some(deduped);
    }
    (!deduped.is_empty()).then_some(deduped)
}

fn normalize_tool_list(value: Option<&Value>) -> Result<Option<Vec<String>>, String> {
    let Some(tools) = normalize_string_list(value, true) else {
        return Ok(None);
    };
    let invalid: Vec<&str> = tools
        .iter()
        .map(String::as_str)
        .filter(|tool| !ALLOWED_AUTOMATION_TOOL_NAMES.contains(tool))
        .collect();
    if !invalid.is_empty() {
        return Err(format!("unknown tool(s): {}", invalid.join(", ")));
    }
    Ok(Some(tools))
}

fn normalize_extensions(
    value: Option<&Value>,
) -> Result<Option<Vec<CronSpecExtensionKind>>, String> {
    let Some(items) = normalize_string_list(value, true) else {
        return Ok(None);
    };
    let mut out = Vec::with_capacity(items.len());
    let mut invalid = Vec::new();
    for item in &items {
        if let Some(kind) = CronSpecExtensionKind::parse(item) {
            out.push(kind);
        } else {
            invalid.push(item.as_str());
        }
    }
    if !invalid.is_empty() {
        return Err(format!("unknown extension(s): {}", invalid.join(", ")));
    }
    Ok(Some(out))
}

fn normalize_model_selection(value: Option<&Value>) -> Option<CronSpecModelSelection> {
    let obj = value.and_then(Value::as_object)?;
    let provider_id = trim_non_empty(obj.get("providerId").or_else(|| obj.get("provider_id")));
    let model_id = trim_non_empty(obj.get("modelId").or_else(|| obj.get("model_id")));
    if provider_id.is_none() && model_id.is_none() {
        return None;
    }
    Some(CronSpecModelSelection {
        provider_id,
        model_id,
    })
}

fn invalid_result(
    external_id: String,
    relative_path: String,
    trigger_kind: AutomationTriggerKind,
    body: String,
    content_hash: String,
    error: impl Into<String>,
) -> CronSpecParseResult {
    CronSpecParseResult {
        external_id,
        relative_path,
        trigger_kind,
        body,
        content_hash,
        spec: None,
        error: Some(error.into()),
    }
}

/// Parse a single automation spec markdown file. Never panics; always returns a structured result.
pub fn parse_cron_spec_file(relative_path: &str, raw: &str) -> CronSpecParseResult {
    let rel = relative_path.replace('\\', "/");
    let trigger_kind = infer_trigger_kind_from_path(&rel);
    let (frontmatter, body) = split_frontmatter(raw);

    let mut fm_map = Map::new();
    if let Some(fm_str) = frontmatter.as_deref() {
        if !fm_str.trim().is_empty() {
            match serde_yaml_ng::from_str::<Value>(fm_str) {
                Ok(Value::Object(map)) => {
                    fm_map = map;
                }
                Ok(Value::Null) => {}
                Ok(_) => {
                    let hash = compute_content_hash(&Value::Object(Map::new()), &body);
                    return invalid_result(
                        rel.clone(),
                        rel,
                        trigger_kind,
                        body,
                        hash,
                        "frontmatter must be a YAML mapping",
                    );
                }
                Err(err) => {
                    let hash = compute_content_hash(&Value::Object(Map::new()), &body);
                    return invalid_result(
                        rel.clone(),
                        rel,
                        trigger_kind,
                        body,
                        hash,
                        format!("failed to parse frontmatter: {err}"),
                    );
                }
            }
        }
    }

    let content_hash = compute_content_hash(&Value::Object(fm_map.clone()), &body);
    let external_id_raw = trim_non_empty(fm_map.get("id"));
    let external_id = external_id_raw.clone().unwrap_or_else(|| rel.clone());

    if trigger_kind != AutomationTriggerKind::Schedule {
        for key in SCHEDULE_ONLY_FIELDS {
            if fm_map.get(*key).is_some_and(|v| !v.is_null()) {
                return invalid_result(
                    external_id,
                    rel,
                    trigger_kind,
                    body,
                    content_hash,
                    format!("field \"{key}\" is only allowed on *.cron.md specs"),
                );
            }
        }
    }
    for key in REMOVED_FIELDS {
        if fm_map.get(*key).is_some_and(|v| !v.is_null()) {
            return invalid_result(
                external_id,
                rel,
                trigger_kind,
                body,
                content_hash,
                format!("field \"{key}\" is no longer supported; cron specs use workspaceRoot as cwd"),
            );
        }
    }
    if trigger_kind != AutomationTriggerKind::Event {
        for key in EVENT_ONLY_FIELDS {
            if fm_map.get(*key).is_some_and(|v| !v.is_null()) {
                return invalid_result(
                    external_id,
                    rel,
                    trigger_kind,
                    body,
                    content_hash,
                    format!("field \"{key}\" is only allowed on .event.md specs"),
                );
            }
        }
    }

    let frontmatter_prompt = trim_non_empty(fm_map.get("prompt"));
    let body_trimmed = body.trim();
    let prompt = frontmatter_prompt
        .or_else(|| (!body_trimmed.is_empty()).then(|| body_trimmed.to_string()));
    let Some(prompt) = prompt else {
        return invalid_result(
            external_id,
            rel,
            trigger_kind,
            body,
            content_hash,
            "prompt is required (frontmatter `prompt` or markdown body)",
        );
    };

    let Some(workspace_root) = trim_non_empty(fm_map.get("workspaceRoot")) else {
        return invalid_result(
            external_id,
            rel,
            trigger_kind,
            body,
            content_hash,
            "workspaceRoot is required",
        );
    };

    let tools = match normalize_tool_list(fm_map.get("tools")) {
        Ok(t) => t,
        Err(msg) => {
            return invalid_result(external_id, rel, trigger_kind, body, content_hash, msg);
        }
    };
    let extensions = match normalize_extensions(fm_map.get("extensions")) {
        Ok(e) => e,
        Err(msg) => {
            return invalid_result(external_id, rel, trigger_kind, body, content_hash, msg);
        }
    };

    let mode = match fm_map.get("mode") {
        None | Some(Value::Null) => CronSpecMode::Yolo,
        Some(Value::String(s)) => match CronSpecMode::parse(s) {
            Some(m) => m,
            None => {
                return invalid_result(
                    external_id,
                    rel,
                    trigger_kind,
                    body,
                    content_hash,
                    "mode must be one of: act, plan, yolo",
                );
            }
        },
        Some(_) => {
            return invalid_result(
                external_id,
                rel,
                trigger_kind,
                body,
                content_hash,
                "mode must be one of: act, plan, yolo",
            );
        }
    };

    let title = trim_non_empty(fm_map.get("title"))
        .or_else(|| external_id_raw.clone())
        .unwrap_or_else(|| filename_stem(&rel));

    let common = CronSpecCommonFields {
        id: external_id_raw,
        title: Some(title),
        prompt: Some(prompt),
        workspace_root: Some(workspace_root),
        mode: Some(mode),
        system_prompt: trim_non_empty(fm_map.get("systemPrompt")),
        model_selection: normalize_model_selection(fm_map.get("modelSelection")),
        max_iterations: as_positive_u32(fm_map.get("maxIterations")),
        timeout_seconds: as_positive_u64(fm_map.get("timeoutSeconds")),
        tools,
        notes_directory: trim_non_empty(fm_map.get("notesDirectory")),
        extensions,
        source: Some(trim_non_empty(fm_map.get("source")).unwrap_or_else(|| "user".into())),
        tags: normalize_tags(fm_map.get("tags")),
        enabled: Some(fm_map.get("enabled").and_then(Value::as_bool).unwrap_or(true)),
        metadata: fm_map.get("metadata").and_then(Value::as_object).cloned(),
    };

    let spec = match trigger_kind {
        AutomationTriggerKind::Schedule => {
            let Some(schedule) = trim_non_empty(fm_map.get("schedule")) else {
                return invalid_result(
                    external_id,
                    rel,
                    trigger_kind,
                    body,
                    content_hash,
                    "schedule is required for *.cron.md specs",
                );
            };
            let timezone = trim_non_empty(fm_map.get("timezone"));
            if let Err(err) = validate_cron_schedule(&schedule, timezone.as_deref(), None) {
                return invalid_result(
                    external_id,
                    rel,
                    trigger_kind,
                    body,
                    content_hash,
                    err.to_string(),
                );
            }
            CronSpec::Schedule {
                common,
                schedule,
                timezone,
            }
        }
        AutomationTriggerKind::Event => {
            let Some(event) = trim_non_empty(fm_map.get("event")) else {
                return invalid_result(
                    external_id,
                    rel,
                    trigger_kind,
                    body,
                    content_hash,
                    "event is required for .event.md specs",
                );
            };
            CronSpec::Event {
                common,
                event,
                filters: fm_map.get("filters").and_then(Value::as_object).cloned(),
                debounce_seconds: as_non_negative_u64(fm_map.get("debounceSeconds")),
                dedupe_window_seconds: as_non_negative_u64(fm_map.get("dedupeWindowSeconds")),
                cooldown_seconds: as_non_negative_u64(fm_map.get("cooldownSeconds")),
                max_parallel: as_positive_u32(fm_map.get("maxParallel")),
            }
        }
        AutomationTriggerKind::OneOff => CronSpec::OneOff { common },
    };

    CronSpecParseResult {
        external_id,
        relative_path: rel,
        trigger_kind,
        body,
        content_hash,
        spec: Some(spec),
        error: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn infers_trigger_kind_from_path() {
        assert_eq!(
            infer_trigger_kind_from_path("cleanup.md"),
            AutomationTriggerKind::OneOff
        );
        assert_eq!(
            infer_trigger_kind_from_path("nightly.cron.md"),
            AutomationTriggerKind::Schedule
        );
        assert_eq!(
            infer_trigger_kind_from_path("events/pr-opened.event.md"),
            AutomationTriggerKind::Event
        );
        assert_eq!(
            infer_trigger_kind_from_path("events\\pr-opened.event.md"),
            AutomationTriggerKind::Event
        );
    }

    #[test]
    fn parses_schedule_spec_with_bom_and_crlf() {
        let raw = "\u{feff}---\r\nid: daily-audit\r\ntitle: Daily Audit\r\nworkspaceRoot: /tmp/repo\r\nschedule: \"0 9 * * *\"\r\ntimezone: Asia/Jakarta\r\ntools:\r\n  - read_files\r\n  - search_codebase\r\nextensions:\r\n  - skills\r\n---\r\nCheck repository health.\r\n";
        let parsed = parse_cron_spec_file("daily-audit.cron.md", raw);
        assert!(parsed.error.is_none(), "unexpected error: {:?}", parsed.error);
        assert_eq!(parsed.external_id, "daily-audit");
        assert_eq!(parsed.trigger_kind, AutomationTriggerKind::Schedule);
        match parsed.spec.unwrap() {
            CronSpec::Schedule {
                common,
                schedule,
                timezone,
            } => {
                assert_eq!(schedule, "0 9 * * *");
                assert_eq!(timezone.as_deref(), Some("Asia/Jakarta"));
                assert_eq!(common.prompt.as_deref(), Some("Check repository health."));
                assert_eq!(common.mode, Some(CronSpecMode::Yolo));
                assert_eq!(
                    common.tools,
                    Some(vec!["read_files".into(), "search_codebase".into()])
                );
            }
            other => panic!("expected schedule spec, got {other:?}"),
        }
    }

    #[test]
    fn rejects_cross_trigger_and_removed_fields() {
        let one_off_with_schedule = "---\nworkspaceRoot: /tmp/repo\nschedule: \"* * * * *\"\n---\nHi\n";
        let res = parse_cron_spec_file("job.md", one_off_with_schedule);
        assert!(res.error.as_deref().unwrap().contains("only allowed on *.cron.md"));

        let spec_with_cwd = "---\nworkspaceRoot: /tmp/repo\ncwd: /tmp/repo/sub\n---\nHi\n";
        let res = parse_cron_spec_file("job.md", spec_with_cwd);
        assert!(res.error.as_deref().unwrap().contains("no longer supported"));

        let schedule_with_event = "---\nworkspaceRoot: /tmp/repo\nschedule: \"0 9 * * *\"\nevent: pr.opened\n---\nHi\n";
        let res = parse_cron_spec_file("job.cron.md", schedule_with_event);
        assert!(res.error.as_deref().unwrap().contains("only allowed on .event.md"));
    }

    #[test]
    fn parses_event_spec_with_filters_and_rate_controls() {
        let raw = r#"---
id: pr-triage
workspaceRoot: /tmp/repo
event: github.pull_request
filters:
  repo: acme/app
  action: [opened, synchronize]
debounceSeconds: 10
dedupeWindowSeconds: 60
cooldownSeconds: 30
maxParallel: 2
---
Triage this PR.
"#;
        let parsed = parse_cron_spec_file("events/pr-triage.event.md", raw);
        assert!(parsed.error.is_none());
        match parsed.spec.unwrap() {
            CronSpec::Event {
                event,
                filters,
                debounce_seconds,
                dedupe_window_seconds,
                cooldown_seconds,
                max_parallel,
                ..
            } => {
                assert_eq!(event, "github.pull_request");
                assert!(filters.is_some());
                assert_eq!(debounce_seconds, Some(10));
                assert_eq!(dedupe_window_seconds, Some(60));
                assert_eq!(cooldown_seconds, Some(30));
                assert_eq!(max_parallel, Some(2));
            }
            other => panic!("expected event spec, got {other:?}"),
        }
    }
}
