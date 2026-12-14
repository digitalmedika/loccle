//! Demonstrates Loccle's Cline-compatible Automation & Scheduler façade:
//! - `LoccleCore::create({ client_name, automation })` with `auto_start: false` and explicit `start()`
//! - File-based specs (`*.md` one-off, `*.cron.md` schedule, `events/*.event.md` event)
//! - Event ingress (`ingest_event`), listing specs/runs/events, and derived Markdown reports.
//!
//! Run locally (no external network required — uses a mock `AgentModel` for demonstration):
//! ```bash
//! cargo run --example automation_scheduler
//! ```

use std::fs;
use std::sync::Arc;

use futures::stream::{self, BoxStream};
use loccle::core::{
    AutomationEventEnvelope, AutomationOptions, ListEventLogsOptions, ListRunsOptions,
    ListSpecsOptions, LoccleCore, LoccleCoreOptions,
};
use loccle::{
    AgentConfig, AgentModel, AgentModelEvent, AgentModelFinishReason, AgentModelRequest, AgentUsage,
};
use serde_json::{Map, json};

struct DemoModel;

impl AgentModel for DemoModel {
    fn stream(&self, req: AgentModelRequest) -> BoxStream<'static, AgentModelEvent> {
        let last_user = req
            .messages
            .iter()
            .rev()
            .find(|m| m.role == loccle::AgentMessageRole::User)
            .map(|m| m.text())
            .unwrap_or_default();
        let reply = format!("Completed automation task for prompt: {}", last_user.lines().next().unwrap_or(""));
        Box::pin(stream::iter([
            AgentModelEvent::TextDelta { text: reply },
            AgentModelEvent::Usage {
                usage: AgentUsage {
                    input_tokens: 42,
                    output_tokens: 18,
                    ..Default::default()
                },
            },
            AgentModelEvent::Finish {
                reason: AgentModelFinishReason::Stop,
                request_id: None,
                error: None,
                error_class: None,
                error_retryable: None,
            },
        ]))
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let temp = tempfile::tempdir()?;
    let workspace = temp.path().join("workspace");
    let cron_dir = workspace.join(".cline").join("cron");
    fs::create_dir_all(cron_dir.join("events"))?;

    // 1. One-off spec (`*.md`)
    fs::write(
        cron_dir.join("repo-audit.md"),
        format!(
            "---\nid: repo-audit\ntitle: Repository Audit\nworkspaceRoot: {}\n---\nInspect repository health and summarize findings.\n",
            workspace.display()
        ),
    )?;

    // 2. Recurring schedule spec (`*.cron.md`)
    fs::write(
        cron_dir.join("nightly.cron.md"),
        format!(
            "---\nid: nightly-check\ntitle: Nightly Check\nworkspaceRoot: {}\nschedule: \"0 2 * * *\"\ntimezone: Asia/Jakarta\n---\nRun nightly regression checks.\n",
            workspace.display()
        ),
    )?;

    // 3. Event-driven spec (`events/*.event.md`)
    fs::write(
        cron_dir.join("events").join("deploy.event.md"),
        format!(
            "---\nid: post-deploy\ntitle: Post-Deploy Verification\nworkspaceRoot: {}\nevent: deploy.finished\nfilters:\n  env: production\n---\nVerify production deployment.\n",
            workspace.display()
        ),
    )?;

    // Equivalent to `ClineCore.create({ clientName: "scheduler", automation: { autoStart: false } })`
    let core = LoccleCore::create(LoccleCoreOptions {
        client_name: Some("scheduler".into()),
        workspace_root: Some(workspace.clone()),
        agent_config: Some(AgentConfig {
            model: Some(Arc::new(DemoModel)),
            ..Default::default()
        }),
        automation: AutomationOptions {
            cron_specs_dir: Some(cron_dir.clone()),
            auto_start: false,
            ..Default::default()
        }
        .into(),
        ..Default::default()
    })
    .await?;

    // Start explicitly (or omit `auto_start: false` / use `AutomationConfig::Enabled` to auto-start)
    core.automation().start().await?;

    // Emit a normalized automation event via `ingest_event` (or via `core.automation().emitter()`)
    let mut attrs = Map::new();
    attrs.insert("env".into(), json!("production"));
    let ingress = core.automation().ingest_event(AutomationEventEnvelope {
        event_id: "evt-deploy-1".into(),
        event_type: "deploy.finished".into(),
        source: "ci".into(),
        subject: Some("release-v1".into()),
        occurred_at: String::new(),
        workspace_root: Some(workspace.to_string_lossy().to_string()),
        payload: None,
        attributes: Some(attrs),
        dedupe_key: None,
    })?;
    println!(
        "Ingested event '{}': matched {} spec(s), queued {} run(s)",
        ingress.event.event_id,
        ingress.matched_spec_ids.len(),
        ingress.queued_runs.len()
    );

    // Run one deterministic dispatch cycle and wait for claimed runs to finish
    core.automation().tick_and_drain().await?;

    let specs = core.automation().list_specs(&ListSpecsOptions::default())?;
    let runs = core.automation().list_runs(&ListRunsOptions::default())?;
    let events = core
        .automation()
        .list_events(&ListEventLogsOptions::default())?;

    println!("Specs discovered: {}", specs.len());
    println!("Events logged: {}", events.len());
    for run in &runs {
        println!(
            "- run {} (trigger={:?}, status={:?}, report={:?})",
            run.run_id, run.trigger_kind, run.status, run.report_path
        );
    }

    core.dispose().await;
    Ok(())
}
