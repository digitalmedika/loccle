#![cfg(feature = "core")]

use std::fs;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use futures::stream::{self, BoxStream};
use loccle::core::automation::{millis_to_iso, now_epoch_ms, now_iso, parse_iso_millis};
use loccle::core::{
    AutomationConfig, AutomationError, AutomationEventEnvelope, AutomationEventProcessingStatus,
    AutomationOptions, AutomationRunStatus, AutomationRunTriggerKind, AutomationRunTurnResult,
    AutomationRuntimeHandler, AutomationSpecParseStatus, ClaimRunsOptions, CronEventIngress,
    CronEventSuppressionReason, CronMaterializer, CronReconciler, CronScope, CronSpecMode,
    CronSpecsLocation, CronStore, EnqueueRunInput, FileCronStore, ListEventLogsOptions,
    ListRunsOptions, ListSchedulesOptions, ListSpecsOptions, LoccleCore, LoccleCoreOptions,
    SESSION_META_HISTORY_ORIGIN, SESSION_META_SCHEDULE_EXECUTION_ID, SESSION_META_SCHEDULE_ID,
    SESSION_META_SCHEDULE_NAME, SESSION_META_SCHEDULE_RUN_NUMBER, ScheduleCreateInput,
    ScheduleService, ScheduleUpdateInput, SessionManifestStore, SessionStore,
    build_headless_tool_policies, build_notes_system_prompt_section, scheduled_task_tool,
};
use loccle::{
    Agent, AgentConfig, AgentMessagePart, AgentMessageRole, AgentModel, AgentModelEvent,
    AgentModelFinishReason, AgentModelRequest, AgentTool, AgentUsage, create_tool,
};
use serde_json::{Map, Value, json};
use tokio_util::sync::CancellationToken;

#[cfg(feature = "sqlite")]
use loccle::core::SqliteCronStore;

struct EchoModel {
    reply_prefix: String,
    fail: bool,
    delay: Option<Duration>,
    calls: Arc<AtomicUsize>,
}

impl EchoModel {
    fn ok(prefix: impl Into<String>) -> Self {
        Self {
            reply_prefix: prefix.into(),
            fail: false,
            delay: None,
            calls: Arc::new(AtomicUsize::new(0)),
        }
    }
}

impl AgentModel for EchoModel {
    fn stream(&self, req: AgentModelRequest) -> BoxStream<'static, AgentModelEvent> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let prompt = req
            .messages
            .iter()
            .rev()
            .find(|m| m.role == AgentMessageRole::User)
            .map(|m| m.text())
            .unwrap_or_default();
        let system = req.system_prompt.clone().unwrap_or_default();
        let text = format!("{}: {} [sys:{}]", self.reply_prefix, prompt, system);
        let fail = self.fail;
        let delay = self.delay;
        Box::pin(async_stream::stream! {
            if let Some(d) = delay {
                tokio::time::sleep(d).await;
            }
            if fail {
                yield AgentModelEvent::Finish {
                    reason: AgentModelFinishReason::Error,
                    request_id: None,
                    error: Some("simulated provider failure".into()),
                    error_class: None,
                    error_retryable: Some(false),
                };
            } else {
                yield AgentModelEvent::TextDelta { text };
                yield AgentModelEvent::Usage {
                    usage: AgentUsage {
                        input_tokens: 100,
                        output_tokens: 25,
                        cache_read_tokens: 10,
                        cache_write_tokens: 0,
                        reasoning_token_count: None,
                        total_cost: Some(0.02),
                    },
                };
                yield AgentModelEvent::Finish {
                    reason: AgentModelFinishReason::Stop,
                    request_id: None,
                    error: None,
                    error_class: None,
                    error_retryable: None,
                };
            }
        })
    }
}

#[tokio::test]
async fn loccle_core_disabled_automation_and_manual_start() {
    let disabled = LoccleCore::create(LoccleCoreOptions {
        client_name: Some("no-auto".into()),
        automation: AutomationConfig::Disabled,
        ..Default::default()
    })
    .await
    .unwrap();
    assert!(!disabled.automation().is_enabled());
    assert!(matches!(
        disabled.automation().list_runs(&ListRunsOptions::default()),
        Err(AutomationError::NotEnabled(_))
    ));
    disabled.dispose().await;

    // auto_start: false waits for explicit `start().await`
    let dir = tempfile::tempdir().unwrap();
    let ws = dir.path().join("ws");
    let cron_dir = ws.join(".cline").join("cron");
    fs::create_dir_all(&cron_dir).unwrap();
    fs::write(
        cron_dir.join("hello.md"),
        format!(
            "---\nid: hello\ntitle: Hello Job\nworkspaceRoot: {}\n---\nSay hello.\n",
            ws.display()
        ),
    )
    .unwrap();

    let model = Arc::new(EchoModel::ok("OK"));
    let core = LoccleCore::create(LoccleCoreOptions {
        client_name: Some("scheduler".into()),
        workspace_root: Some(ws.clone()),
        agent_config: Some(AgentConfig {
            model: Some(model.clone()),
            ..Default::default()
        }),
        automation: AutomationOptions {
            cron_specs_dir: Some(cron_dir.clone()),
            auto_start: false,
            poll_interval_ms: Some(60_000),
            ..Default::default()
        }
        .into(),
        ..Default::default()
    })
    .await
    .unwrap();

    // Before start(), specs haven't been reconciled yet.
    assert!(
        core.automation()
            .list_specs(&ListSpecsOptions::default())
            .unwrap()
            .is_empty()
    );

    core.automation().start().await.unwrap();
    core.automation().tick_and_drain().await.unwrap();

    let specs = core
        .automation()
        .list_specs(&ListSpecsOptions::default())
        .unwrap();
    assert_eq!(specs.len(), 1);
    assert_eq!(specs[0].external_id, "hello");

    let runs = core
        .automation()
        .list_runs(&ListRunsOptions::default())
        .unwrap();
    assert_eq!(runs.len(), 1);
    assert_eq!(runs[0].status, AutomationRunStatus::Done);
    let report_path = runs[0].report_path.as_deref().unwrap();
    let report = fs::read_to_string(report_path).unwrap();
    assert!(report.contains("scheduleId: hello"));
    assert!(report.contains("status: done"));
    assert!(report.contains("OK: Say hello."));
    assert!(report.contains("Input tokens: 100"));

    // Second tick must NOT re-run the same one_off revision.
    core.automation().tick_and_drain().await.unwrap();
    assert_eq!(model.calls.load(Ordering::SeqCst), 1);

    // Editing the one_off spec bumps revision and triggers exactly one new run.
    fs::write(
        cron_dir.join("hello.md"),
        format!(
            "---\nid: hello\ntitle: Hello Job v2\nworkspaceRoot: {}\n---\nSay hello again.\n",
            ws.display()
        ),
    )
    .unwrap();
    core.automation().reconcile_now().await.unwrap();
    core.automation().tick_and_drain().await.unwrap();
    assert_eq!(model.calls.load(Ordering::SeqCst), 2);

    core.dispose().await;
}

#[tokio::test]
async fn reconciler_records_invalid_specs_handles_deletion_and_ignores_reports() {
    let dir = tempfile::tempdir().unwrap();
    let ws = dir.path().join("ws");
    let cron_dir = ws.join(".cline").join("cron");
    fs::create_dir_all(cron_dir.join("reports")).unwrap();

    // Invalid spec (missing workspaceRoot)
    fs::write(cron_dir.join("broken.md"), "---\nid: broken\n---\nNo workspace\n").unwrap();
    // Valid spec
    fs::write(
        cron_dir.join("good.md"),
        format!("---\nid: good\nworkspaceRoot: {}\n---\nValid prompt\n", ws.display()),
    )
    .unwrap();
    // Report file under reports/ must be ignored
    fs::write(
        cron_dir.join("reports").join("crun_123.md"),
        "---\nrunId: crun_123\n---\n# Report\n",
    )
    .unwrap();

    let store: Arc<dyn CronStore> =
        Arc::new(FileCronStore::open(dir.path().join("store.json")).unwrap());
    let reconciler = CronReconciler::from_dir(store.clone(), cron_dir.clone());
    let summary = reconciler.reconcile_all().unwrap();
    assert_eq!(summary.scanned, 2);
    assert_eq!(summary.invalid_parses, 1);

    let broken = store.get_spec_by_source_path("broken.md").unwrap().unwrap();
    assert_eq!(broken.parse_status, AutomationSpecParseStatus::Invalid);
    assert!(broken.parse_error.as_deref().unwrap().contains("workspaceRoot"));

    let good = store.get_spec_by_source_path("good.md").unwrap().unwrap();
    assert_eq!(good.parse_status, AutomationSpecParseStatus::Valid);

    // Queue a run for `good`, then delete `good.md` -> spec marked removed & run cancelled.
    let materializer = CronMaterializer::new(store.clone());
    assert_eq!(materializer.materialize_all().unwrap().one_off_queued, 1);
    fs::remove_file(cron_dir.join("good.md")).unwrap();

    let summary2 = reconciler.reconcile_all().unwrap();
    assert_eq!(summary2.removed, 1);
    let good_after = store.get_spec(&good.spec_id).unwrap().unwrap();
    assert!(good_after.removed);
    let runs = store
        .list_runs(&ListRunsOptions {
            spec_id: Some(good.spec_id),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(runs[0].status, AutomationRunStatus::Cancelled);
}

#[tokio::test]
async fn headless_session_provenance_policies_notes_and_timeout() {
    let dir = tempfile::tempdir().unwrap();
    let ws = dir.path().join("ws");
    let cron_dir = ws.join(".cline").join("cron");
    let sessions_dir = dir.path().join("sessions");
    fs::create_dir_all(&cron_dir).unwrap();

    let notes_dir = ws.join("notes");
    fs::write(
        cron_dir.join("audit.md"),
        format!(
            "---\nid: audit-1\ntitle: Audit Job\nworkspaceRoot: {}\nmode: yolo\nnotesDirectory: {}\ntools:\n  - read_files\n---\nAudit everything.\n",
            ws.display(),
            notes_dir.display()
        ),
    )
    .unwrap();

    let session_store = SessionStore::new(&sessions_dir);
    let model = Arc::new(EchoModel::ok("AUDITED"));

    let core = LoccleCore::create(LoccleCoreOptions {
        client_name: Some("scheduler".into()),
        workspace_root: Some(ws.clone()),
        session_store: Some(session_store.clone()),
        agent_config: Some(AgentConfig {
            model: Some(model),
            ..Default::default()
        }),
        automation: AutomationOptions {
            cron_specs_dir: Some(cron_dir.clone()),
            auto_start: false,
            poll_interval_ms: Some(60_000),
            ..Default::default()
        }
        .into(),
        ..Default::default()
    })
    .await
    .unwrap();

    core.automation().start().await.unwrap();
    core.automation().tick_and_drain().await.unwrap();

    let runs = core
        .automation()
        .list_runs(&ListRunsOptions::default())
        .unwrap();
    assert_eq!(runs.len(), 1);
    assert_eq!(runs[0].status, AutomationRunStatus::Done);
    let session_id = runs[0].session_id.as_deref().unwrap();

    // Verify session manifest provenance keys match Cline's contract
    let manifests = SessionManifestStore::from_store(&session_store);
    let manifest = manifests.read(session_id).unwrap().unwrap();
    assert_eq!(
        manifest.metadata.get(SESSION_META_SCHEDULE_ID).and_then(Value::as_str),
        Some("audit-1")
    );
    assert_eq!(
        manifest.metadata.get(SESSION_META_SCHEDULE_NAME).and_then(Value::as_str),
        Some("Audit Job")
    );
    assert_eq!(
        manifest
            .metadata
            .get(SESSION_META_SCHEDULE_EXECUTION_ID)
            .and_then(Value::as_str),
        Some(runs[0].run_id.as_str())
    );
    assert_eq!(
        manifest
            .metadata
            .get(SESSION_META_SCHEDULE_RUN_NUMBER)
            .and_then(Value::as_u64),
        Some(1)
    );
    assert_eq!(
        manifest
            .metadata
            .get(SESSION_META_HISTORY_ORIGIN)
            .and_then(|v| v.get("mode"))
            .and_then(Value::as_str),
        Some("automation")
    );

    // Verify Notes Directory guidance was injected into the system prompt
    let report = fs::read_to_string(runs[0].report_path.as_deref().unwrap()).unwrap();
    assert!(report.contains("# Notes Directory"));
    assert!(report.contains(&notes_dir.display().to_string()));

    // Verify headless tool policy disables ask_question, enables read_files + submit_and_exit
    let spec = core
        .automation()
        .list_specs(&ListSpecsOptions::default())
        .unwrap()
        .remove(0);
    let policies = build_headless_tool_policies(&spec, CronSpecMode::Yolo);
    assert_eq!(policies.get("*").unwrap().enabled, Some(false));
    assert_eq!(policies.get("read_files").unwrap().enabled, Some(true));
    assert_eq!(policies.get("read_files").unwrap().auto_approve, Some(true));
    assert_eq!(policies.get("ask_question").unwrap().enabled, Some(false));
    assert_eq!(policies.get("submit_and_exit").unwrap().enabled, Some(true));
    assert!(build_notes_system_prompt_section(spec.notes_directory.as_deref()).is_some());

    core.dispose().await;

    // Timeout enforcement test
    let dir2 = tempfile::tempdir().unwrap();
    let ws2 = dir2.path().join("ws");
    let cron_dir2 = ws2.join(".cline").join("cron");
    fs::create_dir_all(&cron_dir2).unwrap();
    fs::write(
        cron_dir2.join("slow.md"),
        format!(
            "---\nid: slow\nworkspaceRoot: {}\ntimeoutSeconds: 1\n---\nTake forever.\n",
            ws2.display()
        ),
    )
    .unwrap();
    let slow_model = Arc::new(EchoModel {
        reply_prefix: "SLOW".into(),
        fail: false,
        delay: Some(Duration::from_secs(5)),
        calls: Arc::new(AtomicUsize::new(0)),
    });
    let core2 = LoccleCore::create(LoccleCoreOptions {
        workspace_root: Some(ws2),
        agent_config: Some(AgentConfig {
            model: Some(slow_model),
            ..Default::default()
        }),
        automation: AutomationOptions {
            cron_specs_dir: Some(cron_dir2),
            auto_start: false,
            poll_interval_ms: Some(60_000),
            ..Default::default()
        }
        .into(),
        ..Default::default()
    })
    .await
    .unwrap();
    core2.automation().start().await.unwrap();
    core2.automation().tick_and_drain().await.unwrap();
    let runs2 = core2
        .automation()
        .list_runs(&ListRunsOptions::default())
        .unwrap();
    assert_eq!(runs2[0].status, AutomationRunStatus::Failed);
    assert!(runs2[0].error.as_deref().unwrap().contains("timed out"));
    let report2 = fs::read_to_string(runs2[0].report_path.as_deref().unwrap()).unwrap();
    assert!(report2.contains("## Error"));
    core2.dispose().await;
}

fn run_store_and_event_contract_suite(store: Arc<dyn CronStore>) {
    let dir = tempfile::tempdir().unwrap();
    let ws = dir.path().join("ws");
    let cron_dir = ws.join(".cline").join("cron");
    fs::create_dir_all(cron_dir.join("events")).unwrap();

    // 1. Overdue schedule catch-up policy ("one overdue catch-up, then advance")
    fs::write(
        cron_dir.join("every-min.cron.md"),
        format!(
            "---\nid: every-min\nworkspaceRoot: {}\nschedule: \"* * * * *\"\ntimezone: UTC\n---\nTick\n",
            ws.display()
        ),
    )
    .unwrap();

    // 2. Event spec with filters, debounce, dedupe_window, cooldown, max_parallel
    fs::write(
        cron_dir.join("events").join("pr.event.md"),
        format!(
            r#"---
id: pr-handler
workspaceRoot: {}
event: github.pr
filters:
  repo.name: acme/loccle
  action: [opened, synchronize]
debounceSeconds: 30
maxParallel: 2
---
Handle PR.
"#,
            ws.display()
        ),
    )
    .unwrap();
    fs::write(
        cron_dir.join("events").join("alert.event.md"),
        format!(
            r#"---
id: alert-handler
workspaceRoot: {}
event: ops.alert
dedupeWindowSeconds: 120
cooldownSeconds: 60
---
Investigate alert.
"#,
            ws.display()
        ),
    )
    .unwrap();

    let reconciler = CronReconciler::from_dir(store.clone(), cron_dir.clone());
    reconciler.reconcile_all().unwrap();

    // Force `next_run_at` to 3 hours ago so it is overdue across many slots
    let sched_spec = store.get_spec_by_external_id("every-min").unwrap().unwrap();
    let now_ms = parse_iso_millis("2026-06-01T12:00:30.000Z").unwrap();
    let overdue_iso = "2026-06-01T09:00:00.000Z";
    store
        .update_spec_next_run_at(&sched_spec.spec_id, Some(overdue_iso))
        .unwrap();

    let materializer = CronMaterializer::with_clock(store.clone(), move || now_ms);
    let m1 = materializer.materialize_all().unwrap();
    assert_eq!(m1.schedule_queued, 1);

    // Calling materialize again at same clock must NOT flood missed slots; next_run_at advanced to 12:01Z!
    let m2 = materializer.materialize_all().unwrap();
    assert_eq!(m2.schedule_queued, 0);
    let sched_after = store.get_spec(&sched_spec.spec_id).unwrap().unwrap();
    assert_eq!(
        sched_after.next_run_at.as_deref(),
        Some("2026-06-01T12:01:00.000Z")
    );

    // Enqueue a newer schedule run and verify cancel_superseded_schedule_runs cancels the older one
    store
        .enqueue_run(EnqueueRunInput {
            spec_id: sched_spec.spec_id.clone(),
            spec_revision: sched_spec.revision,
            trigger_kind: AutomationRunTriggerKind::Schedule,
            scheduled_for: Some("2026-06-01T12:01:00.000Z".into()),
            trigger_event_id: None,
        })
        .unwrap();
    let cancelled = store.cancel_superseded_schedule_runs().unwrap();
    assert_eq!(cancelled, 1);

    // Verify stable 1-based run ordinals even after cancellation
    let sched_runs = store
        .list_runs(&ListRunsOptions {
            spec_id: Some(sched_spec.spec_id.clone()),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(sched_runs.len(), 2);
    let mut ordinals: Vec<u64> = sched_runs
        .iter()
        .map(|r| store.get_run_ordinal(&r.run_id).unwrap().unwrap())
        .collect();
    ordinals.sort();
    assert_eq!(ordinals, vec![1, 2]);

    // 3. Lease claim, concurrency limit, and expired lease reclamation
    let claim_time = "2026-06-01T12:02:00.000Z";
    let claimed = store
        .claim_due_runs(&ClaimRunsOptions {
            now_iso: claim_time.into(),
            lease_ms: 5_000,
            max_concurrency: 1,
            limit: 5,
        })
        .unwrap();
    assert_eq!(claimed.len(), 1);
    assert_eq!(claimed[0].run.attempt_count, 1);

    // While lease is active, cannot reclaim
    let none_claimed = store
        .claim_due_runs(&ClaimRunsOptions {
            now_iso: "2026-06-01T12:02:02.000Z".into(),
            lease_ms: 5_000,
            max_concurrency: 10,
            limit: 5,
        })
        .unwrap();
    assert!(none_claimed.is_empty());

    // After lease expires (12:02:06Z > 12:02:05Z), run is reclaimed with attempt_count = 2
    let reclaimed = store
        .claim_due_runs(&ClaimRunsOptions {
            now_iso: "2026-06-01T12:02:06.000Z".into(),
            lease_ms: 5_000,
            max_concurrency: 10,
            limit: 5,
        })
        .unwrap();
    assert_eq!(reclaimed.len(), 1);
    assert_eq!(reclaimed[0].run.run_id, claimed[0].run.run_id);
    assert_eq!(reclaimed[0].run.attempt_count, 2);
    // Complete it cleanly so it doesn't interfere with later checks
    assert!(
        store
            .complete_run(&reclaimed[0].run.run_id, &reclaimed[0].claim_token, None)
            .unwrap()
    );

    // 4. Event ingress: filters, duplicate, debounce, dedupe_window, cooldown
    let t0 = parse_iso_millis("2026-06-01T13:00:00.000Z").unwrap();
    let clock = Arc::new(std::sync::atomic::AtomicI64::new(t0));
    let clock_clone = clock.clone();
    let ingress = CronEventIngress::with_clock(store.clone(), move || {
        clock_clone.load(Ordering::SeqCst)
    });

    // Filter mismatch
    let mut bad_payload = Map::new();
    bad_payload.insert("repo".into(), json!({ "name": "other/repo" }));
    bad_payload.insert("action".into(), json!("opened"));
    let r_miss = ingress
        .ingest_event(AutomationEventEnvelope {
            event_id: "pr-miss".into(),
            event_type: "github.pr".into(),
            source: "github".into(),
            subject: Some("pr#1".into()),
            occurred_at: millis_to_iso(t0),
            workspace_root: None,
            payload: Some(bad_payload),
            attributes: None,
            dedupe_key: None,
        })
        .unwrap();
    assert_eq!(
        r_miss.event.processing_status,
        AutomationEventProcessingStatus::Unmatched
    );
    assert_eq!(
        r_miss.suppressions[0].reason,
        CronEventSuppressionReason::FilterMismatch
    );

    // Matching PR event #1 -> queued at t0 + 30s (debounce)
    let mut good_payload = Map::new();
    good_payload.insert("repo".into(), json!({ "name": "acme/loccle" }));
    good_payload.insert("action".into(), json!("opened"));
    let r1 = ingress
        .ingest_event(AutomationEventEnvelope {
            event_id: "pr-1".into(),
            event_type: "github.pr".into(),
            source: "github".into(),
            subject: Some("pr#42".into()),
            occurred_at: millis_to_iso(t0),
            workspace_root: None,
            payload: Some(good_payload.clone()),
            attributes: None,
            dedupe_key: None,
        })
        .unwrap();
    assert!(!r1.duplicate);
    assert_eq!(r1.queued_runs.len(), 1);
    assert_eq!(
        r1.queued_runs[0].scheduled_for.as_deref(),
        Some("2026-06-01T13:00:30.000Z")
    );

    // Duplicate event_id rejected
    let r1_dup = ingress
        .ingest_event(AutomationEventEnvelope {
            event_id: "pr-1".into(),
            event_type: "github.pr".into(),
            source: "github".into(),
            subject: Some("pr#42".into()),
            occurred_at: millis_to_iso(t0),
            workspace_root: None,
            payload: Some(good_payload.clone()),
            attributes: None,
            dedupe_key: None,
        })
        .unwrap();
    assert!(r1_dup.duplicate);
    assert_eq!(
        r1_dup.suppressions[0].reason,
        CronEventSuppressionReason::DuplicateEvent
    );

    // Debounce coalescing: 10s later, same subject/dedupe_key -> updates existing queued run to t0 + 40s
    clock.store(t0 + 10_000, Ordering::SeqCst);
    let r2 = ingress
        .ingest_event(AutomationEventEnvelope {
            event_id: "pr-2".into(),
            event_type: "github.pr".into(),
            source: "github".into(),
            subject: Some("pr#42".into()),
            occurred_at: millis_to_iso(t0 + 10_000),
            workspace_root: None,
            payload: Some(good_payload),
            attributes: None,
            dedupe_key: None,
        })
        .unwrap();
    assert_eq!(r2.queued_runs.len(), 1);
    assert_eq!(r2.queued_runs[0].run_id, r1.queued_runs[0].run_id);
    assert_eq!(r2.queued_runs[0].trigger_event_id.as_deref(), Some("pr-2"));
    assert_eq!(
        r2.queued_runs[0].scheduled_for.as_deref(),
        Some("2026-06-01T13:00:40.000Z")
    );

    // Dedupe window & cooldown on alert spec (use real now so created_at matches clock!)
    let real_now = now_epoch_ms();
    let ingress_live = CronEventIngress::with_clock(store.clone(), move || real_now);
    let a1 = ingress_live
        .ingest_event(AutomationEventEnvelope {
            event_id: "alert-1".into(),
            event_type: "ops.alert".into(),
            source: "pager".into(),
            subject: Some("db-cpu".into()),
            occurred_at: millis_to_iso(real_now),
            workspace_root: None,
            payload: None,
            attributes: None,
            dedupe_key: None,
        })
        .unwrap();
    assert_eq!(a1.queued_runs.len(), 1);

    // Same dedupe_key within dedupeWindowSeconds -> DedupeWindow suppression
    let a2 = ingress_live
        .ingest_event(AutomationEventEnvelope {
            event_id: "alert-2".into(),
            event_type: "ops.alert".into(),
            source: "pager".into(),
            subject: Some("db-cpu".into()),
            occurred_at: millis_to_iso(real_now),
            workspace_root: None,
            payload: None,
            attributes: None,
            dedupe_key: None,
        })
        .unwrap();
    assert!(a2.queued_runs.is_empty());
    assert_eq!(
        a2.suppressions[0].reason,
        CronEventSuppressionReason::DedupeWindow
    );

    // Different dedupe_key within cooldownSeconds -> Cooldown suppression
    let a3 = ingress_live
        .ingest_event(AutomationEventEnvelope {
            event_id: "alert-3".into(),
            event_type: "ops.alert".into(),
            source: "pager".into(),
            subject: Some("disk-full".into()),
            occurred_at: millis_to_iso(real_now),
            workspace_root: None,
            payload: None,
            attributes: None,
            dedupe_key: None,
        })
        .unwrap();
    assert!(a3.queued_runs.is_empty());
    assert_eq!(
        a3.suppressions[0].reason,
        CronEventSuppressionReason::Cooldown
    );
    assert_eq!(
        a3.event.processing_status,
        AutomationEventProcessingStatus::Suppressed
    );

    // 5. Event log queries
    let logs = store
        .list_event_logs(&ListEventLogsOptions {
            event_type: Some("ops.alert".into()),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(logs.len(), 3);
}

#[test]
fn file_cron_store_passes_full_contract_suite() {
    let dir = tempfile::tempdir().unwrap();
    let store: Arc<dyn CronStore> =
        Arc::new(FileCronStore::open(dir.path().join("cron.store.json")).unwrap());
    run_store_and_event_contract_suite(store);
}

#[cfg(feature = "sqlite")]
#[test]
fn sqlite_cron_store_passes_full_contract_suite() {
    let dir = tempfile::tempdir().unwrap();
    let store: Arc<dyn CronStore> =
        Arc::new(SqliteCronStore::open(dir.path().join("cron.db")).unwrap());
    run_store_and_event_contract_suite(store);
}

#[tokio::test]
async fn schedule_service_and_opt_in_scheduled_task_tool() {
    let dir = tempfile::tempdir().unwrap();
    let ws = dir.path().join("ws");
    fs::create_dir_all(&ws).unwrap();
    let store: Arc<dyn CronStore> =
        Arc::new(FileCronStore::open(dir.path().join("cron.store.json")).unwrap());
    let schedules = Arc::new(ScheduleService::new(store.clone()));

    let tool = scheduled_task_tool(schedules.clone(), Some(ws.clone()));
    assert!(!tool.retryable());
    assert_eq!(tool.max_retries(), 0);
    assert!(tool.success_context().is_some());

    // Invoke `scheduled_task` end-to-end through `Agent` so we also verify `<hook_context source="ToolSuccess">`
    struct ToolCallingModel(Arc<AtomicUsize>);
    impl AgentModel for ToolCallingModel {
        fn stream(&self, _req: AgentModelRequest) -> BoxStream<'static, AgentModelEvent> {
            let turn = self.0.fetch_add(1, Ordering::SeqCst);
            if turn == 0 {
                Box::pin(stream::iter([
                    AgentModelEvent::ToolCallDelta {
                        index: Some(0),
                        tool_call_id: Some("call_1".into()),
                        tool_name: Some("scheduled_task".into()),
                        input_text: None,
                        input: Some(json!({
                            "operation": "create",
                            "schedule_type": "recurring",
                            "name": "Morning Digest",
                            "prompt": "Summarize git activity",
                            "cron_pattern": "0 9 * * *",
                            "timezone": "Asia/Jakarta",
                            "tags": ["daily", "git"]
                        })),
                        metadata: None,
                    },
                    AgentModelEvent::Finish {
                        reason: AgentModelFinishReason::ToolCalls,
                        request_id: None,
                        error: None,
                        error_class: None,
                        error_retryable: None,
                    },
                ]))
            } else {
                Box::pin(stream::iter([
                    AgentModelEvent::TextDelta {
                        text: "Created Morning Digest.".into(),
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
    }

    let mut agent = Agent::new(AgentConfig {
        model: Some(Arc::new(ToolCallingModel(Arc::new(AtomicUsize::new(0))))),
        cwd: Some(ws.clone()),
        tools: vec![tool.arced()],
        ..Default::default()
    })
    .unwrap();
    let res = agent.run("Schedule a daily digest at 9am WIB").await;
    assert_eq!(res.output_text, "Created Morning Digest.");

    // Verify `<hook_context source="ToolSuccess">` was injected into the conversation transcript
    let has_tool_success_ctx = agent.messages().iter().any(|m| {
        m.role == AgentMessageRole::User
            && m.content.iter().any(|part| match part {
                AgentMessagePart::Text { text } => text.contains("source=\"ToolSuccess\""),
                _ => false,
            })
    });
    assert!(has_tool_success_ctx, "expected <hook_context source=\"ToolSuccess\"> injection");

    let listed = schedules
        .list_schedules(&ListSchedulesOptions {
            tags: Some(vec!["daily".into()]),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(listed.len(), 1);
    let sched_id = listed[0].schedule_id.clone();
    assert_eq!(listed[0].timezone.as_deref(), Some("Asia/Jakarta"));

    // Reconciling an empty cron dir must NOT mark managed schedule as removed!
    let reconciler = CronReconciler::from_dir(store.clone(), ws.join(".cline").join("cron"));
    reconciler.reconcile_all().unwrap();
    assert!(schedules.get_schedule(&sched_id).unwrap().is_some());

    // Pause, resume, run_now, delete via ScheduleService
    let paused = schedules.pause_schedule(&sched_id).unwrap().unwrap();
    assert!(!paused.enabled);

    let resumed = schedules.resume_schedule(&sched_id).unwrap().unwrap();
    assert!(resumed.enabled);

    let triggered = schedules.trigger_schedule_now(&sched_id).unwrap().unwrap();
    assert_eq!(triggered.trigger_kind, AutomationRunTriggerKind::Manual);

    assert!(schedules.delete_schedule(&sched_id).unwrap());
    assert!(schedules.get_schedule(&sched_id).unwrap().is_none());

    // One-time programmatic schedule via ScheduleService
    let once = schedules
        .create_schedule(ScheduleCreateInput {
            name: "One-Shot Reminder".into(),
            prompt: "Check release tags".into(),
            workspace_root: ws.to_string_lossy().to_string(),
            run_at: Some("2027-01-01T00:00:00+07:00".into()),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(once.schedule_type, "once");
    assert_eq!(once.run_at.as_deref(), Some("2026-12-31T17:00:00.000Z"));
    let updated = schedules
        .update_schedule(
            &once.schedule_id,
            ScheduleUpdateInput {
                name: Some("Updated Reminder".into()),
                ..Default::default()
            },
        )
        .unwrap()
        .unwrap();
    assert_eq!(updated.name, "Updated Reminder");
    assert_eq!(
        schedules
            .list_schedules(&ListSchedulesOptions::default())
            .unwrap()
            .len(),
        1
    );
}

#[tokio::test]
async fn event_emitter_and_filesystem_watcher_integration() {
    let dir = tempfile::tempdir().unwrap();
    let ws = dir.path().join("ws");
    let cron_dir = ws.join(".cline").join("cron");
    fs::create_dir_all(cron_dir.join("events")).unwrap();

    fs::write(
        cron_dir.join("events").join("plugin.event.md"),
        format!(
            "---\nid: plugin-evt\nworkspaceRoot: {}\nevent: local.plugin_event\n---\nReact to plugin event.\n",
            ws.display()
        ),
    )
    .unwrap();

    let model = Arc::new(EchoModel::ok("HANDLED"));
    let core = LoccleCore::create(LoccleCoreOptions {
        client_name: Some("scheduler".into()),
        workspace_root: Some(ws.clone()),
        agent_config: Some(AgentConfig {
            model: Some(model),
            ..Default::default()
        }),
        automation: AutomationOptions {
            cron_scope: Some(CronScope::Workspace),
            workspace_root: Some(ws.clone()),
            watcher_debounce_ms: Some(50),
            poll_interval_ms: Some(60_000),
            auto_start: true,
            ..Default::default()
        }
        .into(),
        ..Default::default()
    })
    .await
    .unwrap();

    // Plugin-style event emission via AutomationEventEmitter
    let emitter = core.automation().emitter().unwrap();
    let mut payload = Map::new();
    payload.insert("message".into(), json!("from plugin"));
    let ingress = emitter
        .ingest_event(AutomationEventEnvelope {
            event_id: "plug-1".into(),
            event_type: "local.plugin_event".into(),
            source: "local-plugin".into(),
            subject: Some("demo".into()),
            occurred_at: now_iso(),
            workspace_root: None,
            payload: Some(payload),
            attributes: None,
            dedupe_key: None,
        })
        .unwrap();
    assert_eq!(ingress.queued_runs.len(), 1);

    core.automation().tick_and_drain().await.unwrap();
    let runs = core
        .automation()
        .list_runs(&ListRunsOptions::default())
        .unwrap();
    assert_eq!(runs[0].status, AutomationRunStatus::Done);
    let report = fs::read_to_string(runs[0].report_path.as_deref().unwrap()).unwrap();
    assert!(report.contains("<trigger_event>"));
    assert!(report.contains("from plugin"));
    assert!(report.contains("## Trigger Event"));

    // Verify CronWatcher detects a newly dropped spec file automatically
    fs::write(
        cron_dir.join("watched-job.md"),
        format!(
            "---\nid: watched-job\nworkspaceRoot: {}\n---\nWatched prompt.\n",
            ws.display()
        ),
    )
    .unwrap();

    let mut found = false;
    for _ in 0..30 {
        let specs = core
            .automation()
            .list_specs(&ListSpecsOptions::default())
            .unwrap();
        if specs.iter().any(|s| s.external_id == "watched-job") {
            found = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(found, "CronWatcher did not reconcile newly created spec file");

    core.dispose().await;
}

#[tokio::test]
async fn custom_runtime_handler_works_with_loccle_core() {
    struct CustomHandler(Arc<AtomicUsize>);

    #[async_trait]
    impl AutomationRuntimeHandler for CustomHandler {
        async fn execute_run(
            &self,
            request: loccle::core::AutomationRunRequest,
            _cancel: CancellationToken,
        ) -> Result<AutomationRunTurnResult, String> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok(AutomationRunTurnResult {
                session_id: "custom-sess-1".into(),
                output_text: format!("custom handled: {}", request.prompt),
                ..Default::default()
            })
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let ws = dir.path().join("ws");
    let cron_dir = ws.join(".cline").join("cron");
    fs::create_dir_all(&cron_dir).unwrap();
    fs::write(
        cron_dir.join("job.md"),
        format!("---\nid: custom-job\nworkspaceRoot: {}\n---\nPing\n", ws.display()),
    )
    .unwrap();

    let count = Arc::new(AtomicUsize::new(0));
    let core = LoccleCore::create(LoccleCoreOptions {
        workspace_root: Some(ws),
        runtime_handler: Some(Arc::new(CustomHandler(count.clone()))),
        automation: AutomationOptions {
            cron_specs_dir: Some(cron_dir),
            auto_start: false,
            ..Default::default()
        }
        .into(),
        ..Default::default()
    })
    .await
    .unwrap();

    core.automation().start().await.unwrap();
    core.automation().tick_and_drain().await.unwrap();
    assert_eq!(count.load(Ordering::SeqCst), 1);

    let runs = core
        .automation()
        .list_runs(&ListRunsOptions::default())
        .unwrap();
    assert_eq!(runs[0].session_id.as_deref(), Some("custom-sess-1"));
    assert_eq!(runs[0].status, AutomationRunStatus::Done);
    core.dispose().await;
}

#[test]
fn cron_specs_location_and_tool_call_report_recording() {
    let dir = tempfile::tempdir().unwrap();
    let loc = CronSpecsLocation {
        cron_specs_dir: None,
        scope: Some(CronScope::Workspace),
        workspace_root: Some(dir.path().to_path_buf()),
    };
    assert_eq!(
        loccle::core::resolve_cron_specs_dir(&loc).unwrap(),
        dir.path().join(".cline").join("cron")
    );
    assert_eq!(
        loccle::core::resolve_cron_reports_dir(&loc).unwrap(),
        dir.path().join(".cline").join("cron").join("reports")
    );
    let _tool = create_tool(
        "noop",
        "noop",
        json!({"type": "object"}),
        |_: Value, _| async move { Ok::<_, std::convert::Infallible>(json!({"ok": true})) },
    );
    let _stream: BoxStream<'static, AgentModelEvent> = Box::pin(stream::empty());
}
