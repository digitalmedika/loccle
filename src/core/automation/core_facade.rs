//! High-level SDK entry point (`LoccleCore` & `AutomationController`) modeled after
//! `ClineCore.create({ clientName, automation })` and `ClineCoreAutomationController`
//! in `@cline/sdk`.

use std::path::PathBuf;
use std::sync::Arc;

use crate::agent::AgentConfig;
use crate::core::SessionStore;

use super::runner::{
    AgentConfigFactory, AutomationRuntimeHandler, LocalAutomationRuntimeHandler,
};
use super::schedule_service::ScheduleService;
use super::service::{CronService, CronServiceOptions};
use super::store::CronStore;
use super::types::{
    AutomationError, AutomationEventEnvelope, AutomationEventIngressResult, AutomationResult,
    CronEventLogRecord, CronRunRecord, CronScope, CronSpecRecord, CronSpecsLocation,
    ListEventLogsOptions, ListRunsOptions, ListSpecsOptions,
};

/// Options configuring file-based and event-driven automation on [`LoccleCore`]
/// (mirrors `ClineCoreAutomationOptions`).
#[derive(Clone)]
pub struct AutomationOptions {
    pub cron_specs_dir: Option<PathBuf>,
    pub cron_scope: Option<CronScope>,
    pub workspace_root: Option<PathBuf>,
    pub db_path: Option<PathBuf>,
    pub store: Option<Arc<dyn CronStore>>,
    pub poll_interval_ms: Option<u64>,
    pub claim_lease_seconds: Option<u64>,
    pub global_max_concurrency: Option<usize>,
    pub watcher_debounce_ms: Option<u64>,
    /// Start automation automatically inside [`LoccleCore::create`]. Defaults to `true`.
    /// Set to `false` to start it later with `core.automation().start().await`.
    pub auto_start: bool,
}

impl Default for AutomationOptions {
    fn default() -> Self {
        Self {
            cron_specs_dir: None,
            cron_scope: None,
            workspace_root: None,
            db_path: None,
            store: None,
            poll_interval_ms: None,
            claim_lease_seconds: None,
            global_max_concurrency: None,
            watcher_debounce_ms: None,
            auto_start: true,
        }
    }
}

/// Automation enablement flag on [`LoccleCoreOptions`] (mirrors `automation?: boolean | ClineCoreAutomationOptions`).
#[derive(Clone, Default)]
pub enum AutomationConfig {
    #[default]
    Disabled,
    /// Equivalent to `automation: true` (uses defaults with `auto_start: true`).
    Enabled,
    /// Equivalent to `automation: { ... }`.
    Options(AutomationOptions),
}

impl From<bool> for AutomationConfig {
    fn from(enabled: bool) -> Self {
        if enabled {
            Self::Enabled
        } else {
            Self::Disabled
        }
    }
}

impl From<AutomationOptions> for AutomationConfig {
    fn from(options: AutomationOptions) -> Self {
        Self::Options(options)
    }
}

/// Options passed to [`LoccleCore::create`] (mirrors `ClineCoreOptions` for local in-process SDK use).
#[derive(Default)]
pub struct LoccleCoreOptions {
    pub client_name: Option<String>,
    pub workspace_root: Option<PathBuf>,
    pub session_store: Option<SessionStore>,
    /// Default [`AgentConfig`] cloned for each automation run when neither `runtime_handler`
    /// nor `agent_config_factory` is supplied.
    pub agent_config: Option<AgentConfig>,
    /// Per-run [`AgentConfig`] factory for dynamic model/tool selection.
    pub agent_config_factory: Option<AgentConfigFactory>,
    /// Custom [`AutomationRuntimeHandler`] overriding the default local `ManagedSession`/`Agent` runner.
    pub runtime_handler: Option<Arc<dyn AutomationRuntimeHandler>>,
    /// Enables file-based, schedule-based, and event-driven automation.
    pub automation: AutomationConfig,
}

/// Lightweight, cloneable event emitter passed into plugins or host integrations
/// so they can emit normalized events without owning [`LoccleCore`]
/// (mirrors `ctx.automation.ingestEvent(...)` in Cline's `automation-events.ts` example).
#[derive(Clone)]
pub struct AutomationEventEmitter {
    service: Arc<CronService>,
}

impl AutomationEventEmitter {
    pub fn ingest_event(
        &self,
        event: AutomationEventEnvelope,
    ) -> AutomationResult<AutomationEventIngressResult> {
        self.service.ingest_event(event)
    }
}

/// Public automation controller exposed via `core.automation()`
/// (mirrors `ClineCoreAutomationController` / `ClineCoreAutomationApi`).
#[derive(Clone)]
pub struct AutomationController {
    service: Option<Arc<CronService>>,
}

impl AutomationController {
    fn require_service(&self) -> AutomationResult<&Arc<CronService>> {
        self.service.as_ref().ok_or_else(|| {
            AutomationError::NotEnabled(
                "LoccleCore automation is not enabled. Pass `automation: AutomationConfig::Enabled` or `AutomationOptions` to `LoccleCore::create()`.".into(),
            )
        })
    }

    pub fn is_enabled(&self) -> bool {
        self.service.is_some()
    }

    pub async fn start(&self) -> AutomationResult<()> {
        self.require_service()?.start().await
    }

    pub async fn stop(&self) -> AutomationResult<()> {
        self.require_service()?.stop().await;
        Ok(())
    }

    pub async fn reconcile_now(&self) -> AutomationResult<()> {
        self.require_service()?.reconcile_now()
    }

    pub fn ingest_event(
        &self,
        event: AutomationEventEnvelope,
    ) -> AutomationResult<AutomationEventIngressResult> {
        self.require_service()?.ingest_event(event)
    }

    pub fn list_events(
        &self,
        options: &ListEventLogsOptions,
    ) -> AutomationResult<Vec<CronEventLogRecord>> {
        self.require_service()?.list_event_logs(options)
    }

    pub fn get_event(&self, event_id: &str) -> AutomationResult<Option<CronEventLogRecord>> {
        self.require_service()?.get_event_log(event_id)
    }

    pub fn list_specs(&self, options: &ListSpecsOptions) -> AutomationResult<Vec<CronSpecRecord>> {
        self.require_service()?.list_specs(options)
    }

    pub fn list_runs(&self, options: &ListRunsOptions) -> AutomationResult<Vec<CronRunRecord>> {
        self.require_service()?.list_runs(options)
    }

    pub fn list_active_runs(&self) -> AutomationResult<Vec<CronRunRecord>> {
        self.require_service()?.list_active_runs()
    }

    pub fn list_upcoming_runs(&self, limit: usize) -> AutomationResult<Vec<CronRunRecord>> {
        self.require_service()?.list_upcoming_runs(limit)
    }

    pub fn schedules(&self) -> AutomationResult<Arc<ScheduleService>> {
        Ok(self.require_service()?.schedules())
    }

    pub fn emitter(&self) -> AutomationResult<AutomationEventEmitter> {
        Ok(AutomationEventEmitter {
            service: self.require_service()?.clone(),
        })
    }

    /// Execute one scheduler tick and wait for runs claimed in that tick to complete.
    pub async fn tick_and_drain(&self) -> AutomationResult<()> {
        self.require_service()?.tick_and_drain().await;
        Ok(())
    }
}

/// Top-level local SDK façade modeled after `ClineCore`.
///
/// ```no_run
/// use loccle::core::{AutomationConfig, AutomationOptions, ListRunsOptions, LoccleCore, LoccleCoreOptions};
///
/// # #[tokio::main]
/// # async fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let core = LoccleCore::create(LoccleCoreOptions {
///     client_name: Some("scheduler".into()),
///     automation: AutomationConfig::Enabled,
///     ..Default::default()
/// }).await?;
///
/// // Pass `AutomationOptions { auto_start: false, ..Default::default() }`
/// // to start it later with `core.automation().start().await?`.
/// let runs = core.automation().list_runs(&ListRunsOptions::default())?;
/// println!("runs: {}", runs.len());
/// core.dispose().await;
/// # Ok(())
/// # }
/// ```
pub struct LoccleCore {
    client_name: Option<String>,
    session_store: Option<SessionStore>,
    automation: AutomationController,
}

impl LoccleCore {
    pub async fn create(options: LoccleCoreOptions) -> AutomationResult<Self> {
        let auto_opts = match options.automation {
            AutomationConfig::Disabled => None,
            AutomationConfig::Enabled => Some(AutomationOptions::default()),
            AutomationConfig::Options(opts) => Some(opts),
        };

        let service = if let Some(auto) = &auto_opts {
            let workspace_root = auto
                .workspace_root
                .clone()
                .or(options.workspace_root.clone())
                .or_else(|| std::env::current_dir().ok())
                .unwrap_or_else(|| PathBuf::from("."));

            let runtime_handler: Arc<dyn AutomationRuntimeHandler> =
                if let Some(custom) = options.runtime_handler {
                    custom
                } else if let Some(factory) = options.agent_config_factory {
                    let store = options.session_store.clone();
                    Arc::new(LocalAutomationRuntimeHandler::new(
                        move |req| (factory)(req),
                        store,
                    ))
                } else {
                    let base = options.agent_config.unwrap_or_default();
                    Arc::new(LocalAutomationRuntimeHandler::from_config(
                        base,
                        options.session_store.clone(),
                    ))
                };

            let svc = Arc::new(CronService::new(CronServiceOptions {
                workspace_root: workspace_root.clone(),
                specs: CronSpecsLocation {
                    cron_specs_dir: auto.cron_specs_dir.clone(),
                    scope: auto.cron_scope.map(CronScope::normalized),
                    workspace_root: Some(workspace_root),
                },
                runtime_handler,
                store: auto.store.clone(),
                db_path: auto.db_path.clone(),
                poll_interval_ms: auto.poll_interval_ms,
                claim_lease_seconds: auto.claim_lease_seconds,
                global_max_concurrency: auto.global_max_concurrency,
                watcher_debounce_ms: auto.watcher_debounce_ms,
            })?);
            Some(svc)
        } else {
            None
        };

        let core = Self {
            client_name: options.client_name,
            session_store: options.session_store,
            automation: AutomationController { service },
        };

        if let Some(auto) = auto_opts {
            if auto.auto_start {
                core.automation.start().await?;
            }
        }

        Ok(core)
    }

    pub fn client_name(&self) -> Option<&str> {
        self.client_name.as_deref()
    }

    pub fn session_store(&self) -> Option<&SessionStore> {
        self.session_store.as_ref()
    }

    pub fn automation(&self) -> &AutomationController {
        &self.automation
    }

    /// Cleanly stop watcher, cancel in-flight automation runs, and dispose resources.
    pub async fn dispose(&self) {
        if let Some(svc) = &self.automation.service {
            svc.dispose().await;
        }
    }
}
