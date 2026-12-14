//! Top-level automation orchestrator (`CronService`, equivalent to `cron/service/cron-service.ts`).

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use super::event_ingress::CronEventIngress;
use super::materializer::CronMaterializer;
use super::reconciler::CronReconciler;
use super::runner::{AutomationRuntimeHandler, CronRunner, CronRunnerOptions};
use super::schedule_service::ScheduleService;
use super::store::CronStore;
#[cfg(not(feature = "sqlite"))]
use super::store::FileCronStore;
use super::types::{
    AutomationError, AutomationEventEnvelope, AutomationEventIngressResult, AutomationResult,
    AutomationRunStatus, CronEventLogRecord, CronRunRecord, CronSpecRecord, CronSpecsLocation,
    ListEventLogsOptions, ListRunsOptions, ListSpecsOptions, resolve_cron_specs_dir,
};
use super::watcher::CronWatcher;

#[cfg(feature = "sqlite")]
use super::sqlite_store::SqliteCronStore;

/// Options for constructing [`CronService`].
pub struct CronServiceOptions {
    pub workspace_root: PathBuf,
    pub specs: CronSpecsLocation,
    pub runtime_handler: Arc<dyn AutomationRuntimeHandler>,
    /// Optional explicit store implementation (defaults to `SqliteCronStore` when the `sqlite`
    /// feature is enabled, otherwise [`FileCronStore`]).
    pub store: Option<Arc<dyn CronStore>>,
    /// Optional explicit path for the operational cron store file / SQLite DB.
    pub db_path: Option<PathBuf>,
    pub poll_interval_ms: Option<u64>,
    pub claim_lease_seconds: Option<u64>,
    pub global_max_concurrency: Option<usize>,
    pub watcher_debounce_ms: Option<u64>,
}

fn open_default_store(
    location: &CronSpecsLocation,
    db_path: Option<&PathBuf>,
) -> AutomationResult<Arc<dyn CronStore>> {
    #[cfg(feature = "sqlite")]
    {
        let path = match db_path {
            Some(p) => p.clone(),
            None => resolve_cron_specs_dir(location)?.join("cron.db"),
        };
        let store = SqliteCronStore::open(&path)?;
        return Ok(Arc::new(store));
    }
    #[cfg(not(feature = "sqlite"))]
    {
        let path = match db_path {
            Some(p) => p.clone(),
            None => resolve_cron_specs_dir(location)?.join("cron.store.json"),
        };
        let store = FileCronStore::open(&path)?;
        Ok(Arc::new(store))
    }
}

/// Top-level orchestrator wiring `CronStore`, `CronReconciler`, `CronWatcher`,
/// `CronEventIngress`, `CronMaterializer`, `CronRunner`, and `ScheduleService`.
pub struct CronService {
    store: Arc<dyn CronStore>,
    reconciler: CronReconciler,
    watcher: CronWatcher,
    event_ingress: CronEventIngress,
    materializer: CronMaterializer,
    runner: CronRunner,
    schedules: Arc<ScheduleService>,
    started: AtomicBool,
    disposed: AtomicBool,
}

impl CronService {
    pub fn new(options: CronServiceOptions) -> AutomationResult<Self> {
        let store = match options.store {
            Some(s) => s,
            None => open_default_store(&options.specs, options.db_path.as_ref())?,
        };
        let reconciler = CronReconciler::new(store.clone(), &options.specs)?;
        let materializer = CronMaterializer::new(store.clone());
        let event_ingress = CronEventIngress::new(store.clone());
        let schedules = Arc::new(ScheduleService::new(store.clone()));
        let runner = CronRunner::new(CronRunnerOptions {
            store: store.clone(),
            materializer: materializer.clone(),
            runtime_handler: options.runtime_handler,
            workspace_root: options.workspace_root,
            specs: options.specs,
            poll_interval_ms: options.poll_interval_ms,
            claim_lease_seconds: options.claim_lease_seconds,
            global_max_concurrency: options.global_max_concurrency,
        });

        let mat_for_watcher = materializer.clone();
        let watcher = CronWatcher::new(
            reconciler.clone(),
            options.watcher_debounce_ms,
            Some(Arc::new(move || {
                let _ = mat_for_watcher.materialize_all();
            })),
            None,
        );

        Ok(Self {
            store,
            reconciler,
            watcher,
            event_ingress,
            materializer,
            runner,
            schedules,
            started: AtomicBool::new(false),
            disposed: AtomicBool::new(false),
        })
    }

    pub async fn start(&self) -> AutomationResult<()> {
        if self.disposed.load(Ordering::Acquire) {
            return Err(AutomationError::Disposed);
        }
        if self.started.swap(true, Ordering::AcqRel) {
            return Ok(());
        }
        if let Err(err) = self.start_inner().await {
            self.started.store(false, Ordering::Release);
            return Err(err);
        }
        Ok(())
    }

    async fn start_inner(&self) -> AutomationResult<()> {
        self.reconciler.reconcile_all()?;
        self.materializer.materialize_all()?;
        self.watcher.start()?;
        self.runner.start().await?;
        Ok(())
    }

    pub async fn stop(&self) {
        self.watcher.stop();
        self.runner.stop().await;
        self.started.store(false, Ordering::Release);
    }

    pub async fn dispose(&self) {
        if self.disposed.swap(true, Ordering::AcqRel) {
            return;
        }
        self.watcher.dispose();
        self.runner.dispose().await;
        self.started.store(false, Ordering::Release);
    }

    pub fn reconcile_now(&self) -> AutomationResult<()> {
        self.reconciler.reconcile_all()?;
        self.materializer.materialize_all()?;
        Ok(())
    }

    /// Execute one runner tick and await all spawned executions from this tick.
    pub async fn tick_and_drain(&self) {
        self.runner.tick_and_drain().await;
    }

    pub fn ingest_event(
        &self,
        event: AutomationEventEnvelope,
    ) -> AutomationResult<AutomationEventIngressResult> {
        self.event_ingress.ingest_event(event)
    }

    pub fn list_specs(&self, options: &ListSpecsOptions) -> AutomationResult<Vec<CronSpecRecord>> {
        self.store.list_specs(options)
    }

    pub fn get_spec(&self, spec_id: &str) -> AutomationResult<Option<CronSpecRecord>> {
        self.store.get_spec(spec_id)
    }

    pub fn list_runs(&self, options: &ListRunsOptions) -> AutomationResult<Vec<CronRunRecord>> {
        self.store.list_runs(options)
    }

    pub fn get_run(&self, run_id: &str) -> AutomationResult<Option<CronRunRecord>> {
        self.store.get_run(run_id)
    }

    pub fn list_active_runs(&self) -> AutomationResult<Vec<CronRunRecord>> {
        self.store.list_runs(&ListRunsOptions {
            spec_id: None,
            statuses: Some(vec![AutomationRunStatus::Running]),
            limit: Some(200),
        })
    }

    pub fn list_upcoming_runs(&self, limit: usize) -> AutomationResult<Vec<CronRunRecord>> {
        self.store.list_runs(&ListRunsOptions {
            spec_id: None,
            statuses: Some(vec![AutomationRunStatus::Queued]),
            limit: Some(limit),
        })
    }

    pub fn list_event_logs(
        &self,
        options: &ListEventLogsOptions,
    ) -> AutomationResult<Vec<CronEventLogRecord>> {
        self.store.list_event_logs(options)
    }

    pub fn get_event_log(&self, event_id: &str) -> AutomationResult<Option<CronEventLogRecord>> {
        self.store.get_event_log(event_id)
    }

    pub fn schedules(&self) -> Arc<ScheduleService> {
        self.schedules.clone()
    }

    pub fn store(&self) -> &Arc<dyn CronStore> {
        &self.store
    }
}
