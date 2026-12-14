//! Recursive filesystem watcher for the cron specs directory with per-path debouncing
//! (equivalent to `cron/specs/cron-watcher.ts` in `@cline/core`).

use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use notify::{Event, RecommendedWatcher, RecursiveMode, Watcher};
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use super::reconciler::CronReconciler;
use super::types::{AutomationError, AutomationResult};

pub const DEFAULT_WATCHER_DEBOUNCE_MS: u64 = 250;

type OnReconciledCallback = Arc<dyn Fn() + Send + Sync>;
type OnErrorCallback = Arc<dyn Fn(String) + Send + Sync>;

struct ActiveWatcher {
    _watcher: RecommendedWatcher,
    cancel: CancellationToken,
    worker: JoinHandle<()>,
}

/// Watches `.cline/cron/` recursively for `*.md` spec changes (ignoring `reports/`),
/// debounces rapid editor save bursts per path, and triggers reconciliation + callback.
pub struct CronWatcher {
    reconciler: CronReconciler,
    debounce: Duration,
    on_reconciled: OnReconciledCallback,
    on_error: OnErrorCallback,
    state: Mutex<WatcherState>,
}

struct WatcherState {
    active: Option<ActiveWatcher>,
    disposed: bool,
}

impl CronWatcher {
    pub fn new(
        reconciler: CronReconciler,
        debounce_ms: Option<u64>,
        on_reconciled: Option<OnReconciledCallback>,
        on_error: Option<OnErrorCallback>,
    ) -> Self {
        Self {
            reconciler,
            debounce: Duration::from_millis(debounce_ms.unwrap_or(DEFAULT_WATCHER_DEBOUNCE_MS)),
            on_reconciled: on_reconciled.unwrap_or_else(|| Arc::new(|| {})),
            on_error: on_error.unwrap_or_else(|| Arc::new(|_| {})),
            state: Mutex::new(WatcherState {
                active: None,
                disposed: false,
            }),
        }
    }

    pub fn start(&self) -> AutomationResult<()> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| AutomationError::Runtime("CronWatcher lock poisoned".into()))?;
        if guard.disposed {
            return Err(AutomationError::Disposed);
        }
        if guard.active.is_some() {
            return Ok(());
        }

        let dir = self.reconciler.cron_dir().to_path_buf();
        fs::create_dir_all(&dir)?;
        let watch_root = fs::canonicalize(&dir).unwrap_or(dir);

        let (tx, mut rx) = mpsc::unbounded_channel::<String>();
        let watch_root_for_cb = watch_root.clone();
        let on_err_for_cb = self.on_error.clone();

        let mut watcher = notify::recommended_watcher(move |res: Result<Event, notify::Error>| {
            match res {
                Ok(event) => {
                    for path in event.paths {
                        let rel = match path.strip_prefix(&watch_root_for_cb) {
                            Ok(r) => r.to_string_lossy().replace('\\', "/"),
                            Err(_) => continue,
                        };
                        if rel.is_empty() || !rel.ends_with(".md") || rel.starts_with("reports/") {
                            continue;
                        }
                        let _ = tx.send(rel);
                    }
                }
                Err(err) => {
                    (on_err_for_cb)(format!("cron watcher error: {err}"));
                }
            }
        })
        .map_err(|e| AutomationError::Runtime(format!("failed to initialize cron watcher: {e}")))?;

        watcher
            .watch(&watch_root, RecursiveMode::Recursive)
            .map_err(|e| AutomationError::Runtime(format!("failed to watch cron dir: {e}")))?;

        let cancel = CancellationToken::new();
        let cancel_worker = cancel.clone();
        let reconciler = self.reconciler.clone();
        let debounce = self.debounce;
        let on_reconciled = self.on_reconciled.clone();
        let on_error = self.on_error.clone();

        let worker = tokio::spawn(async move {
            let mut pending: HashMap<String, JoinHandle<()>> = HashMap::new();
            loop {
                tokio::select! {
                    _ = cancel_worker.cancelled() => {
                        for (_, handle) in pending.drain() {
                            handle.abort();
                        }
                        break;
                    }
                    maybe_rel = rx.recv() => {
                        let Some(rel) = maybe_rel else {
                            break;
                        };
                        if let Some(prev) = pending.remove(&rel) {
                            prev.abort();
                        }
                        let reconciler = reconciler.clone();
                        let on_reconciled = on_reconciled.clone();
                        let on_error = on_error.clone();
                        let cancel_task = cancel_worker.clone();
                        let rel_key = rel.clone();
                        let handle = tokio::spawn(async move {
                            if !debounce.is_zero() {
                                tokio::select! {
                                    _ = cancel_task.cancelled() => return,
                                    _ = tokio::time::sleep(debounce) => {}
                                }
                            }
                            if cancel_task.is_cancelled() {
                                return;
                            }
                            let abs: PathBuf = reconciler.cron_dir().join(&rel);
                            let res = if !abs.exists() {
                                reconciler.reconcile_all().map(|_| ())
                            } else {
                                reconciler.reconcile_file(&rel, &abs).map(|_| ())
                            };
                            match res {
                                Ok(()) => (on_reconciled)(),
                                Err(err) => (on_error)(err.to_string()),
                            }
                        });
                        pending.insert(rel_key, handle);
                    }
                }
            }
        });

        guard.active = Some(ActiveWatcher {
            _watcher: watcher,
            cancel,
            worker,
        });
        Ok(())
    }

    pub fn stop(&self) {
        if let Ok(mut guard) = self.state.lock() {
            if let Some(active) = guard.active.take() {
                active.cancel.cancel();
                active.worker.abort();
            }
        }
    }

    pub fn dispose(&self) {
        if let Ok(mut guard) = self.state.lock() {
            guard.disposed = true;
            if let Some(active) = guard.active.take() {
                active.cancel.cancel();
                active.worker.abort();
            }
        }
    }
}
