use super::{
    CheckpointError, CheckpointKind, MAX_STATUS_ATTEMPTS, SessionLiveHistory, SessionManifest,
    SessionManifestStore, SessionStatus, SessionStatusChange, SessionStore, StaleSession,
    find_checkpoint_for_run, read_checkpoint_history, restored_checkpoint_metadata,
    trim_messages_to_checkpoint,
};
use crate::{
    Agent, AgentConfig, AgentError, AgentMessage, AgentRunInput, AgentRunResult, AgentRunStatus,
};
use serde_json::Map;
use std::{io, path::PathBuf};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ManagedSessionError {
    #[error(transparent)]
    Agent(#[from] AgentError),
    #[error(transparent)]
    Store(#[from] io::Error),
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        AgentModel, AgentModelEvent, AgentModelFinishReason, AgentModelRequest, AgentRunStatus,
        core::{
            CheckpointEntry, CheckpointKind, CheckpointOptions, CheckpointRequest, checkpoint_hooks,
        },
    };
    use futures::stream::{self, BoxStream};
    use std::sync::Arc;

    struct Reply(bool);
    impl AgentModel for Reply {
        fn stream(&self, _: AgentModelRequest) -> BoxStream<'static, AgentModelEvent> {
            Box::pin(stream::iter([
                AgentModelEvent::TextDelta {
                    text: "reply".into(),
                },
                AgentModelEvent::Finish {
                    reason: if self.0 {
                        AgentModelFinishReason::Error
                    } else {
                        AgentModelFinishReason::Stop
                    },
                    request_id: None,
                    error: self.0.then(|| "model failed".into()),
                    error_class: None,
                    error_retryable: Some(false),
                },
            ]))
        }
    }
    fn config(fail: bool) -> AgentConfig {
        AgentConfig {
            model: Some(Arc::new(Reply(fail))),
            ..Default::default()
        }
    }

    fn config_with_workspace(fail: bool, cwd: &std::path::Path) -> AgentConfig {
        AgentConfig {
            model: Some(Arc::new(Reply(fail))),
            cwd: Some(cwd.to_path_buf()),
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn resume_preserves_history_and_saves_failed_runs() {
        let dir = tempfile::tempdir().unwrap();
        let store = SessionStore::new(dir.path());
        let mut first = ManagedSession::create(store.clone(), "chat", config(false)).unwrap();
        assert_eq!(
            first.agent().snapshot().conversation_id.as_deref(),
            Some("chat")
        );
        assert_eq!(
            first.run("hello").await.unwrap().status,
            AgentRunStatus::Completed
        );
        let prefix = store.load("chat").unwrap();
        assert_eq!(prefix, first.agent().messages());
        drop(first);
        let mut resumed = ManagedSession::resume(store.clone(), "chat", config(true)).unwrap();
        assert_eq!(resumed.live_history().messages(), prefix);
        let result = resumed.run("again").await.unwrap();
        assert_eq!(result.status, AgentRunStatus::Failed);
        let history = store.load("chat").unwrap();
        assert!(history.starts_with(&prefix) && history.len() > prefix.len());
        assert_eq!(history, resumed.agent().messages());
    }

    #[tokio::test]
    async fn save_error_keeps_original_result_and_retryable_history() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("store");
        let store = SessionStore::new(&root);
        let mut session = ManagedSession::create(store.clone(), "a", config(true)).unwrap();
        std::fs::remove_dir_all(&root).unwrap();
        std::fs::write(&root, "not a directory").unwrap();
        let error = session.run("hello").await.unwrap_err();
        assert_eq!(error.result.status, AgentRunStatus::Failed);
        assert!(error.result.error.unwrap().contains("model failed"));
        std::fs::remove_file(root).unwrap();
        session.save().unwrap();
        assert_eq!(store.load("a").unwrap(), session.agent().messages());
    }

    #[tokio::test]
    async fn live_messages_prefer_the_resident_conversation() {
        let dir = tempfile::tempdir().unwrap();
        let store = SessionStore::new(dir.path());
        let mut session = ManagedSession::create(store.clone(), "live", config(false)).unwrap();
        // An empty live view falls back to the stored transcript.
        let persisted = AgentMessage::user("persisted");
        store
            .save("live", std::slice::from_ref(&persisted))
            .unwrap();
        assert_eq!(session.read_live_messages().unwrap(), [persisted]);

        session.run("hello").await.unwrap();
        let live = session.agent().messages().to_vec();
        // A lagging transcript must not hide the resident conversation.
        store.save("live", &[]).unwrap();
        assert_eq!(session.read_live_messages().unwrap(), live);
        assert_eq!(session.live_history().messages(), live);
    }

    /// A dead process that left a session `running` is reconciled to `failed`
    /// and can be resumed without losing its stored history.
    #[tokio::test]
    async fn crash_recovery_fails_stale_sessions_and_resumes_them() {
        let dir = tempfile::tempdir().unwrap();
        let store = SessionStore::new(dir.path());
        let manifests = SessionManifestStore::from_store(&store);
        let mut crashed = ManagedSession::create(store.clone(), "crash", config(false)).unwrap();
        crashed.run("working").await.unwrap();
        drop(crashed);

        // Simulate the crash: the manifest still claims a running turn from a
        // process that no longer exists.
        let mut manifest = manifests.read("crash").unwrap().unwrap();
        manifest.status = SessionStatus::Running;
        manifest.pid = dead_pid();
        manifest.ended_at = None;
        manifest.exit_code = None;
        manifests.write(&manifest).unwrap();

        let stale = ManagedSession::reconcile_stale_sessions(&store, 200).unwrap();
        assert_eq!(stale.len(), 1);
        assert_eq!(stale[0].session_id, "crash");
        let failed = manifests.read("crash").unwrap().unwrap();
        assert_eq!(failed.status, SessionStatus::Failed);
        assert_eq!(failed.exit_code, Some(1));
        assert_eq!(
            failed
                .metadata
                .get("terminal_marker")
                .and_then(|marker| marker.as_str()),
            Some(super::super::STALE_REASON)
        );
        assert!(
            dir.path().join("hooks.jsonl").exists(),
            "the stale session is logged"
        );

        // Resuming claims the session for this process and restores history.
        let resumed = ManagedSession::resume(store.clone(), "crash", config(false)).unwrap();
        let claimed = manifests.read("crash").unwrap().unwrap();
        assert_eq!(claimed.status, SessionStatus::Running);
        assert_eq!(claimed.pid, std::process::id());
        assert!(claimed.status_lock > failed.status_lock);
        assert_eq!(resumed.agent().messages(), store.load("crash").unwrap());
    }

    fn dead_pid() -> u32 {
        let mut child = std::process::Command::new("sh")
            .args(["-c", "exit 0"])
            .spawn()
            .unwrap();
        let pid = child.id();
        child.wait().unwrap();
        pid
    }

    /// Checkpoints are recorded per user turn, and a chat restore rewinds the
    /// transcript and drops the checkpoints that follow it.
    #[tokio::test]
    async fn checkpoints_are_recorded_per_turn_and_restore_rewinds_chat() {
        let dir = tempfile::tempdir().unwrap();
        let store = SessionStore::new(dir.path());
        let manifests = SessionManifestStore::from_store(&store);
        let mut options = CheckpointOptions::new(dir.path(), "restore", manifests.clone());
        // A host-supplied snapshot keeps this test independent of git; the git
        // snapshot path has its own integration tests.
        options.create_checkpoint = Some(Arc::new(|request: CheckpointRequest| {
            Ok(Some(CheckpointEntry {
                git_ref: format!("sha-{}", request.run_count),
                created_at: 1_700_000_000_000,
                run_count: request.run_count,
                kind: Some(CheckpointKind::Commit),
            }))
        }));
        let config = AgentConfig {
            model: Some(Arc::new(Reply(false))),
            hooks: Some(checkpoint_hooks(options)),
            ..Default::default()
        };
        let mut session = ManagedSession::create(store.clone(), "restore", config).unwrap();
        session.run("first").await.unwrap();
        session.run("second").await.unwrap();
        assert_eq!(
            session
                .checkpoint_history()
                .unwrap()
                .iter()
                .map(|entry| entry.run_count)
                .collect::<Vec<_>>(),
            [1, 2]
        );

        let restored = session.restore_checkpoint(1, false).unwrap();
        assert_eq!(restored.len(), 1, "the completed turn is rewound");
        assert_eq!(restored[0].text(), "first");
        assert_eq!(restored, store.load("restore").unwrap());
        assert_eq!(
            session
                .checkpoint_history()
                .unwrap()
                .iter()
                .map(|entry| entry.run_count)
                .collect::<Vec<_>>(),
            [1]
        );
        assert!(matches!(
            session.restore_checkpoint(0, false),
            Err(CheckpointRestoreError::MissingCheckpoint(0))
        ));
    }

    /// The built-in git snapshot runs once per user turn and a workspace
    /// restore rewinds the files the agent touched.
    #[tokio::test]
    async fn git_checkpoints_restore_the_workspace() {
        let repo = tempfile::tempdir().unwrap();
        git(repo.path(), &["init", "-q"]);
        std::fs::write(repo.path().join("notes.txt"), "v1").unwrap();
        git(repo.path(), &["add", "notes.txt"]);
        git(repo.path(), &["commit", "-q", "-m", "init"]);

        let sessions = tempfile::tempdir().unwrap();
        let store = SessionStore::new(sessions.path());
        let manifests = SessionManifestStore::from_store(&store);
        let config = AgentConfig {
            model: Some(Arc::new(Reply(false))),
            cwd: Some(repo.path().to_path_buf()),
            hooks: Some(checkpoint_hooks(CheckpointOptions::new(
                repo.path(),
                "git-session",
                manifests,
            ))),
            ..Default::default()
        };
        let mut session = ManagedSession::create(store.clone(), "git-session", config).unwrap();
        // A clean worktree falls back to the HEAD commit entry.
        session.run("first").await.unwrap();
        assert_eq!(
            session.checkpoint_history().unwrap()[0].kind,
            Some(CheckpointKind::Commit)
        );

        std::fs::write(repo.path().join("notes.txt"), "v2").unwrap();
        session.run("second").await.unwrap();
        std::fs::write(repo.path().join("notes.txt"), "v3").unwrap();
        session.run("third").await.unwrap();
        let history = session.checkpoint_history().unwrap();
        assert_eq!(
            history
                .iter()
                .map(|entry| entry.run_count)
                .collect::<Vec<_>>(),
            [1, 2, 3]
        );
        assert_eq!(history[1].kind, Some(CheckpointKind::Stash));

        let restored = session.restore_checkpoint(2, true).unwrap();
        assert_eq!(restored.len(), 3);
        assert_eq!(
            std::fs::read_to_string(repo.path().join("notes.txt")).unwrap(),
            "v2"
        );
    }

    fn git(cwd: &std::path::Path, args: &[&str]) {
        let status = std::process::Command::new("git")
            .args(["-C", &cwd.display().to_string()])
            .args(["-c", "user.email=test@example.com"])
            .args(["-c", "user.name=Test"])
            .args(["-c", "commit.gpgsign=false"])
            .args(args)
            .status()
            .unwrap();
        assert!(status.success(), "git {args:?} failed");
    }

    /// A refused workspace restore leaves the conversation untouched.
    #[tokio::test]
    async fn workspace_restore_failure_keeps_the_transcript() {
        let dir = tempfile::tempdir().unwrap();
        let store = SessionStore::new(dir.path());
        let manifests = SessionManifestStore::from_store(&store);
        let mut options = CheckpointOptions::new(dir.path(), "ws", manifests.clone());
        options.create_checkpoint = Some(Arc::new(|request: CheckpointRequest| {
            Ok(Some(CheckpointEntry {
                git_ref: "not-a-git-object".into(),
                created_at: 1,
                run_count: request.run_count,
                kind: Some(CheckpointKind::Commit),
            }))
        }));
        let config = AgentConfig {
            model: Some(Arc::new(Reply(false))),
            hooks: Some(checkpoint_hooks(options)),
            ..config_with_workspace(false, dir.path())
        };
        let mut session = ManagedSession::create(store.clone(), "ws", config).unwrap();
        session.run("first").await.unwrap();
        let before = session.agent().messages().to_vec();
        assert!(session.restore_checkpoint(1, true).is_err());
        assert_eq!(session.agent().messages(), before.as_slice());
        assert_eq!(store.load("ws").unwrap(), before);
    }
}

/// The run finished, but its history could not be saved. Inspect `result`
/// for the original status (including provider failures and aborts).
#[derive(Debug, Error)]
#[error("could not save session history: {source}")]
pub struct SessionSaveError {
    pub source: io::Error,
    pub result: Box<AgentRunResult>,
}

/// An agent whose full transcript is saved after each run. Use one writer per
/// session ID: independently resumed agents do not merge concurrent changes.
///
/// The session also owns a [`SessionManifest`]: the durable runtime record with
/// the owning PID, the current status, and the checkpoint history. A manifest
/// left non-terminal by a crashed process is reconciled to `failed` when the
/// session is resumed (see [`ManagedSession::reconcile_stale_sessions`]).
pub struct ManagedSession {
    id: String,
    agent: Agent,
    store: SessionStore,
    live: SessionLiveHistory,
    manifests: SessionManifestStore,
}

/// Runtime identity recorded in the manifest; the transcript does not carry it.
#[derive(Clone, Default)]
struct SessionIdentity {
    provider: Option<String>,
    model: Option<String>,
    cwd: Option<PathBuf>,
}

impl SessionIdentity {
    fn from_config(config: &AgentConfig) -> Self {
        let non_empty = |value: &str| Some(value.to_owned()).filter(|value| !value.is_empty());
        Self {
            provider: non_empty(&config.provider_id),
            model: non_empty(&config.model_id),
            cwd: config.cwd.clone(),
        }
    }
}

fn now_millis() -> u64 {
    crate::types::now_millis()
}

impl ManagedSession {
    fn agent_for(id: &str, mut config: AgentConfig) -> Result<Agent, AgentError> {
        config.session_id = Some(id.to_owned());
        config.conversation_id.get_or_insert_with(|| id.to_owned());
        Agent::new(config)
    }

    fn attach(store: SessionStore, id: String, mut agent: Agent) -> Self {
        let live = SessionLiveHistory::attach(&mut agent);
        let manifests = SessionManifestStore::from_store(&store);
        Self {
            agent,
            store,
            id,
            live,
            manifests,
        }
    }

    fn fresh_manifest(
        id: &str,
        identity: &SessionIdentity,
        status: SessionStatus,
    ) -> SessionManifest {
        let now = now_millis();
        SessionManifest {
            version: 1,
            session_id: id.to_owned(),
            pid: std::process::id(),
            started_at: now,
            ended_at: None,
            exit_code: None,
            status,
            status_lock: 0,
            provider: identity.provider.clone(),
            model: identity.model.clone(),
            cwd: identity.cwd.clone(),
            workspace_root: identity.cwd.clone(),
            messages_path: Some(format!("session-{id}.json")),
            metadata: Map::new(),
            updated_at: now,
        }
    }

    /// Claim the session for this process: mark it running, clear a previous
    /// terminal result, and create the manifest when an older session predates
    /// manifests.
    fn claim(&self, identity: &SessionIdentity) -> io::Result<()> {
        let Some(mut manifest) = self.manifests.read(&self.id)? else {
            return self
                .manifests
                .create(Self::fresh_manifest(
                    &self.id,
                    identity,
                    SessionStatus::Running,
                ))
                .map(|_| ());
        };
        manifest.status = SessionStatus::Running;
        manifest.pid = std::process::id();
        manifest.ended_at = None;
        manifest.exit_code = None;
        manifest.status_lock += 1;
        manifest.updated_at = now_millis();
        if manifest.provider.is_none() {
            manifest.provider = identity.provider.clone();
        }
        if manifest.model.is_none() {
            manifest.model = identity.model.clone();
        }
        if manifest.workspace_root.is_none() {
            manifest.workspace_root = identity.cwd.clone();
        }
        self.manifests.write(&manifest)
    }

    /// Create a new empty session without overwriting an existing one.
    pub fn create(
        store: SessionStore,
        id: impl Into<String>,
        config: AgentConfig,
    ) -> Result<Self, ManagedSessionError> {
        let id = id.into();
        let identity = SessionIdentity::from_config(&config);
        let agent = Self::agent_for(&id, config)?;
        store.create(&id)?;
        let session = Self::attach(store, id, agent);
        session.manifests.create(Self::fresh_manifest(
            &session.id,
            &identity,
            SessionStatus::Idle,
        ))?;
        Ok(session)
    }

    /// Restore the transcript, propagating missing or malformed session errors.
    ///
    /// Stale sessions left running by a process that is gone are reconciled to
    /// `failed` first, so a crashed run never looks alive; this session then
    /// claims the manifest for the current process.
    pub fn resume(
        store: SessionStore,
        id: impl Into<String>,
        config: AgentConfig,
    ) -> Result<Self, ManagedSessionError> {
        let id = id.into();
        let identity = SessionIdentity::from_config(&config);
        let mut agent = Self::agent_for(&id, config)?;
        agent.restore(store.load(&id)?);
        let session = Self::attach(store, id, agent);
        let _ = session.manifests.reconcile_stale(STALE_RECOVERY_SCAN);
        session.claim(&identity)?;
        Ok(session)
    }

    /// Cline's `reconcileDeadRunningSession` for a whole store: sessions left
    /// non-terminal by a dead process become `failed` and are reported.
    pub fn reconcile_stale_sessions(
        store: &SessionStore,
        limit: usize,
    ) -> io::Result<Vec<StaleSession>> {
        SessionManifestStore::from_store(store).reconcile_stale(limit)
    }

    pub fn id(&self) -> &str {
        &self.id
    }

    pub fn agent(&self) -> &Agent {
        &self.agent
    }

    pub fn live_history(&self) -> SessionLiveHistory {
        self.live.clone()
    }

    /// Cline `readLiveMessages`: the resident conversation is authoritative
    /// because the stored transcript only catches up when a run finishes, so a
    /// mid-run or aborted read would otherwise miss the in-flight exchange.
    /// Falls back to the stored transcript when the live view is empty.
    pub fn read_live_messages(&self) -> io::Result<Vec<AgentMessage>> {
        let live = self.live.messages();
        if !live.is_empty() {
            return Ok(live);
        }
        self.store.read_messages(&self.id)
    }

    /// Save the current history, e.g. to retry a failed save without rerunning tools.
    pub fn save(&self) -> io::Result<()> {
        self.store.save(&self.id, self.agent.messages())
    }

    /// The durable runtime record of this session.
    pub fn manifest(&self) -> io::Result<Option<SessionManifest>> {
        self.manifests.read(&self.id)
    }

    /// Cline `readMessages` for the checkpoint history stored in the manifest.
    pub fn checkpoint_history(&self) -> io::Result<Vec<super::CheckpointEntry>> {
        Ok(self
            .manifest()?
            .map(|manifest| read_checkpoint_history(&manifest.metadata))
            .unwrap_or_default())
    }

    /// Mark the session running, clearing a previous terminal result. Manifest
    /// writes are best effort: the transcript stays authoritative.
    fn mark_running(&self) {
        let _ = (|| -> io::Result<()> {
            let Some(mut manifest) = self.manifests.read(&self.id)? else {
                return Ok(());
            };
            manifest.status = SessionStatus::Running;
            manifest.pid = std::process::id();
            manifest.ended_at = None;
            manifest.exit_code = None;
            manifest.status_lock += 1;
            manifest.updated_at = now_millis();
            self.manifests.write(&manifest)
        })();
    }

    /// Record the terminal (or idle) status of a finished run with the manifest
    /// status lock, retrying when another writer wins the race.
    fn record_run_status(&self, status: AgentRunStatus) {
        let (session_status, exit_code) = match status {
            // A managed session accepts further turns, so a normal result is
            // `idle` rather than a terminal `completed`.
            AgentRunStatus::Completed => (SessionStatus::Idle, None),
            AgentRunStatus::Aborted => (SessionStatus::Cancelled, Some(1)),
            AgentRunStatus::Failed => (SessionStatus::Failed, Some(1)),
            AgentRunStatus::Idle | AgentRunStatus::Running => (SessionStatus::Running, None),
        };
        if session_status == SessionStatus::Running {
            return;
        }
        let _ = (|| -> io::Result<()> {
            for _ in 0..MAX_STATUS_ATTEMPTS {
                let Some(manifest) = self.manifests.read(&self.id)? else {
                    return Ok(());
                };
                let mut change = SessionStatusChange::new(session_status)
                    .with_ended_at(now_millis())
                    .with_metadata(manifest.metadata.clone());
                if let Some(code) = exit_code {
                    change = change.with_exit_code(code);
                }
                if self
                    .manifests
                    .update(&self.id, manifest.status_lock, change)?
                    .updated
                {
                    return Ok(());
                }
            }
            Ok(())
        })();
    }

    /// Cline's checkpoint restore for the conversation and, optionally, the
    /// workspace: rewind to the checkpoint recorded for `run_count`, dropping
    /// every later checkpoint from the manifest.
    ///
    /// The workspace is restored before the transcript, so a refused workspace
    /// restore (for example a moved `HEAD`) leaves the conversation untouched.
    pub fn restore_checkpoint(
        &mut self,
        run_count: usize,
        restore_workspace: bool,
    ) -> Result<Vec<AgentMessage>, CheckpointRestoreError> {
        let manifest = self
            .manifests
            .read(&self.id)?
            .ok_or_else(|| CheckpointRestoreError::MissingManifest(self.id.clone()))?;
        let checkpoint =
            find_checkpoint_for_run(&read_checkpoint_history(&manifest.metadata), run_count)
                .ok_or(CheckpointRestoreError::MissingCheckpoint(run_count))?;
        let messages = trim_messages_to_checkpoint(self.agent.messages(), run_count)?;
        if restore_workspace {
            let cwd = manifest
                .workspace_root
                .clone()
                .or_else(|| manifest.cwd.clone())
                .ok_or_else(|| CheckpointRestoreError::MissingWorkspace(self.id.clone()))?;
            super::checkpoint_git::apply_checkpoint_to_worktree(
                &cwd,
                &checkpoint.git_ref,
                checkpoint.kind.unwrap_or(CheckpointKind::Stash),
            )?;
        }
        self.agent.restore(messages.clone());
        self.save()?;
        let mut metadata = manifest.metadata.clone();
        match restored_checkpoint_metadata(&manifest.metadata, run_count) {
            Some(restored) => {
                // Snapshots after the restore point are unreachable from the
                // conversation now, so their refs are dropped as well.
                if let Some(cwd) = manifest.workspace_root.as_ref().or(manifest.cwd.as_ref()) {
                    let _ = super::retain_checkpoint_refs(cwd, &self.id, &restored.history);
                }
                metadata.insert(
                    "checkpoint".into(),
                    serde_json::to_value(restored).map_err(io::Error::other)?,
                );
            }
            None => {
                metadata.remove("checkpoint");
            }
        }
        let mut restored_manifest = manifest;
        restored_manifest.metadata = metadata;
        restored_manifest.status_lock += 1;
        restored_manifest.updated_at = now_millis();
        let _ = self.manifests.write(&restored_manifest);
        Ok(messages)
    }

    /// `Ok` means persistence succeeded, not necessarily that the agent completed successfully.
    pub async fn run(
        &mut self,
        input: impl Into<AgentRunInput>,
    ) -> Result<AgentRunResult, SessionSaveError> {
        self.mark_running();
        let result = self.agent.run(input).await;
        let saved = self.save();
        self.record_run_status(result.status);
        match saved {
            Ok(()) => Ok(result),
            Err(source) => Err(SessionSaveError {
                source,
                result: Box::new(result),
            }),
        }
    }
}

/// How many manifests `resume` scans while reconciling crashed sessions.
const STALE_RECOVERY_SCAN: usize = 200;

/// A checkpoint restore could not be applied.
#[derive(Debug, Error)]
pub enum CheckpointRestoreError {
    #[error(transparent)]
    Store(#[from] io::Error),
    #[error(transparent)]
    Messages(#[from] CheckpointError),
    #[error("session {0} has no manifest to read checkpoints from")]
    MissingManifest(String),
    #[error("no checkpoint recorded at or before run {0}")]
    MissingCheckpoint(usize),
    #[error("session {0} has no workspace directory to restore")]
    MissingWorkspace(String),
}
