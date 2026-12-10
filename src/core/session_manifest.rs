//! Session manifests and stale-session reconciliation.
//!
//! Modeled on Cline's `session/models/session-manifest.ts` and
//! `services/persistence-service.ts` (`reconcileDeadRunningSession`). The
//! manifest is the durable runtime record next to a transcript: it holds the
//! owning process ID, the session status and its optimistic status lock, and
//! the checkpoint metadata that turn snapshots append to.
use crate::core::SessionStore;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::{
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};
use tempfile::NamedTempFile;

/// Cline's `STALE_REASON` / `STALE_SOURCE` constants.
pub const STALE_REASON: &str = "failed_external_process_exit";
pub const STALE_SOURCE: &str = "stale_session_reconciler";
/// Cline's `OCC_MAX_RETRIES` for optimistic status updates.
pub const MAX_STATUS_ATTEMPTS: usize = 5;

/// Cline's `SESSION_STATUS_VALUES`, minus the fields this SDK does not model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SessionStatus {
    /// Available for input and not executing a turn.
    Idle,
    /// A turn is executing.
    Running,
    /// Work is queued or waiting for a handoff.
    Pending,
    /// The session reached a normal terminal result.
    Completed,
    /// The session terminated because of an execution or setup failure.
    Failed,
    /// The session was intentionally stopped or aborted.
    Cancelled,
}

impl SessionStatus {
    /// Cline's `isNonTerminalSessionStatus`: only these can be reconciled.
    pub fn is_terminal(self) -> bool {
        !matches!(self, Self::Idle | Self::Running | Self::Pending)
    }
}

/// The durable runtime record of one session. Timestamps are Unix epoch
/// milliseconds. Cline stores ISO strings; this SDK format is its own.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionManifest {
    pub version: u32,
    pub session_id: String,
    pub pid: u32,
    pub started_at: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ended_at: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit_code: Option<i32>,
    pub status: SessionStatus,
    /// Optimistic concurrency token: every accepted update increases it.
    pub status_lock: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwd: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workspace_root: Option<PathBuf>,
    /// File name of the transcript published by `SessionStore`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub messages_path: Option<String>,
    /// Session metadata; `checkpoint` holds the turn snapshots.
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub metadata: Map<String, Value>,
    pub updated_at: u64,
}

impl SessionManifest {
    pub fn is_terminal(&self) -> bool {
        self.status.is_terminal()
    }
}

/// The fields an accepted update may change; `None` leaves a field alone.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SessionStatusChange {
    pub status: Option<SessionStatus>,
    pub ended_at: Option<u64>,
    pub exit_code: Option<i32>,
    /// Replaces the manifest metadata when set.
    pub metadata: Option<Map<String, Value>>,
}

impl SessionStatusChange {
    pub fn new(status: SessionStatus) -> Self {
        Self {
            status: Some(status),
            ..Default::default()
        }
    }

    pub fn with_ended_at(mut self, ended_at: u64) -> Self {
        self.ended_at = Some(ended_at);
        self
    }

    pub fn with_exit_code(mut self, exit_code: i32) -> Self {
        self.exit_code = Some(exit_code);
        self
    }

    pub fn with_metadata(mut self, metadata: Map<String, Value>) -> Self {
        self.metadata = Some(metadata);
        self
    }
}

/// Result of an optimistic update, mirroring Cline's `{ updated, statusLock }`.
#[derive(Debug, Clone, PartialEq)]
pub struct StatusUpdate {
    pub updated: bool,
    pub status_lock: u64,
    /// The manifest after the update, or the current one when it lost the race.
    pub manifest: Option<SessionManifest>,
}

/// A session left non-terminal by a process that is gone.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StaleSession {
    pub session_id: String,
    pub pid: u32,
    pub detected_at: u64,
}

/// One manifest per session, backed by files or a configured persistence adapter.
#[derive(Debug, Clone)]
pub struct SessionManifestStore {
    root: PathBuf,
    persistence: Option<std::sync::Arc<dyn super::SessionPersistenceAdapter>>,
}

impl SessionManifestStore {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            persistence: None,
        }
    }

    /// Share the directory of an existing transcript store.
    pub fn from_store(store: &SessionStore) -> Self {
        Self {
            root: store.root().to_owned(),
            persistence: store.persistence.clone(),
        }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Path used by the file backend. Custom adapters need not use this path.
    pub fn path(&self, id: &str) -> io::Result<PathBuf> {
        super::session_store::validate_session_id(id)?;
        Ok(self.root.join(format!("session-{id}.manifest.json")))
    }

    fn sync_dir(&self) -> io::Result<()> {
        #[cfg(unix)]
        fs::File::open(&self.root)?.sync_all()?;
        Ok(())
    }

    /// Write through a temporary file in the same directory, fsync it, publish
    /// it atomically, then fsync the directory, like `SessionStore::write`.
    fn publish(&self, manifest: &SessionManifest, exclusive: bool) -> io::Result<()> {
        let path = self.path(&manifest.session_id)?;
        fs::create_dir_all(&self.root)?;
        let mut tmp = NamedTempFile::new_in(&self.root)?;
        {
            let mut writer = io::BufWriter::new(tmp.as_file_mut());
            serde_json::to_writer(&mut writer, manifest)?;
            writer.write_all(b"\n")?;
            writer.flush()?;
        }
        tmp.as_file().sync_all()?;
        if exclusive {
            tmp.persist_noclobber(path)?;
        } else {
            tmp.persist(path)?;
        }
        self.sync_dir()
    }

    /// Read one manifest; `None` means the file is absent, malformed JSON is
    /// `InvalidData`, and symlinks or other non-regular files are rejected.
    pub fn read(&self, id: &str) -> io::Result<Option<SessionManifest>> {
        let path = self.path(id)?;
        if let Some(adapter) = &self.persistence {
            return adapter.read(id);
        }
        let metadata = match fs::symlink_metadata(&path) {
            Ok(metadata) => metadata,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e),
        };
        if !metadata.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "not a regular session manifest",
            ));
        }
        let file = fs::File::open(&path)?;
        let manifest = serde_json::from_reader(io::BufReader::new(file))
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        Ok(Some(manifest))
    }

    /// Atomically publish a manifest and fsync the directory.
    ///
    /// Concurrent writers from *different* processes are last-writer-wins, just
    /// like the transcript store; `update` relies on the status lock instead.
    pub fn write(&self, manifest: &SessionManifest) -> io::Result<()> {
        if let Some(adapter) = &self.persistence {
            super::session_store::validate_session_id(&manifest.session_id)?;
            return adapter.write(manifest);
        }
        self.publish(manifest, false)
    }

    /// Publish the first manifest for a session; `AlreadyExists` if one exists.
    pub fn create(&self, mut manifest: SessionManifest) -> io::Result<SessionManifest> {
        if manifest.version != 1 {
            manifest.version = 1;
        }
        if let Some(adapter) = &self.persistence {
            super::session_store::validate_session_id(&manifest.session_id)?;
            adapter.create(&manifest)?;
        } else {
            self.publish(&manifest, true)?;
        }
        Ok(manifest)
    }

    /// Optimistic update: applies only when `expected_status_lock` matches, then
    /// stores `expected_status_lock + 1`, like Cline's `updateSession`.
    pub fn update(
        &self,
        id: &str,
        expected_status_lock: u64,
        change: SessionStatusChange,
    ) -> io::Result<StatusUpdate> {
        let Some(mut manifest) = self.read(id)? else {
            return Ok(StatusUpdate {
                updated: false,
                status_lock: 0,
                manifest: None,
            });
        };
        if manifest.status_lock != expected_status_lock {
            return Ok(StatusUpdate {
                updated: false,
                status_lock: manifest.status_lock,
                manifest: Some(manifest),
            });
        }
        if let Some(status) = change.status {
            manifest.status = status;
        }
        if let Some(ended_at) = change.ended_at {
            manifest.ended_at = Some(ended_at);
        }
        if let Some(exit_code) = change.exit_code {
            manifest.exit_code = Some(exit_code);
        }
        if let Some(metadata) = change.metadata {
            manifest.metadata = metadata;
        }
        manifest.status_lock = expected_status_lock.saturating_add(1);
        manifest.updated_at = now_millis();
        if let Some(adapter) = &self.persistence {
            if !adapter.compare_exchange(expected_status_lock, &manifest)? {
                let latest = self.read(id)?;
                return Ok(StatusUpdate {
                    updated: false,
                    status_lock: latest.as_ref().map_or(0, |m| m.status_lock),
                    manifest: latest,
                });
            }
        } else {
            self.write(&manifest)?;
        }
        Ok(StatusUpdate {
            updated: true,
            status_lock: manifest.status_lock,
            manifest: Some(manifest),
        })
    }

    /// Remove a manifest; missing files are not an error, so callers can retry.
    pub fn delete(&self, id: &str) -> io::Result<()> {
        if let Some(adapter) = &self.persistence {
            super::session_store::validate_session_id(id)?;
            return adapter.delete(id);
        }
        match fs::remove_file(self.path(id)?) {
            Ok(()) => self.sync_dir(),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(e),
        }
    }

    /// Every manifest in the backend, sorted by session ID.
    ///
    /// Only `session-{id}.manifest.json` files with a valid ID are considered,
    /// so transcripts, compaction sidecars and temporary files stay invisible. A
    /// malformed manifest is an error rather than a silently skipped session.
    pub fn list(&self) -> io::Result<Vec<SessionManifest>> {
        if let Some(adapter) = &self.persistence {
            let mut manifests = adapter.list()?;
            manifests.sort_by(|a, b| a.session_id.cmp(&b.session_id));
            return Ok(manifests);
        }
        let entries = match fs::read_dir(&self.root) {
            Ok(entries) => entries,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(vec![]),
            Err(e) => return Err(e),
        };
        let mut manifests = Vec::new();
        for entry in entries {
            let entry = entry?;
            let name = entry.file_name();
            let id = name
                .to_str()
                .and_then(|s| s.strip_prefix("session-"))
                .and_then(|s| s.strip_suffix(".manifest.json"));
            let Some(id) = id else { continue };
            if super::session_store::validate_session_id(id).is_err() {
                continue;
            }
            if !entry.file_type()?.is_file() {
                continue;
            }
            if let Some(manifest) = self.read(id)? {
                manifests.push(manifest);
            }
        }
        manifests.sort_by(|a, b| a.session_id.cmp(&b.session_id));
        Ok(manifests)
    }

    /// Cline's `reconcileDeadRunningSession` over every manifest: a
    /// non-terminal session whose PID is gone becomes `failed` with
    /// `terminal_marker` metadata, and one hook-log line is appended.
    pub fn reconcile_stale(&self, limit: usize) -> io::Result<Vec<StaleSession>> {
        if limit == 0 {
            return Ok(vec![]);
        }
        let mut stale = Vec::new();
        let candidates = self.list()?;
        for (scanned, candidate) in candidates
            .into_iter()
            .filter(|m| !m.is_terminal())
            .enumerate()
        {
            if scanned == limit {
                break;
            }
            if is_pid_alive(candidate.pid) {
                continue;
            }
            if let Some(session) = self.reconcile_one(&candidate.session_id)? {
                stale.push(session);
            }
        }
        Ok(stale)
    }

    /// Retry one dead session under the optimistic lock until an attempt lands.
    fn reconcile_one(&self, session_id: &str) -> io::Result<Option<StaleSession>> {
        let detected_at = now_millis();
        for _ in 0..MAX_STATUS_ATTEMPTS {
            let Some(latest) = self.read(session_id)? else {
                return Ok(None);
            };
            if latest.is_terminal() {
                return Ok(None);
            }
            let mut metadata = latest.metadata.clone();
            metadata.insert("terminal_marker".into(), Value::from(STALE_REASON));
            metadata.insert("terminal_marker_at".into(), Value::from(detected_at));
            metadata.insert("terminal_marker_pid".into(), Value::from(latest.pid));
            metadata.insert("terminal_marker_source".into(), Value::from(STALE_SOURCE));
            let change = SessionStatusChange::new(SessionStatus::Failed)
                .with_ended_at(detected_at)
                .with_exit_code(1)
                .with_metadata(metadata);
            if !self.update(session_id, latest.status_lock, change)?.updated {
                continue;
            }
            let session = StaleSession {
                session_id: session_id.to_owned(),
                pid: latest.pid,
                detected_at,
            };
            self.append_stale_log(&session)?;
            return Ok(Some(session));
        }
        Ok(None)
    }

    /// Append Cline's stale-session hook log line to `hooks.jsonl`.
    pub fn append_stale_log(&self, stale: &StaleSession) -> io::Result<()> {
        let entry = serde_json::json!({
            "ts": stale.detected_at,
            "hookName": "session_shutdown",
            "reason": STALE_REASON,
            "sessionId": stale.session_id,
            "pid": stale.pid,
            "source": STALE_SOURCE,
        });
        let mut line = serde_json::to_string(&entry)?;
        line.push('\n');
        fs::create_dir_all(&self.root)?;
        let mut file = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.root.join("hooks.jsonl"))?;
        file.write_all(line.as_bytes())?;
        file.sync_all()
    }
}

/// Unix epoch milliseconds.
fn now_millis() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_millis() as u64)
        .unwrap_or_default()
}

/// Whether `pid` still exists. `EPERM` counts as alive, as in Cline; PID 0 is
/// never a probeable process.
///
/// Non-unix targets cannot probe for a process, so every PID is assumed alive:
/// reporting a live session as stale would fabricate a failure.
pub fn is_pid_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    #[cfg(unix)]
    {
        use nix::{errno::Errno, sys::signal::kill, unistd::Pid};
        let Ok(raw) = i32::try_from(pid) else {
            return false;
        };
        match kill(Pid::from_raw(raw), None) {
            Ok(()) | Err(Errno::EPERM) => true,
            Err(_) => false,
        }
    }
    #[cfg(not(unix))]
    {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn manifest(id: &str, pid: u32, status: SessionStatus) -> SessionManifest {
        SessionManifest {
            version: 1,
            session_id: id.to_owned(),
            pid,
            started_at: 1_000,
            ended_at: None,
            exit_code: None,
            status,
            status_lock: 0,
            provider: Some("openai".into()),
            model: Some("gpt".into()),
            cwd: None,
            workspace_root: None,
            messages_path: Some(format!("session-{id}.json")),
            metadata: Map::new(),
            updated_at: 1_000,
        }
    }

    /// A PID that surely belongs to no live process on this host.
    const DEAD_PID: u32 = 999_999_999;

    fn store(dir: &tempfile::TempDir) -> SessionManifestStore {
        SessionManifestStore::new(dir.path())
    }

    #[test]
    fn round_trips_manifests() {
        let dir = tempfile::tempdir().unwrap();
        let s = store(&dir);
        assert!(s.list().unwrap().is_empty());
        assert!(s.read("a").unwrap().is_none());

        let created = s
            .create(manifest("a", std::process::id(), SessionStatus::Idle))
            .unwrap();
        assert_eq!(
            created,
            manifest("a", std::process::id(), SessionStatus::Idle)
        );
        assert!(s.path("a").unwrap().exists());
        assert_eq!(s.read("a").unwrap(), Some(created.clone()));

        let mut next = created.clone();
        next.status = SessionStatus::Running;
        s.write(&next).unwrap();
        let stored = s.read("a").unwrap().unwrap();
        assert_eq!(stored, next);

        assert_eq!(s.list().unwrap(), [stored]);

        s.delete("a").unwrap();
        assert!(s.read("a").unwrap().is_none());
        s.delete("a").unwrap();
        assert!(s.list().unwrap().is_empty());
    }

    #[test]
    fn create_is_exclusive_and_forces_version_one() {
        let dir = tempfile::tempdir().unwrap();
        let s = store(&dir);
        let mut stale = manifest("a", 1, SessionStatus::Idle);
        stale.version = 7;
        let created = s.create(stale).unwrap();
        assert_eq!(created.version, 1);
        assert_eq!(
            s.create(manifest("a", 1, SessionStatus::Idle))
                .unwrap_err()
                .kind(),
            io::ErrorKind::AlreadyExists
        );
        assert_eq!(s.list().unwrap(), [created]);
    }

    #[test]
    fn malformed_manifest_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let s = store(&dir);
        fs::write(s.path("bad").unwrap(), "{not json").unwrap();
        assert_eq!(
            s.read("bad").unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        assert_eq!(s.list().unwrap_err().kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn list_ignores_other_files_and_sorts_ids() {
        let dir = tempfile::tempdir().unwrap();
        let s = store(&dir);
        s.create(manifest("z", 1, SessionStatus::Idle)).unwrap();
        s.create(manifest("a", 2, SessionStatus::Idle)).unwrap();
        for name in [
            "session-x.json",
            "session-x.compaction.json",
            "stray.json",
            "notes.txt",
        ] {
            fs::write(dir.path().join(name), "{}").unwrap();
        }
        let ids: Vec<_> = s
            .list()
            .unwrap()
            .into_iter()
            .map(|m| m.session_id)
            .collect();
        assert_eq!(ids, ["a", "z"]);
    }

    #[test]
    fn pid_liveness_probe() {
        assert!(is_pid_alive(std::process::id()));
        assert!(!is_pid_alive(0));
        if cfg!(unix) {
            let mut child = std::process::Command::new("sh")
                .args(["-c", "exit 0"])
                .spawn()
                .unwrap();
            let pid = child.id();
            child.wait().unwrap();
            assert!(!is_pid_alive(pid));
        }
    }

    #[test]
    fn reconcile_flips_dead_sessions_only() {
        let dir = tempfile::tempdir().unwrap();
        let s = store(&dir);
        let dead = s
            .create(manifest("dead", DEAD_PID, SessionStatus::Running))
            .unwrap();
        let live = s
            .create(manifest("live", std::process::id(), SessionStatus::Running))
            .unwrap();
        let done = s
            .create(manifest("done", DEAD_PID, SessionStatus::Completed))
            .unwrap();

        let stale = s.reconcile_stale(10).unwrap();
        assert_eq!(stale.len(), 1);
        assert_eq!(stale[0].session_id, "dead");
        assert_eq!(stale[0].pid, DEAD_PID);
        assert!(stale[0].detected_at > 0);

        let reconciled = s.read("dead").unwrap().unwrap();
        assert_eq!(reconciled.status, SessionStatus::Failed);
        assert_eq!(reconciled.status_lock, 1);
        assert_eq!(reconciled.exit_code, Some(1));
        assert_eq!(reconciled.ended_at, Some(stale[0].detected_at));
        assert_eq!(
            reconciled.metadata.get("terminal_marker"),
            Some(&Value::from(STALE_REASON))
        );
        assert_eq!(
            reconciled.metadata.get("terminal_marker_at"),
            Some(&Value::from(stale[0].detected_at))
        );
        assert_eq!(
            reconciled.metadata.get("terminal_marker_pid"),
            Some(&Value::from(DEAD_PID))
        );
        assert_eq!(
            reconciled.metadata.get("terminal_marker_source"),
            Some(&Value::from(STALE_SOURCE))
        );

        assert_eq!(s.read("live").unwrap(), Some(live));
        assert_eq!(s.read("done").unwrap(), Some(done));

        let log = fs::read_to_string(dir.path().join("hooks.jsonl")).unwrap();
        let lines: Vec<&str> = log.lines().collect();
        assert_eq!(lines.len(), 1);
        let entry: Value = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(entry["ts"], Value::from(stale[0].detected_at));
        assert_eq!(entry["hookName"], Value::from("session_shutdown"));
        assert_eq!(entry["reason"], Value::from(STALE_REASON));
        assert_eq!(entry["sessionId"], Value::from("dead"));
        assert_eq!(entry["pid"], Value::from(DEAD_PID));
        assert_eq!(entry["source"], Value::from(STALE_SOURCE));

        // A second scan finds nothing: the dead session is terminal now.
        assert!(s.reconcile_stale(10).unwrap().is_empty());
        assert_eq!(
            fs::read_to_string(dir.path().join("hooks.jsonl"))
                .unwrap()
                .lines()
                .count(),
            1
        );
        let _ = dead;
    }

    #[test]
    fn reconcile_honours_zero_limit_and_missing_root() {
        let dir = tempfile::tempdir().unwrap();
        let s = store(&dir);
        s.create(manifest("dead", DEAD_PID, SessionStatus::Running))
            .unwrap();
        assert!(s.reconcile_stale(0).unwrap().is_empty());
        assert_eq!(s.list().unwrap().len(), 1);

        let empty = SessionManifestStore::new(dir.path().join("absent"));
        assert!(empty.reconcile_stale(5).unwrap().is_empty());
        assert!(empty.list().unwrap().is_empty());
        assert!(empty.read("a").unwrap().is_none());
        empty.delete("a").unwrap();
    }

    #[test]
    fn update_uses_the_optimistic_lock() {
        let dir = tempfile::tempdir().unwrap();
        let s = store(&dir);
        let mut initial = manifest("a", 1, SessionStatus::Running);
        initial
            .metadata
            .insert("title".into(), Value::from("first"));
        s.create(initial).unwrap();

        let mut replacement = Map::new();
        replacement.insert("title".into(), Value::from("second"));
        let update = s
            .update(
                "a",
                0,
                SessionStatusChange::new(SessionStatus::Failed)
                    .with_ended_at(2_000)
                    .with_exit_code(1)
                    .with_metadata(replacement.clone()),
            )
            .unwrap();
        assert!(update.updated);
        assert_eq!(update.status_lock, 1);
        let stored = update.manifest.clone().unwrap();
        assert_eq!(stored.status, SessionStatus::Failed);
        assert_eq!(stored.ended_at, Some(2_000));
        assert_eq!(stored.exit_code, Some(1));
        assert_eq!(stored.metadata, replacement);
        assert_eq!(s.read("a").unwrap(), Some(stored.clone()));

        let stale = s
            .update("a", 0, SessionStatusChange::new(SessionStatus::Idle))
            .unwrap();
        assert!(!stale.updated);
        assert_eq!(stale.status_lock, 1);
        assert_eq!(stale.manifest, Some(stored.clone()));
        assert_eq!(s.read("a").unwrap(), Some(stored));

        let missing = s
            .update("nope", 0, SessionStatusChange::new(SessionStatus::Idle))
            .unwrap();
        assert!(!missing.updated);
        assert_eq!(missing.status_lock, 0);
        assert_eq!(missing.manifest, None);
    }
}
