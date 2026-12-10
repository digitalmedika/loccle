use super::{SessionManifest, SessionPersistenceAdapter, session_store::validate_session_id};
use rusqlite::{Connection, Error, ErrorCode, OptionalExtension, params};
use std::{io, path::Path, sync::Mutex, time::Duration};

/// SQLite session records. Transcripts, compaction, and checkpoint artifacts
/// remain files, as with Cline's local SQLite adapter.
#[derive(Debug)]
pub struct SqliteSessionPersistence {
    db: Mutex<Connection>,
}

fn sql_error(error: Error) -> io::Error {
    io::Error::other(error)
}

fn decode(json: &str) -> io::Result<SessionManifest> {
    serde_json::from_str(json).map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))
}

impl SqliteSessionPersistence {
    /// Open or create a database. Its parent directory must already exist.
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let db = Connection::open(path).map_err(sql_error)?;
        db.busy_timeout(Duration::from_secs(5)).map_err(sql_error)?;
        db.execute_batch(
            "CREATE TABLE IF NOT EXISTS loccle_session_records (
                session_id TEXT PRIMARY KEY NOT NULL,
                status_lock TEXT NOT NULL,
                manifest TEXT NOT NULL
            );",
        )
        .map_err(sql_error)?;
        Ok(Self { db: Mutex::new(db) })
    }

    fn connection(&self) -> io::Result<std::sync::MutexGuard<'_, Connection>> {
        self.db
            .lock()
            .map_err(|_| io::Error::other("SQLite session lock poisoned"))
    }
}

impl SessionPersistenceAdapter for SqliteSessionPersistence {
    fn read(&self, id: &str) -> io::Result<Option<SessionManifest>> {
        validate_session_id(id)?;
        let record: Option<String> = self
            .connection()?
            .query_row(
                "SELECT manifest FROM loccle_session_records WHERE session_id = ?1",
                [id],
                |row| row.get(0),
            )
            .optional()
            .map_err(sql_error)?;
        record.as_deref().map(decode).transpose()
    }

    fn list(&self) -> io::Result<Vec<SessionManifest>> {
        let db = self.connection()?;
        let mut statement = db
            .prepare("SELECT manifest FROM loccle_session_records ORDER BY session_id")
            .map_err(sql_error)?;
        let rows = statement
            .query_map([], |row| row.get::<_, String>(0))
            .map_err(sql_error)?;
        rows.map(|row| decode(&row.map_err(sql_error)?)).collect()
    }

    fn create(&self, manifest: &SessionManifest) -> io::Result<()> {
        validate_session_id(&manifest.session_id)?;
        let json = serde_json::to_string(manifest)?;
        self.connection()?.execute(
            "INSERT INTO loccle_session_records (session_id, status_lock, manifest) VALUES (?1, ?2, ?3)",
            params![manifest.session_id, manifest.status_lock.to_string(), json],
        ).map_err(|error| match error.sqlite_error_code() {
            Some(ErrorCode::ConstraintViolation) => io::Error::new(io::ErrorKind::AlreadyExists, error),
            _ => sql_error(error),
        })?;
        Ok(())
    }

    fn write(&self, manifest: &SessionManifest) -> io::Result<()> {
        validate_session_id(&manifest.session_id)?;
        let json = serde_json::to_string(manifest)?;
        self.connection()?.execute(
            "INSERT INTO loccle_session_records (session_id, status_lock, manifest) VALUES (?1, ?2, ?3)
             ON CONFLICT(session_id) DO UPDATE SET status_lock = excluded.status_lock, manifest = excluded.manifest",
            params![manifest.session_id, manifest.status_lock.to_string(), json],
        ).map_err(sql_error)?;
        Ok(())
    }

    fn compare_exchange(
        &self,
        expected_status_lock: u64,
        manifest: &SessionManifest,
    ) -> io::Result<bool> {
        validate_session_id(&manifest.session_id)?;
        let json = serde_json::to_string(manifest)?;
        let changed = self
            .connection()?
            .execute(
                "UPDATE loccle_session_records SET status_lock = ?2, manifest = ?3
             WHERE session_id = ?1 AND status_lock = ?4",
                params![
                    manifest.session_id,
                    manifest.status_lock.to_string(),
                    json,
                    expected_status_lock.to_string()
                ],
            )
            .map_err(sql_error)?;
        Ok(changed == 1)
    }

    fn delete(&self, id: &str) -> io::Result<()> {
        validate_session_id(id)?;
        self.connection()?
            .execute(
                "DELETE FROM loccle_session_records WHERE session_id = ?1",
                [id],
            )
            .map_err(sql_error)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        AgentConfig,
        core::{
            ManagedSession, SessionManifestStore, SessionStatus, SessionStatusChange, SessionStore,
        },
    };

    #[test]
    fn records_persist_and_are_isolated_from_file_backend() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sessions.sqlite3");
        let open = || {
            SessionStore::with_persistence_adapter(
                dir.path(),
                SqliteSessionPersistence::open(&path).unwrap(),
            )
        };
        let config = || AgentConfig {
            provider_id: "openai-compatible".into(),
            model_id: "test".into(),
            api_key: Some("unused".into()),
            base_url: Some("http://127.0.0.1:1/v1".into()),
            ..Default::default()
        };
        let session = ManagedSession::create(open(), "chat", config()).unwrap();
        let manifest = session.manifest().unwrap().unwrap();
        drop(session);

        let store = open();
        let manifests = SessionManifestStore::from_store(&store);
        let other = SessionManifestStore::from_store(&open());
        assert!(store.load("chat").unwrap().is_empty());
        assert_eq!(manifests.list().unwrap(), [manifest.clone()]);
        assert!(
            SessionManifestStore::new(dir.path())
                .read("chat")
                .unwrap()
                .is_none()
        );
        assert_eq!(
            manifests.create(manifest.clone()).unwrap_err().kind(),
            io::ErrorKind::AlreadyExists
        );

        let mut replacement = manifest.clone();
        replacement.status_lock += 1;
        replacement.status = SessionStatus::Running;
        assert!(
            store
                .persistence
                .as_ref()
                .unwrap()
                .compare_exchange(manifest.status_lock, &replacement)
                .unwrap()
        );
        assert!(
            !other
                .update(
                    "chat",
                    manifest.status_lock,
                    SessionStatusChange::new(SessionStatus::Failed)
                )
                .unwrap()
                .updated
        );
        assert!(
            !store
                .persistence
                .as_ref()
                .unwrap()
                .compare_exchange(manifest.status_lock, &manifest)
                .unwrap()
        );
        assert_eq!(other.read("chat").unwrap(), Some(replacement));
        assert!(ManagedSession::resume(store, "chat", config()).is_ok());
        manifests.delete("chat").unwrap();
        assert!(other.list().unwrap().is_empty());
    }
}
