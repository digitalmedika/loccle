use super::SessionManifest;
use std::{fmt, io};

/// Storage for session records, separate from transcript and checkpoint files.
/// `SessionManifestStore` implements session lifecycle logic on top of these
/// operations; `SessionStore::new` uses the local file format by default.
pub trait SessionPersistenceAdapter: fmt::Debug + Send + Sync {
    fn read(&self, id: &str) -> io::Result<Option<SessionManifest>>;
    fn list(&self) -> io::Result<Vec<SessionManifest>>;
    /// Insert a new record or return `AlreadyExists` without writing.
    fn create(&self, manifest: &SessionManifest) -> io::Result<()>;
    /// Insert or replace a record.
    fn write(&self, manifest: &SessionManifest) -> io::Result<()>;
    /// Replace an existing record atomically if its status lock matches.
    fn compare_exchange(
        &self,
        expected_status_lock: u64,
        manifest: &SessionManifest,
    ) -> io::Result<bool>;
    /// Remove a record; deleting a missing ID succeeds.
    fn delete(&self, id: &str) -> io::Result<()>;
}
