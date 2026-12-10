use super::SessionStore;
use std::{fs, io, time::SystemTime};

/// Lightweight local equivalent of a recent-session record. `updated_at` is
/// the modification time of the published transcript, not its last message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecentSession {
    pub id: String,
    pub updated_at: SystemTime,
}
impl SessionStore {
    pub(super) fn recent_session(&self, id: &str) -> io::Result<Option<RecentSession>> {
        match fs::symlink_metadata(self.path(id)?) {
            Ok(meta) if meta.is_file() => Ok(Some(RecentSession {
                id: id.to_owned(),
                updated_at: meta.modified()?,
            })),
            Ok(_) => Ok(None),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e),
        }
    }

    /// List most recently saved sessions first, without decoding transcripts.
    /// Equal timestamps are ordered by ID. A concurrent deletion is skipped.
    pub fn list_recent(&self, limit: usize) -> io::Result<Vec<RecentSession>> {
        let mut records = Vec::new();
        if limit == 0 {
            return Ok(records);
        }
        for id in self.list()? {
            if let Some(record) = self.recent_session(&id)? {
                records.push(record);
            }
        }
        records.sort_unstable_by(|a, b| {
            b.updated_at
                .cmp(&a.updated_at)
                .then_with(|| a.id.cmp(&b.id))
        });
        records.truncate(limit);
        Ok(records)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn recent_is_ordered_by_persistence_not_id() {
        let root = tempfile::tempdir().unwrap();
        let store = SessionStore::new(root.path());
        store.create("a").unwrap();
        store.create("z").unwrap();
        fs::File::options()
            .write(true)
            .open(store.path("a").unwrap())
            .unwrap()
            .set_modified(SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(10))
            .unwrap();
        assert_eq!(store.list_recent(1).unwrap()[0].id, "z");
        assert!(store.list_recent(0).unwrap().is_empty());
    }
}
