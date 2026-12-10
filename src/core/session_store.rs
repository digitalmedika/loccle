//! File-backed conversations, following Cline's `session/stores/atomic-file.ts`.
use super::SessionPersistenceAdapter;
use crate::AgentMessage;
use serde::Serialize;
use std::{
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
    sync::Arc,
};
use tempfile::NamedTempFile;

/// Local store in an application-controlled directory. Concurrent saves are last-writer-wins.
#[derive(Debug, Clone)]
pub struct SessionStore {
    root: PathBuf,
    pub(super) persistence: Option<Arc<dyn SessionPersistenceAdapter>>,
}

fn valid(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 128
        && id
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_'))
}

/// Reject IDs that could escape the store directory or collide with the
/// manifests and sidecars stored beside the transcripts.
pub(crate) fn validate_session_id(id: &str) -> io::Result<()> {
    if valid(id) {
        return Ok(());
    }
    Err(io::Error::new(
        io::ErrorKind::InvalidInput,
        "expected 1–128 ASCII letters, digits, hyphens or underscores",
    ))
}

impl SessionStore {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            persistence: None,
        }
    }

    /// Keep transcripts and sidecars under `root`, with manifests in `adapter`.
    /// Use a dedicated adapter namespace for this root. Existing file manifests
    /// are neither migrated nor consulted when an adapter is selected.
    pub fn with_persistence_adapter(
        root: impl Into<PathBuf>,
        adapter: impl SessionPersistenceAdapter + 'static,
    ) -> Self {
        Self {
            root: root.into(),
            persistence: Some(Arc::new(adapter)),
        }
    }

    /// Directory holding transcripts and sidecars (and manifests by default).
    pub fn root(&self) -> &Path {
        &self.root
    }

    pub(crate) fn path(&self, id: &str) -> io::Result<PathBuf> {
        validate_session_id(id)?;
        Ok(self.root.join(format!("session-{id}.json")))
    }
    fn sync_dir(&self) -> io::Result<()> {
        #[cfg(unix)]
        fs::File::open(&self.root)?.sync_all()?;
        Ok(())
    }
    /// Publish an empty transcript, returning AlreadyExists if the ID is taken.
    pub fn create(&self, id: &str) -> io::Result<()> {
        self.create_with_messages(id, &[])
    }
    /// Publish the complete initial transcript without replacing another session.
    pub(super) fn create_with_messages(
        &self,
        id: &str,
        messages: &[AgentMessage],
    ) -> io::Result<()> {
        self.write(id, messages, true)
    }
    /// Atomically insert or replace a conversation.
    pub fn save(&self, id: &str, messages: &[AgentMessage]) -> io::Result<()> {
        self.write(id, messages, false)
    }
    fn write(&self, id: &str, messages: &[AgentMessage], exclusive: bool) -> io::Result<()> {
        #[derive(Serialize)]
        struct Transcript<'a> {
            version: u32,
            messages: &'a [AgentMessage],
        }
        let path = self.path(id)?;
        fs::create_dir_all(&self.root)?;
        let mut tmp = NamedTempFile::new_in(&self.root)?;
        {
            let mut writer = io::BufWriter::new(tmp.as_file_mut());
            serde_json::to_writer(
                &mut writer,
                &Transcript {
                    version: 1,
                    messages,
                },
            )?;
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
    pub fn load(&self, id: &str) -> io::Result<Vec<AgentMessage>> {
        let path = self.path(id)?;
        if !fs::symlink_metadata(&path)?.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "not a regular session file",
            ));
        }
        super::load_transcript(&path)
    }
    /// Sorted session IDs; unrelated files and temporary writes are not visible.
    pub fn list(&self) -> io::Result<Vec<String>> {
        let entries = match fs::read_dir(&self.root) {
            Ok(entries) => entries,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(vec![]),
            Err(e) => return Err(e),
        };
        let mut ids = Vec::new();
        for entry in entries {
            let entry = entry?;
            let name = entry.file_name();
            if let Some(id) = name
                .to_str()
                .and_then(|s| s.strip_prefix("session-"))
                .and_then(|s| s.strip_suffix(".json"))
                .filter(|s| valid(s))
                && entry.file_type()?.is_file()
            {
                ids.push(id.to_owned());
            }
        }
        ids.sort();
        Ok(ids)
    }
    pub fn delete(&self, id: &str) -> io::Result<()> {
        fs::remove_file(self.path(id)?)?;
        self.sync_dir()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn racing_creators_publish_once() {
        let dir = tempfile::tempdir().unwrap();
        let store = SessionStore::new(dir.path());
        let barrier = std::sync::Barrier::new(4);
        std::thread::scope(|scope| {
            let threads: Vec<_> = (0..4)
                .map(|_| {
                    scope.spawn(|| {
                        barrier.wait();
                        match store.create("shared") {
                            Ok(()) => 1,
                            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => 0,
                            Err(e) => panic!("{e}"),
                        }
                    })
                })
                .collect();
            assert_eq!(
                threads
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .sum::<usize>(),
                1
            );
        });
        assert!(store.load("shared").unwrap().is_empty());
    }
    #[test]
    fn lifecycle() {
        let dir = tempfile::tempdir().unwrap();
        let s = SessionStore::new(dir.path().join("sessions"));
        assert!(s.list().unwrap().is_empty());
        s.create("z").unwrap();
        assert!(s.load("z").unwrap().is_empty());
        let messages = [AgentMessage::user("hello")];
        s.save("z", &messages).unwrap();
        assert_eq!(
            s.create("z").unwrap_err().kind(),
            io::ErrorKind::AlreadyExists
        );
        assert_eq!(s.load("z").unwrap(), messages);
        s.create("a").unwrap();
        fs::write(s.root.join("stray.json"), "{}").unwrap();
        assert_eq!(s.list().unwrap(), ["a", "z"]);
        s.delete("z").unwrap();
        assert_eq!(s.load("z").unwrap_err().kind(), io::ErrorKind::NotFound);
    }
    #[test]
    fn rejects_unsafe_ids() {
        let dir = tempfile::tempdir().unwrap();
        let s = SessionStore::new(dir.path());
        for id in [
            "",
            "../escape",
            "a/b",
            "a\\b",
            ".",
            "foo:bar",
            &"x".repeat(129),
        ] {
            for result in [
                s.create(id),
                s.load(id).map(drop),
                s.save(id, &[]),
                s.delete(id),
            ] {
                assert_eq!(result.unwrap_err().kind(), io::ErrorKind::InvalidInput);
            }
        }
        assert!(s.list().unwrap().is_empty());
    }
}
