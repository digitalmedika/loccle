//! Persisted transcript forks and their ancestry. This module starts no runtimes.
use super::{
    CheckpointError, SessionManifest, SessionManifestStore, SessionStatus, SessionStore,
    session_store::validate_session_id, trim_messages_before_user_run,
};
use serde_json::{Map, Value, json};
use std::{collections::HashMap, io};
use thiserror::Error;

/// Input to Cline's `createForkSessionMetadata`. Loccle timestamps are Unix
/// epoch milliseconds.
#[derive(Debug, Clone, Copy)]
pub struct ForkSessionMetadata<'a> {
    pub metadata: Option<&'a Map<String, Value>>,
    pub forked_from_session_id: &'a str,
    pub forked_at: u64,
    pub source: &'a str,
    pub before_run_count: Option<usize>,
}

/// Copy metadata, replace the immediate fork origin, and drop Cline's inherited
/// handoff markers. Titles and session creation remain caller-owned.
pub fn create_fork_session_metadata(input: ForkSessionMetadata<'_>) -> Map<String, Value> {
    let mut metadata = input.metadata.cloned().unwrap_or_default();
    for key in [
        "handoff",
        "cloudHandoffScope",
        "cloudHandoffIntent",
        "cloudHandoffSeedDispatched",
    ] {
        metadata.remove(key);
    }
    let mut fork = Map::from_iter([
        (
            "forkedFromSessionId".into(),
            json!(input.forked_from_session_id),
        ),
        ("forkedAt".into(), json!(input.forked_at)),
        ("source".into(), json!(input.source)),
    ]);
    if let Some(count) = input.before_run_count {
        fork.insert("beforeRunCount".into(), json!(count));
    }
    if let Some(checkpoints) = metadata.get("checkpoint") {
        fork.insert("checkpoints".into(), checkpoints.clone());
    }
    metadata.insert("fork".into(), Value::Object(fork));
    metadata
}

/// The source and destination of a storage-only fork.
#[derive(Debug, Clone, Copy)]
pub struct ForkSessionInput<'a> {
    pub source_session_id: &'a str,
    pub target_session_id: &'a str,
    /// Optional one-based run to exclude, along with all subsequent messages.
    pub before_run_count: Option<usize>,
    /// Caller label written to `metadata.fork.source`.
    pub source: &'a str,
}

impl<'a> ForkSessionInput<'a> {
    pub fn new(source_session_id: &'a str, target_session_id: &'a str) -> Self {
        Self {
            source_session_id,
            target_session_id,
            before_run_count: None,
            source: "loccle",
        }
    }
}

#[derive(Debug, Error)]
pub enum SessionForkError {
    #[error(transparent)]
    Store(#[from] io::Error),
    #[error(transparent)]
    RunBoundary(#[from] CheckpointError),
    #[error("cannot fork empty session {0}")]
    EmptySource(String),
}

/// An immediate edge from a source session to a fork. A deleted source can
/// still be referenced; it does not get a synthetic graph node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionGraphEdge {
    pub source_session_id: String,
    pub target_session_id: String,
    pub before_run_count: Option<usize>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SessionGraph {
    /// Sessions with persisted transcripts, sorted by ID.
    pub session_ids: Vec<String>,
    /// Fork edges sorted by target ID. IDs alone never imply ancestry.
    pub edges: Vec<SessionGraphEdge>,
}

impl SessionStore {
    /// Clone a persisted transcript or its prefix into a fresh idle session.
    /// The source is not claimed or stopped. No runtime, workspace checkpoint,
    /// or caller-managed compaction sidecar is copied or executed.
    ///
    /// The transcript and manifest use separate stores. A failed manifest create
    /// triggers best-effort removal of the newly created transcript.
    ///
    /// ```
    /// use loccle::{AgentMessage, core::{ForkSessionInput, SessionStore}};
    /// let root = tempfile::tempdir().unwrap();
    /// let store = SessionStore::new(root.path());
    /// store.save("original", &[AgentMessage::user("hello")]).unwrap();
    /// store.fork_session(ForkSessionInput::new("original", "branch")).unwrap();
    /// assert_eq!(store.session_graph().unwrap().edges[0].source_session_id, "original");
    /// ```
    pub fn fork_session(
        &self,
        input: ForkSessionInput<'_>,
    ) -> Result<SessionManifest, SessionForkError> {
        let target = input.target_session_id;
        validate_session_id(target)?;
        if target == input.source_session_id {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "fork requires a different target session ID",
            )
            .into());
        }
        let messages = self.load(input.source_session_id)?;
        if messages.is_empty() {
            return Err(SessionForkError::EmptySource(
                input.source_session_id.into(),
            ));
        }
        let messages = match input.before_run_count {
            Some(count) => trim_messages_before_user_run(&messages, count)?,
            None => messages,
        };
        let manifests = SessionManifestStore::from_store(self);
        let source_manifest = manifests.read(input.source_session_id)?;
        let now = super::now_millis();
        let mut metadata = create_fork_session_metadata(ForkSessionMetadata {
            metadata: source_manifest.as_ref().map(|manifest| &manifest.metadata),
            forked_from_session_id: input.source_session_id,
            forked_at: now,
            source: input.source,
            before_run_count: input.before_run_count,
        });
        // Checkpoint refs belong to the source. Keep their provenance under
        // `fork.checkpoints` without enabling workspace rewinds in the child.
        // History must also derive totals from the child's own transcript,
        // since the source aggregates won't track new messages in the child.
        for key in [
            "checkpoint",
            "terminal_marker",
            "terminal_marker_at",
            "terminal_marker_pid",
            "terminal_marker_source",
            "subagent",
            "usage",
            "totalCost",
        ] {
            metadata.remove(key);
        }
        if input.before_run_count.is_some() {
            metadata.remove("prompt");
        }
        let mut manifest = SessionManifest {
            version: 1,
            session_id: target.into(),
            pid: std::process::id(),
            started_at: now,
            ended_at: None,
            exit_code: None,
            status: SessionStatus::Idle,
            status_lock: 0,
            provider: None,
            model: None,
            cwd: None,
            workspace_root: None,
            messages_path: Some(format!("session-{target}.json")),
            metadata,
            updated_at: now,
        };
        if let Some(source) = source_manifest {
            manifest.provider = source.provider;
            manifest.model = source.model;
            manifest.cwd = source.cwd;
            manifest.workspace_root = source.workspace_root;
        }

        self.create_with_messages(target, &messages)?;
        match manifests.create(manifest) {
            Ok(manifest) => Ok(manifest),
            Err(err) => {
                let _ = self.delete(target);
                Err(err.into())
            }
        }
    }

    /// Read fork lineage without loading message bodies. Ignore absent or
    /// invalid ancestry metadata; orphaned edges retain their source ID.
    pub fn session_graph(&self) -> io::Result<SessionGraph> {
        let session_ids = self.list()?;
        if session_ids.is_empty() {
            return Ok(SessionGraph::default());
        }
        let manifests: HashMap<_, _> = SessionManifestStore::from_store(self)
            .list()?
            .into_iter()
            .map(|m| (m.session_id, m.metadata))
            .collect();
        let edges = session_ids
            .iter()
            .filter_map(|target| {
                let fork = manifests.get(target)?.get("fork")?;
                let source = fork.get("forkedFromSessionId")?.as_str()?;
                if source == target || validate_session_id(source).is_err() {
                    return None;
                }
                Some(SessionGraphEdge {
                    source_session_id: source.into(),
                    target_session_id: target.clone(),
                    before_run_count: fork
                        .get("beforeRunCount")
                        .and_then(Value::as_u64)
                        .and_then(|count| usize::try_from(count).ok())
                        .filter(|&count| count != 0),
                })
            })
            .collect();
        Ok(SessionGraph { session_ids, edges })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AgentMessage, AgentMessagePart, AgentMessageRole};

    fn transcript() -> Vec<AgentMessage> {
        vec![
            AgentMessage::user("first"),
            AgentMessage::new(
                AgentMessageRole::Assistant,
                vec![AgentMessagePart::text("reply")],
            ),
            AgentMessage::user("second"),
        ]
    }

    #[test]
    fn fork_metadata_matches_cline_copy_and_cleanup() {
        let source = json!({
            "title": "Original",
            "handoff": {},
            "cloudHandoffScope": "cloud",
            "cloudHandoffIntent": "next",
            "cloudHandoffSeedDispatched": true,
            "checkpoint": {"history": [1]},
            "fork": {"forkedFromSessionId": "older"}
        });
        let input = ForkSessionMetadata {
            metadata: source.as_object(),
            forked_from_session_id: "parent",
            forked_at: 123,
            source: "host",
            before_run_count: Some(0),
        };
        assert_eq!(
            Value::Object(create_fork_session_metadata(input)),
            json!({
                "title": "Original",
                "checkpoint": {"history": [1]},
                "fork": {
                    "forkedFromSessionId": "parent", "forkedAt": 123, "source": "host",
                    "beforeRunCount": 0, "checkpoints": {"history": [1]}
                }
            })
        );
        assert!(source.get("handoff").is_some());
    }

    #[test]
    fn full_fork_preserves_messages_and_partial_fork_starts_fresh_state() {
        let root = tempfile::tempdir().unwrap();
        let store = SessionStore::new(root.path());
        let manifests = SessionManifestStore::from_store(&store);
        let messages = transcript();
        store.save("root", &messages).unwrap();
        let mut full = store
            .fork_session(ForkSessionInput::new("root", "full"))
            .unwrap();
        assert_eq!(store.load("full").unwrap(), messages);
        assert!(full.metadata["fork"].get("beforeRunCount").is_none());

        full.status = SessionStatus::Failed;
        full.status_lock = 7;
        full.ended_at = Some(12);
        full.exit_code = Some(1);
        full.provider = Some("provider".into());
        full.metadata.extend(Map::from_iter([
            ("title".into(), json!("Title")),
            ("checkpoint".into(), json!({"history": [1, 2]})),
            ("terminal_marker".into(), json!("unexpected process exit")),
            ("usage".into(), json!({"inputTokens": 50})),
            ("totalCost".into(), json!(2)),
            ("prompt".into(), json!("cached prompt")),
        ]));
        manifests.write(&full).unwrap();
        let partial = store
            .fork_session(ForkSessionInput {
                before_run_count: Some(2),
                ..ForkSessionInput::new("full", "partial")
            })
            .unwrap();
        assert_eq!(store.load("partial").unwrap(), messages[..2]);
        assert_eq!(store.load("full").unwrap(), messages);
        assert_eq!(manifests.read("full").unwrap().unwrap(), full);
        assert_eq!(partial.status, SessionStatus::Idle);
        assert_eq!(partial.status_lock, 0);
        assert_eq!(partial.ended_at, None);
        assert_eq!(partial.exit_code, None);
        assert_eq!(partial.provider, full.provider);
        assert_eq!(partial.metadata["title"], "Title");
        assert_eq!(
            partial.metadata["fork"]["checkpoints"],
            full.metadata["checkpoint"]
        );
        for key in [
            "checkpoint",
            "terminal_marker",
            "usage",
            "totalCost",
            "prompt",
        ] {
            assert!(!partial.metadata.contains_key(key), "inherited {key}");
        }

        // Removing a parent does not rewrite a fork's durable origin.
        store.delete("root").unwrap();
        let graph = store.session_graph().unwrap();
        assert_eq!(graph.session_ids, ["full", "partial"]);
        assert_eq!(
            graph.edges,
            [
                SessionGraphEdge {
                    source_session_id: "root".into(),
                    target_session_id: "full".into(),
                    before_run_count: None
                },
                SessionGraphEdge {
                    source_session_id: "full".into(),
                    target_session_id: "partial".into(),
                    before_run_count: Some(2)
                },
            ]
        );
    }

    #[test]
    fn run_boundary_errors_do_not_publish_a_target() {
        let root = tempfile::tempdir().unwrap();
        let store = SessionStore::new(root.path());
        let folded = AgentMessage::with_metadata(
            AgentMessageRole::User,
            vec![AgentMessagePart::text("summary")],
            Map::from_iter([("userRunSpan".into(), json!(2))]),
        );
        store.save("folded", &[folded]).unwrap();
        let fork = |count| {
            store.fork_session(ForkSessionInput {
                before_run_count: Some(count),
                ..ForkSessionInput::new("folded", "fork")
            })
        };
        assert!(matches!(
            fork(0),
            Err(SessionForkError::RunBoundary(
                CheckpointError::InvalidRunCount
            ))
        ));
        assert!(matches!(
            fork(1),
            Err(SessionForkError::RunBoundary(
                CheckpointError::FoldedUserRun { .. }
            ))
        ));
        assert!(matches!(
            fork(3),
            Err(SessionForkError::RunBoundary(
                CheckpointError::MissingUserRun(3)
            ))
        ));
        store.create("empty").unwrap();
        assert!(matches!(
            store.fork_session(ForkSessionInput::new("empty", "fork")),
            Err(SessionForkError::EmptySource(_))
        ));
        assert_eq!(store.list().unwrap(), ["empty", "folded"]);
        store.save("source", &transcript()).unwrap();
        store
            .fork_session(ForkSessionInput {
                before_run_count: Some(1),
                ..ForkSessionInput::new("source", "fork")
            })
            .unwrap();
        assert!(store.load("fork").unwrap().is_empty());
    }

    #[test]
    fn destinations_are_exclusive_and_manifest_conflicts_roll_back() {
        let root = tempfile::tempdir().unwrap();
        let store = SessionStore::new(root.path());
        store.save("root", &transcript()).unwrap();
        let input = ForkSessionInput::new("root", "fork");
        let existing = store.fork_session(input).unwrap();
        let check_exists = |err| {
            assert!(
                matches!(err, SessionForkError::Store(e) if e.kind() == io::ErrorKind::AlreadyExists)
            )
        };
        for input in [
            ForkSessionInput::new("root", "root"),
            ForkSessionInput::new("root", "../fork"),
        ] {
            assert!(
                matches!(store.fork_session(input), Err(SessionForkError::Store(e)) if e.kind() == io::ErrorKind::InvalidInput)
            );
        }
        check_exists(store.fork_session(input).unwrap_err());
        assert_eq!(store.load("fork").unwrap(), store.load("root").unwrap());

        store.delete("fork").unwrap();
        check_exists(store.fork_session(input).unwrap_err());
        assert_eq!(
            store.load("fork").unwrap_err().kind(),
            io::ErrorKind::NotFound
        );
        assert_eq!(
            SessionManifestStore::from_store(&store)
                .read("fork")
                .unwrap(),
            Some(existing)
        );
        assert!(store.session_graph().unwrap().edges.is_empty());
    }

    #[test]
    fn graph_does_not_infer_relationships_from_session_ids() {
        let root = tempfile::tempdir().unwrap();
        let store = SessionStore::new(root.path());
        assert_eq!(store.session_graph().unwrap(), SessionGraph::default());
        store.save("root", &transcript()).unwrap();
        store.create("root__independent").unwrap();
        let mut fork = store
            .fork_session(ForkSessionInput::new("root", "fork"))
            .unwrap();
        fork.metadata
            .insert("fork".into(), json!({"forkedFromSessionId": "fork"}));
        SessionManifestStore::from_store(&store)
            .write(&fork)
            .unwrap();
        let graph = store.session_graph().unwrap();
        assert_eq!(graph.session_ids, ["fork", "root", "root__independent"]);
        assert!(graph.edges.is_empty());
    }

    #[cfg(feature = "sqlite")]
    #[test]
    fn fork_graph_uses_configured_manifest_adapter() {
        let root = tempfile::tempdir().unwrap();
        let adapter =
            super::super::SqliteSessionPersistence::open(root.path().join("sessions.db")).unwrap();
        let store = SessionStore::with_persistence_adapter(root.path(), adapter);
        store.save("root", &transcript()).unwrap();
        let manifest = store
            .fork_session(ForkSessionInput::new("root", "fork"))
            .unwrap();
        let manifests = SessionManifestStore::from_store(&store);
        assert!(!manifests.path("fork").unwrap().exists());
        assert_eq!(manifests.read("fork").unwrap(), Some(manifest));
        assert_eq!(
            store.session_graph().unwrap().edges[0].source_session_id,
            "root"
        );
    }
}
