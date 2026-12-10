//! Turn checkpoints.
//!
//! Modeled on Cline's `hooks/checkpoint-hooks.ts` (one snapshot per user turn)
//! and `session/checkpoint-restore.ts` (history lookup and message trimming).
//! A checkpoint is a stash-shaped git commit of the workspace taken before a
//! user turn reaches the model, kept under a private ref and recorded in the
//! session manifest metadata. Snapshots never run in a non-repository, and a
//! clean worktree falls back to a HEAD commit entry.
use super::{SessionManifestStore, SessionStatusChange, checkpoint_git};
use crate::hooks::AgentRuntimeHooks;
use crate::{AgentMessage, AgentMessageRole};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::{
    io,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::{SystemTime, UNIX_EPOCH},
};

/// Cline's `CheckpointEntry.kind`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CheckpointKind {
    /// Stash-shaped snapshot of worktree, index, and untracked files.
    Stash,
    /// Fallback to the commit that `HEAD` pointed at.
    Commit,
}

/// Cline's `CheckpointEntry`: one snapshot per user turn. Serialized with
/// Cline's camelCase keys (`ref`, `createdAt`, `runCount`, `kind`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CheckpointEntry {
    /// Git object ID of the snapshot commit.
    #[serde(rename = "ref")]
    pub git_ref: String,
    /// Unix epoch milliseconds.
    pub created_at: u64,
    /// User turn number, counted span-aware so compaction cannot renumber.
    pub run_count: usize,
    /// Absent in hand-written metadata; Cline resolves the kind from git.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<CheckpointKind>,
}

/// Cline's `CheckpointMetadata`, stored under `metadata.checkpoint`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointMetadata {
    pub latest: CheckpointEntry,
    pub history: Vec<CheckpointEntry>,
}

/// Errors produced while trimming or resolving checkpoints.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CheckpointError {
    /// `run_count` must be a positive integer.
    InvalidRunCount,
    /// No user turn carries that number (e.g. it was never checkpointed).
    MissingUserRun(usize),
    /// The turn is folded into a compacted summary message.
    FoldedUserRun {
        run_count: usize,
        first: usize,
        last: usize,
    },
}

impl std::fmt::Display for CheckpointError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidRunCount => {
                write!(formatter, "checkpointRunCount must be a positive integer")
            }
            Self::MissingUserRun(run) => {
                write!(formatter, "could not find user message for run {run}")
            }
            Self::FoldedUserRun {
                run_count,
                first,
                last,
            } => write!(
                formatter,
                "run {run_count} is folded into a compacted message spanning runs {first}-{last}"
            ),
        }
    }
}

impl std::error::Error for CheckpointError {}

fn now_millis() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_millis() as u64)
        .unwrap_or_default()
}

fn metadata_of(message: &AgentMessage) -> Option<&Map<String, Value>> {
    message.metadata.as_ref()
}

fn metadata_kind(message: &AgentMessage) -> Option<&str> {
    metadata_of(message)?.get("kind")?.as_str()
}

fn stored_run_span(message: &AgentMessage) -> Option<usize> {
    let span = metadata_of(message)?.get("userRunSpan")?.as_u64()?;
    usize::try_from(span).ok()
}

/// Cline's `SYNTHETIC_USER_MESSAGE_KINDS`: runtime notices that are not turns.
const SYNTHETIC_USER_MESSAGE_KINDS: [&str; 7] = [
    "auto_compaction",
    "compaction_budget_emergency",
    "completion_reminder",
    "loop_detection_notice",
    "manual_compaction",
    "mistake_stop_notice",
    "recovery_notice",
];

const RESUMPTION_PREFIX: &str = "[TASK RESUMPTION]";
const ACT_MODE_CONTINUATION: &str =
    "The user approved switching to act mode. Continue with the approved plan now.";

/// Cline's `isSyntheticContinuationPrompt`: harness-injected resumption text.
fn is_synthetic_continuation(text: &str) -> bool {
    let normalized = super::message_history::strip_mode_notices(text);
    let normalized = normalized.trim();
    normalized.starts_with(RESUMPTION_PREFIX) || normalized == ACT_MODE_CONTINUATION
}

/// Cline's `readVisibleUserContent` reduced to whether a turn is visible: text
/// parts carry the user's words, attachments always count.
fn has_visible_content(message: &AgentMessage) -> bool {
    let mut text = String::new();
    for part in &message.content {
        match part {
            crate::AgentMessagePart::Text { text: chunk } => text.push_str(chunk),
            crate::AgentMessagePart::ToolCall(_) | crate::AgentMessagePart::ToolResult(_) => {
                return true;
            }
            crate::AgentMessagePart::Reasoning { .. } => {}
        }
    }
    !super::message_history::strip_mode_notices(&text)
        .trim()
        .is_empty()
}

/// Cline's `getUserRunSpan`: how many user turns one message represents.
/// Compaction summaries carry `metadata.userRunSpan` for the runs they fold.
pub fn user_run_span(message: &AgentMessage) -> usize {
    if message.role != AgentMessageRole::User {
        return 0;
    }
    let kind = metadata_kind(message);
    let stored = stored_run_span(message);
    if matches!(kind, Some("compaction" | "compaction_summary")) {
        return stored.unwrap_or(1);
    }
    if let Some(span) = stored {
        return span;
    }
    if kind.is_some_and(|kind| SYNTHETIC_USER_MESSAGE_KINDS.contains(&kind)) {
        return 0;
    }
    if !has_visible_content(message) || is_synthetic_continuation(&message.text()) {
        return 0;
    }
    1
}

/// Cline's `countUserRunMessages`: span-aware turn count.
pub fn count_user_runs(messages: &[AgentMessage]) -> usize {
    messages.iter().map(user_run_span).sum()
}

/// Cline's `findUserRunMessage`: index and span of the message carrying
/// `run_count`, or why it cannot be addressed.
fn find_user_run_message(
    messages: &[AgentMessage],
    run_count: usize,
) -> Result<(usize, usize), CheckpointError> {
    if run_count < 1 {
        return Err(CheckpointError::InvalidRunCount);
    }
    let mut counted = 0usize;
    for (index, message) in messages.iter().enumerate() {
        let span = user_run_span(message);
        if span < 1 {
            continue;
        }
        let first = counted + 1;
        counted += span;
        if counted == run_count {
            return Ok((index, span));
        }
        if counted > run_count {
            return Err(CheckpointError::FoldedUserRun {
                run_count,
                first,
                last: counted,
            });
        }
    }
    Err(CheckpointError::MissingUserRun(run_count))
}

/// Cline's `trimMessagesToCheckpoint`: keep the transcript through the user
/// message that started `run_count`.
pub fn trim_messages_to_checkpoint(
    messages: &[AgentMessage],
    run_count: usize,
) -> Result<Vec<AgentMessage>, CheckpointError> {
    let (index, _) = find_user_run_message(messages, run_count)?;
    Ok(messages[..=index].to_vec())
}

/// Cline's `trimMessagesBeforeUserRun`: drop the user message that started
/// `run_count` and everything after it.
pub fn trim_messages_before_user_run(
    messages: &[AgentMessage],
    run_count: usize,
) -> Result<Vec<AgentMessage>, CheckpointError> {
    let (index, span) = find_user_run_message(messages, run_count)?;
    if span != 1 {
        return Err(CheckpointError::FoldedUserRun {
            run_count,
            first: run_count,
            last: run_count + span - 1,
        });
    }
    Ok(messages[..index].to_vec())
}

/// Cline's `readSessionCheckpointHistory`, reading `metadata.checkpoint`.
pub fn read_checkpoint_history(metadata: &Map<String, Value>) -> Vec<CheckpointEntry> {
    let history = metadata
        .get("checkpoint")
        .and_then(|checkpoint| checkpoint.get("history"))
        .and_then(Value::as_array);
    let Some(history) = history else {
        return Vec::new();
    };
    history
        .iter()
        .filter_map(|entry| serde_json::from_value::<CheckpointEntry>(entry.clone()).ok())
        .filter(|entry| !entry.git_ref.trim().is_empty() && entry.run_count >= 1)
        .collect()
}

/// Cline's `readCheckpointMetadata`: `latest` plus the durable history.
pub fn read_checkpoint_metadata(metadata: &Map<String, Value>) -> Option<CheckpointMetadata> {
    let history = read_checkpoint_history(metadata);
    let latest = metadata
        .get("checkpoint")
        .and_then(|checkpoint| checkpoint.get("latest"))
        .and_then(|latest| serde_json::from_value::<CheckpointEntry>(latest.clone()).ok())
        .filter(|entry| !entry.git_ref.trim().is_empty())?;
    Some(CheckpointMetadata { latest, history })
}

/// Cline's `upsertCheckpointHistory`: one entry per user run.
pub fn upsert_checkpoint_history(
    history: &[CheckpointEntry],
    entry: CheckpointEntry,
) -> Vec<CheckpointEntry> {
    match history
        .iter()
        .position(|candidate| candidate.run_count == entry.run_count)
    {
        None => history.iter().cloned().chain([entry]).collect(),
        Some(index) => history
            .iter()
            .enumerate()
            .map(|(current, candidate)| {
                if current == index {
                    entry.clone()
                } else {
                    candidate.clone()
                }
            })
            .collect(),
    }
}

/// Cline's `findCheckpointForRun`: the newest checkpoint at or before a run.
pub fn find_checkpoint_for_run(
    history: &[CheckpointEntry],
    run_count: usize,
) -> Option<CheckpointEntry> {
    history
        .iter()
        .filter(|entry| entry.run_count <= run_count)
        .max_by_key(|entry| entry.run_count)
        .cloned()
}

/// Cline's `createRestoredCheckpointMetadata`: only the checkpoints a restored
/// session still owns.
pub fn restored_checkpoint_metadata(
    metadata: &Map<String, Value>,
    run_count: usize,
) -> Option<CheckpointMetadata> {
    let history: Vec<CheckpointEntry> = read_checkpoint_history(metadata)
        .into_iter()
        .filter(|entry| entry.run_count <= run_count)
        .collect();
    let latest = history.last().cloned()?;
    Some(CheckpointMetadata { latest, history })
}

/// Write `metadata.checkpoint` back into a manifest with the optimistic lock,
/// retrying when another writer wins the race (Cline's `OCC_MAX_RETRIES`).
fn store_checkpoint_metadata(
    manifests: &SessionManifestStore,
    session_id: &str,
    metadata: CheckpointMetadata,
) -> io::Result<()> {
    for _ in 0..super::session_manifest::MAX_STATUS_ATTEMPTS {
        let Some(manifest) = manifests.read(session_id)? else {
            return Ok(());
        };
        let mut next = manifest.metadata.clone();
        next.insert(
            "checkpoint".into(),
            serde_json::to_value(&metadata).map_err(io::Error::other)?,
        );
        let update = manifests.update(
            session_id,
            manifest.status_lock,
            SessionStatusChange::default().with_metadata(next),
        )?;
        if update.updated {
            return Ok(());
        }
    }
    Ok(())
}

/// One snapshot request, mirroring Cline's `createCheckpoint` callback.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckpointRequest {
    pub cwd: PathBuf,
    pub session_id: String,
    pub run_count: usize,
}

/// Host-supplied snapshot implementation. Returning `None` skips the turn.
pub type CreateCheckpointHandler =
    Arc<dyn Fn(CheckpointRequest) -> io::Result<Option<CheckpointEntry>> + Send + Sync>;

/// Checkpoint hook configuration, mirroring Cline's
/// `CreateCheckpointHooksOptions`.
pub struct CheckpointOptions {
    pub cwd: PathBuf,
    pub session_id: String,
    /// Manifest store holding `metadata.checkpoint`.
    pub manifests: SessionManifestStore,
    /// Replaces the built-in git snapshot when set.
    pub create_checkpoint: Option<CreateCheckpointHandler>,
}

impl CheckpointOptions {
    pub fn new(
        cwd: impl Into<PathBuf>,
        session_id: impl Into<String>,
        manifests: SessionManifestStore,
    ) -> Self {
        Self {
            cwd: cwd.into(),
            session_id: session_id.into(),
            manifests,
            create_checkpoint: None,
        }
    }
}

/// Cline's `deleteCheckpointRefs`: drop every snapshot ref of one session,
/// e.g. when the session itself is deleted. Errors are the caller's to ignore.
pub fn delete_checkpoint_refs(cwd: &Path, session_id: &str) -> io::Result<()> {
    checkpoint_git::delete_checkpoint_refs(cwd, session_id)
}

/// Cline's `retainCheckpointRefs`: keep only the refs the durable history still
/// references, so a restore cannot leak unreachable snapshots.
pub fn retain_checkpoint_refs(
    cwd: &Path,
    session_id: &str,
    history: &[CheckpointEntry],
) -> io::Result<()> {
    let keep: Vec<usize> = history.iter().map(|entry| entry.run_count).collect();
    checkpoint_git::retain_checkpoint_refs(cwd, session_id, &keep)
}

/// Built-in snapshot: stash-shaped commit stored under a private ref, falling
/// back to the `HEAD` commit for clean worktrees or snapshot failures.
fn builtin_checkpoint(cwd: &Path, session_id: &str, run_count: usize) -> Option<CheckpointEntry> {
    let head_entry = || {
        checkpoint_git::head_commit(cwd)
            .ok()
            .flatten()
            .map(|commit| CheckpointEntry {
                git_ref: commit,
                created_at: now_millis(),
                run_count,
                kind: Some(CheckpointKind::Commit),
            })
    };
    if !checkpoint_git::is_git_repository(cwd) {
        return None;
    }
    let message = format!("sontoloyo checkpoint {session_id} run={run_count}");
    match checkpoint_git::create_worktree_stash_commit(
        cwd,
        &checkpoint_git::scratch_dir(cwd, session_id),
        &message,
    ) {
        Ok(Some(commit)) => {
            // The private ref keeps the snapshot reachable for `gc` without
            // surfacing it in the user's stash list.
            if checkpoint_git::store_checkpoint_ref(cwd, session_id, run_count, &commit).is_err() {
                return None;
            }
            Some(CheckpointEntry {
                git_ref: commit,
                created_at: now_millis(),
                run_count,
                kind: Some(CheckpointKind::Stash),
            })
        }
        // A clean worktree with no untracked files is the expected case, and a
        // failed snapshot degrades the same way: the HEAD entry.
        Ok(None) | Err(_) => head_entry(),
    }
}

fn snapshot_entry(options: &CheckpointOptions, run_count: usize) -> Option<CheckpointEntry> {
    if let Some(handler) = &options.create_checkpoint {
        let request = CheckpointRequest {
            cwd: options.cwd.clone(),
            session_id: options.session_id.clone(),
            run_count,
        };
        return handler(request).ok().flatten();
    }
    builtin_checkpoint(&options.cwd, &options.session_id, run_count)
}

/// Cline's `createCheckpointHooks`: snapshot the workspace once per user turn,
/// before the first model request of that turn, and record it in the manifest.
///
/// A run is checkpointed when it introduces a new user turn. A continuation of
/// a run that was already checkpointed is skipped, so the pre-run snapshot is
/// never overwritten by the now-mutated workspace; that decision reads the
/// durable manifest history, so it still holds after a process restart.
pub fn checkpoint_hooks(options: CheckpointOptions) -> AgentRuntimeHooks {
    let options = Arc::new(options);
    let run_message_start: Arc<Mutex<Option<usize>>> = Arc::new(Mutex::new(None));

    let before_run_start = Arc::clone(&run_message_start);
    let before_model_start = Arc::clone(&run_message_start);
    AgentRuntimeHooks::new()
        .on_before_run(move |context| {
            let start = Arc::clone(&before_run_start);
            async move {
                // Sub-agents share the parent's workspace; only the root agent
                // numbers user turns.
                if context.snapshot.parent_agent_id.is_none() {
                    *start.lock().unwrap_or_else(|poison| poison.into_inner()) =
                        Some(context.snapshot.messages.len());
                }
                None
            }
        })
        .on_before_model(move |context| {
            let options = Arc::clone(&options);
            let start = Arc::clone(&before_model_start);
            async move {
                let snapshot = &context.snapshot;
                if snapshot.parent_agent_id.is_some() || snapshot.iteration != 1 {
                    return None;
                }
                let start = start
                    .lock()
                    .unwrap_or_else(|poison| poison.into_inner())
                    .take();
                let current_run_messages = match start {
                    Some(start) if start <= snapshot.messages.len() => &snapshot.messages[start..],
                    // Hosts that seed the prompt before the run leave no delta.
                    _ => snapshot
                        .messages
                        .last()
                        .map(std::slice::from_ref)
                        .unwrap_or(&[]),
                };
                let run_count = count_user_runs(&snapshot.messages);
                if run_count < 1 {
                    return None;
                }
                let metadata = options
                    .manifests
                    .read(&options.session_id)
                    .ok()
                    .flatten()
                    .map(|manifest| manifest.metadata)
                    .unwrap_or_default();
                let existing = read_checkpoint_metadata(&metadata);
                let introduced_user_run = count_user_runs(current_run_messages) >= 1;
                let already_checkpointed = existing.as_ref().is_some_and(|current| {
                    current
                        .history
                        .iter()
                        .any(|entry| entry.run_count == run_count)
                });
                if !introduced_user_run && already_checkpointed {
                    return None;
                }
                let entry = snapshot_entry(&options, run_count)?;
                if existing
                    .as_ref()
                    .is_some_and(|current| current.latest.git_ref == entry.git_ref)
                {
                    return None;
                }
                let history = upsert_checkpoint_history(
                    existing
                        .map(|current| current.history)
                        .unwrap_or_default()
                        .as_slice(),
                    entry.clone(),
                );
                let _ = store_checkpoint_metadata(
                    &options.manifests,
                    &options.session_id,
                    CheckpointMetadata {
                        latest: entry,
                        history,
                    },
                );
                None
            }
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AgentMessage, AgentMessagePart, AgentMessageRole};
    use serde_json::json;

    fn user(text: &str) -> AgentMessage {
        AgentMessage::user(text)
    }

    fn user_with(text: &str, metadata: serde_json::Value) -> AgentMessage {
        let metadata = metadata.as_object().cloned().unwrap_or_default();
        AgentMessage::with_metadata(
            AgentMessageRole::User,
            vec![AgentMessagePart::text(text)],
            metadata,
        )
    }

    fn assistant(text: &str) -> AgentMessage {
        AgentMessage::new(
            AgentMessageRole::Assistant,
            vec![AgentMessagePart::text(text)],
        )
    }

    fn entry(run_count: usize, git_ref: &str) -> CheckpointEntry {
        CheckpointEntry {
            git_ref: git_ref.into(),
            created_at: 1_700_000_000_000 + run_count as u64,
            run_count,
            kind: Some(CheckpointKind::Stash),
        }
    }

    #[test]
    fn spans_mirror_clines_user_run_rules() {
        assert_eq!(user_run_span(&user("hello")), 1);
        assert_eq!(user_run_span(&assistant("reply")), 0);
        assert_eq!(user_run_span(&user("   ")), 0);
        // Runtime notices and resumption prompts are not user turns.
        assert_eq!(
            user_run_span(&user_with("queued", json!({"kind": "auto_compaction"}))),
            0
        );
        assert_eq!(
            user_run_span(&user_with("[TASK RESUMPTION] continue", json!({}))),
            0
        );
        // A compaction summary carries the turns it folded.
        assert_eq!(
            user_run_span(&user_with(
                "summary",
                json!({"kind": "compaction_summary", "userRunSpan": 3})
            )),
            3
        );
        assert_eq!(
            user_run_span(&user_with("edited", json!({"userRunSpan": 0}))),
            0
        );
        assert_eq!(count_user_runs(&[user("a"), assistant("b"), user("c")]), 2);
    }

    #[test]
    fn trimming_addresses_user_runs_inclusively_and_exclusively() {
        let messages = vec![
            user("first"),
            assistant("reply"),
            user("second"),
            assistant("reply"),
            user("third"),
        ];
        assert_eq!(
            trim_messages_to_checkpoint(&messages, 2).unwrap(),
            messages[..3]
        );
        assert_eq!(
            trim_messages_before_user_run(&messages, 2).unwrap(),
            messages[..2]
        );
        assert_eq!(
            trim_messages_to_checkpoint(&messages, 3).unwrap().len(),
            messages.len()
        );
        assert_eq!(
            trim_messages_to_checkpoint(&messages, 0).unwrap_err(),
            CheckpointError::InvalidRunCount
        );
        assert_eq!(
            trim_messages_to_checkpoint(&messages, 9).unwrap_err(),
            CheckpointError::MissingUserRun(9)
        );

        // A compacted summary spans runs 1-3, so run 2 cannot be addressed.
        let compacted = vec![
            user_with(
                "summary of three turns",
                json!({"kind": "compaction_summary", "userRunSpan": 3}),
            ),
            assistant("reply"),
            user("fourth"),
        ];
        assert_eq!(
            trim_messages_to_checkpoint(&compacted, 2).unwrap_err(),
            CheckpointError::FoldedUserRun {
                run_count: 2,
                first: 1,
                last: 3
            }
        );
        assert_eq!(
            trim_messages_to_checkpoint(&compacted, 4).unwrap().len(),
            compacted.len()
        );
        assert_eq!(
            trim_messages_before_user_run(&compacted, 4).unwrap(),
            compacted[..2]
        );
    }

    #[test]
    fn history_is_upserted_looked_up_and_trimmed() {
        let mut history = upsert_checkpoint_history(&[], entry(1, "sha-1"));
        history = upsert_checkpoint_history(&history, entry(2, "sha-2"));
        assert_eq!(history.len(), 2);
        // Re-checkpointing the same turn replaces its entry in place.
        history = upsert_checkpoint_history(&history, entry(2, "sha-2b"));
        assert_eq!(history.len(), 2);
        assert_eq!(history[1].git_ref, "sha-2b");

        assert_eq!(find_checkpoint_for_run(&history, 0), None);
        assert_eq!(
            find_checkpoint_for_run(&history, 1).unwrap().git_ref,
            "sha-1"
        );
        assert_eq!(
            find_checkpoint_for_run(&history, 9).unwrap().git_ref,
            "sha-2b"
        );

        let mut metadata = Map::new();
        metadata.insert(
            "checkpoint".into(),
            json!({"latest": entry(2, "sha-2b"), "history": history}),
        );
        let restored = restored_checkpoint_metadata(&metadata, 1).unwrap();
        assert_eq!(restored.history.len(), 1);
        assert_eq!(restored.latest.git_ref, "sha-1");
        assert_eq!(restored_checkpoint_metadata(&metadata, 0), None);
    }

    #[test]
    fn malformed_history_entries_are_ignored() {
        let mut metadata = Map::new();
        metadata.insert(
            "checkpoint".into(),
            json!({
                "latest": {"ref": "", "createdAt": 1, "runCount": 1},
                "history": [
                    {"ref": "sha-1", "createdAt": 10, "runCount": 1, "kind": "stash"},
                    {"ref": "sha-2", "createdAt": 20, "runCount": 0},
                    {"ref": "", "createdAt": 30, "runCount": 2},
                    {"ref": "sha-4", "createdAt": 40, "runCount": 4},
                    "not an entry"
                ]
            }),
        );
        let history = read_checkpoint_history(&metadata);
        assert_eq!(
            history
                .iter()
                .map(|entry| entry.run_count)
                .collect::<Vec<_>>(),
            [1, 4]
        );
        assert_eq!(history[0].kind, Some(CheckpointKind::Stash));
        // An unparsable `latest` means there is no usable metadata at all.
        assert_eq!(read_checkpoint_metadata(&metadata), None);
    }

    struct Reply;
    impl crate::AgentModel for Reply {
        fn stream(
            &self,
            _: crate::AgentModelRequest,
        ) -> futures::stream::BoxStream<'static, crate::AgentModelEvent> {
            Box::pin(futures::stream::iter([
                crate::AgentModelEvent::TextDelta {
                    text: "reply".into(),
                },
                crate::AgentModelEvent::Finish {
                    reason: crate::AgentModelFinishReason::Stop,
                    request_id: None,
                    error: None,
                    error_class: None,
                    error_retryable: Some(false),
                },
            ]))
        }
    }

    #[tokio::test]
    async fn hooks_record_one_checkpoint_per_user_turn() {
        let dir = tempfile::tempdir().unwrap();
        let manifests = SessionManifestStore::new(dir.path());
        let now = 1;
        manifests
            .create(super::super::SessionManifest {
                version: 1,
                session_id: "chat".into(),
                pid: std::process::id(),
                started_at: now,
                ended_at: None,
                exit_code: None,
                status: super::super::SessionStatus::Running,
                status_lock: 0,
                provider: None,
                model: None,
                cwd: None,
                workspace_root: None,
                messages_path: Some("session-chat.json".into()),
                metadata: Map::new(),
                updated_at: now,
            })
            .unwrap();

        let mut options = CheckpointOptions::new(dir.path(), "chat", manifests.clone());
        // A host-supplied snapshot keeps this test independent of git while
        // exercising the same gating, dedupe, and metadata path.
        options.create_checkpoint = Some(Arc::new(|request: CheckpointRequest| {
            Ok(Some(CheckpointEntry {
                git_ref: format!("sha-{}", request.run_count),
                created_at: 1_700_000_000_000,
                run_count: request.run_count,
                kind: Some(CheckpointKind::Commit),
            }))
        }));
        let config = crate::AgentConfig {
            model: Some(Arc::new(Reply)),
            hooks: Some(checkpoint_hooks(options)),
            ..Default::default()
        };
        let mut agent = crate::Agent::new(config).unwrap();
        agent.run("first").await;
        let history = read_checkpoint_history(&manifests.read("chat").unwrap().unwrap().metadata);
        assert_eq!(history.len(), 1);
        assert_eq!(history[0].run_count, 1);
        assert_eq!(history[0].git_ref, "sha-1");

        agent.run("second").await;
        let manifest = manifests.read("chat").unwrap().unwrap();
        let metadata = read_checkpoint_metadata(&manifest.metadata).unwrap();
        assert_eq!(metadata.latest.run_count, 2);
        assert_eq!(metadata.history.len(), 2);
    }
}
