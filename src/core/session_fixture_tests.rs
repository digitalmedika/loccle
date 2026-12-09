use super::persisted_compaction;
use crate::{AgentMessage, AgentPrepareTurnContext, AgentPrepareTurnResult, prepare_turn_handler};
use serde::Deserialize;
use std::path::PathBuf;

// Text-only excerpt of Cline's session.messages.json and basic.compaction.json:
// first turn, its compacted representation, and the next user message (ts -> createdAt).
#[derive(Deserialize)]
struct Fixture {
    conversation_id: String,
    prefix: Vec<AgentMessage>,
    projection: Vec<AgentMessage>,
    tail: Vec<AgentMessage>,
}

struct TempDir(PathBuf);
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn context(id: &str, messages: Vec<AgentMessage>) -> AgentPrepareTurnContext {
    AgentPrepareTurnContext::new(
        "lead".into(),
        Some(id.into()),
        None,
        1,
        messages,
        None,
        vec![],
        None,
        Default::default(),
        false,
        None,
        None,
    )
}

async fn seeded() -> (Fixture, TempDir, PathBuf) {
    let f: Fixture =
        serde_json::from_str(include_str!("../../tests/fixtures/session_prefix.json")).unwrap();
    let dir = TempDir(std::env::temp_dir().join(format!(
        "session-fixture-{}-{}",
        std::process::id(),
        AgentMessage::user("").id
    )));
    std::fs::create_dir(&dir.0).unwrap();
    let path = dir.0.join("custom.sidecar");
    let projection = f.projection.clone();
    let handler = persisted_compaction(
        path.clone(),
        prepare_turn_handler(move |_| {
            let messages = Some(projection.clone());
            async move {
                Some(AgentPrepareTurnResult {
                    messages,
                    system_prompt: None,
                })
            }
        }),
    );
    let result = handler(context(&f.conversation_id, f.prefix.clone()))
        .await
        .unwrap();
    assert_eq!(result.messages.as_ref(), Some(&f.projection));
    assert!(path.is_file(), "expected sidecar at {}", path.display());
    (f, dir, path)
}

async fn restore(
    path: PathBuf,
    id: &str,
    history: Vec<AgentMessage>,
) -> Option<AgentPrepareTurnResult> {
    persisted_compaction(path, prepare_turn_handler(|_| async { None }))(context(id, history)).await
}

#[tokio::test]
async fn fresh_handler_restores_compacted_prefix_and_preserves_tail() {
    let (f, _dir, path) = seeded().await;
    let history = [f.prefix, f.tail.clone()].concat();
    let result = restore(path, &f.conversation_id, history).await.unwrap();
    assert_eq!(result.messages, Some([f.projection, f.tail].concat()));
}

#[tokio::test]
async fn edited_prefix_and_noop_return_no_projection() {
    let (mut f, _dir, path) = seeded().await;
    // Keep IDs, boundary, and length unchanged; only the prefix content differs.
    f.prefix[0].content = AgentMessage::user("edited request").content;
    assert!(
        restore(path, &f.conversation_id, [f.prefix, f.tail].concat())
            .await
            .is_none()
    );
}

#[tokio::test]
async fn truncated_sidecar_falls_back_to_original_history() {
    let (f, _dir, path) = seeded().await;
    std::fs::write(&path, b"{\"version\":").unwrap();
    assert!(restore(path, &f.conversation_id, f.prefix).await.is_none());
}

#[tokio::test]
async fn identical_prefix_in_another_conversation_is_not_reused() {
    let (f, _dir, path) = seeded().await;
    assert!(
        restore(path, "other-session", [f.prefix, f.tail].concat())
            .await
            .is_none()
    );
}
