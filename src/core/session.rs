//! Compaction sidecars, modeled on Cline's `session/models/session-compaction.ts`.
use super::write_json_atomic;
use crate::{AgentMessage, AgentPrepareTurnResult, PrepareTurnHandler, prepare_turn_handler};
use aws_lc_rs::digest::{Context, SHA256};
use serde::{Deserialize, Serialize};
use std::{
    fs::File,
    io::{self, BufReader},
    path::{Path, PathBuf},
    sync::Arc,
};

#[derive(Serialize, Deserialize)]
struct Sidecar {
    version: u32,
    conversation_id: Option<String>,
    source_message_count: usize,
    source_prefix_hash: String,
    messages: Vec<AgentMessage>,
    system_prompt: Option<String>,
}

// IDs and timestamps are transport fields: restoring identical content with fresh
// IDs must still match. Domain-separate this hash from Cline's TS message codec.
fn fingerprint(source: &[AgentMessage]) -> String {
    let mut digest = Context::new(&SHA256);
    digest.update(b"sontoloyo-compaction-source-v1\n");
    for m in source {
        let durable = (&m.role, &m.content, &m.metadata, &m.model_info, &m.metrics);
        digest.update(&serde_json::to_vec(&durable).expect("serializable message fields"));
        digest.update(b"\n");
    }
    format!(
        "sha256:{}",
        digest
            .finish()
            .as_ref()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    )
}

impl Sidecar {
    fn project(
        mut self,
        source: &[AgentMessage],
        conversation: Option<&str>,
    ) -> Option<AgentPrepareTurnResult> {
        if self.version != 1
            || self.messages.is_empty()
            || self.conversation_id.as_deref() != conversation
            || self.source_prefix_hash != fingerprint(source.get(..self.source_message_count)?)
        {
            return None;
        }
        self.messages
            .extend_from_slice(&source[self.source_message_count..]);
        Some(AgentPrepareTurnResult {
            messages: Some(self.messages),
            system_prompt: self.system_prompt,
        })
    }
}

fn read(path: &Path) -> io::Result<Option<Sidecar>> {
    match File::open(path) {
        Ok(file) => Ok(Some(serde_json::from_reader(BufReader::new(file))?)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

/// Wrap a compaction strategy with a durable projection. Give each session a
/// separate **sidecar** path, never its transcript path, in an existing directory.
/// One writer per session. On resume, restore the full transcript as usual and
/// configure the same path. A changed source prefix invalidates the projection.
/// Sidecar I/O failures emit a status notice, not a run failure.
/// ```
/// use sontoloyo::{AgentConfig, core::{auto_basic_compaction, persisted_compaction}};
/// let config = AgentConfig {
///     prepare_turn: Some(persisted_compaction("session.compaction.json".into(), auto_basic_compaction(Some(128_000)))),
///     ..Default::default()
/// };
/// ```
pub fn persisted_compaction(path: PathBuf, strategy: PrepareTurnHandler) -> PrepareTurnHandler {
    let path = Arc::new(path);
    prepare_turn_handler(move |mut ctx| {
        let strategy = strategy.clone();
        let path = path.clone();
        async move {
            let original_len = ctx.messages.len();
            let mut source = std::mem::take(&mut ctx.messages);
            source.retain(|m| {
                !m.metadata
                    .as_ref()
                    .is_some_and(|v| v.get("displayOnly").and_then(|v| v.as_bool()) == Some(true))
            });
            let filtered = original_len != source.len();
            let read_path = path.clone();
            let loaded = tokio::task::spawn_blocking(move || read(&read_path)).await;
            let cached = match loaded {
                Ok(Ok(state)) => {
                    state.and_then(|s| s.project(&source, ctx.conversation_id.as_deref()))
                }
                _ => {
                    ctx.emit_status_notice(
                        "Compaction sidecar unreadable; using full transcript",
                        None,
                    );
                    None
                }
            };
            let reused = cached.is_some();
            let prior = cached.unwrap_or_default();
            ctx.messages = prior.messages.unwrap_or_else(|| source.clone());
            if let Some(prompt) = &prior.system_prompt {
                ctx.system_prompt = Some(prompt.clone());
            }
            let result = strategy(ctx.clone()).await.unwrap_or_default();
            if ctx.cancellation_token.is_cancelled() {
                return None;
            }
            let prompt = result.system_prompt.or(prior.system_prompt);
            if let Some(messages) = result
                .messages
                .filter(|m| !m.is_empty() && m != &ctx.messages)
            {
                let state = Sidecar {
                    version: 1,
                    conversation_id: ctx.conversation_id.clone(),
                    source_message_count: source.len(),
                    source_prefix_hash: fingerprint(&source),
                    messages: messages.clone(),
                    system_prompt: prompt.clone(),
                };
                if !matches!(
                    tokio::task::spawn_blocking(move || write_json_atomic(&path, &state)).await,
                    Ok(Ok(()))
                ) {
                    ctx.emit_status_notice(
                        "Compaction sidecar not saved; using in-memory projection",
                        None,
                    );
                }
                return Some(AgentPrepareTurnResult {
                    messages: Some(messages),
                    system_prompt: prompt,
                });
            }
            // A cached projection alone cannot fix an overflow of that same request.
            if ctx.overflow_recovery {
                return None;
            }
            (reused || filtered || prompt.is_some()).then(|| AgentPrepareTurnResult {
                messages: (reused || filtered).then_some(ctx.messages),
                system_prompt: prompt,
            })
        }
    })
}
