//! Hydrated history records, modeled on Cline's `runtime/host/history.ts`.
use super::{RecentSession, SessionManifest, SessionManifestStore, SessionStore};
use crate::{AgentMessage, AgentMessagePart, AgentMessageRole, AgentUsage};
use serde_json::{Map, Value};
use std::{io, time::SystemTime};

/// History metadata stored with the session or inferred from its transcript.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SessionHistoryMetadata {
    pub title: Option<String>,
    /// Session-local totals, not the usage of any child sessions. Without a
    /// stored total, only usage recorded on surviving transcript messages counts.
    pub usage: Option<AgentUsage>,
    /// Provider-reported cost; `None` means no cost was recorded.
    pub total_cost: Option<f64>,
}

/// Rich counterpart of [`RecentSession`]. Hydration does not modify storage.
#[derive(Debug, Clone, PartialEq)]
pub struct SessionHistoryRecord {
    pub id: String,
    /// Modification time of the published transcript.
    pub updated_at: SystemTime,
    /// The stored initial prompt or the first non-empty user message's display text.
    pub prompt: Option<String>,
    pub provider: Option<String>,
    pub model: Option<String>,
    pub metadata: SessionHistoryMetadata,
}

impl SessionStore {
    /// Read a rich history record. `None` means there is no published transcript.
    /// Existing manifests can supply `title`, `prompt`, `usage`, and `totalCost`
    /// in their `metadata` map. Missing fields are derived from the transcript.
    pub fn read_history_record(&self, id: &str) -> io::Result<Option<SessionHistoryRecord>> {
        let Some(recent) = self.recent_session(id)? else {
            return Ok(None);
        };
        self.hydrate_history_record(&SessionManifestStore::from_store(self), recent)
    }

    /// List hydrated records in the same order and with the same default limit
    /// (200) as [`SessionStore::list_history`]. Concurrent deletions are skipped;
    /// malformed transcripts or manifests are reported as errors.
    pub fn list_history_records(
        &self,
        limit: Option<usize>,
    ) -> io::Result<Vec<SessionHistoryRecord>> {
        let mut records = Vec::new();
        let manifests = SessionManifestStore::from_store(self);
        for recent in self.list_history(limit)? {
            if let Some(record) = self.hydrate_history_record(&manifests, recent)? {
                records.push(record);
            }
        }
        Ok(records)
    }

    fn hydrate_history_record(
        &self,
        manifests: &SessionManifestStore,
        recent: RecentSession,
    ) -> io::Result<Option<SessionHistoryRecord>> {
        let messages = match self.load(&recent.id) {
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
            loaded => loaded?,
        };
        let manifest = manifests.read(&recent.id)?;
        let stored = manifest.as_ref().map(|manifest| &manifest.metadata);
        let transcript_prompt = first_prompt(&messages);
        let title = stored_title(stored)
            .or_else(|| inferred_title(transcript_prompt.as_deref(), &messages));
        let prompt = metadata_string(stored, "prompt")
            .map(str::to_owned)
            .or(transcript_prompt);
        let inferred_usage = summarize_usage(&messages);
        let inferred_cost = inferred_usage.as_ref().and_then(|usage| usage.total_cost);
        let mut usage = stored
            .and_then(|metadata| metadata.get("usage"))
            .and_then(|value| serde_json::from_value::<AgentUsage>(value.clone()).ok())
            .or(inferred_usage);
        let stored_cost = stored
            .and_then(|metadata| metadata.get("totalCost"))
            .and_then(Value::as_f64)
            .and_then(valid_cost);
        let total_cost = stored_cost
            .or_else(|| usage.as_ref()?.total_cost.and_then(valid_cost))
            .or(inferred_cost);
        if let Some(usage) = &mut usage {
            usage.total_cost = total_cost;
        }

        let (provider, model) = provider_and_model(manifest.as_ref(), &messages);
        Ok(Some(SessionHistoryRecord {
            id: recent.id,
            updated_at: recent.updated_at,
            prompt,
            provider,
            model,
            metadata: SessionHistoryMetadata {
                title,
                usage,
                total_cost,
            },
        }))
    }
}

fn nonempty(text: &str) -> Option<&str> {
    let text = text.trim();
    (!text.is_empty()).then_some(text)
}

fn metadata_string<'a>(metadata: Option<&'a Map<String, Value>>, key: &str) -> Option<&'a str> {
    nonempty(metadata?.get(key)?.as_str()?)
}

fn message_text(message: &AgentMessage) -> String {
    message
        .content
        .iter()
        .filter_map(|part| match part {
            AgentMessagePart::Text { text } => nonempty(text),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Remove runtime notices from history display without changing model input.
fn user_text(input: &str) -> String {
    let mut text = input.trim();
    for tag in ["user_input", "user_command"] {
        if let Some(rest) = text.strip_prefix(&format!("<{tag}"))
            && rest.starts_with(|c: char| c == '>' || c.is_whitespace())
            && let Some((_, content)) = rest.split_once('>')
            && let Some(content) = content.strip_suffix(&format!("</{tag}>"))
        {
            text = content.trim();
        }
    }
    super::message_history::strip_mode_notices(text)
        .trim()
        .to_owned()
}

fn first_prompt(messages: &[AgentMessage]) -> Option<String> {
    messages
        .iter()
        .filter(|msg| msg.role == AgentMessageRole::User)
        .find_map(|msg| {
            let text = user_text(&message_text(msg));
            (!text.is_empty()).then_some(text)
        })
}

/// Resolve a title without hydrating usage or provider metadata (for search).
pub(super) fn title_for_search(
    manifest: Option<&SessionManifest>,
    messages: &[AgentMessage],
) -> Option<String> {
    let stored = manifest.map(|manifest| &manifest.metadata);
    stored_title(stored).or_else(|| inferred_title(first_prompt(messages).as_deref(), messages))
}

fn stored_title(stored: Option<&Map<String, Value>>) -> Option<String> {
    if let Some(title) = metadata_string(stored, "title") {
        return Some(title.to_owned());
    }
    // Cline derives a longer first-line title when the session row has a prompt.
    let prompt = metadata_string(stored, "prompt")?;
    let text = super::strip_skill_roots(&user_text(prompt));
    let line = text.trim().lines().next().and_then(nonempty)?;
    Some(
        line.chars()
            .take(120)
            .collect::<String>()
            .trim_end()
            .to_owned(),
    )
}

fn inferred_title(transcript_prompt: Option<&str>, messages: &[AgentMessage]) -> Option<String> {
    // Hydration of transcript-only sessions uses the 50-character display title.
    let assistant_text;
    let text = if let Some(prompt) = transcript_prompt {
        prompt
    } else {
        assistant_text = messages
            .iter()
            .filter(|msg| msg.role == AgentMessageRole::Assistant)
            .find_map(|msg| {
                let text = message_text(msg);
                (!text.is_empty()).then_some(text)
            })?;
        &assistant_text
    };
    let line = super::strip_skill_roots(text)
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if line.chars().count() > 50 {
        let prefix = line.chars().take(47).collect::<String>();
        return Some(format!("{}...", prefix.trim_end()));
    }
    (!line.is_empty()).then_some(line)
}

fn provider_and_model(
    manifest: Option<&SessionManifest>,
    messages: &[AgentMessage],
) -> (Option<String>, Option<String>) {
    fn known(text: &str) -> Option<&str> {
        nonempty(text).filter(|text| !text.eq_ignore_ascii_case("unknown"))
    }
    fn metadata_identity<'a>(manifest: &'a SessionManifest, key: &str) -> Option<&'a str> {
        let value = manifest.metadata.get(key)?;
        value
            .as_str()
            .or_else(|| value.get("id")?.as_str())
            .and_then(known)
    }
    let mut provider = manifest.and_then(|m| {
        m.provider
            .as_deref()
            .and_then(known)
            .or_else(|| metadata_identity(m, "provider"))
    });
    let mut model = manifest.and_then(|m| {
        m.model
            .as_deref()
            .and_then(known)
            .or_else(|| metadata_identity(m, "model"))
    });
    for identity in messages
        .iter()
        .rev()
        .filter_map(|message| message.model_info.as_ref())
    {
        provider = provider.or_else(|| known(&identity.provider));
        model = model.or_else(|| known(&identity.id));
        if provider.is_some() && model.is_some() {
            break;
        }
    }
    (provider.map(str::to_owned), model.map(str::to_owned))
}

fn valid_cost(cost: f64) -> Option<f64> {
    (cost.is_finite() && cost >= 0.0).then_some(cost)
}

fn summarize_usage(messages: &[AgentMessage]) -> Option<AgentUsage> {
    let mut totals: Option<AgentUsage> = None;
    for usage in messages.iter().filter_map(|msg| msg.metrics.as_ref()) {
        let sum = totals.get_or_insert_with(AgentUsage::default);
        sum.input_tokens = sum.input_tokens.saturating_add(usage.input_tokens);
        sum.output_tokens = sum.output_tokens.saturating_add(usage.output_tokens);
        sum.cache_read_tokens = sum
            .cache_read_tokens
            .saturating_add(usage.cache_read_tokens);
        sum.cache_write_tokens = sum
            .cache_write_tokens
            .saturating_add(usage.cache_write_tokens);
        if let Some(tokens) = usage.reasoning_token_count {
            let total = sum.reasoning_token_count.get_or_insert(0);
            *total = total.saturating_add(tokens);
        }
        if let Some(cost) = usage.total_cost.and_then(valid_cost) {
            // Do not report infinity if a transcript contains unreasonable costs.
            sum.total_cost = Some((sum.total_cost.unwrap_or(0.0) + cost).min(f64::MAX));
        }
    }
    totals
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        AgentConfig, ModelInfoRef,
        core::{ManagedSession, SessionSearchInput},
    };
    use serde_json::json;

    fn assistant(text: &str, metrics: AgentUsage) -> AgentMessage {
        let mut message = AgentMessage::new(
            AgentMessageRole::Assistant,
            vec![AgentMessagePart::text(text)],
        );
        message.metrics = Some(metrics);
        message
    }

    #[test]
    fn hydrates_transcript_only_sessions() {
        let dir = tempfile::tempdir().unwrap();
        let store = SessionStore::new(dir.path());
        let mut first = assistant(
            "initial reply",
            AgentUsage {
                input_tokens: 10,
                output_tokens: 3,
                cache_read_tokens: 7,
                cache_write_tokens: 9,
                total_cost: Some(0.25),
                ..Default::default()
            },
        );
        first.model_info = Some(ModelInfoRef {
            id: "older-model".into(),
            provider: "provider".into(),
        });
        let mut last = assistant(
            "another reply",
            AgentUsage {
                input_tokens: 5,
                output_tokens: 1,
                reasoning_token_count: Some(2),
                total_cost: Some(0.5),
                ..Default::default()
            },
        );
        last.model_info = Some(ModelInfoRef {
            id: "latest-model".into(),
            provider: "Unknown".into(),
        });
        let messages = [
            AgentMessage::user("<mode_notice>internal</mode_notice>"),
            AgentMessage::user(
                "<user_input mode=\"plan\">Inspect src\nthen add tests</user_input>",
            ),
            first,
            last,
        ];
        store.save("chat", &messages).unwrap();

        let record = store.read_history_record("chat").unwrap().unwrap();
        assert_eq!(
            record.prompt.as_deref(),
            Some("Inspect src\nthen add tests")
        );
        assert_eq!(
            record.metadata.title.as_deref(),
            Some("Inspect src then add tests")
        );
        assert_eq!(record.provider.as_deref(), Some("provider"));
        assert_eq!(record.model.as_deref(), Some("latest-model"));
        assert_eq!(record.metadata.total_cost, Some(0.75));
        assert_eq!(
            record.metadata.usage,
            Some(AgentUsage {
                input_tokens: 15,
                output_tokens: 4,
                cache_read_tokens: 7,
                cache_write_tokens: 9,
                reasoning_token_count: Some(2),
                total_cost: Some(0.75),
            })
        );
        assert_eq!(store.read_messages("chat").unwrap(), messages);
        assert_eq!(store.list_history_records(None).unwrap(), [record]);
        assert!(store.list_history_records(Some(0)).unwrap().is_empty());
    }

    #[test]
    fn manifest_metadata_overrides_inference_and_survives_reopen() {
        let dir = tempfile::tempdir().unwrap();
        let store = SessionStore::new(dir.path());
        let _session = ManagedSession::create(
            store.clone(),
            "chat",
            AgentConfig {
                model: Some(std::sync::Arc::new(Reply)),
                ..Default::default()
            },
        )
        .unwrap();
        store
            .save(
                "chat",
                &[
                    AgentMessage::user("Search for needle"),
                    assistant(
                        "answer",
                        AgentUsage {
                            input_tokens: 10,
                            total_cost: Some(0.25),
                            ..Default::default()
                        },
                    ),
                ],
            )
            .unwrap();
        let manifests = SessionManifestStore::from_store(&store);
        let mut manifest = manifests.read("chat").unwrap().unwrap();
        manifest.provider = Some("unknown".into());
        manifest.model = Some(" row-model ".into());
        manifest.metadata = json!({
            "title": "  Pinned title  ",
            "prompt": "  Original prompt\nwith a second line  ",
            "provider": { "id": "manifest-provider" },
            "usage": { "inputTokens": 100, "outputTokens": 8, "cacheReadTokens": 1, "cacheWriteTokens": 2 },
            "totalCost": 0.0,
        }).as_object().unwrap().clone();
        manifests.write(&manifest).unwrap();

        let store = SessionStore::new(dir.path());
        let record = store.read_history_record("chat").unwrap().unwrap();
        assert_eq!(
            record.prompt.as_deref(),
            Some("Original prompt\nwith a second line")
        );
        assert_eq!(record.metadata.title.as_deref(), Some("Pinned title"));
        assert_eq!(record.provider.as_deref(), Some("manifest-provider"));
        assert_eq!(record.model.as_deref(), Some("row-model"));
        assert_eq!(record.metadata.total_cost, Some(0.0));
        let usage = record.metadata.usage.unwrap();
        assert_eq!(usage.input_tokens, 100);
        assert_eq!(usage.total_cost, Some(0.0));
        let hits = store
            .search_messages(&SessionSearchInput::new("needle"))
            .unwrap();
        assert_eq!(hits[0].title, "Pinned title");
        assert_eq!(hits[0].ordinal, 0);

        manifest.metadata.remove("title");
        manifest
            .metadata
            .insert("totalCost".into(), json!("invalid"));
        manifests.write(&manifest).unwrap();
        let record = store.read_history_record("chat").unwrap().unwrap();
        assert_eq!(record.metadata.title.as_deref(), Some("Original prompt"));
        assert_eq!(record.metadata.total_cost, Some(0.25));
        assert_eq!(record.metadata.usage.unwrap().input_tokens, 100);
    }

    struct Reply;
    impl crate::AgentModel for Reply {
        fn stream(
            &self,
            _: crate::AgentModelRequest,
        ) -> futures::stream::BoxStream<'static, crate::AgentModelEvent> {
            use crate::{AgentModelEvent, AgentModelFinishReason};
            Box::pin(futures::stream::iter([
                AgentModelEvent::TextDelta {
                    text: "answer".into(),
                },
                AgentModelEvent::Usage {
                    usage: AgentUsage {
                        input_tokens: 5,
                        output_tokens: 2,
                        total_cost: Some(0.25),
                        ..Default::default()
                    },
                },
                AgentModelEvent::Finish {
                    reason: AgentModelFinishReason::Stop,
                    request_id: None,
                    error: None,
                    error_class: None,
                    error_retryable: None,
                },
            ]))
        }
    }

    #[tokio::test]
    async fn reads_managed_run_totals_after_resume() {
        let dir = tempfile::tempdir().unwrap();
        let store = SessionStore::new(dir.path());
        let config = || AgentConfig {
            model: Some(std::sync::Arc::new(Reply)),
            ..Default::default()
        };
        let mut session = ManagedSession::create(store.clone(), "chat", config()).unwrap();
        session.run("first prompt").await.unwrap();
        drop(session);
        let mut session = ManagedSession::resume(store.clone(), "chat", config()).unwrap();
        session.run("second prompt").await.unwrap();

        let record = store.read_history_record("chat").unwrap().unwrap();
        assert_eq!(record.prompt.as_deref(), Some("first prompt"));
        assert_eq!(record.metadata.title.as_deref(), Some("first prompt"));
        assert_eq!(record.metadata.total_cost, Some(0.5));
        let usage = record.metadata.usage.unwrap();
        assert_eq!(usage.input_tokens, 10);
        assert_eq!(usage.output_tokens, 4);
    }

    #[cfg(feature = "sqlite")]
    #[test]
    fn reads_metadata_from_configured_adapter() {
        use crate::core::SqliteSessionPersistence;
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("history.sqlite");
        let store = SessionStore::with_persistence_adapter(
            dir.path(),
            SqliteSessionPersistence::open(&db_path).unwrap(),
        );
        let _session = ManagedSession::create(
            store.clone(),
            "chat",
            AgentConfig {
                model: Some(std::sync::Arc::new(Reply)),
                ..Default::default()
            },
        )
        .unwrap();
        let manifests = SessionManifestStore::from_store(&store);
        let mut manifest = manifests.read("chat").unwrap().unwrap();
        manifest
            .metadata
            .insert("title".into(), json!("SQLite title"));
        manifests.write(&manifest).unwrap();
        assert_eq!(
            store.list_history_records(None).unwrap()[0]
                .metadata
                .title
                .as_deref(),
            Some("SQLite title")
        );
    }

    #[test]
    fn handles_empty_and_assistant_only_sessions() {
        let dir = tempfile::tempdir().unwrap();
        let store = SessionStore::new(dir.path());
        assert!(store.read_history_record("missing").unwrap().is_none());
        assert_eq!(
            store.read_history_record("../bad").unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
        store.create("empty").unwrap();
        let empty = store.read_history_record("empty").unwrap().unwrap();
        assert_eq!(empty.prompt, None);
        assert_eq!(empty.metadata, SessionHistoryMetadata::default());

        let reply = AgentMessage::new(
            AgentMessageRole::Assistant,
            vec![AgentMessagePart::text("é".repeat(60))],
        );
        store.save("assistant", &[reply]).unwrap();
        let record = store.read_history_record("assistant").unwrap().unwrap();
        assert_eq!(record.prompt, None);
        assert_eq!(
            record.metadata.title.unwrap(),
            format!("{}...", "é".repeat(47))
        );
        assert_eq!(record.metadata.total_cost, None);
    }
}
