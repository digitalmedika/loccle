use super::{SessionLiveHistory, SessionStore};
use crate::{Agent, AgentConfig, AgentError, AgentMessage, AgentRunInput, AgentRunResult};
use std::io;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ManagedSessionError {
    #[error(transparent)]
    Agent(#[from] AgentError),
    #[error(transparent)]
    Store(#[from] io::Error),
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        AgentModel, AgentModelEvent, AgentModelFinishReason, AgentModelRequest, AgentRunStatus,
    };
    use futures::stream::{self, BoxStream};
    use std::sync::Arc;

    struct Reply(bool);
    impl AgentModel for Reply {
        fn stream(&self, _: AgentModelRequest) -> BoxStream<'static, AgentModelEvent> {
            Box::pin(stream::iter([
                AgentModelEvent::TextDelta {
                    text: "reply".into(),
                },
                AgentModelEvent::Finish {
                    reason: if self.0 {
                        AgentModelFinishReason::Error
                    } else {
                        AgentModelFinishReason::Stop
                    },
                    request_id: None,
                    error: self.0.then(|| "model failed".into()),
                    error_class: None,
                    error_retryable: Some(false),
                },
            ]))
        }
    }
    fn config(fail: bool) -> AgentConfig {
        AgentConfig {
            model: Some(Arc::new(Reply(fail))),
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn resume_preserves_history_and_saves_failed_runs() {
        let dir = tempfile::tempdir().unwrap();
        let store = SessionStore::new(dir.path());
        let mut first = ManagedSession::create(store.clone(), "chat", config(false)).unwrap();
        assert_eq!(
            first.agent().snapshot().conversation_id.as_deref(),
            Some("chat")
        );
        assert_eq!(
            first.run("hello").await.unwrap().status,
            AgentRunStatus::Completed
        );
        let prefix = store.load("chat").unwrap();
        assert_eq!(prefix, first.agent().messages());
        drop(first);
        let mut resumed = ManagedSession::resume(store.clone(), "chat", config(true)).unwrap();
        assert_eq!(resumed.live_history().messages(), prefix);
        let result = resumed.run("again").await.unwrap();
        assert_eq!(result.status, AgentRunStatus::Failed);
        let history = store.load("chat").unwrap();
        assert!(history.starts_with(&prefix) && history.len() > prefix.len());
        assert_eq!(history, resumed.agent().messages());
    }

    #[tokio::test]
    async fn save_error_keeps_original_result_and_retryable_history() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("store");
        let store = SessionStore::new(&root);
        let mut session = ManagedSession::create(store.clone(), "a", config(true)).unwrap();
        std::fs::remove_dir_all(&root).unwrap();
        std::fs::write(&root, "not a directory").unwrap();
        let error = session.run("hello").await.unwrap_err();
        assert_eq!(error.result.status, AgentRunStatus::Failed);
        assert!(error.result.error.unwrap().contains("model failed"));
        std::fs::remove_file(root).unwrap();
        session.save().unwrap();
        assert_eq!(store.load("a").unwrap(), session.agent().messages());
    }

    #[tokio::test]
    async fn live_messages_prefer_the_resident_conversation() {
        let dir = tempfile::tempdir().unwrap();
        let store = SessionStore::new(dir.path());
        let mut session = ManagedSession::create(store.clone(), "live", config(false)).unwrap();
        // An empty live view falls back to the stored transcript.
        let persisted = AgentMessage::user("persisted");
        store
            .save("live", std::slice::from_ref(&persisted))
            .unwrap();
        assert_eq!(session.read_live_messages().unwrap(), [persisted]);

        session.run("hello").await.unwrap();
        let live = session.agent().messages().to_vec();
        // A lagging transcript must not hide the resident conversation.
        store.save("live", &[]).unwrap();
        assert_eq!(session.read_live_messages().unwrap(), live);
        assert_eq!(session.live_history().messages(), live);
    }
}

/// The run finished, but its history could not be saved. Inspect `result`
/// for the original status (including provider failures and aborts).
#[derive(Debug, Error)]
#[error("could not save session history: {source}")]
pub struct SessionSaveError {
    pub source: io::Error,
    pub result: Box<AgentRunResult>,
}

/// An agent whose full transcript is saved after each run. Use one writer per
/// session ID: independently resumed agents do not merge concurrent changes.
pub struct ManagedSession {
    id: String,
    agent: Agent,
    store: SessionStore,
    live: SessionLiveHistory,
}

impl ManagedSession {
    fn agent_for(id: &str, mut config: AgentConfig) -> Result<Agent, AgentError> {
        config.session_id = Some(id.to_owned());
        config.conversation_id.get_or_insert_with(|| id.to_owned());
        Agent::new(config)
    }

    fn attach(store: SessionStore, id: String, mut agent: Agent) -> Self {
        let live = SessionLiveHistory::attach(&mut agent);
        Self {
            agent,
            store,
            id,
            live,
        }
    }

    /// Create a new empty session without overwriting an existing one.
    pub fn create(
        store: SessionStore,
        id: impl Into<String>,
        config: AgentConfig,
    ) -> Result<Self, ManagedSessionError> {
        let id = id.into();
        let agent = Self::agent_for(&id, config)?;
        store.create(&id)?;
        Ok(Self::attach(store, id, agent))
    }

    /// Restore the transcript, propagating missing or malformed session errors.
    pub fn resume(
        store: SessionStore,
        id: impl Into<String>,
        config: AgentConfig,
    ) -> Result<Self, ManagedSessionError> {
        let id = id.into();
        let mut agent = Self::agent_for(&id, config)?;
        agent.restore(store.load(&id)?);
        Ok(Self::attach(store, id, agent))
    }

    pub fn id(&self) -> &str {
        &self.id
    }

    pub fn agent(&self) -> &Agent {
        &self.agent
    }

    pub fn live_history(&self) -> SessionLiveHistory {
        self.live.clone()
    }

    /// Cline `readLiveMessages`: the resident conversation is authoritative
    /// because the stored transcript only catches up when a run finishes, so a
    /// mid-run or aborted read would otherwise miss the in-flight exchange.
    /// Falls back to the stored transcript when the live view is empty.
    pub fn read_live_messages(&self) -> io::Result<Vec<AgentMessage>> {
        let live = self.live.messages();
        if !live.is_empty() {
            return Ok(live);
        }
        self.store.read_messages(&self.id)
    }

    /// Save the current history, e.g. to retry a failed save without rerunning tools.
    pub fn save(&self) -> io::Result<()> {
        self.store.save(&self.id, self.agent.messages())
    }

    /// `Ok` means persistence succeeded, not necessarily that the agent completed successfully.
    pub async fn run(
        &mut self,
        input: impl Into<AgentRunInput>,
    ) -> Result<AgentRunResult, SessionSaveError> {
        let result = self.agent.run(input).await;
        match self.save() {
            Ok(()) => Ok(result),
            Err(source) => Err(SessionSaveError {
                source,
                result: Box::new(result),
            }),
        }
    }
}
