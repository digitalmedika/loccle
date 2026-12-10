use crate::{Agent, AgentEvent, AgentMessage};
use std::sync::{Arc, RwLock};

/// Read-only in-memory history for a resident managed session. Can be cloned
/// before starting a run and queried while the model or a tool is still busy.
/// Only committed messages are included, never incomplete token deltas or
/// a compacted request projection. Dropping the session freezes this view.
#[derive(Clone)]
pub struct SessionLiveHistory(Arc<RwLock<Vec<AgentMessage>>>);
impl SessionLiveHistory {
    pub(super) fn attach(agent: &mut Agent) -> Self {
        let history = Self(Arc::new(RwLock::new(agent.messages().to_vec())));
        let state = Arc::clone(&history.0);
        agent.subscribe(move |event| {
            if let AgentEvent::MessageAdded { snapshot, .. } = event {
                // Steering can insert before a pending tool call instead of appending.
                state
                    .write()
                    .unwrap_or_else(|p| p.into_inner())
                    .clone_from(&snapshot.messages);
            }
        });
        history
    }
    pub fn messages(&self) -> Vec<AgentMessage> {
        self.0.read().unwrap_or_else(|p| p.into_inner()).clone()
    }
}
