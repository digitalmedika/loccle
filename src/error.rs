use thiserror::Error;

/// Configuration/construction error. Failures during a run do not use this type;
/// they are reported via `AgentRunResult { status: Failed, error, .. }`.
#[derive(Debug, Error)]
pub enum AgentError {
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),
    #[error("unknown provider: '{0}'")]
    UnknownProvider(String),
}
