use thiserror::Error;

/// Error konfigurasi/konstruksi. Kegagalan saat run tidak memakai tipe ini,
/// melainkan dilaporkan lewat `AgentRunResult { status: Failed, error, .. }`.
#[derive(Debug, Error)]
pub enum AgentError {
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),
    #[error("unknown provider: '{0}'")]
    UnknownProvider(String),
}
