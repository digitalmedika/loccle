use thiserror::Error;

/// Error konfigurasi/konstruksi. Kegagalan saat run tidak memakai tipe ini,
/// melainkan dilaporkan lewat `AgentRunResult { status: Failed, error, .. }`.
#[derive(Debug, Error)]
pub enum AgentError {
    #[error("konfigurasi tidak valid: {0}")]
    InvalidConfig(String),
    #[error("provider tidak dikenal: '{0}'")]
    UnknownProvider(String),
}
