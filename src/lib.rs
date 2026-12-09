//! # sontoloyo
//!
//! AI Agent SDK berbasis Rust yang mencontoh harness SDK cline.
//!
//! ```no_run
//! use sontoloyo::{Agent, AgentConfig};
//!
//! # #[tokio::main]
//! # async fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let mut agent = Agent::new(AgentConfig {
//!     provider_id: "openai-compatible".into(),
//!     model_id: "your-model-name".into(),
//!     api_key: std::env::var("PROVIDER_API_KEY").ok(),
//!     base_url: Some("https://your-provider.com/v1".into()),
//!     ..Default::default()
//! })?;
//!
//! let result = agent.run("Halo!").await;
//! println!("{}", result.output_text);
//! # Ok(())
//! # }
//! ```

pub mod agent;
pub mod error;
pub mod llms;
pub mod types;

pub use agent::{AbortHandle, Agent, AgentConfig, AgentEventListener, SubscriptionId};
pub use error::AgentError;
pub use llms::{ProviderConfig, create_model};
pub use types::*;
