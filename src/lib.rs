//! # loccle
//!
//! Rust-based AI Agent SDK modeled after the Cline SDK harness.
//!
//! ## API layers
//!
//! - [`types`]: shared message, event, and model contracts.
//! - [`llms`]: provider adapters that implement [`AgentModel`].
//! - [`agent`], [`hooks`], [`tool`]: the in-memory runtime and extension points.
//! - `core`: optional sessions, persistence, compaction, and host tools.
//!
//! The `core` feature is on by default; disable default features to build the
//! runtime and providers without stateful services. `sqlite` enables `core`
//! and adds an alternate session-record backend. Standard runtime imports,
//! such as [`Agent`] and [`AgentConfig`], are re-exported from the crate root.
//!
//! ```no_run
//! use serde::{Deserialize, Serialize};
//! use serde_json::json;
//! use loccle::{Agent, AgentConfig, create_tool};
//! use std::convert::Infallible;
//!
//! #[derive(Deserialize)]
//! struct WeatherInput {
//!     city: String,
//! }
//!
//! #[derive(Serialize)]
//! struct WeatherOutput {
//!     forecast: String,
//! }
//!
//! # #[tokio::main]
//! # async fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let get_weather = create_tool(
//!     "get_weather",
//!     "Return the current weather for a city.",
//!     json!({
//!         "type": "object",
//!         "properties": { "city": { "type": "string" } },
//!         "required": ["city"],
//!     }),
//!     |input: WeatherInput, _ctx| async move {
//!         Ok::<_, Infallible>(WeatherOutput {
//!             forecast: format!("sunny in {}", input.city),
//!         })
//!     },
//! )
//! .arced();
//!
//! let mut agent = Agent::new(AgentConfig {
//!     provider_id: "openai-compatible".into(),
//!     model_id: "your-model-name".into(),
//!     api_key: std::env::var("PROVIDER_API_KEY").ok(),
//!     base_url: Some("https://your-provider.com/v1".into()),
//!     tools: vec![get_weather],
//!     ..Default::default()
//! })?;
//!
//! let result = agent.run("What's the weather in Jakarta?").await;
//! println!("{}", result.output_text);
//! # Ok(())
//! # }
//! ```

pub mod agent;
#[cfg(feature = "core")]
pub mod core;
pub mod error;
pub mod hooks;
pub mod llms;
pub mod tool;
pub mod types;

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;

pub use agent::{
    AbortHandle, Agent, AgentConfig, AgentEventListener, AgentRuntime,
    CONTENT_FILTER_EMPTY_TURN_MESSAGE, CONTEXT_WINDOW_OVERFLOW_NO_RECOVERY_MESSAGE,
    CONTEXT_WINDOW_OVERFLOW_NOTHING_TO_COMPACT_MESSAGE,
    CONTEXT_WINDOW_OVERFLOW_RECOVERY_FAILED_MESSAGE, MAX_TOKENS_INCOMPLETE_TURN_MESSAGE,
    MAX_TOKENS_RECOVERY_LIMIT, MAX_TOKENS_RECOVERY_NUDGE, PROVIDER_ERROR_MAX_RETRIES,
    PROVIDER_ERROR_RETRY_BASE_DELAY_MS, PROVIDER_ERROR_RETRY_MAX_DELAY_MS, SteerHandle,
    SubscriptionId, create_agent,
};
pub use error::AgentError;
pub use hooks::{
    AfterModelHook, AfterRunHook, AfterToolHook, AgentAfterModelContext, AgentAfterRunContext,
    AgentAfterToolContext, AgentAfterToolResult, AgentBeforeModelContext, AgentBeforeModelResult,
    AgentBeforeToolContext, AgentBeforeToolResult, AgentPrepareTurnContext, AgentPrepareTurnResult,
    AgentRunLifecycleContext, AgentRunStartResult, AgentRuntimeHooks, AgentRuntimePlugin,
    AgentRuntimePluginContext, AgentRuntimePluginSetup, AgentStopControl, BeforeModelHook,
    BeforeRunHook, BeforeToolHook, ConsumePendingUserMessageHandler, FunctionPlugin, OnEventHook,
    PrepareTurnHandler, TOOL_REJECTION_SUFFIX, ToolApprovalHandler, ToolApprovalRequest,
    ToolApprovalResult, ToolPolicy, USER_REJECTED_TOOL_REASON, approval_handler, create_plugin,
    pending_user_message_handler, prepare_turn_handler, resolve_tool_policy, try_approval_handler,
};
pub use llms::{
    ProviderConfig, classify_http_error, classify_provider_error, classify_provider_error_value,
    create_model, is_retryable_http_status, is_retryable_provider_error,
    is_retryable_provider_error_value,
};
pub use tool::{
    AgentTool, AgentToolContext, FunctionTool, ToolError, create_tool,
    normalize_json_like_strings_for_schema, normalize_tool_input_schema, try_create_tool,
};
pub use types::*;
