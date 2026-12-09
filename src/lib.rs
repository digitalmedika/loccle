//! # sontoloyo
//!
//! Rust-based AI Agent SDK modeled after the Cline SDK harness.
//!
//! ```no_run
//! use serde::{Deserialize, Serialize};
//! use serde_json::json;
//! use sontoloyo::{Agent, AgentConfig, create_tool};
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
pub mod error;
pub mod hooks;
pub mod llms;
pub mod tool;
pub mod types;

pub use agent::{
    AbortHandle, Agent, AgentConfig, AgentEventListener, AgentRuntime, SubscriptionId, create_agent,
};
pub use error::AgentError;
pub use hooks::{
    AfterModelHook, AfterRunHook, AfterToolHook, AgentAfterModelContext, AgentAfterRunContext,
    AgentAfterToolContext, AgentAfterToolResult, AgentBeforeModelContext, AgentBeforeModelResult,
    AgentBeforeToolContext, AgentBeforeToolResult, AgentPrepareTurnContext, AgentPrepareTurnResult,
    AgentRunLifecycleContext, AgentRunStartResult, AgentRuntimeHooks, AgentRuntimePlugin,
    AgentRuntimePluginContext, AgentRuntimePluginSetup, AgentStopControl, BeforeModelHook,
    BeforeRunHook, BeforeToolHook, FunctionPlugin, OnEventHook, PrepareTurnHandler,
    TOOL_REJECTION_SUFFIX, ToolApprovalHandler, ToolApprovalRequest, ToolApprovalResult,
    ToolPolicy, USER_REJECTED_TOOL_REASON, approval_handler, create_plugin, prepare_turn_handler,
    resolve_tool_policy, try_approval_handler,
};
pub use llms::{ProviderConfig, create_model};
pub use tool::{
    AgentTool, AgentToolContext, FunctionTool, ToolError, create_tool,
    normalize_json_like_strings_for_schema, normalize_tool_input_schema, try_create_tool,
};
pub use types::*;
