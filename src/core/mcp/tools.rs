//! Conversion from MCP server tools into Loccle [`AgentTool`] instances and
//! disabled-tool policy helpers.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use serde_json::Value;

use crate::{AgentTool, ToolError, ToolPolicy, ToolResultPolicy, create_tool};

use super::apps::is_mcp_tool_visible_to_model;
use super::name_transform::default_mcp_tool_name_transform;
use super::types::{
    McpError, McpToolCallRequest, McpToolDescriptor, McpToolNameTransform, McpToolProvider,
};

/// Options for [`create_mcp_tools`].
pub struct CreateMcpToolsOptions {
    pub server_name: String,
    pub provider: Arc<dyn McpToolProvider>,
    pub name_transform: Option<McpToolNameTransform>,
    pub timeout: Option<Duration>,
    pub retryable: Option<bool>,
    pub max_retries: Option<u32>,
}

impl CreateMcpToolsOptions {
    pub fn new(server_name: impl Into<String>, provider: Arc<dyn McpToolProvider>) -> Self {
        Self {
            server_name: server_name.into(),
            provider,
            name_transform: None,
            timeout: None,
            retryable: None,
            max_retries: None,
        }
    }
}

fn default_mcp_description(server_name: &str, tool: &McpToolDescriptor) -> String {
    if let Some(base) = tool.description.as_deref().map(str::trim)
        && !base.is_empty()
    {
        return base.to_string();
    }
    format!(
        "Execute MCP tool \"{}\" from server \"{server_name}\".",
        tool.name
    )
}

/// Convert the model-visible tools advertised by an MCP server into [`AgentTool`]s.
///
/// Behavior:
/// - filters out app-only tools (`!is_mcp_tool_visible_to_model`)
/// - transforms tool names via `name_transform` (default [`default_mcp_tool_name_transform`])
/// - opts into [`ToolResultPolicy::CacheOversized`]
/// - forwards tool arguments and [`crate::AgentToolContext`] to `provider.call_tool`
pub async fn create_mcp_tools(
    options: CreateMcpToolsOptions,
) -> Result<Vec<Arc<dyn AgentTool>>, McpError> {
    let descriptors = options.provider.list_tools(&options.server_name).await?;
    Ok(create_mcp_tools_from_descriptors(descriptors, options))
}

/// Synchronous variant of [`create_mcp_tools`] when tool descriptors have already
/// been fetched (avoids a duplicate `list_tools` round trip).
pub fn create_mcp_tools_from_descriptors(
    descriptors: Vec<McpToolDescriptor>,
    options: CreateMcpToolsOptions,
) -> Vec<Arc<dyn AgentTool>> {
    let name_transform: McpToolNameTransform = options
        .name_transform
        .unwrap_or_else(|| Arc::new(default_mcp_tool_name_transform));

    descriptors
        .into_iter()
        .filter(is_mcp_tool_visible_to_model)
        .map(|descriptor| {
            let agent_tool_name = (name_transform)(&options.server_name, &descriptor.name);
            let description = default_mcp_description(&options.server_name, &descriptor);
            let server_name = options.server_name.clone();
            let tool_name = descriptor.name;
            let provider = Arc::clone(&options.provider);

            let mut tool = create_tool(
                agent_tool_name,
                description,
                descriptor.input_schema,
                move |input: Value, context| {
                    let provider = Arc::clone(&provider);
                    let server_name = server_name.clone();
                    let tool_name = tool_name.clone();
                    async move {
                        let arguments = match input {
                            Value::Object(map) => Some(map),
                            _ => None,
                        };
                        provider
                            .call_tool(McpToolCallRequest {
                                server_name,
                                tool_name,
                                arguments,
                                context: Some(context),
                            })
                            .await
                            .map_err(|err| ToolError::new(err.to_string()))
                    }
                },
            )
            .result_policy(ToolResultPolicy::CacheOversized);

            if let Some(timeout) = options.timeout {
                tool = tool.timeout(timeout);
            }
            if let Some(retryable) = options.retryable {
                tool = tool.retryable(retryable);
            }
            if let Some(max_retries) = options.max_retries {
                tool = tool.max_retries(max_retries);
            }
            tool.arced()
        })
        .collect()
}

/// Build a single disabled [`ToolPolicy`] map entry for an MCP tool.
pub fn create_disabled_mcp_tool_policy(
    server_name: &str,
    tool_name: &str,
    name_transform: Option<&McpToolNameTransform>,
) -> HashMap<String, ToolPolicy> {
    let transformed = match name_transform {
        Some(transform) => transform(server_name, tool_name),
        None => default_mcp_tool_name_transform(server_name, tool_name),
    };
    HashMap::from([(
        transformed,
        ToolPolicy {
            enabled: Some(false),
            auto_approve: None,
        },
    )])
}

/// Build disabled [`ToolPolicy`] entries for multiple MCP tools on one server.
pub fn create_disabled_mcp_tool_policies<I, S>(
    server_name: &str,
    tool_names: I,
    name_transform: Option<&McpToolNameTransform>,
) -> HashMap<String, ToolPolicy>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut policies = HashMap::new();
    for tool_name in tool_names {
        policies.extend(create_disabled_mcp_tool_policy(
            server_name,
            tool_name.as_ref(),
            name_transform,
        ));
    }
    policies
}
