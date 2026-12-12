//! MCP Apps extension metadata, visibility filtering, and session runtime.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use super::name_transform::default_mcp_tool_name_transform;
use super::types::{
    McpError, McpManager, McpResourceReadRequest, McpResourceReadResult, McpToolCallRequest,
    McpToolCallResult, McpToolDescriptor, McpToolNameTransform,
};

pub const MCP_APPS_EXTENSION_ID: &str = "io.modelcontextprotocol/ui";
pub const MCP_APP_MIME_TYPE: &str = "text/html;profile=mcp-app";
pub const MCP_APP_RESOURCE_URI_SCHEME: &str = "ui";

/// Visibility target for an MCP Apps tool (`_meta.ui.visibility`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum McpAppToolVisibility {
    Model,
    App,
}

/// Parsed UI metadata for an MCP tool (`_meta.ui`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McpAppToolMeta {
    pub resource_uri: Option<String>,
    pub visibility: Vec<McpAppToolVisibility>,
}

const DEFAULT_VISIBILITY: &[McpAppToolVisibility] = &[
    McpAppToolVisibility::Model,
    McpAppToolVisibility::App,
];

/// Build the MCP client `capabilities` payload advertising MCP Apps UI support.
pub fn create_mcp_apps_client_capabilities() -> Value {
    json!({
        "extensions": {
            MCP_APPS_EXTENSION_ID: {
                "mimeTypes": [MCP_APP_MIME_TYPE]
            }
        }
    })
}

/// Returns `true` when `uri` is a syntactically valid `ui://` resource URI.
pub fn is_mcp_app_resource_uri(uri: &str) -> bool {
    reqwest::Url::parse(uri)
        .map(|parsed| parsed.scheme().eq_ignore_ascii_case(MCP_APP_RESOURCE_URI_SCHEME))
        .unwrap_or(false)
}

/// Extract MCP Apps UI metadata from a tool's `_meta` map, if present.
pub fn get_mcp_app_tool_meta(meta: Option<&Map<String, Value>>) -> Option<McpAppToolMeta> {
    let ui = meta?.get("ui")?.as_object()?;
    let resource_uri = ui
        .get("resourceUri")
        .and_then(Value::as_str)
        .filter(|uri| is_mcp_app_resource_uri(uri))
        .map(String::from);

    let visibility = match ui.get("visibility").and_then(Value::as_array) {
        Some(entries) => entries
            .iter()
            .filter_map(|entry| match entry.as_str() {
                Some("model") => Some(McpAppToolVisibility::Model),
                Some("app") => Some(McpAppToolVisibility::App),
                _ => None,
            })
            .collect(),
        None => DEFAULT_VISIBILITY.to_vec(),
    };

    Some(McpAppToolMeta {
        resource_uri,
        visibility,
    })
}

/// Returns `true` if the tool should be exposed to the LLM model.
pub fn is_mcp_tool_visible_to_model(tool: &McpToolDescriptor) -> bool {
    get_mcp_app_tool_meta(tool.meta.as_ref())
        .map(|meta| meta.visibility.contains(&McpAppToolVisibility::Model))
        .unwrap_or(true)
}

/// Returns `true` if the tool may be invoked by an MCP App UI.
pub fn is_mcp_tool_visible_to_app(tool: &McpToolDescriptor) -> bool {
    get_mcp_app_tool_meta(tool.meta.as_ref())
        .map(|meta| meta.visibility.contains(&McpAppToolVisibility::App))
        .unwrap_or(true)
}

/// Binding linking an agent tool name to its MCP server, original tool name, and `ui://` resource.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct McpAppToolBinding {
    pub server_name: String,
    pub tool_name: String,
    pub resource_uri: String,
}

/// Request to read a `ui://` resource through [`McpAppsRuntime`].
#[derive(Debug, Clone)]
pub struct McpAppResourceReadRequest {
    pub server_name: String,
    pub uri: String,
}

/// Request to invoke an app-visible MCP tool through [`McpAppsRuntime`].
#[derive(Debug, Clone)]
pub struct McpAppToolCallRequest {
    pub server_name: String,
    pub tool_name: String,
    pub arguments: Option<Map<String, Value>>,
}

/// Predicate checking whether a given transformed agent tool name is enabled in the session.
pub type McpToolEnabledCheck = Arc<dyn Fn(&str) -> bool + Send + Sync>;

/// Options for [`create_mcp_apps_runtime`].
pub struct CreateMcpAppsRuntimeOptions {
    pub manager: Arc<dyn McpManager>,
    pub server_names: Vec<String>,
    pub agent_tools: HashMap<String, Vec<McpToolDescriptor>>,
    pub name_transform: Option<McpToolNameTransform>,
    pub is_tool_enabled: Option<McpToolEnabledCheck>,
}

/// Session-scoped MCP Apps helper mediating `ui://` resource reads and app-initiated tool calls.
pub struct McpAppsRuntime {
    manager: Arc<dyn McpManager>,
    server_names: HashSet<String>,
    app_tool_bindings: HashMap<String, Option<McpAppToolBinding>>,
    name_transform: McpToolNameTransform,
    is_tool_enabled: Option<McpToolEnabledCheck>,
}

impl McpAppsRuntime {
    /// Look up the UI binding for an agent tool name.
    pub fn resolve_tool(&self, agent_tool_name: &str) -> Option<McpAppToolBinding> {
        self.app_tool_bindings
            .get(agent_tool_name)
            .and_then(|binding| binding.clone())
    }

    /// Read a `ui://` resource from a server enabled in this session.
    pub async fn read_resource(
        &self,
        request: McpAppResourceReadRequest,
    ) -> Result<McpResourceReadResult, McpError> {
        self.require_server(&request.server_name)?;
        if !is_mcp_app_resource_uri(&request.uri) {
            return Err(McpError::Config(format!(
                "MCP Apps can only read ui:// resources, not \"{}\".",
                request.uri
            )));
        }
        self.manager
            .read_resource(McpResourceReadRequest {
                server_name: request.server_name,
                uri: request.uri,
                context: None,
            })
            .await
    }

    /// Call an app-visible tool on a server enabled in this session.
    pub async fn call_tool(
        &self,
        request: McpAppToolCallRequest,
    ) -> Result<McpToolCallResult, McpError> {
        self.require_server(&request.server_name)?;
        let descriptors = self.manager.list_tools(&request.server_name).await?;
        let descriptor = descriptors
            .iter()
            .find(|d| d.name == request.tool_name)
            .ok_or_else(|| {
                McpError::Protocol(format!(
                    "MCP tool \"{}\" was not found on server \"{}\".",
                    request.tool_name, request.server_name
                ))
            })?;
        if !is_mcp_tool_visible_to_app(descriptor) {
            return Err(McpError::Config(format!(
                "MCP tool \"{}\" on server \"{}\" cannot be called by an app.",
                request.tool_name, request.server_name
            )));
        }
        if let Some(check) = &self.is_tool_enabled {
            let agent_name = (self.name_transform)(&request.server_name, &request.tool_name);
            if !check(&agent_name) {
                return Err(McpError::Config(format!(
                    "MCP tool \"{}\" on server \"{}\" is disabled for this session.",
                    request.tool_name, request.server_name
                )));
            }
        }
        self.manager
            .call_tool(McpToolCallRequest {
                server_name: request.server_name,
                tool_name: request.tool_name,
                arguments: request.arguments,
                context: None,
            })
            .await
    }

    fn require_server(&self, server_name: &str) -> Result<(), McpError> {
        if !self.server_names.contains(server_name) {
            return Err(McpError::UnknownServer(format!(
                "MCP server \"{server_name}\" is not available in this session."
            )));
        }
        Ok(())
    }
}

/// Construct a session-scoped [`McpAppsRuntime`].
pub fn create_mcp_apps_runtime(options: CreateMcpAppsRuntimeOptions) -> McpAppsRuntime {
    let server_names: HashSet<String> = options.server_names.into_iter().collect();
    let name_transform: McpToolNameTransform = options
        .name_transform
        .unwrap_or_else(|| Arc::new(default_mcp_tool_name_transform));

    let mut app_tool_bindings = HashMap::new();
    for (server_name, descriptors) in options.agent_tools {
        for descriptor in descriptors
            .into_iter()
            .filter(is_mcp_tool_visible_to_model)
        {
            let resource_uri = get_mcp_app_tool_meta(descriptor.meta.as_ref())
                .and_then(|meta| meta.resource_uri);
            let agent_tool_name = (name_transform)(&server_name, &descriptor.name);
            let binding = resource_uri.map(|uri| McpAppToolBinding {
                server_name: server_name.clone(),
                tool_name: descriptor.name,
                resource_uri: uri,
            });
            app_tool_bindings.insert(agent_tool_name, binding);
        }
    }

    McpAppsRuntime {
        manager: options.manager,
        server_names,
        app_tool_bindings,
        name_transform,
        is_tool_enabled: options.is_tool_enabled,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn descriptor_with_meta(meta: Option<Value>) -> McpToolDescriptor {
        McpToolDescriptor {
            name: "test".into(),
            description: None,
            input_schema: json!({"type": "object"}),
            annotations: None,
            meta: meta.and_then(|v| v.as_object().cloned()),
        }
    }

    #[test]
    fn advertises_mcp_apps_capabilities() {
        assert_eq!(
            create_mcp_apps_client_capabilities(),
            json!({
                "extensions": {
                    "io.modelcontextprotocol/ui": {
                        "mimeTypes": ["text/html;profile=mcp-app"]
                    }
                }
            })
        );
    }

    #[test]
    fn validates_ui_resource_uris() {
        assert!(is_mcp_app_resource_uri("ui://weather/view.html"));
        assert!(!is_mcp_app_resource_uri("https://example.test/view.html"));
        assert!(!is_mcp_app_resource_uri("not a uri"));
    }

    #[test]
    fn visibility_rules_match_spec() {
        let plain = descriptor_with_meta(None);
        assert_eq!(get_mcp_app_tool_meta(plain.meta.as_ref()), None);
        assert!(is_mcp_tool_visible_to_model(&plain));
        assert!(is_mcp_tool_visible_to_app(&plain));

        let with_uri =
            descriptor_with_meta(Some(json!({"ui": {"resourceUri": "ui://weather/view.html"}})));
        let meta = get_mcp_app_tool_meta(with_uri.meta.as_ref()).unwrap();
        assert_eq!(meta.resource_uri.as_deref(), Some("ui://weather/view.html"));
        assert_eq!(
            meta.visibility,
            vec![McpAppToolVisibility::Model, McpAppToolVisibility::App]
        );

        let app_only = descriptor_with_meta(Some(json!({"ui": {"visibility": ["app"]}})));
        assert!(!is_mcp_tool_visible_to_model(&app_only));
        assert!(is_mcp_tool_visible_to_app(&app_only));

        let model_only = descriptor_with_meta(Some(json!({"ui": {"visibility": ["model"]}})));
        assert!(is_mcp_tool_visible_to_model(&model_only));
        assert!(!is_mcp_tool_visible_to_app(&model_only));

        let invalid_uri_and_unknown = descriptor_with_meta(Some(json!({
            "ui": {
                "resourceUri": "https://example.test/view.html",
                "visibility": ["app", "everyone"]
            }
        })));
        let meta = get_mcp_app_tool_meta(invalid_uri_and_unknown.meta.as_ref()).unwrap();
        assert_eq!(meta.resource_uri, None);
        assert_eq!(meta.visibility, vec![McpAppToolVisibility::App]);

        let non_array_vis = descriptor_with_meta(Some(json!({"ui": {"visibility": "app"}})));
        assert!(is_mcp_tool_visible_to_model(&non_array_vis));

        for empty_vis in [json!([]), json!(["everyone"])] {
            let hidden = descriptor_with_meta(Some(json!({"ui": {"visibility": empty_vis}})));
            assert!(!is_mcp_tool_visible_to_model(&hidden));
            assert!(!is_mcp_tool_visible_to_app(&hidden));
        }
    }
}
