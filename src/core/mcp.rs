//! Model Context Protocol (MCP) client, manager, settings loader, and tool wrappers.
//!
//! Supported transports (native, zero external MCP SDK dependency):
//! - `stdio`: newline-delimited JSON-RPC 2.0 with automatic `Content-Length` framing fallback.
//! - `streamableHttp`: JSON-RPC `POST` with JSON or SSE streaming responses, `Mcp-Session-Id`,
//!   and origin-bound redirect header stripping.
//! - `sse`: legacy HTTP+SSE (`event: endpoint` + `event: message` + JSON-RPC `POST`).
//!
//! # Example
//!
//! ```no_run
//! use std::sync::Arc;
//! use loccle::{Agent, AgentConfig};
//! use loccle::core::mcp::{
//!     CreateMcpToolsOptions, DefaultMcpServerClientFactoryOptions, InMemoryMcpManager,
//!     McpManager, McpManagerOptions, McpServerRegistration, McpServerTransportConfig,
//!     create_default_mcp_server_client_factory, create_mcp_tools,
//! };
//!
//! # #[tokio::main]
//! # async fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let factory = create_default_mcp_server_client_factory(DefaultMcpServerClientFactoryOptions::default());
//! let manager = Arc::new(InMemoryMcpManager::new(McpManagerOptions::new(factory)));
//! manager
//!     .register_server(McpServerRegistration::new(
//!         "docs",
//!         McpServerTransportConfig::streamable_http("https://mcp.example.com/mcp"),
//!     ))
//!     .await?;
//!
//! let tools = create_mcp_tools(CreateMcpToolsOptions::new("docs", manager.clone())).await?;
//! let _agent = Agent::new(AgentConfig {
//!     tools,
//!     ..Default::default()
//! })?;
//! manager.dispose().await?;
//! # Ok(())
//! # }
//! ```

mod apps;
mod client;
mod config_loader;
mod manager;
mod name_transform;
mod timeout;
mod tools;
mod types;

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use async_trait::async_trait;
use futures::future::join_all;

use crate::{
    AgentError, AgentRuntimePlugin, AgentRuntimePluginContext, AgentRuntimePluginSetup, AgentTool,
};

pub use apps::{
    CreateMcpAppsRuntimeOptions, MCP_APP_MIME_TYPE, MCP_APP_RESOURCE_URI_SCHEME,
    MCP_APPS_EXTENSION_ID, McpAppResourceReadRequest, McpAppToolBinding, McpAppToolCallRequest,
    McpAppToolMeta, McpAppToolVisibility, McpAppsRuntime, McpToolEnabledCheck,
    create_mcp_apps_client_capabilities, create_mcp_apps_runtime, get_mcp_app_tool_meta,
    is_mcp_app_resource_uri, is_mcp_tool_visible_to_app, is_mcp_tool_visible_to_model,
};
pub use client::{
    DefaultMcpServerClientFactoryOptions, SseMcpClient, StdioMcpClient, StreamableHttpMcpClient,
    create_default_mcp_server_client_factory,
};
pub use config_loader::{
    AgentPluginMcpEnvValue, AgentPluginMcpServer, DEFAULT_MCP_SETTINGS_FILE_NAME, McpSettingsFile,
    PluginMcpServerResolution, get_mcp_server_oauth_status, has_mcp_settings_file, list_mcp_server_oauth_statuses,
    load_mcp_settings_file, normalize_plugin_mcp_server_registration,
    parse_mcp_server_registration, register_mcp_servers_from_settings_file,
    resolve_mcp_remote_proxy_transport, resolve_mcp_server_registration,
    resolve_mcp_server_registrations, resolve_native_mcp_transport,
    resolve_plugin_mcp_server_registrations, set_mcp_server_disabled,
};
pub use manager::{DEFAULT_MCP_TOOLS_CACHE_TTL_MS, InMemoryMcpManager, McpManagerOptions};
pub use name_transform::default_mcp_tool_name_transform;
pub use timeout::{
    DEFAULT_HTTP_MCP_CONNECT_TIMEOUT_MS, DEFAULT_MCP_CONNECT_TIMEOUT_MS,
    DEFAULT_MCP_TIMEOUT_SECONDS, MAX_MCP_TIMEOUT_SECONDS, MIN_MCP_TIMEOUT_SECONDS,
    clamp_mcp_timeout_seconds, format_mcp_timeout_error_message, is_mcp_timeout_configured,
    resolve_mcp_request_timeout, resolve_mcp_request_timeout_ms, resolve_mcp_timeout_seconds,
};
pub use tools::{
    CreateMcpToolsOptions, create_disabled_mcp_tool_policies, create_disabled_mcp_tool_policy,
    create_mcp_tools, create_mcp_tools_from_descriptors,
};
pub use types::{
    BoxMcpFuture, McpClientResourceReadRequest, McpClientToolCallRequest, McpConnectionStatus,
    McpError, McpManager, McpResourceContents, McpResourceReadRequest, McpResourceReadResult,
    McpServerClient, McpServerClientFactory, McpServerOAuthClientConfig, McpServerOAuthState,
    McpServerOAuthStatus, McpServerRegistration, McpServerSnapshot, McpServerTransportConfig,
    McpSseTransportConfig, McpStdioTransportConfig, McpStreamableHttpTransportConfig,
    McpToolAnnotations, McpToolCallRequest, McpToolCallResult, McpToolDescriptor,
    McpToolNameTransform, McpToolProvider, normalize_mcp_tool_annotations,
    sync_mcp_client_factory,
};

/// Options for [`load_mcp_tools`].
#[derive(Default)]
pub struct LoadMcpToolsOptions {
    pub registrations: Vec<McpServerRegistration>,
    pub client_factory_options: DefaultMcpServerClientFactoryOptions,
    pub client_factory: Option<McpServerClientFactory>,
    pub name_transform: Option<McpToolNameTransform>,
    pub mcp_apps: bool,
    pub is_tool_enabled: Option<McpToolEnabledCheck>,
    pub retryable: Option<bool>,
    pub max_retries: Option<u32>,
}

/// Result returned by [`load_mcp_tools`] and [`load_mcp_tools_from_settings_file`].
pub struct LoadedMcpRuntime {
    pub manager: Arc<InMemoryMcpManager>,
    pub tools: Vec<Arc<dyn AgentTool>>,
    /// Per-server connection or tool-listing failures skipped during startup.
    pub errors: Vec<(String, McpError)>,
    pub mcp_apps: Option<McpAppsRuntime>,
}

impl LoadedMcpRuntime {
    /// Disconnect and unregister all servers owned by this runtime.
    pub async fn shutdown(&self) -> Result<(), McpError> {
        self.manager.dispose().await
    }
}

/// Register the provided MCP servers, connect enabled servers in parallel, and build
/// their [`AgentTool`] wrappers while isolating per-server startup failures.
pub async fn load_mcp_tools(mut options: LoadMcpToolsOptions) -> Result<LoadedMcpRuntime, McpError> {
    options.client_factory_options.mcp_apps =
        options.client_factory_options.mcp_apps || options.mcp_apps;
    let factory = options.client_factory.unwrap_or_else(|| {
        create_default_mcp_server_client_factory(options.client_factory_options.clone())
    });
    let manager = Arc::new(InMemoryMcpManager::new(McpManagerOptions::new(factory)));

    for registration in &options.registrations {
        manager.register_server(registration.clone()).await?;
    }

    let enabled: Vec<McpServerRegistration> = options
        .registrations
        .into_iter()
        .filter(|r| !r.is_disabled())
        .collect();

    let name_transform = options.name_transform.clone();
    let retryable = options.retryable;
    let max_retries = options.max_retries;

    let tasks = enabled.iter().map(|reg| {
        let manager = Arc::clone(&manager);
        let server_name = reg.name.clone();
        let timeout = resolve_mcp_request_timeout(reg.timeout_seconds);
        let name_transform = name_transform.clone();
        async move {
            let descriptors = manager.list_tools(&server_name).await?;
            let provider: Arc<dyn McpToolProvider> = manager;
            let tools = create_mcp_tools_from_descriptors(
                descriptors.clone(),
                CreateMcpToolsOptions {
                    server_name: server_name.clone(),
                    provider,
                    name_transform,
                    timeout: Some(timeout),
                    retryable,
                    max_retries,
                },
            );
            Ok::<_, McpError>((server_name, descriptors, tools))
        }
    });

    let results = join_all(tasks).await;
    let mut tools = Vec::new();
    let mut errors = Vec::new();
    let mut agent_tools = HashMap::new();

    for (reg, outcome) in enabled.iter().zip(results) {
        match outcome {
            Ok((name, descriptors, server_tools)) => {
                tools.extend(server_tools);
                agent_tools.insert(name, descriptors);
            }
            Err(err) => {
                errors.push((reg.name.clone(), err));
            }
        }
    }

    let mcp_apps = options.mcp_apps.then(|| {
        create_mcp_apps_runtime(CreateMcpAppsRuntimeOptions {
            manager: Arc::clone(&manager) as Arc<dyn McpManager>,
            server_names: enabled.iter().map(|r| r.name.clone()).collect(),
            agent_tools,
            name_transform: options.name_transform,
            is_tool_enabled: options.is_tool_enabled,
        })
    });

    Ok(LoadedMcpRuntime {
        manager,
        tools,
        errors,
        mcp_apps,
    })
}

/// Load MCP server registrations from an MCP settings JSON file (`mcp_settings.json`)
/// and connect all enabled servers in parallel.
pub async fn load_mcp_tools_from_settings_file(
    file_path: impl AsRef<Path>,
    mut options: LoadMcpToolsOptions,
) -> Result<LoadedMcpRuntime, McpError> {
    options.registrations = resolve_mcp_server_registrations(file_path)?;
    load_mcp_tools(options).await
}

struct McpPlugin {
    manager: Arc<dyn McpManager>,
    name_transform: Option<McpToolNameTransform>,
}

#[async_trait]
impl AgentRuntimePlugin for McpPlugin {
    fn name(&self) -> &str {
        "mcp"
    }

    async fn setup(
        &self,
        _context: AgentRuntimePluginContext,
    ) -> Result<Option<AgentRuntimePluginSetup>, AgentError> {
        let snapshots = self.manager.list_servers().await;
        let mut tools = Vec::new();
        for snap in snapshots {
            if snap.disabled {
                continue;
            }
            let server_tools = create_mcp_tools(CreateMcpToolsOptions {
                server_name: snap.name.clone(),
                provider: Arc::clone(&self.manager) as Arc<dyn McpToolProvider>,
                name_transform: self.name_transform.clone(),
                timeout: None,
                retryable: None,
                max_retries: None,
            })
            .await
            .map_err(|err| {
                AgentError::InvalidConfig(format!(
                    "Failed to initialize MCP server \"{}\": {err}",
                    snap.name
                ))
            })?;
            tools.extend(server_tools);
        }
        Ok(Some(AgentRuntimePluginSetup { tools, hooks: None }))
    }
}

/// Create an [`AgentRuntimePlugin`] that lazily discovers tools from the enabled
/// servers registered on `manager` during plugin setup.
pub fn mcp_plugin(
    manager: Arc<dyn McpManager>,
    name_transform: Option<McpToolNameTransform>,
) -> Arc<dyn AgentRuntimePlugin> {
    Arc::new(McpPlugin {
        manager,
        name_transform,
    })
}
