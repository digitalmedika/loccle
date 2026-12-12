//! In-memory MCP server lifecycle manager.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use tokio::sync::{Mutex, RwLock};

use super::timeout::{is_mcp_timeout_configured, resolve_mcp_timeout_seconds};
use super::types::{
    McpClientResourceReadRequest, McpClientToolCallRequest, McpConnectionStatus, McpError,
    McpManager, McpResourceReadRequest, McpResourceReadResult, McpServerClient,
    McpServerClientFactory, McpServerRegistration, McpServerSnapshot, McpToolCallRequest,
    McpToolCallResult, McpToolDescriptor, McpToolProvider,
};

/// Default TTL for `tools/list` responses cached per server (5 seconds).
pub const DEFAULT_MCP_TOOLS_CACHE_TTL_MS: u64 = 5_000;

/// Configuration for [`InMemoryMcpManager`].
pub struct McpManagerOptions {
    pub client_factory: McpServerClientFactory,
    /// Cache TTL for `tools/list` responses. Defaults to 5 seconds.
    pub tools_cache_ttl: Duration,
}

impl McpManagerOptions {
    pub fn new(client_factory: McpServerClientFactory) -> Self {
        Self {
            client_factory,
            tools_cache_ttl: Duration::from_millis(DEFAULT_MCP_TOOLS_CACHE_TTL_MS),
        }
    }

    pub fn with_tools_cache_ttl(mut self, ttl: Duration) -> Self {
        self.tools_cache_ttl = ttl;
        self
    }
}

struct ManagedServerState {
    registration: McpServerRegistration,
    client: Option<Arc<dyn McpServerClient>>,
    status: McpConnectionStatus,
    last_error: Option<String>,
    updated_at: u64,
    tool_cache: Option<Vec<McpToolDescriptor>>,
    tool_cache_updated_at: Option<Instant>,
}

struct ServerEntry {
    op_lock: Mutex<()>,
    state: Mutex<ManagedServerState>,
}

/// In-memory [`McpManager`] implementation managing server connections,
/// tool list caching, per-server exclusivity, and clean disposal.
pub struct InMemoryMcpManager {
    client_factory: McpServerClientFactory,
    tools_cache_ttl: Duration,
    servers: RwLock<HashMap<String, Arc<ServerEntry>>>,
}

impl InMemoryMcpManager {
    pub fn new(options: McpManagerOptions) -> Self {
        Self {
            client_factory: options.client_factory,
            tools_cache_ttl: options.tools_cache_ttl,
            servers: RwLock::new(HashMap::new()),
        }
    }

    async fn get_entry(&self, server_name: &str) -> Result<Arc<ServerEntry>, McpError> {
        self.servers
            .read()
            .await
            .get(server_name)
            .cloned()
            .ok_or_else(|| McpError::UnknownServer(server_name.to_string()))
    }

    async fn connect_entry(
        &self,
        entry: &ServerEntry,
    ) -> Result<Arc<dyn McpServerClient>, McpError> {
        let (registration, existing_client) = {
            let mut state = entry.state.lock().await;
            if state.registration.is_disabled() {
                return Err(McpError::ServerDisabled(state.registration.name.clone()));
            }
            if state.status == McpConnectionStatus::Connected
                && let Some(client) = state.client.clone()
            {
                return Ok(client);
            }
            state.status = McpConnectionStatus::Connecting;
            state.updated_at = crate::core::now_millis();
            (state.registration.clone(), state.client.clone())
        };

        let client = match existing_client {
            Some(c) => c,
            None => match (self.client_factory)(registration.clone()).await {
                Ok(created) => {
                    // Transfer ownership before connect so a failed initialize is still
                    // reachable for cleanup, retry, and manager disposal.
                    let mut state = entry.state.lock().await;
                    state.client = Some(Arc::clone(&created));
                    created
                }
                Err(err) => {
                    let mut state = entry.state.lock().await;
                    state.status = McpConnectionStatus::Disconnected;
                    state.last_error = Some(err.to_string());
                    state.updated_at = crate::core::now_millis();
                    return Err(err);
                }
            },
        };

        match client.connect().await {
            Ok(()) => {
                let mut state = entry.state.lock().await;
                state.status = McpConnectionStatus::Connected;
                state.last_error = None;
                state.updated_at = crate::core::now_millis();
                Ok(client)
            }
            Err(err) => {
                let _ = client.disconnect().await;
                let mut state = entry.state.lock().await;
                state.status = McpConnectionStatus::Disconnected;
                state.last_error = Some(err.to_string());
                state.updated_at = crate::core::now_millis();
                Err(err)
            }
        }
    }

    async fn disconnect_entry(&self, entry: &ServerEntry) -> Result<(), McpError> {
        let client = {
            let mut state = entry.state.lock().await;
            let Some(client) = state.client.clone() else {
                state.status = McpConnectionStatus::Disconnected;
                state.updated_at = crate::core::now_millis();
                return Ok(());
            };
            client
        };

        let result = client.disconnect().await;
        let mut state = entry.state.lock().await;
        state.status = McpConnectionStatus::Disconnected;
        state.updated_at = crate::core::now_millis();
        result
    }
}

#[async_trait]
impl McpToolProvider for InMemoryMcpManager {
    async fn list_tools(&self, server_name: &str) -> Result<Vec<McpToolDescriptor>, McpError> {
        let entry = self.get_entry(server_name).await?;
        {
            let state = entry.state.lock().await;
            if let (Some(cache), Some(updated_at)) = (&state.tool_cache, state.tool_cache_updated_at)
                && updated_at.elapsed() <= self.tools_cache_ttl
            {
                return Ok(cache.clone());
            }
        }
        self.refresh_tools(server_name).await
    }

    async fn call_tool(&self, request: McpToolCallRequest) -> Result<McpToolCallResult, McpError> {
        let entry = self.get_entry(&request.server_name).await?;
        let _guard = entry.op_lock.lock().await;
        let client = self.connect_entry(&entry).await?;
        {
            let mut state = entry.state.lock().await;
            state.updated_at = crate::core::now_millis();
        }
        client
            .call_tool(McpClientToolCallRequest {
                name: request.tool_name,
                arguments: request.arguments,
                context: request.context,
            })
            .await
    }
}

#[async_trait]
impl McpManager for InMemoryMcpManager {
    async fn register_server(&self, registration: McpServerRegistration) -> Result<(), McpError> {
        let existing = self.servers.read().await.get(&registration.name).cloned();
        let entry = match existing {
            Some(entry) => entry,
            None => {
                let mut map = self.servers.write().await;
                if let Some(entry) = map.get(&registration.name).cloned() {
                    entry
                } else {
                    let entry = Arc::new(ServerEntry {
                        op_lock: Mutex::new(()),
                        state: Mutex::new(ManagedServerState {
                            registration: registration.clone(),
                            client: None,
                            status: McpConnectionStatus::Disconnected,
                            last_error: None,
                            updated_at: crate::core::now_millis(),
                            tool_cache: None,
                            tool_cache_updated_at: None,
                        }),
                    });
                    map.insert(registration.name.clone(), entry);
                    return Ok(());
                }
            }
        };

        let _guard = entry.op_lock.lock().await;
        let should_reset = {
            let mut state = entry.state.lock().await;
            let transport_changed = state.registration.transport != registration.transport;
            // Preserve unconfigured vs explicit default timeout because connect/initialize
            // uses a dedicated connect budget only when timeout is not explicitly configured.
            let timeout_changed = is_mcp_timeout_configured(state.registration.timeout_seconds)
                != is_mcp_timeout_configured(registration.timeout_seconds)
                || (resolve_mcp_timeout_seconds(state.registration.timeout_seconds)
                    - resolve_mcp_timeout_seconds(registration.timeout_seconds))
                .abs()
                    > f64::EPSILON;
            state.registration = registration;
            state.updated_at = crate::core::now_millis();
            transport_changed || timeout_changed
        };

        if should_reset {
            self.disconnect_entry(&entry).await?;
            let mut state = entry.state.lock().await;
            state.client = None;
            state.tool_cache = None;
            state.tool_cache_updated_at = None;
        }
        Ok(())
    }

    async fn unregister_server(&self, server_name: &str) -> Result<(), McpError> {
        let entry = self.get_entry(server_name).await?;
        let _guard = entry.op_lock.lock().await;
        let disconnect_res = self.disconnect_entry(&entry).await;
        self.servers.write().await.remove(server_name);
        disconnect_res
    }

    async fn connect_server(&self, server_name: &str) -> Result<(), McpError> {
        let entry = self.get_entry(server_name).await?;
        let _guard = entry.op_lock.lock().await;
        self.connect_entry(&entry).await.map(|_| ())
    }

    async fn disconnect_server(&self, server_name: &str) -> Result<(), McpError> {
        let entry = self.get_entry(server_name).await?;
        let _guard = entry.op_lock.lock().await;
        self.disconnect_entry(&entry).await
    }

    async fn set_server_disabled(&self, server_name: &str, disabled: bool) -> Result<(), McpError> {
        let entry = self.get_entry(server_name).await?;
        let _guard = entry.op_lock.lock().await;
        {
            let mut state = entry.state.lock().await;
            state.registration.disabled = Some(disabled);
            state.updated_at = crate::core::now_millis();
        }
        if disabled {
            self.disconnect_entry(&entry).await?;
        }
        Ok(())
    }

    async fn list_servers(&self) -> Vec<McpServerSnapshot> {
        let entries: Vec<Arc<ServerEntry>> = self.servers.read().await.values().cloned().collect();
        let mut snapshots = Vec::with_capacity(entries.len());
        for entry in entries {
            let state = entry.state.lock().await;
            snapshots.push(McpServerSnapshot {
                name: state.registration.name.clone(),
                status: state.status,
                disabled: state.registration.is_disabled(),
                last_error: state.last_error.clone(),
                tool_count: state.tool_cache.as_ref().map_or(0, Vec::len),
                updated_at: state.updated_at,
                metadata: state.registration.metadata.clone(),
            });
        }
        snapshots.sort_by(|a, b| a.name.cmp(&b.name));
        snapshots
    }

    async fn refresh_tools(&self, server_name: &str) -> Result<Vec<McpToolDescriptor>, McpError> {
        let entry = self.get_entry(server_name).await?;
        let _guard = entry.op_lock.lock().await;
        let client = self.connect_entry(&entry).await?;
        let tools = client.list_tools().await?;
        let mut state = entry.state.lock().await;
        state.tool_cache = Some(tools.clone());
        state.tool_cache_updated_at = Some(Instant::now());
        state.updated_at = crate::core::now_millis();
        Ok(tools)
    }

    async fn read_resource(
        &self,
        request: McpResourceReadRequest,
    ) -> Result<McpResourceReadResult, McpError> {
        let entry = self.get_entry(&request.server_name).await?;
        let fast_client = {
            let mut state = entry.state.lock().await;
            if state.status == McpConnectionStatus::Connected && !state.registration.is_disabled() {
                if let Some(client) = state.client.clone() {
                    state.updated_at = crate::core::now_millis();
                    Some(client)
                } else {
                    None
                }
            } else {
                None
            }
        };

        let client = match fast_client {
            Some(client) => client,
            None => {
                let _guard = entry.op_lock.lock().await;
                let client = self.connect_entry(&entry).await?;
                let mut state = entry.state.lock().await;
                state.updated_at = crate::core::now_millis();
                client
            }
        };

        client
            .read_resource(McpClientResourceReadRequest {
                uri: request.uri,
                context: request.context,
            })
            .await
    }

    async fn dispose(&self) -> Result<(), McpError> {
        let names: Vec<String> = self.servers.read().await.keys().cloned().collect();
        // One wedged server must not prevent disconnecting the remaining servers.
        let mut errors = Vec::new();
        for name in names {
            if let Err(err) = self.unregister_server(&name).await {
                errors.push(format!("{name}: {err}"));
            }
        }
        if !errors.is_empty() {
            return Err(McpError::DisposeFailed(errors.join("; ")));
        }
        Ok(())
    }
}
