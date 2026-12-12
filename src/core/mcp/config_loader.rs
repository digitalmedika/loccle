//! MCP settings JSON loader, `npx mcp-remote` native transport upgrade, atomic
//! updates, OAuth status calculation, and plugin MCP server normalization.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::Write as _;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::timeout::clamp_mcp_timeout_seconds;
use super::types::{
    McpError, McpManager, McpServerOAuthClientConfig, McpServerOAuthState, McpServerOAuthStatus,
    McpServerRegistration, McpServerTransportConfig, McpSseTransportConfig,
    McpStdioTransportConfig, McpStreamableHttpTransportConfig,
};

// =============================================================================
// `npx mcp-remote` -> native Streamable HTTP upgrade (remote-proxy.ts)
// =============================================================================

fn executable_name(command: &str) -> String {
    let trimmed = command.trim();
    let base = trimmed
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();
    base.strip_suffix(".cmd")
        .or_else(|| base.strip_suffix(".exe"))
        .unwrap_or(&base)
        .to_string()
}

fn is_mcp_remote_package(arg: &str) -> bool {
    let Some(rest) = arg.strip_prefix("mcp-remote") else {
        return false;
    };
    if rest.is_empty() {
        return true;
    }
    let Some(version) = rest.strip_prefix('@') else {
        return false;
    };
    !version.is_empty() && !version.contains('/') && !version.chars().any(char::is_whitespace)
}

/// Recognizes the exact no-option `npx mcp-remote <url>` proxy shape emitted by
/// older marketplace entries and upgrades it to a native Streamable HTTP transport.
pub fn resolve_mcp_remote_proxy_transport(
    transport: &McpStdioTransportConfig,
) -> Option<McpStreamableHttpTransportConfig> {
    if executable_name(&transport.command) != "npx" {
        return None;
    }
    if transport.env.as_ref().is_some_and(|env| !env.is_empty()) {
        return None;
    }
    let args = transport.args.as_deref().unwrap_or(&[]);
    let mut index = 0;
    while matches!(args.get(index).map(String::as_str), Some("-y" | "--yes")) {
        index += 1;
    }
    let pkg = args.get(index)?;
    if !is_mcp_remote_package(pkg) {
        return None;
    }
    if args.len() != index + 2 {
        return None;
    }
    let raw_url = args.get(index + 1)?;
    let parsed = reqwest::Url::parse(raw_url).ok()?;
    if parsed.scheme() != "http" && parsed.scheme() != "https" {
        return None;
    }
    Some(McpStreamableHttpTransportConfig {
        url: parsed.to_string(),
        headers: None,
    })
}

/// Upgrade a proxy `stdio` config to native `streamableHttp` when applicable.
pub fn resolve_native_mcp_transport(
    transport: McpServerTransportConfig,
) -> McpServerTransportConfig {
    match transport {
        McpServerTransportConfig::Stdio(stdio) => match resolve_mcp_remote_proxy_transport(&stdio) {
            Some(http) => McpServerTransportConfig::StreamableHttp(http),
            None => McpServerTransportConfig::Stdio(stdio),
        },
        other => other,
    }
}

// =============================================================================
// Settings file parsing (`mcp_settings.json`)
// =============================================================================

/// Default filename for MCP server settings JSON files.
pub const DEFAULT_MCP_SETTINGS_FILE_NAME: &str = "mcp_settings.json";

/// Parsed MCP settings file (`{ "mcpServers": { ... } }`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct McpSettingsFile {
    pub mcp_servers: BTreeMap<String, McpServerRegistration>,
}

fn parse_optional_string_map(
    obj: &Map<String, Value>,
    field: &str,
    server_name: &str,
) -> Result<Option<BTreeMap<String, String>>, McpError> {
    let Some(val) = obj.get(field) else {
        return Ok(None);
    };
    let Some(map) = val.as_object() else {
        return Err(McpError::Config(format!(
            "Invalid MCP server \"{server_name}\": {field} must be an object of strings"
        )));
    };
    let mut out = BTreeMap::new();
    for (k, v) in map {
        let Some(s) = v.as_str() else {
            return Err(McpError::Config(format!(
                "Invalid MCP server \"{server_name}\": {field}.{k} must be a string"
            )));
        };
        out.insert(k.clone(), s.to_string());
    }
    Ok(Some(out))
}

fn parse_optional_string_vec(
    obj: &Map<String, Value>,
    field: &str,
    server_name: &str,
) -> Result<Option<Vec<String>>, McpError> {
    let Some(val) = obj.get(field) else {
        return Ok(None);
    };
    let Some(arr) = val.as_array() else {
        return Err(McpError::Config(format!(
            "Invalid MCP server \"{server_name}\": {field} must be an array of strings"
        )));
    };
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let Some(s) = item.as_str() else {
            return Err(McpError::Config(format!(
                "Invalid MCP server \"{server_name}\": {field}[{idx}] must be a string"
            )));
        };
        out.push(s.to_string());
    }
    Ok(Some(out))
}

fn parse_optional_bool(
    obj: &Map<String, Value>,
    field: &str,
    server_name: &str,
) -> Result<Option<bool>, McpError> {
    let Some(val) = obj.get(field) else {
        return Ok(None);
    };
    val.as_bool().map(Some).ok_or_else(|| {
        McpError::Config(format!(
            "Invalid MCP server \"{server_name}\": {field} must be a boolean"
        ))
    })
}

fn parse_optional_non_empty_string(
    obj: &Map<String, Value>,
    field: &str,
    server_name: &str,
) -> Result<Option<String>, McpError> {
    let Some(val) = obj.get(field) else {
        return Ok(None);
    };
    match val.as_str() {
        Some(s) if !s.is_empty() => Ok(Some(s.to_string())),
        _ => Err(McpError::Config(format!(
            "Invalid MCP server \"{server_name}\": {field} must be a non-empty string"
        ))),
    }
}

fn parse_url_field(
    obj: &Map<String, Value>,
    field: &str,
    server_name: &str,
) -> Result<String, McpError> {
    let raw = obj.get(field).and_then(Value::as_str).ok_or_else(|| {
        McpError::Config(format!(
            "Invalid MCP server \"{server_name}\": {field} must be a valid URL string"
        ))
    })?;
    reqwest::Url::parse(raw).map_err(|_| {
        McpError::Config(format!(
            "Invalid MCP server \"{server_name}\": {field} is not a valid URL"
        ))
    })?;
    Ok(raw.to_string())
}

fn parse_timeout_field(obj: &Map<String, Value>) -> Option<f64> {
    // Preserve omission and malformed values without rejecting the server,
    // clamping finite numbers into [MIN, MAX] seconds.
    obj.get("timeout")
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite())
        .map(clamp_mcp_timeout_seconds)
}

fn parse_optional_metadata(
    obj: &Map<String, Value>,
    server_name: &str,
) -> Result<Option<Map<String, Value>>, McpError> {
    let Some(val) = obj.get("metadata") else {
        return Ok(None);
    };
    val.as_object().cloned().map(Some).ok_or_else(|| {
        McpError::Config(format!(
            "Invalid MCP server \"{server_name}\": metadata must be an object"
        ))
    })
}

fn parse_optional_oauth_client(
    obj: &Map<String, Value>,
    server_name: &str,
) -> Result<Option<McpServerOAuthClientConfig>, McpError> {
    let Some(val) = obj.get("oauthClient") else {
        return Ok(None);
    };
    let Some(map) = val.as_object() else {
        return Err(McpError::Config(format!(
            "Invalid MCP server \"{server_name}\": oauthClient must be an object"
        )));
    };
    let client_id = map
        .get("clientId")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            McpError::Config(format!(
                "Invalid MCP server \"{server_name}\": oauthClient.clientId must be a non-empty string"
            ))
        })?
        .to_string();
    let client_secret = match map.get("clientSecret") {
        None => None,
        Some(v) => match v.as_str() {
            Some(s) if !s.is_empty() => Some(s.to_string()),
            _ => {
                return Err(McpError::Config(format!(
                    "Invalid MCP server \"{server_name}\": oauthClient.clientSecret must be a non-empty string"
                )));
            }
        },
    };
    Ok(Some(McpServerOAuthClientConfig {
        client_id,
        client_secret,
    }))
}

fn parse_optional_oauth_state(
    obj: &Map<String, Value>,
    server_name: &str,
) -> Result<Option<McpServerOAuthState>, McpError> {
    let Some(val) = obj.get("oauth") else {
        return Ok(None);
    };
    let Some(map) = val.as_object() else {
        return Err(McpError::Config(format!(
            "Invalid MCP server \"{server_name}\": oauth must be an object"
        )));
    };
    let redirect_url = match map.get("redirectUrl") {
        None => None,
        Some(v) => {
            let s = v.as_str().ok_or_else(|| {
                McpError::Config(format!(
                    "Invalid MCP server \"{server_name}\": oauth.redirectUrl must be a URL"
                ))
            })?;
            reqwest::Url::parse(s).map_err(|_| {
                McpError::Config(format!(
                    "Invalid MCP server \"{server_name}\": oauth.redirectUrl must be a valid URL"
                ))
            })?;
            Some(s.to_string())
        }
    };
    let state = McpServerOAuthState {
        client_information: map
            .get("clientInformation")
            .and_then(Value::as_object)
            .cloned(),
        tokens: map.get("tokens").and_then(Value::as_object).cloned(),
        code_verifier: map
            .get("codeVerifier")
            .and_then(Value::as_str)
            .map(String::from),
        discovery_state: map
            .get("discoveryState")
            .and_then(Value::as_object)
            .cloned(),
        redirect_url,
        last_error: map
            .get("lastError")
            .and_then(Value::as_str)
            .map(String::from),
        last_authenticated_at: map
            .get("lastAuthenticatedAt")
            .and_then(Value::as_u64)
            .filter(|&v| v > 0),
        authorization_required: map.get("authorizationRequired").and_then(Value::as_bool),
    };
    Ok(Some(state))
}

fn map_legacy_transport_type(raw: &str) -> Option<&'static str> {
    match raw {
        "stdio" => Some("stdio"),
        "sse" => Some("sse"),
        "http" | "streamableHttp" => Some("streamableHttp"),
        _ => None,
    }
}

/// Parse one raw MCP settings entry without requiring sibling entries to be valid.
pub fn parse_mcp_server_registration(
    name: &str,
    value: &Value,
) -> Result<McpServerRegistration, McpError> {
    let Some(obj) = value.as_object() else {
        return Err(McpError::Config(format!(
            "Invalid MCP server \"{name}\": expected an object"
        )));
    };

    let disabled = parse_optional_bool(obj, "disabled", name)?;
    let timeout_seconds = parse_timeout_field(obj);
    let metadata = parse_optional_metadata(obj, name)?;
    let oauth_client = parse_optional_oauth_client(obj, name)?;
    let oauth = parse_optional_oauth_state(obj, name)?;

    let raw_transport = if let Some(nested) = obj.get("transport") {
        let Some(t_obj) = nested.as_object() else {
            return Err(McpError::Config(format!(
                "Invalid MCP server \"{name}\": transport must be an object"
            )));
        };
        let t_type = t_obj.get("type").and_then(Value::as_str).ok_or_else(|| {
            McpError::Config(format!(
                "Invalid MCP server \"{name}\": transport.type is required"
            ))
        })?;
        match t_type {
            "stdio" => {
                let command = parse_optional_non_empty_string(t_obj, "command", name)?
                    .ok_or_else(|| {
                        McpError::Config(format!(
                            "Invalid MCP server \"{name}\": transport.command is required"
                        ))
                    })?;
                McpServerTransportConfig::Stdio(McpStdioTransportConfig {
                    command,
                    args: parse_optional_string_vec(t_obj, "args", name)?,
                    cwd: parse_optional_non_empty_string(t_obj, "cwd", name)?,
                    env: parse_optional_string_map(t_obj, "env", name)?,
                })
            }
            "sse" => McpServerTransportConfig::Sse(McpSseTransportConfig {
                url: parse_url_field(t_obj, "url", name)?,
                headers: parse_optional_string_map(t_obj, "headers", name)?,
            }),
            "streamableHttp" => {
                McpServerTransportConfig::StreamableHttp(McpStreamableHttpTransportConfig {
                    url: parse_url_field(t_obj, "url", name)?,
                    headers: parse_optional_string_map(t_obj, "headers", name)?,
                })
            }
            other => {
                return Err(McpError::Config(format!(
                    "Invalid MCP server \"{name}\": unsupported transport.type \"{other}\""
                )));
            }
        }
    } else if obj.contains_key("command") {
        let explicit_type = obj.get("type").and_then(Value::as_str);
        if let Some(t) = explicit_type
            && !matches!(t, "stdio" | "sse" | "streamableHttp")
        {
            return Err(McpError::Config(format!(
                "Invalid MCP server \"{name}\": invalid type \"{t}\""
            )));
        }
        let legacy_type = match obj.get("transportType") {
            None => None,
            Some(v) => {
                let raw = v.as_str().ok_or_else(|| {
                    McpError::Config(format!(
                        "Invalid MCP server \"{name}\": transportType must be a string"
                    ))
                })?;
                Some(map_legacy_transport_type(raw).ok_or_else(|| {
                    McpError::Config(format!(
                        "Invalid MCP server \"{name}\": unsupported transportType \"{raw}\""
                    ))
                })?)
            }
        };
        let resolved_type = explicit_type.or(legacy_type);
        if let Some(t) = resolved_type
            && t != "stdio"
        {
            return Err(McpError::Config(format!(
                "Invalid MCP server \"{name}\": expected type \"stdio\" for command-based MCP server"
            )));
        }
        let command =
            parse_optional_non_empty_string(obj, "command", name)?.ok_or_else(|| {
                McpError::Config(format!(
                    "Invalid MCP server \"{name}\": command must be a non-empty string"
                ))
            })?;
        McpServerTransportConfig::Stdio(McpStdioTransportConfig {
            command,
            args: parse_optional_string_vec(obj, "args", name)?,
            cwd: parse_optional_non_empty_string(obj, "cwd", name)?,
            env: parse_optional_string_map(obj, "env", name)?,
        })
    } else if obj.contains_key("url") {
        let explicit_type = obj.get("type").and_then(Value::as_str);
        if let Some(t) = explicit_type
            && !matches!(t, "stdio" | "sse" | "streamableHttp")
        {
            return Err(McpError::Config(format!(
                "Invalid MCP server \"{name}\": invalid type \"{t}\""
            )));
        }
        let legacy_type = match obj.get("transportType") {
            None => None,
            Some(v) => {
                let raw = v.as_str().ok_or_else(|| {
                    McpError::Config(format!(
                        "Invalid MCP server \"{name}\": transportType must be a string"
                    ))
                })?;
                Some(map_legacy_transport_type(raw).ok_or_else(|| {
                    McpError::Config(format!(
                        "Invalid MCP server \"{name}\": unsupported transportType \"{raw}\""
                    ))
                })?)
            }
        };
        let resolved_type = explicit_type.or(legacy_type).unwrap_or("sse");
        let url = parse_url_field(obj, "url", name)?;
        let headers = parse_optional_string_map(obj, "headers", name)?;
        match resolved_type {
            "streamableHttp" => {
                McpServerTransportConfig::StreamableHttp(McpStreamableHttpTransportConfig {
                    url,
                    headers,
                })
            }
            "sse" => McpServerTransportConfig::Sse(McpSseTransportConfig { url, headers }),
            _ => {
                return Err(McpError::Config(format!(
                    "Invalid MCP server \"{name}\": expected type \"sse\" or \"streamableHttp\" for URL-based MCP server"
                )));
            }
        }
    } else {
        return Err(McpError::Config(format!(
            "Invalid MCP server \"{name}\": expected transport, command, or url"
        )));
    };

    Ok(McpServerRegistration {
        name: name.to_string(),
        transport: resolve_native_mcp_transport(raw_transport),
        disabled,
        timeout_seconds,
        metadata,
        oauth_client,
        oauth,
    })
}

fn read_json_object(file_path: &Path) -> Result<Map<String, Value>, McpError> {
    let raw = fs::read_to_string(file_path)?;
    let parsed: Value = serde_json::from_str(&raw).map_err(|err| {
        McpError::Config(format!(
            "Failed to parse MCP settings JSON at \"{}\": {err}",
            file_path.display()
        ))
    })?;
    parsed.as_object().cloned().ok_or_else(|| {
        McpError::Config(format!(
            "Invalid MCP settings at \"{}\": expected object.",
            file_path.display()
        ))
    })
}

/// Check whether an MCP settings file exists at `file_path`.
pub fn has_mcp_settings_file(file_path: impl AsRef<Path>) -> bool {
    file_path.as_ref().exists()
}

/// Load and validate all server entries in an MCP settings file.
pub fn load_mcp_settings_file(file_path: impl AsRef<Path>) -> Result<McpSettingsFile, McpError> {
    let path = file_path.as_ref();
    let root = read_json_object(path)?;
    let servers_obj = root
        .get("mcpServers")
        .and_then(Value::as_object)
        .ok_or_else(|| {
            McpError::Config(format!(
                "Invalid MCP settings at \"{}\": mcpServers must be an object.",
                path.display()
            ))
        })?;
    let mut mcp_servers = BTreeMap::new();
    for (name, raw_entry) in servers_obj {
        let registration = parse_mcp_server_registration(name, raw_entry)?;
        mcp_servers.insert(name.clone(), registration);
    }
    Ok(McpSettingsFile { mcp_servers })
}

/// Load all server registrations from an MCP settings file.
pub fn resolve_mcp_server_registrations(
    file_path: impl AsRef<Path>,
) -> Result<Vec<McpServerRegistration>, McpError> {
    let file = load_mcp_settings_file(file_path)?;
    Ok(file.mcp_servers.into_values().collect())
}

/// Resolve one named server from an MCP settings file without requiring sibling
/// entries to be valid.
pub fn resolve_mcp_server_registration(
    server_name: &str,
    file_path: impl AsRef<Path>,
) -> Result<Option<McpServerRegistration>, McpError> {
    let root = read_json_object(file_path.as_ref())?;
    let Some(servers) = root.get("mcpServers").and_then(Value::as_object) else {
        return Ok(None);
    };
    let Some(entry) = servers.get(server_name) else {
        return Ok(None);
    };
    if !entry.is_object() {
        return Ok(None);
    }
    parse_mcp_server_registration(server_name, entry).map(Some)
}

fn atomic_write_json_pretty(path: &Path, value: &Value) -> Result<(), McpError> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    let mut tmp = tempfile::Builder::new()
        .prefix(".mcp_settings_")
        .tempfile_in(parent)?;
    let mut rendered = serde_json::to_string_pretty(value)
        .map_err(|err| McpError::Config(format!("Failed to serialize MCP settings: {err}")))?;
    rendered.push('\n');
    tmp.as_file_mut().write_all(rendered.as_bytes())?;
    tmp.as_file_mut().flush()?;
    tmp.persist(path).map_err(|err| McpError::Io(err.error))?;
    Ok(())
}

/// Atomically toggle the `disabled` flag for one named server in an MCP settings file.
pub fn set_mcp_server_disabled(
    file_path: impl AsRef<Path>,
    name: &str,
    disabled: bool,
) -> Result<(), McpError> {
    let path = file_path.as_ref();
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return Err(McpError::Config(
            "MCP server settings toggle requires a server name.".into(),
        ));
    }
    let mut root = read_json_object(path)?;
    let servers = root
        .get_mut("mcpServers")
        .and_then(Value::as_object_mut)
        .ok_or_else(|| {
            McpError::Config(format!(
                "Invalid MCP settings at \"{}\": mcpServers must be an object.",
                path.display()
            ))
        })?;
    let entry = servers
        .get_mut(trimmed)
        .and_then(Value::as_object_mut)
        .ok_or_else(|| McpError::UnknownServer(trimmed.to_string()))?;
    if disabled {
        entry.insert("disabled".into(), Value::Bool(true));
    } else {
        entry.remove("disabled");
    }
    atomic_write_json_pretty(path, &Value::Object(root))
}

/// Register every server from an MCP settings file into an [`McpManager`].
pub async fn register_mcp_servers_from_settings_file<M: McpManager + ?Sized>(
    manager: &M,
    file_path: impl AsRef<Path>,
) -> Result<Vec<McpServerRegistration>, McpError> {
    let registrations = resolve_mcp_server_registrations(file_path)?;
    for registration in &registrations {
        manager.register_server(registration.clone()).await?;
    }
    Ok(registrations)
}

/// Calculate OAuth status for one parsed [`McpServerRegistration`].
pub fn get_mcp_server_oauth_status(registration: &McpServerRegistration) -> McpServerOAuthStatus {
    let oauth_supported = !matches!(registration.transport, McpServerTransportConfig::Stdio(_));
    let access_token = registration
        .oauth
        .as_ref()
        .and_then(|o| o.tokens.as_ref())
        .and_then(|t| t.get("access_token"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let tokens_match_client = match &registration.oauth_client {
        None => true,
        Some(configured) => {
            let token_info = registration
                .oauth
                .as_ref()
                .and_then(|o| o.client_information.as_ref());
            let info_id = token_info
                .and_then(|m| m.get("client_id"))
                .and_then(Value::as_str);
            let info_secret = token_info
                .and_then(|m| m.get("client_secret"))
                .and_then(Value::as_str);
            info_id == Some(configured.client_id.as_str())
                && info_secret == configured.client_secret.as_deref()
        }
    };

    let oauth_configured = oauth_supported && tokens_match_client && access_token.is_some();
    McpServerOAuthStatus {
        server_name: registration.name.clone(),
        oauth_supported,
        oauth_configured,
        authorization_required: oauth_supported
            && !oauth_configured
            && registration
                .oauth
                .as_ref()
                .and_then(|o| o.authorization_required)
                == Some(true),
        last_error: registration
            .oauth
            .as_ref()
            .and_then(|o| o.last_error.clone()),
        last_authenticated_at: registration
            .oauth
            .as_ref()
            .and_then(|o| o.last_authenticated_at),
    }
}

/// List sorted OAuth statuses for all servers in an MCP settings file.
pub fn list_mcp_server_oauth_statuses(
    file_path: impl AsRef<Path>,
) -> Result<Vec<McpServerOAuthStatus>, McpError> {
    let registrations = resolve_mcp_server_registrations(file_path)?;
    let mut statuses: Vec<McpServerOAuthStatus> = registrations
        .iter()
        .map(get_mcp_server_oauth_status)
        .collect();
    statuses.sort_by(|a, b| a.server_name.cmp(&b.server_name));
    Ok(statuses)
}

// =============================================================================
// Plugin MCP server registration normalization (plugin-server-registration.ts)
// =============================================================================

/// Environment value entry for a plugin-contributed stdio MCP server.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum AgentPluginMcpEnvValue {
    Literal(String),
    Reference {
        #[serde(rename = "fromEnv", default)]
        from_env: Option<String>,
        #[serde(default)]
        value: Option<String>,
        #[serde(default)]
        required: Option<bool>,
    },
}

/// Plugin-declared MCP server contribution before environment resolution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AgentPluginMcpServer {
    pub name: String,
    pub transport: McpServerTransportConfig,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub env: Option<BTreeMap<String, AgentPluginMcpEnvValue>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Map<String, Value>>,
}

/// Result of resolving one plugin-contributed MCP server.
#[derive(Debug, Clone, PartialEq)]
pub struct PluginMcpServerResolution<Owner> {
    pub owner: Owner,
    pub name: String,
    pub registration: Option<McpServerRegistration>,
    pub load_error: Option<String>,
}

/// Normalize one plugin-contributed MCP server and resolve `fromEnv` bindings.
pub fn normalize_plugin_mcp_server_registration(
    server: &AgentPluginMcpServer,
) -> (String, Option<McpServerRegistration>, Option<String>) {
    let name = server.name.trim().to_string();
    if name.is_empty() {
        return (name, None, Some("empty MCP server name".into()));
    }

    match &server.transport {
        McpServerTransportConfig::Stdio(stdio) => {
            if stdio.command.trim().is_empty() {
                return (
                    name,
                    None,
                    Some("stdio MCP transport requires command".into()),
                );
            }
            let mut merged_env: BTreeMap<String, String> = stdio.env.clone().unwrap_or_default();
            if let Some(env_entries) = &server.env {
                for (target_name, entry) in env_entries {
                    match entry {
                        AgentPluginMcpEnvValue::Literal(val) => {
                            merged_env.insert(target_name.clone(), val.clone());
                        }
                        AgentPluginMcpEnvValue::Reference {
                            from_env,
                            value,
                            required,
                        } => {
                            let source_name = from_env
                                .as_deref()
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                                .unwrap_or(target_name.as_str());
                            if let Ok(env_val) = std::env::var(source_name)
                                && !env_val.is_empty()
                            {
                                merged_env.insert(target_name.clone(), env_val);
                            } else if let Some(fallback) = value {
                                merged_env.insert(target_name.clone(), fallback.clone());
                            } else if *required == Some(true) {
                                return (
                                    name,
                                    None,
                                    Some(format!(
                                        "required environment variable \"{source_name}\" is not set"
                                    )),
                                );
                            }
                        }
                    }
                }
            }
            let registration = McpServerRegistration {
                name: name.clone(),
                transport: McpServerTransportConfig::Stdio(McpStdioTransportConfig {
                    command: stdio.command.clone(),
                    args: stdio.args.clone(),
                    cwd: stdio.cwd.clone(),
                    env: (!merged_env.is_empty()).then_some(merged_env),
                }),
                disabled: None,
                timeout_seconds: None,
                metadata: server.metadata.clone(),
                oauth_client: None,
                oauth: None,
            };
            (name, Some(registration), None)
        }
        McpServerTransportConfig::Sse(sse) => {
            if server.env.is_some() {
                return (
                    name,
                    None,
                    Some("top-level env is only supported for stdio MCP transports".into()),
                );
            }
            if sse.url.trim().is_empty() {
                return (name, None, Some("sse MCP transport requires url".into()));
            }
            let registration = McpServerRegistration {
                name: name.clone(),
                transport: McpServerTransportConfig::Sse(sse.clone()),
                disabled: None,
                timeout_seconds: None,
                metadata: server.metadata.clone(),
                oauth_client: None,
                oauth: None,
            };
            (name, Some(registration), None)
        }
        McpServerTransportConfig::StreamableHttp(http) => {
            if server.env.is_some() {
                return (
                    name,
                    None,
                    Some("top-level env is only supported for stdio MCP transports".into()),
                );
            }
            if http.url.trim().is_empty() {
                return (
                    name,
                    None,
                    Some("streamableHttp MCP transport requires url".into()),
                );
            }
            let registration = McpServerRegistration {
                name: name.clone(),
                transport: McpServerTransportConfig::StreamableHttp(http.clone()),
                disabled: None,
                timeout_seconds: None,
                metadata: server.metadata.clone(),
                oauth_client: None,
                oauth: None,
            };
            (name, Some(registration), None)
        }
    }
}

/// Normalize multiple plugin-contributed MCP servers and reject duplicate names.
pub fn resolve_plugin_mcp_server_registrations<Owner>(
    servers: Vec<(AgentPluginMcpServer, Owner, Option<String>)>,
) -> Vec<PluginMcpServerResolution<Owner>> {
    let mut first_owner_by_name: HashMap<String, Option<String>> = HashMap::new();
    servers
        .into_iter()
        .map(|(server, owner, owner_label)| {
            let (name, registration, load_error) =
                normalize_plugin_mcp_server_registration(&server);
            let Some(reg) = registration else {
                return PluginMcpServerResolution {
                    owner,
                    name,
                    registration: None,
                    load_error: Some(
                        load_error.unwrap_or_else(|| "invalid MCP server registration".into()),
                    ),
                };
            };
            if let Some(first_owner) = first_owner_by_name.get(&reg.name) {
                let owner_text = first_owner
                    .as_deref()
                    .map(|o| format!(" already registered by {o}"))
                    .unwrap_or_default();
                return PluginMcpServerResolution {
                    owner,
                    name: reg.name.clone(),
                    registration: None,
                    load_error: Some(format!(
                        "duplicate MCP server name \"{}\"{owner_text}",
                        reg.name
                    )),
                };
            }
            first_owner_by_name.insert(reg.name.clone(), owner_label);
            PluginMcpServerResolution {
                owner,
                name: reg.name.clone(),
                registration: Some(reg),
                load_error: None,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn upgrades_npx_mcp_remote_proxy_to_streamable_http() {
        let stdio = McpStdioTransportConfig {
            command: "npx".into(),
            args: Some(vec![
                "-y".into(),
                "mcp-remote@0.1.0".into(),
                "https://mcp.example.test/mcp".into(),
            ]),
            cwd: None,
            env: None,
        };
        let upgraded = resolve_native_mcp_transport(McpServerTransportConfig::Stdio(stdio));
        assert_eq!(
            upgraded,
            McpServerTransportConfig::StreamableHttp(McpStreamableHttpTransportConfig {
                url: "https://mcp.example.test/mcp".into(),
                headers: None,
            })
        );
    }

    #[test]
    fn keeps_npx_mcp_remote_as_stdio_when_env_or_extra_flags_present() {
        let with_env = McpStdioTransportConfig {
            command: "npx".into(),
            args: Some(vec![
                "mcp-remote".into(),
                "https://mcp.example.test/mcp".into(),
            ]),
            cwd: None,
            env: Some(BTreeMap::from([("TOKEN".into(), "secret".into())])),
        };
        assert!(resolve_mcp_remote_proxy_transport(&with_env).is_none());

        let with_extra = McpStdioTransportConfig {
            command: "npx".into(),
            args: Some(vec![
                "mcp-remote".into(),
                "https://mcp.example.test/mcp".into(),
                "--header".into(),
            ]),
            cwd: None,
            env: None,
        };
        assert!(resolve_mcp_remote_proxy_transport(&with_extra).is_none());
    }

    #[test]
    fn parses_nested_and_legacy_settings_formats() {
        let nested = parse_mcp_server_registration(
            "nested",
            &json!({
                "transport": {
                    "type": "streamableHttp",
                    "url": "https://api.example.test/mcp",
                    "headers": { "X-Api-Key": "k" }
                },
                "timeout": 90000
            }),
        )
        .unwrap();
        assert_eq!(nested.timeout_seconds, Some(3600.0));
        assert!(matches!(
            nested.transport,
            McpServerTransportConfig::StreamableHttp(_)
        ));

        let legacy_http = parse_mcp_server_registration(
            "legacy_http",
            &json!({
                "transportType": "http",
                "url": "https://api.example.test/mcp",
                "timeout": "not-a-number"
            }),
        )
        .unwrap();
        assert_eq!(legacy_http.timeout_seconds, None);
        assert!(matches!(
            legacy_http.transport,
            McpServerTransportConfig::StreamableHttp(_)
        ));

        let legacy_sse_default = parse_mcp_server_registration(
            "legacy_sse",
            &json!({
                "url": "https://api.example.test/sse"
            }),
        )
        .unwrap();
        assert!(matches!(
            legacy_sse_default.transport,
            McpServerTransportConfig::Sse(_)
        ));

        let legacy_stdio = parse_mcp_server_registration(
            "local",
            &json!({
                "command": "node",
                "args": ["server.js"],
                "disabled": true
            }),
        )
        .unwrap();
        assert!(legacy_stdio.is_disabled());
        assert!(matches!(
            legacy_stdio.transport,
            McpServerTransportConfig::Stdio(_)
        ));
    }

    #[test]
    fn resolve_single_registration_tolerates_malformed_siblings() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(DEFAULT_MCP_SETTINGS_FILE_NAME);
        fs::write(
            &path,
            serde_json::to_string_pretty(&json!({
                "mcpServers": {
                    "broken": { "url": "not-a-url" },
                    "healthy": { "command": "echo", "args": ["hi"] }
                }
            }))
            .unwrap(),
        )
        .unwrap();

        assert!(load_mcp_settings_file(&path).is_err());
        let healthy = resolve_mcp_server_registration("healthy", &path)
            .unwrap()
            .unwrap();
        assert_eq!(healthy.name, "healthy");
    }

    #[test]
    fn toggles_server_disabled_atomically() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(DEFAULT_MCP_SETTINGS_FILE_NAME);
        fs::write(
            &path,
            serde_json::to_string_pretty(&json!({
                "customTopLevel": 42,
                "mcpServers": {
                    "docs": { "url": "https://mcp.example.test/sse" }
                }
            }))
            .unwrap(),
        )
        .unwrap();

        set_mcp_server_disabled(&path, "docs", true).unwrap();
        let reg = resolve_mcp_server_registration("docs", &path)
            .unwrap()
            .unwrap();
        assert!(reg.is_disabled());

        set_mcp_server_disabled(&path, "docs", false).unwrap();
        let reg = resolve_mcp_server_registration("docs", &path)
            .unwrap()
            .unwrap();
        assert!(!reg.is_disabled());

        let raw: Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(raw["customTopLevel"], json!(42));
    }
}
