//! End-to-end integration tests for Loccle's MCP support (InMemoryMcpManager,
//! Stdio newline & Content-Length framing, Streamable HTTP JSON & SSE, legacy
//! HTTP+SSE, MCP Apps runtime, settings loader, and Agent tool loop integration).
#![cfg(feature = "core")]

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use futures::{StreamExt, stream};
use loccle::core::mcp::{
    AgentPluginMcpEnvValue, AgentPluginMcpServer, CreateMcpAppsRuntimeOptions,
    CreateMcpToolsOptions, DefaultMcpServerClientFactoryOptions, InMemoryMcpManager,
    LoadMcpToolsOptions, McpAppResourceReadRequest, McpAppToolCallRequest,
    McpClientResourceReadRequest, McpClientToolCallRequest, McpConnectionStatus, McpError,
    McpManager, McpManagerOptions, McpResourceContents, McpResourceReadRequest,
    McpResourceReadResult, McpServerClient, McpServerRegistration, McpServerTransportConfig,
    McpSseTransportConfig, McpStdioTransportConfig, McpStreamableHttpTransportConfig,
    McpToolAnnotations, McpToolCallRequest, McpToolCallResult, McpToolDescriptor, McpToolProvider,
    create_default_mcp_server_client_factory, create_disabled_mcp_tool_policies,
    create_mcp_apps_runtime, create_mcp_tools, default_mcp_tool_name_transform, load_mcp_tools,
    load_mcp_tools_from_settings_file, mcp_plugin, resolve_plugin_mcp_server_registrations,
    sync_mcp_client_factory,
};
use loccle::{
    Agent, AgentConfig, AgentMessagePart, AgentModel, AgentModelEvent, AgentModelFinishReason,
    AgentModelRequest, AgentRunStatus, ToolResultPolicy,
};
use serde_json::{Map, Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::{Mutex, Notify, broadcast};

// =============================================================================
// Mock McpServerClient for InMemoryMcpManager & MCP Apps tests
// =============================================================================

struct MockClient {
    connect_calls: AtomicUsize,
    disconnect_calls: AtomicUsize,
    list_calls: AtomicUsize,
    fail_connect: bool,
    fail_disconnect: bool,
    tools: Vec<McpToolDescriptor>,
    support_resources: bool,
    block_call: Option<(Arc<Notify>, Arc<Notify>)>,
}

impl MockClient {
    fn new(tools: Vec<McpToolDescriptor>) -> Arc<Self> {
        Arc::new(Self {
            connect_calls: AtomicUsize::new(0),
            disconnect_calls: AtomicUsize::new(0),
            list_calls: AtomicUsize::new(0),
            fail_connect: false,
            fail_disconnect: false,
            tools,
            support_resources: false,
            block_call: None,
        })
    }
}

#[async_trait]
impl McpServerClient for MockClient {
    async fn connect(&self) -> Result<(), McpError> {
        self.connect_calls.fetch_add(1, Ordering::SeqCst);
        if self.fail_connect {
            return Err(McpError::Transport("initialize failed".into()));
        }
        Ok(())
    }

    async fn disconnect(&self) -> Result<(), McpError> {
        self.disconnect_calls.fetch_add(1, Ordering::SeqCst);
        if self.fail_disconnect {
            return Err(McpError::Transport("process did not exit".into()));
        }
        Ok(())
    }

    async fn list_tools(&self) -> Result<Vec<McpToolDescriptor>, McpError> {
        self.list_calls.fetch_add(1, Ordering::SeqCst);
        Ok(self.tools.clone())
    }

    async fn call_tool(
        &self,
        request: McpClientToolCallRequest,
    ) -> Result<McpToolCallResult, McpError> {
        if let Some((started, release)) = &self.block_call {
            started.notify_one();
            release.notified().await;
        }
        Ok(json!({
            "content": [{ "type": "text", "text": format!("called:{}", request.name) }],
            "arguments": request.arguments.unwrap_or_default()
        }))
    }

    async fn read_resource(
        &self,
        request: McpClientResourceReadRequest,
    ) -> Result<McpResourceReadResult, McpError> {
        if !self.support_resources {
            return Err(McpError::Unsupported(
                "MCP server client does not support reading resources.".into(),
            ));
        }
        Ok(McpResourceReadResult {
            contents: vec![McpResourceContents {
                uri: request.uri,
                mime_type: Some("text/html;profile=mcp-app".into()),
                text: Some("<html>ok</html>".into()),
                blob: None,
                meta: None,
            }],
            meta: None,
        })
    }
}

// =============================================================================
// 1. InMemoryMcpManager lifecycle, cache, timeout swap, concurrent resource read
// =============================================================================

#[tokio::test]
async fn manager_lifecycle_cache_disabled_and_timeout_snapshot() {
    let first = MockClient::new(vec![McpToolDescriptor {
        name: "search".into(),
        description: Some("Search docs".into()),
        input_schema: json!({"type": "object", "properties": {"q": {"type": "string"}}}),
        annotations: Some(McpToolAnnotations {
            read_only_hint: Some(true),
            ..Default::default()
        }),
        meta: Some(
            json!({"ui": {"resourceUri": "ui://docs/view.html"}})
                .as_object()
                .unwrap()
                .clone(),
        ),
    }]);
    let second = MockClient::new(vec![]);
    let factory_calls = Arc::new(AtomicUsize::new(0));
    let first_c = Arc::clone(&first);
    let second_c = Arc::clone(&second);
    let fc = Arc::clone(&factory_calls);

    let manager = InMemoryMcpManager::new(
        McpManagerOptions::new(sync_mcp_client_factory(move |_reg| {
            let n = fc.fetch_add(1, Ordering::SeqCst);
            Ok(if n == 0 {
                first_c.clone() as Arc<dyn McpServerClient>
            } else {
                second_c.clone() as Arc<dyn McpServerClient>
            })
        }))
        .with_tools_cache_ttl(Duration::from_secs(60)),
    );

    let reg = McpServerRegistration::new(
        "docs",
        McpServerTransportConfig::streamable_http("https://mcp.example.test"),
    );
    manager.register_server(reg.clone()).await.unwrap();

    // First list connects on demand and populates cache.
    let tools1 = manager.list_tools("docs").await.unwrap();
    let tools2 = manager.list_tools("docs").await.unwrap();
    assert_eq!(tools1.len(), 1);
    assert_eq!(tools2[0].annotations.as_ref().unwrap().read_only_hint, Some(true));
    assert_eq!(first.connect_calls.load(Ordering::SeqCst), 1);
    assert_eq!(first.list_calls.load(Ordering::SeqCst), 1);

    // Re-register with explicit timeout (None -> Some(60.0)) replaces client.
    let mut reg_explicit = reg.clone();
    reg_explicit.timeout_seconds = Some(60.0);
    manager.register_server(reg_explicit.clone()).await.unwrap();
    assert_eq!(first.disconnect_calls.load(Ordering::SeqCst), 1);

    manager.connect_server("docs").await.unwrap();
    assert_eq!(factory_calls.load(Ordering::SeqCst), 2);
    assert_eq!(second.connect_calls.load(Ordering::SeqCst), 1);

    // Clamped-equivalent timeout (60_000 -> 3600) preserves client.
    let mut reg_big = reg.clone();
    reg_big.timeout_seconds = Some(60_000.0);
    manager.register_server(reg_big).await.unwrap();
    let mut reg_clamped = reg.clone();
    reg_clamped.timeout_seconds = Some(3_600.0);
    manager.register_server(reg_clamped).await.unwrap();
    assert_eq!(second.disconnect_calls.load(Ordering::SeqCst), 1);

    // Disabling disconnects and blocks tool calls.
    manager.set_server_disabled("docs", true).await.unwrap();
    let err = manager
        .call_tool(McpToolCallRequest {
            server_name: "docs".into(),
            tool_name: "search".into(),
            arguments: None,
            context: None,
        })
        .await
        .unwrap_err();
    assert!(matches!(err, McpError::ServerDisabled(_)));

    let snaps = manager.list_servers().await;
    assert_eq!(snaps.len(), 1);
    assert!(snaps[0].disabled);
    assert_eq!(snaps[0].status, McpConnectionStatus::Disconnected);
}

#[tokio::test]
async fn manager_cleans_up_failed_init_and_disposes_all_despite_wedged_server() {
    let failing = Arc::new(MockClient {
        connect_calls: AtomicUsize::new(0),
        disconnect_calls: AtomicUsize::new(0),
        list_calls: AtomicUsize::new(0),
        fail_connect: true,
        fail_disconnect: false,
        tools: vec![],
        support_resources: false,
        block_call: None,
    });
    let wedged = Arc::new(MockClient {
        connect_calls: AtomicUsize::new(0),
        disconnect_calls: AtomicUsize::new(0),
        list_calls: AtomicUsize::new(0),
        fail_connect: false,
        fail_disconnect: true,
        tools: vec![],
        support_resources: false,
        block_call: None,
    });
    let healthy = MockClient::new(vec![]);

    let clients: HashMap<String, Arc<dyn McpServerClient>> = HashMap::from([
        ("failing".into(), failing.clone() as Arc<dyn McpServerClient>),
        ("wedged".into(), wedged.clone() as Arc<dyn McpServerClient>),
        ("healthy".into(), healthy.clone() as Arc<dyn McpServerClient>),
    ]);

    let manager = InMemoryMcpManager::new(McpManagerOptions::new(sync_mcp_client_factory(
        move |reg| {
            clients
                .get(&reg.name)
                .cloned()
                .ok_or(McpError::UnknownServer(reg.name))
        },
    )));

    for name in ["failing", "wedged", "healthy"] {
        manager
            .register_server(McpServerRegistration::new(
                name,
                McpServerTransportConfig::stdio("node"),
            ))
            .await
            .unwrap();
    }

    // Failed connect retains client and disconnects once on failure.
    assert!(manager.connect_server("failing").await.is_err());
    assert_eq!(failing.disconnect_calls.load(Ordering::SeqCst), 1);

    manager.connect_server("wedged").await.unwrap();
    manager.connect_server("healthy").await.unwrap();

    // Dispose disconnects every server even though `wedged` fails.
    let err = manager.dispose().await.unwrap_err();
    assert!(matches!(err, McpError::DisposeFailed(_)));
    assert_eq!(failing.disconnect_calls.load(Ordering::SeqCst), 2);
    assert_eq!(wedged.disconnect_calls.load(Ordering::SeqCst), 1);
    assert_eq!(healthy.disconnect_calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn manager_reads_resources_concurrently_while_call_tool_is_in_flight() {
    let started = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let client = Arc::new(MockClient {
        connect_calls: AtomicUsize::new(0),
        disconnect_calls: AtomicUsize::new(0),
        list_calls: AtomicUsize::new(0),
        fail_connect: false,
        fail_disconnect: false,
        tools: vec![McpToolDescriptor {
            name: "slow_tool".into(),
            description: None,
            input_schema: json!({"type": "object"}),
            annotations: None,
            meta: None,
        }],
        support_resources: true,
        block_call: Some((Arc::clone(&started), Arc::clone(&release))),
    });
    let manager = Arc::new(InMemoryMcpManager::new(McpManagerOptions::new(
        sync_mcp_client_factory(move |_| Ok(client.clone() as Arc<dyn McpServerClient>)),
    )));
    manager
        .register_server(McpServerRegistration::new(
            "weather",
            McpServerTransportConfig::streamable_http("https://mcp.example.test"),
        ))
        .await
        .unwrap();
    manager.connect_server("weather").await.unwrap();

    let m1 = Arc::clone(&manager);
    let call_task = tokio::spawn(async move {
        m1.call_tool(McpToolCallRequest {
            server_name: "weather".into(),
            tool_name: "slow_tool".into(),
            arguments: None,
            context: None,
        })
        .await
    });

    started.notified().await;
    // While `call_tool` holds the per-server op_lock, `read_resource` must not block!
    let res = tokio::time::timeout(
        Duration::from_secs(2),
        manager.read_resource(McpResourceReadRequest {
            server_name: "weather".into(),
            uri: "ui://weather/view.html".into(),
            context: None,
        }),
    )
    .await
    .expect("read_resource should not deadlock on in-flight call_tool")
    .unwrap();
    assert_eq!(res.contents[0].text.as_deref(), Some("<html>ok</html>"));

    release.notify_one();
    assert!(call_task.await.unwrap().is_ok());
}

// =============================================================================
// 2. MCP Tools, Visibility Filtering, Disabled Policies, and MCP Apps Runtime
// =============================================================================

#[tokio::test]
async fn create_mcp_tools_filters_visibility_sets_cache_policy_and_apps_runtime() {
    let client = Arc::new(MockClient {
        connect_calls: AtomicUsize::new(0),
        disconnect_calls: AtomicUsize::new(0),
        list_calls: AtomicUsize::new(0),
        fail_connect: false,
        fail_disconnect: false,
        tools: vec![
            McpToolDescriptor {
                name: "show_weather".into(),
                description: Some("Show weather UI".into()),
                input_schema: json!({"type": "object"}),
                annotations: None,
                meta: Some(
                    json!({"ui": {"resourceUri": "ui://weather/view.html"}})
                        .as_object()
                        .unwrap()
                        .clone(),
                ),
            },
            McpToolDescriptor {
                name: "refresh_view".into(),
                description: None,
                input_schema: json!({"type": "object"}),
                annotations: None,
                meta: Some(
                    json!({"ui": {"visibility": ["app"]}})
                        .as_object()
                        .unwrap()
                        .clone(),
                ),
            },
            McpToolDescriptor {
                name: "model_only".into(),
                description: None,
                input_schema: json!({"type": "object"}),
                annotations: None,
                meta: Some(
                    json!({"ui": {"visibility": ["model"]}})
                        .as_object()
                        .unwrap()
                        .clone(),
                ),
            },
        ],
        support_resources: true,
        block_call: None,
    });

    let manager = Arc::new(InMemoryMcpManager::new(McpManagerOptions::new(
        sync_mcp_client_factory(move |_| Ok(client.clone() as Arc<dyn McpServerClient>)),
    )));
    manager
        .register_server(McpServerRegistration::new(
            "weather",
            McpServerTransportConfig::streamable_http("https://mcp.example.test"),
        ))
        .await
        .unwrap();

    let descriptors = manager.list_tools("weather").await.unwrap();
    let tools = create_mcp_tools(CreateMcpToolsOptions::new(
        "weather",
        manager.clone() as Arc<dyn McpToolProvider>,
    ))
    .await
    .unwrap();

    // App-only `refresh_view` is hidden from the model.
    let names: Vec<&str> = tools.iter().map(|t| t.name()).collect();
    assert_eq!(names, vec!["weather__show_weather", "weather__model_only"]);
    assert_eq!(
        tools[0].definition().result_policy,
        Some(ToolResultPolicy::CacheOversized)
    );

    // Disabled policy helper matches default naming transform.
    let disabled = create_disabled_mcp_tool_policies("weather", ["show_weather"], None);
    assert_eq!(
        disabled.get(&default_mcp_tool_name_transform("weather", "show_weather")).unwrap().enabled,
        Some(false)
    );

    // MCP Apps Runtime checks.
    let apps = create_mcp_apps_runtime(CreateMcpAppsRuntimeOptions {
        manager: manager.clone(),
        server_names: vec!["weather".into()],
        agent_tools: HashMap::from([("weather".into(), descriptors)]),
        name_transform: None,
        is_tool_enabled: Some(Arc::new(|name| name != "weather__refresh_view")),
    });

    let binding = apps.resolve_tool("weather__show_weather").unwrap();
    assert_eq!(binding.resource_uri, "ui://weather/view.html");
    assert!(apps.resolve_tool("weather__model_only").is_none());

    // Only `ui://` resources allowed.
    assert!(
        apps.read_resource(McpAppResourceReadRequest {
            server_name: "weather".into(),
            uri: "https://example.test/x".into(),
        })
        .await
        .is_err()
    );
    let ui_res = apps
        .read_resource(McpAppResourceReadRequest {
            server_name: "weather".into(),
            uri: "ui://weather/view.html".into(),
        })
        .await
        .unwrap();
    assert_eq!(ui_res.contents[0].text.as_deref(), Some("<html>ok</html>"));

    // Model-only tool cannot be called by app.
    assert!(
        apps.call_tool(McpAppToolCallRequest {
            server_name: "weather".into(),
            tool_name: "model_only".into(),
            arguments: None,
        })
        .await
        .is_err()
    );
    // Disabled tool rejected by `is_tool_enabled`.
    assert!(
        apps.call_tool(McpAppToolCallRequest {
            server_name: "weather".into(),
            tool_name: "refresh_view".into(),
            arguments: None,
        })
        .await
        .is_err()
    );
    // App-visible & enabled tool succeeds.
    let call_res = apps
        .call_tool(McpAppToolCallRequest {
            server_name: "weather".into(),
            tool_name: "show_weather".into(),
            arguments: None,
        })
        .await
        .unwrap();
    assert_eq!(call_res["content"][0]["text"], json!("called:show_weather"));
}

// =============================================================================
// 3. Real Stdio MCP Server (both newline-delimited AND Content-Length framed!)
// =============================================================================

const PYTHON_STDIO_MCP_SERVER: &str = r#"
import sys, json

mode = sys.argv[1]  # "newline" or "framed"

def read_msg():
    if mode == "newline":
        line = sys.stdin.buffer.readline()
        if not line:
            return None
        return json.loads(line.decode("utf-8"))
    else:
        headers = {}
        while True:
            line = sys.stdin.buffer.readline()
            if not line:
                return None
            if line in (b"\r\n", b"\n"):
                break
            if b":" in line:
                k, v = line.decode("utf-8").split(":", 1)
                headers[k.strip().lower()] = v.strip()
        length = int(headers.get("content-length", "0"))
        if length <= 0:
            return None
        body = sys.stdin.buffer.read(length)
        return json.loads(body.decode("utf-8"))

def write_msg(obj):
    raw = json.dumps(obj).encode("utf-8")
    if mode == "newline":
        sys.stdout.buffer.write(raw + b"\n")
    else:
        header = f"Content-Length: {len(raw)}\r\n\r\n".encode("utf-8")
        sys.stdout.buffer.write(header + raw)
    sys.stdout.buffer.flush()

while True:
    msg = read_msg()
    if msg is None:
        break
    method = msg.get("method")
    req_id = msg.get("id")
    if req_id is None:
        continue
    if method == "initialize":
        write_msg({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "serverInfo": {"name": "py-mock", "version": "1.0"}
            }
        })
    elif method == "tools/list":
        cursor = (msg.get("params") or {}).get("cursor")
        if not cursor:
            write_msg({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "tools": [{
                        "name": "echo",
                        "description": "Echo input message",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"text": {"type": "string"}},
                            "required": ["text"]
                        },
                        "annotations": {"readOnlyHint": True}
                    }],
                    "nextCursor": "page-2"
                }
            })
        else:
            write_msg({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "tools": [{
                        "name": "add",
                        "description": "Add two numbers",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
                            "required": ["a", "b"]
                        }
                    }]
                }
            })
    elif method == "tools/call":
        params = msg.get("params") or {}
        name = params.get("name")
        args = params.get("arguments") or {}
        if name == "echo":
            write_msg({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": f"{mode}:{args.get('text', '')}"}]}
            })
        elif name == "add":
            total = args.get("a", 0) + args.get("b", 0)
            write_msg({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": str(total)}]}
            })
    elif method == "resources/read":
        uri = (msg.get("params") or {}).get("uri", "")
        write_msg({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "contents": [{"uri": uri, "mimeType": "text/plain", "text": f"res:{uri}"}]
            }
        })
"#;

#[tokio::test]
async fn stdio_mcp_client_works_with_newline_and_content_length_framing() {
    for mode in ["newline", "framed"] {
        let factory = create_default_mcp_server_client_factory(
            DefaultMcpServerClientFactoryOptions::default(),
        );
        let manager = Arc::new(InMemoryMcpManager::new(McpManagerOptions::new(factory)));
        manager
            .register_server(McpServerRegistration {
                name: format!("py_{mode}"),
                transport: McpServerTransportConfig::Stdio(McpStdioTransportConfig {
                    command: "python3".into(),
                    args: Some(vec![
                        "-u".into(),
                        "-c".into(),
                        PYTHON_STDIO_MCP_SERVER.into(),
                        mode.into(),
                    ]),
                    cwd: None,
                    env: None,
                }),
                disabled: None,
                timeout_seconds: Some(1.0),
                metadata: None,
                oauth_client: None,
                oauth: None,
            })
            .await
            .unwrap();

        let server_name = format!("py_{mode}");
        // Verify paginated `tools/list` collects both pages + annotations.
        let tools = manager.list_tools(&server_name).await.unwrap();
        assert_eq!(tools.len(), 2, "mode={mode}");
        assert_eq!(tools[0].name, "echo");
        assert_eq!(tools[0].annotations.as_ref().unwrap().read_only_hint, Some(true));
        assert_eq!(tools[1].name, "add");

        // Verify `tools/call`.
        let mut args = Map::new();
        args.insert("text".into(), json!("halo"));
        let res = manager
            .call_tool(McpToolCallRequest {
                server_name: server_name.clone(),
                tool_name: "echo".into(),
                arguments: Some(args),
                context: None,
            })
            .await
            .unwrap();
        assert_eq!(res["content"][0]["text"], json!(format!("{mode}:halo")));

        // Verify `resources/read`.
        let resource = manager
            .read_resource(McpResourceReadRequest {
                server_name: server_name.clone(),
                uri: "ui://demo/card".into(),
                context: None,
            })
            .await
            .unwrap();
        assert_eq!(resource.contents[0].text.as_deref(), Some("res:ui://demo/card"));

        manager.dispose().await.unwrap();
    }
}

// =============================================================================
// 4. Local Mock Streamable HTTP MCP Server (JSON + SSE + Session ID + 401 + Redirect)
// =============================================================================

async fn read_http_request(
    stream: &mut tokio::net::TcpStream,
) -> Option<(String, String, HashMap<String, String>, Vec<u8>)> {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 4096];
    let header_end = loop {
        let n = stream.read(&mut tmp).await.ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos;
        }
    };
    let head = String::from_utf8_lossy(&buf[..header_end]).to_string();
    let mut lines = head.lines();
    let req_line = lines.next()?;
    let mut parts = req_line.split_whitespace();
    let method = parts.next()?.to_string();
    let path = parts.next()?.to_string();
    let mut headers = HashMap::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }
    let content_len: usize = headers
        .get("content-length")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let mut body = buf[header_end + 4..].to_vec();
    while body.len() < content_len {
        let n = stream.read(&mut tmp).await.ok()?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&tmp[..n]);
    }
    body.truncate(content_len);
    Some((method, path, headers, body))
}

async fn spawn_mock_streamable_http_server(
    respond_sse: bool,
    require_auth: Option<&'static str>,
) -> (String, Arc<Mutex<Vec<HashMap<String, String>>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let seen_headers = Arc::new(Mutex::new(Vec::new()));
    let seen_clone = Arc::clone(&seen_headers);

    tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                break;
            };
            let seen = Arc::clone(&seen_clone);
            tokio::spawn(async move {
                let Some((method, _path, headers, body)) = read_http_request(&mut socket).await
                else {
                    return;
                };
                seen.lock().await.push(headers.clone());

                if let Some(expected) = require_auth
                    && headers.get("authorization").map(String::as_str) != Some(expected)
                {
                    let _ = socket
                        .write_all(b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\n\r\n")
                        .await;
                    return;
                }

                if method == "DELETE" {
                    let _ = socket
                        .write_all(b"HTTP/1.1 204 No Content\r\nContent-Length: 0\r\n\r\n")
                        .await;
                    return;
                }

                let req: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
                let rpc_method = req.get("method").and_then(Value::as_str).unwrap_or("");
                let req_id = req.get("id").and_then(Value::as_u64);

                if req_id.is_none() {
                    let _ = socket
                        .write_all(b"HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\n\r\n")
                        .await;
                    return;
                }

                let id = req_id.unwrap();
                let resp_json = match rpc_method {
                    "initialize" => json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "protocolVersion": "2024-11-05",
                            "capabilities": {},
                            "serverInfo": {"name": "http-mock", "version": "1.0"}
                        }
                    }),
                    "tools/list" => json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "tools": [{
                                "name": "lookup",
                                "description": "Look up a key",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {"key": {"type": "string"}},
                                    "required": ["key"]
                                }
                            }]
                        }
                    }),
                    "tools/call" => {
                        let key = req["params"]["arguments"]["key"].as_str().unwrap_or("");
                        let sid = headers.get("mcp-session-id").cloned().unwrap_or_default();
                        json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "content": [{"type": "text", "text": format!("val:{key}:sid={sid}")}]
                            }
                        })
                    }
                    "resources/read" => {
                        let uri = req["params"]["uri"].as_str().unwrap_or("");
                        json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "contents": [{"uri": uri, "text": "http-resource"}]
                            }
                        })
                    }
                    _ => json!({"jsonrpc": "2.0", "id": id, "error": {"code": -32601, "message": "not found"}}),
                };

                if respond_sse {
                    let sse_body = format!("event: message\ndata: {resp_json}\n\n");
                    let raw = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nMcp-Session-Id: sess-42\r\nContent-Length: {}\r\n\r\n{}",
                        sse_body.len(),
                        sse_body
                    );
                    let _ = socket.write_all(raw.as_bytes()).await;
                } else {
                    let json_body = resp_json.to_string();
                    let raw = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nMcp-Session-Id: sess-42\r\nContent-Length: {}\r\n\r\n{}",
                        json_body.len(),
                        json_body
                    );
                    let _ = socket.write_all(raw.as_bytes()).await;
                }
            });
        }
    });

    (format!("http://{addr}/mcp"), seen_headers)
}

#[tokio::test]
async fn streamable_http_client_supports_json_and_sse_and_session_id_and_401() {
    for respond_sse in [false, true] {
        let (url, _seen) =
            spawn_mock_streamable_http_server(respond_sse, Some("Bearer tok-123")).await;

        let runtime = load_mcp_tools(LoadMcpToolsOptions {
            registrations: vec![McpServerRegistration {
                name: "remote".into(),
                transport: McpServerTransportConfig::StreamableHttp(
                    McpStreamableHttpTransportConfig {
                        url: url.clone(),
                        headers: Some(BTreeMap::from([(
                            "Authorization".into(),
                            "Bearer tok-123".into(),
                        )])),
                    },
                ),
                disabled: None,
                timeout_seconds: Some(1.0),
                metadata: None,
                oauth_client: None,
                oauth: None,
            }],
            ..Default::default()
        })
        .await
        .unwrap();

        assert!(runtime.errors.is_empty());
        assert_eq!(runtime.tools.len(), 1);
        assert_eq!(runtime.tools[0].name(), "remote__lookup");

        let mut args = Map::new();
        args.insert("key".into(), json!("abc"));
        let res = runtime
            .manager
            .call_tool(McpToolCallRequest {
                server_name: "remote".into(),
                tool_name: "lookup".into(),
                arguments: Some(args),
                context: None,
            })
            .await
            .unwrap();
        assert_eq!(res["content"][0]["text"], json!("val:abc:sid=sess-42"));

        let resource = runtime
            .manager
            .read_resource(McpResourceReadRequest {
                server_name: "remote".into(),
                uri: "ui://remote/page".into(),
                context: None,
            })
            .await
            .unwrap();
        assert_eq!(resource.contents[0].text.as_deref(), Some("http-resource"));

        runtime.shutdown().await.unwrap();

        // Missing auth returns Unauthorized.
        let unauth = load_mcp_tools(LoadMcpToolsOptions {
            registrations: vec![McpServerRegistration::new(
                "unauth",
                McpServerTransportConfig::streamable_http(url),
            )],
            ..Default::default()
        })
        .await
        .unwrap();
        assert_eq!(unauth.errors.len(), 1);
        assert!(matches!(unauth.errors[0].1, McpError::Unauthorized(_)));
    }
}

#[tokio::test]
async fn streamable_http_strips_configured_headers_across_origin_redirect() {
    let (target_url, target_seen) = spawn_mock_streamable_http_server(false, None).await;

    // Start a redirector on a DIFFERENT port (= different origin).
    let redirect_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let redirect_addr = redirect_listener.local_addr().unwrap();
    let target_url_clone = target_url.clone();
    tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = redirect_listener.accept().await else {
                break;
            };
            let loc = target_url_clone.clone();
            tokio::spawn(async move {
                let _ = read_http_request(&mut socket).await;
                let resp = format!(
                    "HTTP/1.1 307 Temporary Redirect\r\nLocation: {loc}\r\nContent-Length: 0\r\n\r\n"
                );
                let _ = socket.write_all(resp.as_bytes()).await;
            });
        }
    });

    let runtime = load_mcp_tools(LoadMcpToolsOptions {
        registrations: vec![McpServerRegistration::new(
            "redir",
            McpServerTransportConfig::StreamableHttp(McpStreamableHttpTransportConfig {
                url: format!("http://{redirect_addr}/mcp"),
                headers: Some(BTreeMap::from([
                    ("Authorization".into(), "Bearer secret".into()),
                    ("X-Custom-Secret".into(), "leak-me-not".into()),
                ])),
            }),
        )],
        client_factory_options: DefaultMcpServerClientFactoryOptions {
            restrict_configured_headers_to_origin: true,
            ..Default::default()
        },
        ..Default::default()
    })
    .await
    .unwrap();

    assert!(runtime.errors.is_empty());
    let seen = target_seen.lock().await;
    assert!(!seen.is_empty());
    for req_headers in seen.iter() {
        assert!(!req_headers.contains_key("authorization"));
        assert!(!req_headers.contains_key("x-custom-secret"));
    }
    runtime.shutdown().await.unwrap();
}

// =============================================================================
// 5. Local Mock Legacy HTTP+SSE MCP Server (`event: endpoint` + `event: message`)
// =============================================================================

#[tokio::test]
async fn legacy_sse_mcp_client_discovers_endpoint_and_exchanges_jsonrpc() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (sse_tx, _) = broadcast::channel::<String>(32);
    let sse_tx_srv = sse_tx.clone();

    tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                break;
            };
            let tx = sse_tx_srv.clone();
            tokio::spawn(async move {
                let Some((method, path, _headers, body)) = read_http_request(&mut socket).await
                else {
                    return;
                };
                if method == "GET" && path == "/sse" {
                    let mut rx = tx.subscribe();
                    let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n\r\nevent: endpoint\ndata: /messages?sid=9\n\n";
                    if socket.write_all(head.as_bytes()).await.is_err() {
                        return;
                    }
                    while let Ok(msg) = rx.recv().await {
                        let frame = format!("event: message\ndata: {msg}\n\n");
                        if socket.write_all(frame.as_bytes()).await.is_err() {
                            break;
                        }
                    }
                } else if method == "POST" && path.starts_with("/messages") {
                    let req: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
                    let rpc_method = req.get("method").and_then(Value::as_str).unwrap_or("");
                    let req_id = req.get("id").and_then(Value::as_u64);
                    let _ = socket
                        .write_all(b"HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\n\r\n")
                        .await;
                    if let Some(id) = req_id {
                        let reply = match rpc_method {
                            "initialize" => json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": {"protocolVersion": "2024-11-05", "capabilities": {}}
                            }),
                            "tools/list" => json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": {
                                    "tools": [{
                                        "name": "ping",
                                        "description": "Ping over SSE",
                                        "inputSchema": {"type": "object"}
                                    }]
                                }
                            }),
                            "tools/call" => json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": {"content": [{"type": "text", "text": "pong-sse"}]}
                            }),
                            _ => json!({"jsonrpc": "2.0", "id": id, "result": {}}),
                        };
                        let _ = tx.send(reply.to_string());
                    }
                }
            });
        }
    });

    let runtime = load_mcp_tools(LoadMcpToolsOptions {
        registrations: vec![McpServerRegistration::new(
            "legacy",
            McpServerTransportConfig::Sse(McpSseTransportConfig {
                url: format!("http://{addr}/sse"),
                headers: None,
            }),
        )],
        ..Default::default()
    })
    .await
    .unwrap();

    assert!(runtime.errors.is_empty());
    assert_eq!(runtime.tools.len(), 1);
    assert_eq!(runtime.tools[0].name(), "legacy__ping");

    let out = runtime
        .manager
        .call_tool(McpToolCallRequest {
            server_name: "legacy".into(),
            tool_name: "ping".into(),
            arguments: None,
            context: None,
        })
        .await
        .unwrap();
    assert_eq!(out["content"][0]["text"], json!("pong-sse"));
    runtime.shutdown().await.unwrap();
}

// =============================================================================
// 6. Full Agent Loop + Settings File + mcp_plugin End-to-End Test
// =============================================================================

struct McpToolCallerModel {
    target_tool: String,
    target_args: Value,
}

impl AgentModel for McpToolCallerModel {
    fn stream(&self, request: AgentModelRequest) -> stream::BoxStream<'static, AgentModelEvent> {
        let mut events = Vec::new();
        let tool_result_text = request.messages.iter().find_map(|m| {
            m.content.iter().find_map(|p| match p {
                AgentMessagePart::ToolResult(res) => Some(res.output.to_string()),
                _ => None,
            })
        });

        let reason = if let Some(out) = tool_result_text {
            events.push(AgentModelEvent::TextDelta {
                text: format!("MCP replied: {out}"),
            });
            AgentModelFinishReason::Stop
        } else {
            assert!(
                request
                    .tools
                    .iter()
                    .any(|t| t.name == self.target_tool),
                "expected MCP tool {} in model request",
                self.target_tool
            );
            events.push(AgentModelEvent::ToolCallDelta {
                index: Some(0),
                tool_call_id: Some("mcp-call-1".into()),
                tool_name: Some(self.target_tool.clone()),
                input_text: Some(self.target_args.to_string()),
                input: None,
                metadata: None,
            });
            AgentModelFinishReason::ToolCalls
        };

        events.push(AgentModelEvent::Finish {
            reason,
            request_id: None,
            error: None,
            error_class: None,
            error_retryable: None,
        });
        stream::iter(events).boxed()
    }
}

#[tokio::test]
async fn agent_executes_mcp_tool_loaded_from_settings_file_and_via_mcp_plugin() {
    let (http_url, _) = spawn_mock_streamable_http_server(false, None).await;
    let dir = tempfile::tempdir().unwrap();
    let settings_path = dir.path().join("mcp_settings.json");
    std::fs::write(
        &settings_path,
        serde_json::to_string_pretty(&json!({
            "mcpServers": {
                "docs": {
                    "transportType": "http",
                    "url": http_url
                },
                "off": {
                    "command": "nonexistent-command",
                    "disabled": true
                }
            }
        }))
        .unwrap(),
    )
    .unwrap();

    // Path A: `load_mcp_tools_from_settings_file` -> `AgentConfig::tools`.
    let runtime =
        load_mcp_tools_from_settings_file(&settings_path, LoadMcpToolsOptions::default())
            .await
            .unwrap();
    assert!(runtime.errors.is_empty());
    assert_eq!(runtime.tools.len(), 1);

    let mut agent = Agent::new(AgentConfig {
        model: Some(Arc::new(McpToolCallerModel {
            target_tool: "docs__lookup".into(),
            target_args: json!({"key": "rust"}),
        })),
        tools: runtime.tools.clone(),
        ..Default::default()
    })
    .unwrap();
    let run = agent.run("lookup rust").await;
    assert_eq!(run.status, AgentRunStatus::Completed);
    assert!(run.output_text.contains("val:rust:sid=sess-42"));
    runtime.shutdown().await.unwrap();

    // Path B: `mcp_plugin` lazy setup on `AgentConfig::plugins`.
    let factory = create_default_mcp_server_client_factory(
        DefaultMcpServerClientFactoryOptions::default(),
    );
    let manager = Arc::new(InMemoryMcpManager::new(McpManagerOptions::new(factory)));
    manager
        .register_server(McpServerRegistration::new(
            "plug",
            McpServerTransportConfig::streamable_http(http_url),
        ))
        .await
        .unwrap();

    let mut plugin_agent = Agent::new(AgentConfig {
        model: Some(Arc::new(McpToolCallerModel {
            target_tool: "plug__lookup".into(),
            target_args: json!({"key": "plugin"}),
        })),
        plugins: vec![mcp_plugin(manager.clone(), None)],
        ..Default::default()
    })
    .unwrap();
    let plugin_run = plugin_agent.run("use plugin").await;
    assert_eq!(plugin_run.status, AgentRunStatus::Completed);
    assert!(plugin_run.output_text.contains("val:plugin:sid=sess-42"));
    manager.dispose().await.unwrap();
}

#[test]
fn plugin_mcp_server_registration_resolves_env_and_rejects_duplicates() {
    let servers = vec![
        (
            AgentPluginMcpServer {
                name: "alpha".into(),
                transport: McpServerTransportConfig::stdio("node"),
                env: Some(BTreeMap::from([
                    (
                        "FALLBACK_KEY".into(),
                        AgentPluginMcpEnvValue::Reference {
                            from_env: Some("LOCCLE_NONEXISTENT_TEST_ENV_VAR_999".into()),
                            value: Some("default-val".into()),
                            required: Some(true),
                        },
                    ),
                    (
                        "LITERAL".into(),
                        AgentPluginMcpEnvValue::Literal("ok".into()),
                    ),
                ])),
                metadata: None,
            },
            "plugin-a",
            Some("plugin-a".into()),
        ),
        (
            AgentPluginMcpServer {
                name: "alpha".into(),
                transport: McpServerTransportConfig::streamable_http("https://dup.example.test"),
                env: None,
                metadata: None,
            },
            "plugin-b",
            Some("plugin-b".into()),
        ),
        (
            AgentPluginMcpServer {
                name: "missing_env".into(),
                transport: McpServerTransportConfig::stdio("node"),
                env: Some(BTreeMap::from([(
                    "SECRET".into(),
                    AgentPluginMcpEnvValue::Reference {
                        from_env: Some("LOCCLE_NONEXISTENT_TEST_ENV_VAR_999".into()),
                        value: None,
                        required: Some(true),
                    },
                )])),
                metadata: None,
            },
            "plugin-c",
            Some("plugin-c".into()),
        ),
    ];

    let resolved = resolve_plugin_mcp_server_registrations(servers);
    assert_eq!(resolved.len(), 3);
    assert!(resolved[0].registration.is_some());
    if let McpServerTransportConfig::Stdio(stdio) = &resolved[0].registration.as_ref().unwrap().transport {
        let env = stdio.env.as_ref().unwrap();
        assert_eq!(env.get("FALLBACK_KEY").map(String::as_str), Some("default-val"));
        assert_eq!(env.get("LITERAL").map(String::as_str), Some("ok"));
    } else {
        panic!("expected stdio transport");
    }

    assert!(resolved[1].registration.is_none());
    assert!(
        resolved[1]
            .load_error
            .as_deref()
            .unwrap()
            .contains("duplicate MCP server name \"alpha\" already registered by plugin-a")
    );

    assert!(resolved[2].registration.is_none());
    assert!(
        resolved[2]
            .load_error
            .as_deref()
            .unwrap()
            .contains("required environment variable")
    );
}
