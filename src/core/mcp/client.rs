//! Native MCP transport clients: `stdio` (newline & Content-Length framing),
//! `streamableHttp` (JSON + SSE + `Mcp-Session-Id`), and legacy `sse`
//! (`event: endpoint` + `event: message`), plus the default client factory.

use std::collections::{BTreeMap, HashMap};
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use futures::StreamExt as _;
use reqwest::header::{ACCEPT, CONTENT_TYPE, HeaderMap, HeaderName, HeaderValue};
use serde_json::{Map, Value, json};
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
use tokio::process::Command;
use tokio::sync::{Mutex, Notify, oneshot};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use super::apps::create_mcp_apps_client_capabilities;
use super::timeout::{
    DEFAULT_HTTP_MCP_CONNECT_TIMEOUT_MS, DEFAULT_MCP_CONNECT_TIMEOUT_MS,
    format_mcp_timeout_error_message, is_mcp_timeout_configured, resolve_mcp_request_timeout_ms,
};
use super::types::{
    McpClientResourceReadRequest, McpClientToolCallRequest, McpError, McpResourceContents,
    McpResourceReadResult, McpServerClient, McpServerClientFactory, McpServerRegistration,
    McpServerTransportConfig, McpToolCallResult, McpToolDescriptor, normalize_mcp_tool_annotations,
    sync_mcp_client_factory,
};

const MCP_PROTOCOL_VERSION: &str = "2024-11-05";
const STDIO_MCP_GRACEFUL_SHUTDOWN_TIMEOUT_MS: u64 = 250;
const STDIO_MCP_FORCED_SHUTDOWN_TIMEOUT_MS: u64 = 2_000;
const MAX_STDERR_BYTES: usize = 16_384;
const MAX_MCP_REDIRECTS: usize = 20;
const MAX_TOOLS_LIST_PAGES: usize = 100;

/// Options for [`create_default_mcp_server_client_factory`].
#[derive(Debug, Clone, Default)]
pub struct DefaultMcpServerClientFactoryOptions {
    pub client_name: Option<String>,
    pub client_version: Option<String>,
    /// Keep literal configured headers on the declared MCP origin only and strip
    /// client-managed headers (`mcp-protocol-version`, `mcp-session-id`).
    pub restrict_configured_headers_to_origin: bool,
    /// Advertise MCP Apps UI extension capabilities during `initialize`.
    pub mcp_apps: bool,
}

impl DefaultMcpServerClientFactoryOptions {
    fn resolved_client_name(&self) -> String {
        self.client_name
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("loccle")
            .to_string()
    }

    fn resolved_client_version(&self) -> String {
        self.client_version
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(env!("CARGO_PKG_VERSION"))
            .to_string()
    }
}

/// Create the default [`McpServerClientFactory`] supporting `stdio`,
/// `streamableHttp`, and `sse` transports natively.
pub fn create_default_mcp_server_client_factory(
    options: DefaultMcpServerClientFactoryOptions,
) -> McpServerClientFactory {
    sync_mcp_client_factory(move |registration| match &registration.transport {
        McpServerTransportConfig::Stdio(_) => {
            Ok(Arc::new(StdioMcpClient::new(registration, options.clone())) as Arc<dyn McpServerClient>)
        }
        McpServerTransportConfig::StreamableHttp(_) => Ok(Arc::new(StreamableHttpMcpClient::new(
            registration,
            options.clone(),
        )) as Arc<dyn McpServerClient>),
        McpServerTransportConfig::Sse(_) => {
            Ok(Arc::new(SseMcpClient::new(registration, options.clone())) as Arc<dyn McpServerClient>)
        }
    })
}

// =============================================================================
// Shared MCP JSON-RPC parsing helpers
// =============================================================================

fn build_initialize_params(options: &DefaultMcpServerClientFactoryOptions) -> Value {
    json!({
        "protocolVersion": MCP_PROTOCOL_VERSION,
        "capabilities": if options.mcp_apps {
            create_mcp_apps_client_capabilities()
        } else {
            json!({})
        },
        "clientInfo": {
            "name": options.resolved_client_name(),
            "version": options.resolved_client_version(),
        }
    })
}

fn parse_tools_list_page(result: &Value) -> (Vec<McpToolDescriptor>, Option<String>) {
    let tools = result
        .get("tools")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(|item| {
                    let obj = item.as_object()?;
                    let name = obj.get("name")?.as_str()?.to_string();
                    let input_schema = obj.get("inputSchema")?;
                    if !input_schema.is_object() {
                        return None;
                    }
                    let description = obj
                        .get("description")
                        .and_then(Value::as_str)
                        .map(String::from);
                    let annotations = normalize_mcp_tool_annotations(obj.get("annotations"));
                    let meta = obj.get("_meta").and_then(Value::as_object).cloned();
                    Some(McpToolDescriptor {
                        name,
                        description,
                        input_schema: input_schema.clone(),
                        annotations,
                        meta,
                    })
                })
                .collect()
        })
        .unwrap_or_default();

    let next_cursor = result
        .get("nextCursor")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(String::from);
    (tools, next_cursor)
}

fn parse_resource_read_result(
    server_name: &str,
    result: Value,
) -> Result<McpResourceReadResult, McpError> {
    let obj = result.as_object().ok_or_else(|| {
        McpError::Protocol(format!(
            "MCP server \"{server_name}\" returned an invalid resources/read result: expected object"
        ))
    })?;
    let raw_contents = obj
        .get("contents")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            McpError::Protocol(format!(
                "MCP server \"{server_name}\" returned an invalid resources/read result: missing contents array"
            ))
        })?;
    let mut contents = Vec::with_capacity(raw_contents.len());
    for entry in raw_contents {
        let entry_obj = entry.as_object().ok_or_else(|| {
            McpError::Protocol(format!(
                "MCP server \"{server_name}\" returned an invalid resources/read content item"
            ))
        })?;
        let uri = entry_obj
            .get("uri")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                McpError::Protocol(format!(
                    "MCP server \"{server_name}\" returned a resource content item without uri"
                ))
            })?
            .to_string();
        contents.push(McpResourceContents {
            uri,
            mime_type: entry_obj
                .get("mimeType")
                .and_then(Value::as_str)
                .map(String::from),
            text: entry_obj
                .get("text")
                .and_then(Value::as_str)
                .map(String::from),
            blob: entry_obj
                .get("blob")
                .and_then(Value::as_str)
                .map(String::from),
            meta: entry_obj.get("_meta").and_then(Value::as_object).cloned(),
        });
    }
    let meta = obj.get("_meta").and_then(Value::as_object).cloned();
    Ok(McpResourceReadResult { contents, meta })
}

fn extract_jsonrpc_response(msg: &Value) -> Option<(u64, Result<Value, McpError>)> {
    let obj = msg.as_object()?;
    let id = obj.get("id")?.as_u64()?;
    if let Some(error) = obj.get("error").and_then(Value::as_object) {
        let message = error
            .get("message")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(String::from)
            .unwrap_or_else(|| {
                let code = error
                    .get("code")
                    .and_then(Value::as_i64)
                    .map(|c| c.to_string())
                    .unwrap_or_else(|| "unknown".into());
                format!("MCP request failed with code {code}")
            });
        return Some((id, Err(McpError::Protocol(message))));
    }
    let result = obj.get("result").cloned().unwrap_or(Value::Null);
    Some((id, Ok(result)))
}

fn combine_initialize_errors(
    server_name: &str,
    newline_error: McpError,
    framed_error: McpError,
) -> McpError {
    let newline_msg = newline_error.to_string();
    let framed_msg = framed_error.to_string();
    if newline_msg == framed_msg {
        return newline_error;
    }
    McpError::Transport(format!(
        "MCP server \"{server_name}\" failed to initialize. \
         Newline-delimited attempt: {newline_msg} \
         Content-Length framed attempt: {framed_msg}"
    ))
}

// =============================================================================
// Stdio framing parsers & encoders
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StdioProtocolMode {
    Newline,
    Framed,
}

fn encode_stdio_message(mode: StdioProtocolMode, message: &Value) -> Result<Vec<u8>, McpError> {
    let body = serde_json::to_vec(message)
        .map_err(|err| McpError::Protocol(format!("Failed to serialize MCP message: {err}")))?;
    match mode {
        StdioProtocolMode::Newline => {
            let mut out = body;
            out.push(b'\n');
            Ok(out)
        }
        StdioProtocolMode::Framed => {
            let header = format!("Content-Length: {}\r\n\r\n", body.len());
            let mut out = Vec::with_capacity(header.len() + body.len());
            out.extend_from_slice(header.as_bytes());
            out.extend_from_slice(&body);
            Ok(out)
        }
    }
}

struct FramedMessageParser {
    buffer: Vec<u8>,
}

impl FramedMessageParser {
    fn new() -> Self {
        Self { buffer: Vec::new() }
    }

    fn push(&mut self, chunk: &[u8]) -> Result<Vec<String>, McpError> {
        self.buffer.extend_from_slice(chunk);
        let mut messages = Vec::new();
        while let Some(sep) = find_subslice(&self.buffer, b"\r\n\r\n") {
            let header_text = std::str::from_utf8(&self.buffer[..sep]).map_err(|_| {
                McpError::Protocol("Invalid MCP stdio frame: non-UTF-8 header.".into())
            })?;
            let content_length = parse_content_length_header(header_text).ok_or_else(|| {
                McpError::Protocol(
                    "Invalid MCP stdio frame: missing Content-Length header.".into(),
                )
            })?;
            let body_start = sep + 4;
            let body_end = body_start.saturating_add(content_length);
            if self.buffer.len() < body_end {
                break;
            }
            let body_str = std::str::from_utf8(&self.buffer[body_start..body_end])
                .map_err(|_| McpError::Protocol("Invalid MCP stdio frame: non-UTF-8 body.".into()))?
                .to_string();
            self.buffer.drain(..body_end);
            messages.push(body_str);
        }
        Ok(messages)
    }
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn parse_content_length_header(header_text: &str) -> Option<usize> {
    for line in header_text.split("\r\n") {
        if let Some((name, val)) = line.split_once(':')
            && name.trim().eq_ignore_ascii_case("content-length")
            && let Ok(len) = val.trim().parse::<usize>()
        {
            return Some(len);
        }
    }
    None
}

struct NewlineMessageParser {
    buffer: Vec<u8>,
}

impl NewlineMessageParser {
    fn new() -> Self {
        Self { buffer: Vec::new() }
    }

    fn push(&mut self, chunk: &[u8]) -> Result<Vec<String>, McpError> {
        self.buffer.extend_from_slice(chunk);
        let mut messages = Vec::new();
        while let Some(pos) = self.buffer.iter().position(|&b| b == b'\n') {
            let line_bytes: Vec<u8> = self.buffer.drain(..=pos).collect();
            let line = std::str::from_utf8(&line_bytes)
                .map_err(|_| {
                    McpError::Protocol("Invalid MCP stdio line: non-UTF-8 bytes.".into())
                })?
                .trim();
            if !line.is_empty() {
                messages.push(line.to_string());
            }
        }
        Ok(messages)
    }
}

// =============================================================================
// StdioMcpClient
// =============================================================================

type PendingMap = Arc<Mutex<HashMap<u64, oneshot::Sender<Result<Value, McpError>>>>>;

struct ActiveStdioSession {
    protocol_mode: StdioProtocolMode,
    stdin: Arc<Mutex<Option<tokio::process::ChildStdin>>>,
    pending: PendingMap,
    exited: Arc<Notify>,
    exited_flag: Arc<std::sync::atomic::AtomicBool>,
    kill_tx: Option<oneshot::Sender<()>>,
    reader_task: JoinHandle<()>,
    stderr_task: JoinHandle<()>,
    supervisor_task: JoinHandle<()>,
}

/// Native stdio MCP client supporting both newline-delimited and Content-Length
/// framed JSON-RPC 2.0.
pub struct StdioMcpClient {
    registration: McpServerRegistration,
    options: DefaultMcpServerClientFactoryOptions,
    request_timeout_ms: u64,
    connect_attempt_timeout_ms: u64,
    next_request_id: AtomicU64,
    active: Mutex<Option<ActiveStdioSession>>,
    connected: std::sync::atomic::AtomicBool,
}

impl StdioMcpClient {
    pub fn new(
        registration: McpServerRegistration,
        options: DefaultMcpServerClientFactoryOptions,
    ) -> Self {
        let request_timeout_ms = resolve_mcp_request_timeout_ms(registration.timeout_seconds);
        let connect_attempt_timeout_ms = if is_mcp_timeout_configured(registration.timeout_seconds) {
            request_timeout_ms
        } else {
            DEFAULT_MCP_CONNECT_TIMEOUT_MS
        };
        Self {
            registration,
            options,
            request_timeout_ms,
            connect_attempt_timeout_ms,
            next_request_id: AtomicU64::new(1),
            active: Mutex::new(None),
            connected: std::sync::atomic::AtomicBool::new(false),
        }
    }

    async fn ensure_agent_plugin_data_directory(&self) -> Result<(), McpError> {
        let Some(metadata) = &self.registration.metadata else {
            return Ok(());
        };
        if metadata.get("source").and_then(Value::as_str) != Some("agent-plugin") {
            return Ok(());
        }
        if let Some(data_path) = metadata
            .get("pluginDataPath")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            tokio::fs::create_dir_all(data_path).await?;
        }
        Ok(())
    }

    async fn spawn_session(&self, mode: StdioProtocolMode) -> Result<(), McpError> {
        let McpServerTransportConfig::Stdio(stdio) = &self.registration.transport else {
            return Err(McpError::Unsupported(format!(
                "Unsupported MCP transport for \"{}\": {}",
                self.registration.name,
                self.registration.transport.transport_type_name()
            )));
        };

        let mut cmd = Command::new(&stdio.command);
        if let Some(args) = &stdio.args {
            cmd.args(args);
        }
        if let Some(cwd) = &stdio.cwd {
            cmd.current_dir(cwd);
        }
        if let Some(env) = &stdio.env {
            cmd.envs(env);
        }
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        let mut child = cmd.spawn().map_err(|err| {
            McpError::Transport(format!(
                "MCP process spawn error for \"{}\": {err}",
                self.registration.name
            ))
        })?;

        let stdin = child.stdin.take().ok_or_else(|| {
            McpError::Transport(format!(
                "Failed to open stdin for MCP server \"{}\"",
                self.registration.name
            ))
        })?;
        let mut stdout = child.stdout.take().ok_or_else(|| {
            McpError::Transport(format!(
                "Failed to open stdout for MCP server \"{}\"",
                self.registration.name
            ))
        })?;
        let mut stderr = child.stderr.take().ok_or_else(|| {
            McpError::Transport(format!(
                "Failed to open stderr for MCP server \"{}\"",
                self.registration.name
            ))
        })?;

        let pending: PendingMap = Arc::new(Mutex::new(HashMap::new()));
        let stderr_buf = Arc::new(Mutex::new(String::new()));
        let exited = Arc::new(Notify::new());
        let exited_flag = Arc::new(std::sync::atomic::AtomicBool::new(false));

        let stderr_buf_clone = Arc::clone(&stderr_buf);
        let stderr_task = tokio::spawn(async move {
            let mut chunk = [0u8; 4096];
            loop {
                match stderr.read(&mut chunk).await {
                    Ok(0) | Err(_) => break,
                    Ok(n) => {
                        let text = String::from_utf8_lossy(&chunk[..n]);
                        let mut guard = stderr_buf_clone.lock().await;
                        guard.push_str(&text);
                        if guard.len() > MAX_STDERR_BYTES {
                            let mut safe_start = guard.len() - MAX_STDERR_BYTES;
                            while safe_start < guard.len() && !guard.is_char_boundary(safe_start) {
                                safe_start += 1;
                            }
                            guard.drain(..safe_start);
                        }
                    }
                }
            }
        });

        let pending_for_stdout = Arc::clone(&pending);
        let stderr_for_stdout = Arc::clone(&stderr_buf);
        let server_name_stdout = self.registration.name.clone();
        let reader_task = tokio::spawn(async move {
            let mut framed_parser = FramedMessageParser::new();
            let mut newline_parser = NewlineMessageParser::new();
            let mut buf = [0u8; 8192];
            loop {
                match stdout.read(&mut buf).await {
                    Ok(0) => break,
                    Err(err) => {
                        fail_all_pending(
                            &pending_for_stdout,
                            format!(
                                "MCP stdout read error for \"{server_name_stdout}\": {err}"
                            ),
                        )
                        .await;
                        break;
                    }
                    Ok(n) => {
                        let parsed_lines = match mode {
                            StdioProtocolMode::Framed => framed_parser.push(&buf[..n]),
                            StdioProtocolMode::Newline => newline_parser.push(&buf[..n]),
                        };
                        let messages = match parsed_lines {
                            Ok(msgs) => msgs,
                            Err(err) => {
                                let stderr_text = stderr_for_stdout.lock().await.trim().to_string();
                                let suffix = if stderr_text.is_empty() {
                                    String::new()
                                } else {
                                    format!(" stderr: {stderr_text}")
                                };
                                fail_all_pending(
                                    &pending_for_stdout,
                                    format!(
                                        "Invalid MCP response from \"{server_name_stdout}\": {err}.{suffix}"
                                    ),
                                )
                                .await;
                                break;
                            }
                        };
                        for text in messages {
                            let value: Value = match serde_json::from_str(&text) {
                                Ok(v) => v,
                                Err(err) => {
                                    let stderr_text =
                                        stderr_for_stdout.lock().await.trim().to_string();
                                    let suffix = if stderr_text.is_empty() {
                                        String::new()
                                    } else {
                                        format!(" stderr: {stderr_text}")
                                    };
                                    fail_all_pending(
                                        &pending_for_stdout,
                                        format!(
                                            "Invalid MCP response from \"{server_name_stdout}\": {err}.{suffix}"
                                        ),
                                    )
                                    .await;
                                    return;
                                }
                            };
                            if let Some((id, outcome)) = extract_jsonrpc_response(&value)
                                && let Some(tx) = pending_for_stdout.lock().await.remove(&id)
                            {
                                let _ = tx.send(outcome);
                            }
                        }
                    }
                }
            }
        });

        let (kill_tx, mut kill_rx) = oneshot::channel::<()>();
        let pending_for_exit = Arc::clone(&pending);
        let stderr_for_exit = Arc::clone(&stderr_buf);
        let exited_for_sup = Arc::clone(&exited);
        let exited_flag_for_sup = Arc::clone(&exited_flag);
        let server_name_exit = self.registration.name.clone();

        let supervisor_task = tokio::spawn(async move {
            tokio::select! {
                status_res = child.wait() => {
                    exited_flag_for_sup.store(true, Ordering::SeqCst);
                    exited_for_sup.notify_waiters();
                    let stderr_text = stderr_for_exit.lock().await.trim().to_string();
                    let suffix = if stderr_text.is_empty() {
                        String::new()
                    } else {
                        format!(" stderr: {stderr_text}")
                    };
                    let msg = match status_res {
                        Ok(status) => {
                            let code = status
                                .code()
                                .map(|c| c.to_string())
                                .unwrap_or_else(|| "null".into());
                            format!("MCP process exited for \"{server_name_exit}\" (code={code}).{suffix}")
                        }
                        Err(err) => {
                            format!("MCP process error for \"{server_name_exit}\": {err}.{suffix}")
                        }
                    };
                    fail_all_pending(&pending_for_exit, msg).await;
                }
                _ = &mut kill_rx => {
                    // Graceful SIGTERM -> forced SIGKILL escalation.
                    #[cfg(unix)]
                    if let Some(pid) = child.id() {
                        let _ = nix::sys::signal::kill(
                            nix::unistd::Pid::from_raw(pid as i32),
                            nix::sys::signal::Signal::SIGTERM,
                        );
                    }
                    #[cfg(not(unix))]
                    let _ = child.start_kill();

                    let wait_term = tokio::time::timeout(
                        Duration::from_millis(STDIO_MCP_FORCED_SHUTDOWN_TIMEOUT_MS),
                        child.wait(),
                    )
                    .await;
                    if wait_term.is_err() {
                        let _ = child.kill().await;
                        let _ = tokio::time::timeout(
                            Duration::from_millis(STDIO_MCP_FORCED_SHUTDOWN_TIMEOUT_MS),
                            child.wait(),
                        )
                        .await;
                    }
                    exited_flag_for_sup.store(true, Ordering::SeqCst);
                    exited_for_sup.notify_waiters();
                }
            }
        });

        let mut active = self.active.lock().await;
        *active = Some(ActiveStdioSession {
            protocol_mode: mode,
            stdin: Arc::new(Mutex::new(Some(stdin))),
            pending,
            exited,
            exited_flag,
            kill_tx: Some(kill_tx),
            reader_task,
            stderr_task,
            supervisor_task,
        });
        Ok(())
    }

    async fn send_request(
        &self,
        method: &str,
        params: Option<Value>,
        timeout_ms: u64,
        cancel: Option<&CancellationToken>,
    ) -> Result<Value, McpError> {
        let (mode, stdin_arc, pending_arc) = {
            let guard = self.active.lock().await;
            let session = guard.as_ref().ok_or_else(|| {
                McpError::Transport(format!(
                    "MCP server \"{}\" is not connected.",
                    self.registration.name
                ))
            })?;
            (
                session.protocol_mode,
                Arc::clone(&session.stdin),
                Arc::clone(&session.pending),
            )
        };

        if let Some(token) = cancel
            && token.is_cancelled()
        {
            return Err(McpError::Aborted(format!(
                "MCP request aborted for \"{}\" ({method}).",
                self.registration.name
            )));
        }

        let id = self.next_request_id.fetch_add(1, Ordering::Relaxed);
        let mut payload = Map::new();
        payload.insert("jsonrpc".into(), Value::String("2.0".into()));
        payload.insert("id".into(), Value::Number(id.into()));
        payload.insert("method".into(), Value::String(method.into()));
        if let Some(p) = params {
            payload.insert("params".into(), p);
        }
        let encoded = encode_stdio_message(mode, &Value::Object(payload))?;

        let (tx, rx) = oneshot::channel();
        pending_arc.lock().await.insert(id, tx);

        let write_result = {
            let mut stdin_guard = stdin_arc.lock().await;
            match stdin_guard.as_mut() {
                Some(stdin) => match stdin.write_all(&encoded).await {
                    Ok(()) => stdin.flush().await,
                    Err(err) => Err(err),
                },
                None => Err(std::io::Error::new(
                    std::io::ErrorKind::BrokenPipe,
                    "stdin closed",
                )),
            }
        };

        if let Err(err) = write_result {
            pending_arc.lock().await.remove(&id);
            return Err(McpError::Transport(format!(
                "Failed writing MCP request ({method}) to \"{}\": {err}",
                self.registration.name
            )));
        }

        let sleep = tokio::time::sleep(Duration::from_millis(timeout_ms));
        tokio::pin!(sleep);

        let outcome = if let Some(token) = cancel {
            tokio::select! {
                res = rx => res,
                _ = &mut sleep => {
                    pending_arc.lock().await.remove(&id);
                    return Err(McpError::Timeout(format_mcp_timeout_error_message(
                        &self.registration.name,
                        timeout_ms,
                        Some(method),
                    )));
                }
                _ = token.cancelled() => {
                    pending_arc.lock().await.remove(&id);
                    return Err(McpError::Aborted(format!(
                        "MCP request aborted for \"{}\" ({method}).",
                        self.registration.name
                    )));
                }
            }
        } else {
            tokio::select! {
                res = rx => res,
                _ = &mut sleep => {
                    pending_arc.lock().await.remove(&id);
                    return Err(McpError::Timeout(format_mcp_timeout_error_message(
                        &self.registration.name,
                        timeout_ms,
                        Some(method),
                    )));
                }
            }
        };

        match outcome {
            Ok(result) => result,
            Err(_) => Err(McpError::Transport(format!(
                "Disconnected from MCP server \"{}\".",
                self.registration.name
            ))),
        }
    }

    async fn send_notification(&self, method: &str, params: Option<Value>) -> Result<(), McpError> {
        let (mode, stdin_arc) = {
            let guard = self.active.lock().await;
            let Some(session) = guard.as_ref() else {
                return Ok(());
            };
            (session.protocol_mode, Arc::clone(&session.stdin))
        };
        let mut payload = Map::new();
        payload.insert("jsonrpc".into(), Value::String("2.0".into()));
        payload.insert("method".into(), Value::String(method.into()));
        if let Some(p) = params {
            payload.insert("params".into(), p);
        }
        let encoded = encode_stdio_message(mode, &Value::Object(payload))?;
        let mut stdin_guard = stdin_arc.lock().await;
        if let Some(stdin) = stdin_guard.as_mut() {
            let _ = stdin.write_all(&encoded).await;
            let _ = stdin.flush().await;
        }
        Ok(())
    }
}

async fn fail_all_pending(pending: &PendingMap, message: String) {
    let entries: Vec<_> = pending.lock().await.drain().collect();
    for (_, tx) in entries {
        let _ = tx.send(Err(McpError::Transport(message.clone())));
    }
}

#[async_trait]
impl McpServerClient for StdioMcpClient {
    async fn connect(&self) -> Result<(), McpError> {
        if self.connected.load(Ordering::SeqCst) {
            return Ok(());
        }
        if !matches!(
            self.registration.transport,
            McpServerTransportConfig::Stdio(_)
        ) {
            return Err(McpError::Unsupported(format!(
                "Unsupported MCP transport for \"{}\": {}",
                self.registration.name,
                self.registration.transport.transport_type_name()
            )));
        }

        self.ensure_agent_plugin_data_directory().await?;
        let init_params = build_initialize_params(&self.options);

        self.spawn_session(StdioProtocolMode::Newline).await?;
        if let Err(newline_err) = self
            .send_request(
                "initialize",
                Some(init_params.clone()),
                self.connect_attempt_timeout_ms,
                None,
            )
            .await
        {
            let _ = self.disconnect().await;
            self.spawn_session(StdioProtocolMode::Framed).await?;
            if let Err(framed_err) = self
                .send_request(
                    "initialize",
                    Some(init_params),
                    self.connect_attempt_timeout_ms,
                    None,
                )
                .await
            {
                let _ = self.disconnect().await;
                return Err(combine_initialize_errors(
                    &self.registration.name,
                    newline_err,
                    framed_err,
                ));
            }
        }

        self.send_notification("notifications/initialized", None)
            .await?;
        self.connected.store(true, Ordering::SeqCst);
        Ok(())
    }

    async fn disconnect(&self) -> Result<(), McpError> {
        self.connected.store(false, Ordering::SeqCst);
        let session = self.active.lock().await.take();
        let Some(mut session) = session else {
            return Ok(());
        };

        fail_all_pending(
            &session.pending,
            format!("Disconnected from MCP server \"{}\".", self.registration.name),
        )
        .await;

        // Close stdin first so well-behaved servers exit cleanly.
        {
            let mut stdin_guard = session.stdin.lock().await;
            if let Some(mut stdin) = stdin_guard.take() {
                let _ = stdin.shutdown().await;
            }
        }

        if !session.exited_flag.load(Ordering::SeqCst) {
            let graceful = tokio::time::timeout(
                Duration::from_millis(STDIO_MCP_GRACEFUL_SHUTDOWN_TIMEOUT_MS),
                session.exited.notified(),
            )
            .await;
            if graceful.is_err() && !session.exited_flag.load(Ordering::SeqCst) {
                if let Some(kill_tx) = session.kill_tx.take() {
                    let _ = kill_tx.send(());
                }
                let _ = tokio::time::timeout(
                    Duration::from_millis(STDIO_MCP_FORCED_SHUTDOWN_TIMEOUT_MS * 2),
                    &mut session.supervisor_task,
                )
                .await;
            }
        }

        session.reader_task.abort();
        session.stderr_task.abort();
        session.supervisor_task.abort();
        Ok(())
    }

    async fn list_tools(&self) -> Result<Vec<McpToolDescriptor>, McpError> {
        let mut all_tools = Vec::new();
        let mut cursor: Option<String> = None;
        for _ in 0..MAX_TOOLS_LIST_PAGES {
            let params = cursor.as_ref().map(|c| json!({ "cursor": c }));
            let result = self
                .send_request("tools/list", params, self.request_timeout_ms, None)
                .await?;
            let (page_tools, next_cursor) = parse_tools_list_page(&result);
            all_tools.extend(page_tools);
            match next_cursor {
                Some(next) => cursor = Some(next),
                None => break,
            }
        }
        Ok(all_tools)
    }

    async fn call_tool(
        &self,
        request: McpClientToolCallRequest,
    ) -> Result<McpToolCallResult, McpError> {
        let cancel = request.context.as_ref().map(|c| &c.cancellation_token);
        self.send_request(
            "tools/call",
            Some(json!({
                "name": request.name,
                "arguments": Value::Object(request.arguments.unwrap_or_default()),
            })),
            self.request_timeout_ms,
            cancel,
        )
        .await
    }

    async fn read_resource(
        &self,
        request: McpClientResourceReadRequest,
    ) -> Result<McpResourceReadResult, McpError> {
        let cancel = request.context.as_ref().map(|c| &c.cancellation_token);
        let raw = self
            .send_request(
                "resources/read",
                Some(json!({ "uri": request.uri })),
                self.request_timeout_ms,
                cancel,
            )
            .await?;
        parse_resource_read_result(&self.registration.name, raw)
    }
}

// =============================================================================
// Shared HTTP helpers (origin-bound redirects, SSE parser, auth headers)
// =============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
struct McpSseEvent {
    event: Option<String>,
    data: String,
}

#[derive(Default)]
struct McpSseParser {
    buffer: Vec<u8>,
    event_name: Option<String>,
    data_lines: Vec<String>,
}

impl McpSseParser {
    fn push(&mut self, chunk: &[u8]) -> Vec<McpSseEvent> {
        self.buffer.extend_from_slice(chunk);
        let mut events = Vec::new();
        while let Some(pos) = self.buffer.iter().position(|&b| b == b'\n') {
            let mut line: Vec<u8> = self.buffer.drain(..=pos).collect();
            line.pop();
            if line.last() == Some(&b'\r') {
                line.pop();
            }
            let text = String::from_utf8_lossy(&line);
            self.process_line(&text, &mut events);
        }
        events
    }

    fn finish(&mut self) -> Vec<McpSseEvent> {
        let mut events = Vec::new();
        if !self.buffer.is_empty() {
            let rest = std::mem::take(&mut self.buffer);
            let text = String::from_utf8_lossy(&rest)
                .trim_end_matches('\r')
                .to_string();
            self.process_line(&text, &mut events);
        }
        self.dispatch(&mut events);
        events
    }

    fn process_line(&mut self, line: &str, events: &mut Vec<McpSseEvent>) {
        if line.is_empty() {
            self.dispatch(events);
        } else if line.starts_with(':') {
            // Comment line; ignore.
        } else if let Some(rest) = line.strip_prefix("event:") {
            self.event_name = Some(rest.strip_prefix(' ').unwrap_or(rest).to_string());
        } else if let Some(rest) = line.strip_prefix("data:") {
            self.data_lines
                .push(rest.strip_prefix(' ').unwrap_or(rest).to_string());
        }
    }

    fn dispatch(&mut self, events: &mut Vec<McpSseEvent>) {
        if !self.data_lines.is_empty() {
            events.push(McpSseEvent {
                event: self.event_name.take(),
                data: self.data_lines.join("\n"),
            });
            self.data_lines.clear();
        } else {
            self.event_name = None;
        }
    }
}

fn build_http_client() -> Result<reqwest::Client, McpError> {
    reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .map_err(|err| McpError::Transport(format!("Failed to build MCP HTTP client: {err}")))
}

fn has_static_authorization_header(headers: Option<&BTreeMap<String, String>>) -> bool {
    headers.is_some_and(|map| {
        map.keys()
            .any(|name| name.eq_ignore_ascii_case("authorization"))
    })
}

fn stored_oauth_access_token(registration: &McpServerRegistration) -> Option<String> {
    registration
        .oauth
        .as_ref()
        .and_then(|o| o.tokens.as_ref())
        .and_then(|t| t.get("access_token"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
}

fn resolve_configured_headers(
    registration: &McpServerRegistration,
    raw_headers: Option<&BTreeMap<String, String>>,
    restrict_to_origin: bool,
) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    let oauth_token = stored_oauth_access_token(registration);
    if let Some(headers) = raw_headers {
        for (name, value) in headers {
            let lower = name.to_ascii_lowercase();
            if restrict_to_origin
                && (lower == "mcp-protocol-version"
                    || lower == "mcp-session-id"
                    || (lower == "authorization" && oauth_token.is_some()))
            {
                continue;
            }
            out.insert(name.clone(), value.clone());
        }
    }
    if !has_static_authorization_header(Some(&out))
        && let Some(token) = oauth_token
    {
        out.insert("Authorization".into(), format!("Bearer {token}"));
    }
    out
}

fn url_origin(url: &reqwest::Url) -> String {
    url.origin().ascii_serialization()
}

fn is_cross_origin_sensitive_header(name: &str) -> bool {
    name.eq_ignore_ascii_case("authorization")
        || name.eq_ignore_ascii_case("cookie")
        || name.eq_ignore_ascii_case("proxy-authorization")
}

/// Send an HTTP request following up to 20 redirects while stripping configured
/// and sensitive headers whenever a redirect crosses the declared MCP origin.
#[allow(clippy::too_many_arguments)]
async fn send_with_origin_bound_redirects(
    http: &reqwest::Client,
    declared_origin: &str,
    method: reqwest::Method,
    initial_url: reqwest::Url,
    base_headers: &HeaderMap,
    configured_header_names: &[String],
    restrict_configured_headers_to_origin: bool,
    body: Option<Vec<u8>>,
) -> Result<reqwest::Response, McpError> {
    let mut current_url = initial_url;
    let mut current_method = method;
    let mut current_body = body;
    let mut headers = base_headers.clone();

    if url_origin(&current_url) != declared_origin {
        strip_cross_origin_headers(
            &mut headers,
            configured_header_names,
            restrict_configured_headers_to_origin,
        );
    }

    for _ in 0..=MAX_MCP_REDIRECTS {
        let mut req = http
            .request(current_method.clone(), current_url.clone())
            .headers(headers.clone());
        if let Some(bytes) = &current_body {
            req = req.body(bytes.clone());
        }
        let resp = req
            .send()
            .await
            .map_err(|err| McpError::Transport(format!("MCP HTTP request failed: {err}")))?;

        let status = resp.status().as_u16();
        if !matches!(status, 301 | 302 | 303 | 307 | 308) {
            return Ok(resp);
        }

        let Some(location) = resp.headers().get(reqwest::header::LOCATION) else {
            return Ok(resp);
        };
        let location_str = location.to_str().map_err(|_| {
            McpError::Transport("MCP HTTP redirect contained non-UTF-8 Location header".into())
        })?;
        let next_url = current_url.join(location_str).map_err(|err| {
            McpError::Transport(format!("MCP HTTP redirect has invalid Location URL: {err}"))
        })?;

        if url_origin(&next_url) != declared_origin {
            strip_cross_origin_headers(
                &mut headers,
                configured_header_names,
                restrict_configured_headers_to_origin,
            );
        }

        if status == 303
            || ((status == 301 || status == 302) && current_method == reqwest::Method::POST)
        {
            current_method = reqwest::Method::GET;
            current_body = None;
            headers.remove(CONTENT_TYPE);
        }
        current_url = next_url;
    }

    Err(McpError::Transport(
        "MCP HTTP request exceeded maximum redirect count.".into(),
    ))
}

fn strip_cross_origin_headers(
    headers: &mut HeaderMap,
    configured_header_names: &[String],
    restrict_configured_headers_to_origin: bool,
) {
    let to_remove: Vec<HeaderName> = headers
        .keys()
        .filter(|name| {
            let s = name.as_str();
            is_cross_origin_sensitive_header(s)
                || (restrict_configured_headers_to_origin
                    && configured_header_names
                        .iter()
                        .any(|cfg| cfg.eq_ignore_ascii_case(s)))
        })
        .cloned()
        .collect();
    for name in to_remove {
        headers.remove(name);
    }
}

fn format_unauthorized_error(server_name: &str, has_static_auth: bool) -> McpError {
    if has_static_auth {
        McpError::Unauthorized(format!(
            "MCP server \"{server_name}\" rejected its configured Authorization header. \
             Update or remove that header before connecting."
        ))
    } else {
        McpError::Unauthorized(format!(
            "MCP server \"{server_name}\" requires authorization (HTTP 401/403). \
             Provide an Authorization header or OAuth access token."
        ))
    }
}

fn apply_configured_headers(
    map: &mut HeaderMap,
    configured: &BTreeMap<String, String>,
) -> Result<(), McpError> {
    for (k, v) in configured {
        let name = HeaderName::from_bytes(k.as_bytes()).map_err(|err| {
            McpError::Config(format!("Invalid MCP HTTP header name \"{k}\": {err}"))
        })?;
        let val = HeaderValue::from_str(v).map_err(|err| {
            McpError::Config(format!("Invalid MCP HTTP header value for \"{k}\": {err}"))
        })?;
        map.insert(name, val);
    }
    Ok(())
}

// =============================================================================
// StreamableHttpMcpClient
// =============================================================================

struct StreamableHttpState {
    connected: bool,
    session_id: Option<String>,
    http: Option<reqwest::Client>,
}

/// Native MCP Streamable HTTP client (`POST` JSON-RPC 2.0 with JSON or SSE
/// responses, `Mcp-Session-Id`, `MCP-Protocol-Version`, and origin-bound redirects).
pub struct StreamableHttpMcpClient {
    registration: McpServerRegistration,
    options: DefaultMcpServerClientFactoryOptions,
    request_timeout_ms: u64,
    connect_attempt_timeout_ms: u64,
    next_request_id: AtomicU64,
    state: Mutex<StreamableHttpState>,
}

impl StreamableHttpMcpClient {
    pub fn new(
        registration: McpServerRegistration,
        options: DefaultMcpServerClientFactoryOptions,
    ) -> Self {
        let request_timeout_ms = resolve_mcp_request_timeout_ms(registration.timeout_seconds);
        let connect_attempt_timeout_ms = if is_mcp_timeout_configured(registration.timeout_seconds) {
            request_timeout_ms
        } else {
            DEFAULT_HTTP_MCP_CONNECT_TIMEOUT_MS
        };
        Self {
            registration,
            options,
            request_timeout_ms,
            connect_attempt_timeout_ms,
            next_request_id: AtomicU64::new(1),
            state: Mutex::new(StreamableHttpState {
                connected: false,
                session_id: None,
                http: None,
            }),
        }
    }

    fn endpoint_and_headers(
        &self,
    ) -> Result<(reqwest::Url, BTreeMap<String, String>, bool), McpError> {
        let McpServerTransportConfig::StreamableHttp(cfg) = &self.registration.transport else {
            return Err(McpError::Unsupported(format!(
                "Unsupported MCP transport for \"{}\": {}",
                self.registration.name,
                self.registration.transport.transport_type_name()
            )));
        };
        let url = reqwest::Url::parse(&cfg.url).map_err(|err| {
            McpError::Config(format!(
                "Invalid streamableHttp URL for \"{}\": {err}",
                self.registration.name
            ))
        })?;
        let has_static_auth = has_static_authorization_header(cfg.headers.as_ref());
        let headers = resolve_configured_headers(
            &self.registration,
            cfg.headers.as_ref(),
            self.options.restrict_configured_headers_to_origin,
        );
        Ok((url, headers, has_static_auth))
    }

    #[allow(clippy::too_many_arguments)]
    async fn post_jsonrpc(
        &self,
        http: &reqwest::Client,
        session_id: Option<&str>,
        method: &str,
        id: Option<u64>,
        params: Option<Value>,
        timeout_ms: u64,
        cancel: Option<&CancellationToken>,
    ) -> Result<(Option<Value>, Option<String>), McpError> {
        let (url, configured_headers, has_static_auth) = self.endpoint_and_headers()?;
        let declared_origin = url_origin(&url);
        let configured_names: Vec<String> = configured_headers.keys().cloned().collect();

        let mut headers = HeaderMap::new();
        apply_configured_headers(&mut headers, &configured_headers)?;
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        headers.insert(
            ACCEPT,
            HeaderValue::from_static("application/json, text/event-stream"),
        );
        headers.insert(
            HeaderName::from_static("mcp-protocol-version"),
            HeaderValue::from_static(MCP_PROTOCOL_VERSION),
        );
        if let Some(sid) = session_id
            && let Ok(val) = HeaderValue::from_str(sid)
        {
            headers.insert(HeaderName::from_static("mcp-session-id"), val);
        }

        let mut payload = Map::new();
        payload.insert("jsonrpc".into(), Value::String("2.0".into()));
        if let Some(req_id) = id {
            payload.insert("id".into(), Value::Number(req_id.into()));
        }
        payload.insert("method".into(), Value::String(method.into()));
        if let Some(p) = params {
            payload.insert("params".into(), p);
        }
        let body = serde_json::to_vec(&Value::Object(payload))
            .map_err(|err| McpError::Protocol(format!("Failed to serialize MCP request: {err}")))?;

        let server_name = self.registration.name.clone();
        let restrict = self.options.restrict_configured_headers_to_origin;
        let fut = async move {
            let resp = send_with_origin_bound_redirects(
                http,
                &declared_origin,
                reqwest::Method::POST,
                url,
                &headers,
                &configured_names,
                restrict,
                Some(body),
            )
            .await?;

            let status = resp.status();
            if status == reqwest::StatusCode::UNAUTHORIZED
                || status == reqwest::StatusCode::FORBIDDEN
            {
                return Err(format_unauthorized_error(&server_name, has_static_auth));
            }
            if !status.is_success() {
                let text = resp.text().await.unwrap_or_default();
                let detail = text.trim();
                return Err(McpError::Transport(if detail.is_empty() {
                    format!(
                        "MCP server \"{server_name}\" returned HTTP {} for {method}.",
                        status.as_u16()
                    )
                } else {
                    format!(
                        "MCP server \"{server_name}\" returned HTTP {} for {method}: {detail}",
                        status.as_u16()
                    )
                }));
            }

            let returned_session_id = resp
                .headers()
                .get("mcp-session-id")
                .and_then(|v| v.to_str().ok())
                .map(String::from);

            let Some(expected_id) = id else {
                // Notification; 200/202/204 with or without body is valid.
                return Ok((None, returned_session_id));
            };

            let content_type = resp
                .headers()
                .get(CONTENT_TYPE)
                .and_then(|v| v.to_str().ok())
                .unwrap_or("")
                .to_ascii_lowercase();

            if content_type.starts_with("text/event-stream") {
                let mut parser = McpSseParser::default();
                let mut stream = resp.bytes_stream();
                while let Some(chunk_res) = stream.next().await {
                    let chunk = chunk_res.map_err(|err| {
                        McpError::Transport(format!(
                            "MCP SSE stream read error for \"{server_name}\": {err}"
                        ))
                    })?;
                    for evt in parser.push(&chunk) {
                        if let Ok(val) = serde_json::from_str::<Value>(&evt.data)
                            && let Some((resp_id, outcome)) = extract_jsonrpc_response(&val)
                            && resp_id == expected_id
                        {
                            return outcome.map(|v| (Some(v), returned_session_id));
                        }
                    }
                }
                for evt in parser.finish() {
                    if let Ok(val) = serde_json::from_str::<Value>(&evt.data)
                        && let Some((resp_id, outcome)) = extract_jsonrpc_response(&val)
                        && resp_id == expected_id
                    {
                        return outcome.map(|v| (Some(v), returned_session_id));
                    }
                }
                Err(McpError::Protocol(format!(
                    "MCP server \"{server_name}\" closed SSE stream without a response for {method}."
                )))
            } else {
                let text = resp.text().await.map_err(|err| {
                    McpError::Transport(format!(
                        "Failed reading MCP HTTP response from \"{server_name}\": {err}"
                    ))
                })?;
                let val: Value = serde_json::from_str(&text).map_err(|err| {
                    McpError::Protocol(format!(
                        "Invalid MCP JSON response from \"{server_name}\": {err}"
                    ))
                })?;
                let (_, outcome) = extract_jsonrpc_response(&val).ok_or_else(|| {
                    McpError::Protocol(format!(
                        "MCP server \"{server_name}\" returned malformed JSON-RPC response."
                    ))
                })?;
                outcome.map(|v| (Some(v), returned_session_id))
            }
        };

        run_with_timeout_and_cancel(fut, &self.registration.name, method, timeout_ms, cancel).await
    }

    async fn ensure_connected(&self) -> Result<(reqwest::Client, Option<String>), McpError> {
        {
            let guard = self.state.lock().await;
            if guard.connected
                && let Some(http) = guard.http.clone()
            {
                return Ok((http, guard.session_id.clone()));
            }
        }
        self.connect().await?;
        let guard = self.state.lock().await;
        let http = guard.http.clone().ok_or_else(|| {
            McpError::Transport(format!(
                "MCP server \"{}\" is not connected.",
                self.registration.name
            ))
        })?;
        Ok((http, guard.session_id.clone()))
    }
}

#[async_trait]
impl McpServerClient for StreamableHttpMcpClient {
    async fn connect(&self) -> Result<(), McpError> {
        {
            let guard = self.state.lock().await;
            if guard.connected {
                return Ok(());
            }
        }

        let http = build_http_client()?;
        let init_id = self.next_request_id.fetch_add(1, Ordering::Relaxed);
        let (_, session_id) = self
            .post_jsonrpc(
                &http,
                None,
                "initialize",
                Some(init_id),
                Some(build_initialize_params(&self.options)),
                self.connect_attempt_timeout_ms,
                None,
            )
            .await?;

        self.post_jsonrpc(
            &http,
            session_id.as_deref(),
            "notifications/initialized",
            None,
            None,
            self.connect_attempt_timeout_ms,
            None,
        )
        .await?;

        let mut guard = self.state.lock().await;
        guard.http = Some(http);
        guard.session_id = session_id;
        guard.connected = true;
        Ok(())
    }

    async fn disconnect(&self) -> Result<(), McpError> {
        let (http, session_id) = {
            let mut guard = self.state.lock().await;
            guard.connected = false;
            (guard.http.take(), guard.session_id.take())
        };
        if let (Some(http), Some(sid)) = (http, session_id)
            && let Ok((url, configured_headers, _)) = self.endpoint_and_headers()
        {
            let declared_origin = url_origin(&url);
            let configured_names: Vec<String> = configured_headers.keys().cloned().collect();
            let mut headers = HeaderMap::new();
            let _ = apply_configured_headers(&mut headers, &configured_headers);
            if let Ok(val) = HeaderValue::from_str(&sid) {
                headers.insert(HeaderName::from_static("mcp-session-id"), val);
            }
            let _ = tokio::time::timeout(
                Duration::from_secs(2),
                send_with_origin_bound_redirects(
                    &http,
                    &declared_origin,
                    reqwest::Method::DELETE,
                    url,
                    &headers,
                    &configured_names,
                    self.options.restrict_configured_headers_to_origin,
                    None,
                ),
            )
            .await;
        }
        Ok(())
    }

    async fn list_tools(&self) -> Result<Vec<McpToolDescriptor>, McpError> {
        let (http, session_id) = self.ensure_connected().await?;
        let mut all_tools = Vec::new();
        let mut cursor: Option<String> = None;
        for _ in 0..MAX_TOOLS_LIST_PAGES {
            let id = self.next_request_id.fetch_add(1, Ordering::Relaxed);
            let params = cursor.as_ref().map(|c| json!({ "cursor": c }));
            let (raw, _) = self
                .post_jsonrpc(
                    &http,
                    session_id.as_deref(),
                    "tools/list",
                    Some(id),
                    params,
                    self.request_timeout_ms,
                    None,
                )
                .await?;
            let result = raw.unwrap_or(Value::Null);
            let (page_tools, next_cursor) = parse_tools_list_page(&result);
            all_tools.extend(page_tools);
            match next_cursor {
                Some(next) => cursor = Some(next),
                None => break,
            }
        }
        Ok(all_tools)
    }

    async fn call_tool(
        &self,
        request: McpClientToolCallRequest,
    ) -> Result<McpToolCallResult, McpError> {
        let (http, session_id) = self.ensure_connected().await?;
        let id = self.next_request_id.fetch_add(1, Ordering::Relaxed);
        let cancel = request.context.as_ref().map(|c| &c.cancellation_token);
        let (raw, _) = self
            .post_jsonrpc(
                &http,
                session_id.as_deref(),
                "tools/call",
                Some(id),
                Some(json!({
                    "name": request.name,
                    "arguments": Value::Object(request.arguments.unwrap_or_default()),
                })),
                self.request_timeout_ms,
                cancel,
            )
            .await?;
        Ok(raw.unwrap_or(Value::Null))
    }

    async fn read_resource(
        &self,
        request: McpClientResourceReadRequest,
    ) -> Result<McpResourceReadResult, McpError> {
        let (http, session_id) = self.ensure_connected().await?;
        let id = self.next_request_id.fetch_add(1, Ordering::Relaxed);
        let cancel = request.context.as_ref().map(|c| &c.cancellation_token);
        let (raw, _) = self
            .post_jsonrpc(
                &http,
                session_id.as_deref(),
                "resources/read",
                Some(id),
                Some(json!({ "uri": request.uri })),
                self.request_timeout_ms,
                cancel,
            )
            .await?;
        parse_resource_read_result(&self.registration.name, raw.unwrap_or(Value::Null))
    }
}

// =============================================================================
// Legacy HTTP+SSE MCP Client (`SseMcpClient`)
// =============================================================================

struct ActiveSseSession {
    http: reqwest::Client,
    message_endpoint: reqwest::Url,
    declared_origin: String,
    configured_headers: BTreeMap<String, String>,
    has_static_auth: bool,
    pending: PendingMap,
    cancel: CancellationToken,
    reader_task: JoinHandle<()>,
}

/// Native MCP legacy HTTP+SSE client (`GET` SSE stream yielding `event: endpoint`
/// and `event: message`, plus JSON-RPC `POST` requests to the advertised endpoint).
pub struct SseMcpClient {
    registration: McpServerRegistration,
    options: DefaultMcpServerClientFactoryOptions,
    request_timeout_ms: u64,
    connect_attempt_timeout_ms: u64,
    next_request_id: AtomicU64,
    active: Mutex<Option<ActiveSseSession>>,
}

impl SseMcpClient {
    pub fn new(
        registration: McpServerRegistration,
        options: DefaultMcpServerClientFactoryOptions,
    ) -> Self {
        let request_timeout_ms = resolve_mcp_request_timeout_ms(registration.timeout_seconds);
        let connect_attempt_timeout_ms = if is_mcp_timeout_configured(registration.timeout_seconds) {
            request_timeout_ms
        } else {
            DEFAULT_HTTP_MCP_CONNECT_TIMEOUT_MS
        };
        Self {
            registration,
            options,
            request_timeout_ms,
            connect_attempt_timeout_ms,
            next_request_id: AtomicU64::new(1),
            active: Mutex::new(None),
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn send_rpc(
        &self,
        session_http: &reqwest::Client,
        message_endpoint: &reqwest::Url,
        declared_origin: &str,
        configured_headers: &BTreeMap<String, String>,
        has_static_auth: bool,
        pending: &PendingMap,
        method: &str,
        id: Option<u64>,
        params: Option<Value>,
        timeout_ms: u64,
        cancel: Option<&CancellationToken>,
    ) -> Result<Option<Value>, McpError> {
        let mut headers = HeaderMap::new();
        apply_configured_headers(&mut headers, configured_headers)?;
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        let configured_names: Vec<String> = configured_headers.keys().cloned().collect();

        let mut payload = Map::new();
        payload.insert("jsonrpc".into(), Value::String("2.0".into()));
        if let Some(req_id) = id {
            payload.insert("id".into(), Value::Number(req_id.into()));
        }
        payload.insert("method".into(), Value::String(method.into()));
        if let Some(p) = params {
            payload.insert("params".into(), p);
        }
        let body = serde_json::to_vec(&Value::Object(payload))
            .map_err(|err| McpError::Protocol(format!("Failed to serialize MCP request: {err}")))?;

        let rx = if let Some(req_id) = id {
            let (tx, rx) = oneshot::channel();
            pending.lock().await.insert(req_id, tx);
            Some((req_id, rx))
        } else {
            None
        };

        let server_name = self.registration.name.clone();
        let restrict = self.options.restrict_configured_headers_to_origin;
        let endpoint = message_endpoint.clone();
        let origin = declared_origin.to_string();
        let pending_clone = Arc::clone(pending);

        let fut = async move {
            let resp = send_with_origin_bound_redirects(
                session_http,
                &origin,
                reqwest::Method::POST,
                endpoint,
                &headers,
                &configured_names,
                restrict,
                Some(body),
            )
            .await;

            let resp = match resp {
                Ok(r) => r,
                Err(err) => {
                    if let Some((req_id, _)) = &rx {
                        pending_clone.lock().await.remove(req_id);
                    }
                    return Err(err);
                }
            };

            let status = resp.status();
            if status == reqwest::StatusCode::UNAUTHORIZED
                || status == reqwest::StatusCode::FORBIDDEN
            {
                if let Some((req_id, _)) = &rx {
                    pending_clone.lock().await.remove(req_id);
                }
                return Err(format_unauthorized_error(&server_name, has_static_auth));
            }
            if !status.is_success() {
                if let Some((req_id, _)) = &rx {
                    pending_clone.lock().await.remove(req_id);
                }
                let text = resp.text().await.unwrap_or_default();
                return Err(McpError::Transport(format!(
                    "MCP SSE server \"{server_name}\" returned HTTP {} for {method}: {}",
                    status.as_u16(),
                    text.trim()
                )));
            }

            let Some((req_id, rx)) = rx else {
                return Ok(None);
            };

            // Some servers return direct JSON on 200 OK instead of sending over SSE.
            let content_type = resp
                .headers()
                .get(CONTENT_TYPE)
                .and_then(|v| v.to_str().ok())
                .unwrap_or("")
                .to_ascii_lowercase();
            if content_type.contains("application/json") {
                let text = resp.text().await.unwrap_or_default();
                if !text.trim().is_empty()
                    && let Ok(val) = serde_json::from_str::<Value>(&text)
                    && let Some((_, outcome)) = extract_jsonrpc_response(&val)
                {
                    pending_clone.lock().await.remove(&req_id);
                    return outcome.map(Some);
                }
            }

            match rx.await {
                Ok(outcome) => outcome.map(Some),
                Err(_) => Err(McpError::Transport(format!(
                    "Disconnected from MCP SSE server \"{server_name}\"."
                ))),
            }
        };

        let result =
            run_with_timeout_and_cancel(fut, &self.registration.name, method, timeout_ms, cancel)
                .await;
        if result.is_err()
            && let Some(req_id) = id
        {
            pending.lock().await.remove(&req_id);
        }
        result
    }

    async fn snapshot_session(
        &self,
    ) -> Result<
        (
            reqwest::Client,
            reqwest::Url,
            String,
            BTreeMap<String, String>,
            bool,
            PendingMap,
        ),
        McpError,
    > {
        {
            let guard = self.active.lock().await;
            if let Some(s) = guard.as_ref() {
                return Ok((
                    s.http.clone(),
                    s.message_endpoint.clone(),
                    s.declared_origin.clone(),
                    s.configured_headers.clone(),
                    s.has_static_auth,
                    Arc::clone(&s.pending),
                ));
            }
        }
        self.connect().await?;
        let guard = self.active.lock().await;
        let s = guard.as_ref().ok_or_else(|| {
            McpError::Transport(format!(
                "MCP server \"{}\" is not connected.",
                self.registration.name
            ))
        })?;
        Ok((
            s.http.clone(),
            s.message_endpoint.clone(),
            s.declared_origin.clone(),
            s.configured_headers.clone(),
            s.has_static_auth,
            Arc::clone(&s.pending),
        ))
    }
}

#[async_trait]
impl McpServerClient for SseMcpClient {
    async fn connect(&self) -> Result<(), McpError> {
        {
            if self.active.lock().await.is_some() {
                return Ok(());
            }
        }

        let McpServerTransportConfig::Sse(cfg) = &self.registration.transport else {
            return Err(McpError::Unsupported(format!(
                "Unsupported MCP transport for \"{}\": {}",
                self.registration.name,
                self.registration.transport.transport_type_name()
            )));
        };
        let url = reqwest::Url::parse(&cfg.url).map_err(|err| {
            McpError::Config(format!(
                "Invalid sse URL for \"{}\": {err}",
                self.registration.name
            ))
        })?;
        let declared_origin = url_origin(&url);
        let has_static_auth = has_static_authorization_header(cfg.headers.as_ref());
        let configured_headers = resolve_configured_headers(
            &self.registration,
            cfg.headers.as_ref(),
            self.options.restrict_configured_headers_to_origin,
        );
        let configured_names: Vec<String> = configured_headers.keys().cloned().collect();
        let http = build_http_client()?;

        let mut headers = HeaderMap::new();
        apply_configured_headers(&mut headers, &configured_headers)?;
        headers.insert(ACCEPT, HeaderValue::from_static("text/event-stream"));

        let server_name = self.registration.name.clone();
        let restrict = self.options.restrict_configured_headers_to_origin;
        let resp = run_with_timeout_and_cancel(
            async {
                let r = send_with_origin_bound_redirects(
                    &http,
                    &declared_origin,
                    reqwest::Method::GET,
                    url.clone(),
                    &headers,
                    &configured_names,
                    restrict,
                    None,
                )
                .await?;
                let status = r.status();
                if status == reqwest::StatusCode::UNAUTHORIZED
                    || status == reqwest::StatusCode::FORBIDDEN
                {
                    return Err(format_unauthorized_error(&server_name, has_static_auth));
                }
                if !status.is_success() {
                    let text = r.text().await.unwrap_or_default();
                    return Err(McpError::Transport(format!(
                        "MCP SSE connect to \"{server_name}\" failed with HTTP {}: {}",
                        status.as_u16(),
                        text.trim()
                    )));
                }
                Ok(r)
            },
            &self.registration.name,
            "connect",
            self.connect_attempt_timeout_ms,
            None,
        )
        .await?;

        let pending: PendingMap = Arc::new(Mutex::new(HashMap::new()));
        let cancel = CancellationToken::new();
        let (endpoint_tx, endpoint_rx) = oneshot::channel::<Result<reqwest::Url, McpError>>();

        let base_url = url.clone();
        let pending_reader = Arc::clone(&pending);
        let cancel_reader = cancel.clone();
        let server_name_reader = self.registration.name.clone();

        let reader_task = tokio::spawn(async move {
            let mut endpoint_tx = Some(endpoint_tx);
            let mut parser = McpSseParser::default();
            let mut stream = resp.bytes_stream();
            loop {
                tokio::select! {
                    _ = cancel_reader.cancelled() => break,
                    next = stream.next() => {
                        let Some(chunk_res) = next else {
                            break;
                        };
                        let chunk = match chunk_res {
                            Ok(c) => c,
                            Err(err) => {
                                let msg = format!("MCP SSE stream error for \"{server_name_reader}\": {err}");
                                if let Some(tx) = endpoint_tx.take() {
                                    let _ = tx.send(Err(McpError::Transport(msg.clone())));
                                }
                                fail_all_pending(&pending_reader, msg).await;
                                return;
                            }
                        };
                        for evt in parser.push(&chunk) {
                            match evt.event.as_deref() {
                                Some("endpoint") => {
                                    if let Some(tx) = endpoint_tx.take() {
                                        let resolved = base_url.join(evt.data.trim()).map_err(|err| {
                                            McpError::Protocol(format!(
                                                "Invalid MCP SSE endpoint URL \"{}\": {err}",
                                                evt.data.trim()
                                            ))
                                        });
                                        let _ = tx.send(resolved);
                                    }
                                }
                                Some("message") | None => {
                                    if let Ok(val) = serde_json::from_str::<Value>(&evt.data)
                                        && let Some((id, outcome)) = extract_jsonrpc_response(&val)
                                        && let Some(tx) = pending_reader.lock().await.remove(&id)
                                    {
                                        let _ = tx.send(outcome);
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
            if let Some(tx) = endpoint_tx.take() {
                let _ = tx.send(Err(McpError::Transport(format!(
                    "MCP SSE stream for \"{server_name_reader}\" closed before sending endpoint."
                ))));
            }
            fail_all_pending(
                &pending_reader,
                format!("MCP SSE stream closed for \"{server_name_reader}\"."),
            )
            .await;
        });

        let message_endpoint = match run_with_timeout_and_cancel(
            async move {
                endpoint_rx.await.map_err(|_| {
                    McpError::Transport(format!(
                        "MCP SSE stream for \"{}\" closed before sending endpoint.",
                        self.registration.name
                    ))
                })?
            },
            &self.registration.name,
            "connect",
            self.connect_attempt_timeout_ms,
            None,
        )
        .await
        {
            Ok(ep) => ep,
            Err(err) => {
                cancel.cancel();
                reader_task.abort();
                return Err(err);
            }
        };

        let init_id = self.next_request_id.fetch_add(1, Ordering::Relaxed);
        if let Err(err) = self
            .send_rpc(
                &http,
                &message_endpoint,
                &declared_origin,
                &configured_headers,
                has_static_auth,
                &pending,
                "initialize",
                Some(init_id),
                Some(build_initialize_params(&self.options)),
                self.connect_attempt_timeout_ms,
                None,
            )
            .await
        {
            cancel.cancel();
            reader_task.abort();
            return Err(err);
        }

        if let Err(err) = self
            .send_rpc(
                &http,
                &message_endpoint,
                &declared_origin,
                &configured_headers,
                has_static_auth,
                &pending,
                "notifications/initialized",
                None,
                None,
                self.connect_attempt_timeout_ms,
                None,
            )
            .await
        {
            cancel.cancel();
            reader_task.abort();
            return Err(err);
        }

        *self.active.lock().await = Some(ActiveSseSession {
            http,
            message_endpoint,
            declared_origin,
            configured_headers,
            has_static_auth,
            pending,
            cancel,
            reader_task,
        });
        Ok(())
    }

    async fn disconnect(&self) -> Result<(), McpError> {
        let session = self.active.lock().await.take();
        if let Some(session) = session {
            session.cancel.cancel();
            session.reader_task.abort();
            fail_all_pending(
                &session.pending,
                format!("Disconnected from MCP server \"{}\".", self.registration.name),
            )
            .await;
        }
        Ok(())
    }

    async fn list_tools(&self) -> Result<Vec<McpToolDescriptor>, McpError> {
        let (http, endpoint, origin, headers, has_static_auth, pending) =
            self.snapshot_session().await?;
        let mut all_tools = Vec::new();
        let mut cursor: Option<String> = None;
        for _ in 0..MAX_TOOLS_LIST_PAGES {
            let id = self.next_request_id.fetch_add(1, Ordering::Relaxed);
            let params = cursor.as_ref().map(|c| json!({ "cursor": c }));
            let raw = self
                .send_rpc(
                    &http,
                    &endpoint,
                    &origin,
                    &headers,
                    has_static_auth,
                    &pending,
                    "tools/list",
                    Some(id),
                    params,
                    self.request_timeout_ms,
                    None,
                )
                .await?
                .unwrap_or(Value::Null);
            let (page_tools, next_cursor) = parse_tools_list_page(&raw);
            all_tools.extend(page_tools);
            match next_cursor {
                Some(next) => cursor = Some(next),
                None => break,
            }
        }
        Ok(all_tools)
    }

    async fn call_tool(
        &self,
        request: McpClientToolCallRequest,
    ) -> Result<McpToolCallResult, McpError> {
        let (http, endpoint, origin, headers, has_static_auth, pending) =
            self.snapshot_session().await?;
        let id = self.next_request_id.fetch_add(1, Ordering::Relaxed);
        let cancel = request.context.as_ref().map(|c| &c.cancellation_token);
        let raw = self
            .send_rpc(
                &http,
                &endpoint,
                &origin,
                &headers,
                has_static_auth,
                &pending,
                "tools/call",
                Some(id),
                Some(json!({
                    "name": request.name,
                    "arguments": Value::Object(request.arguments.unwrap_or_default()),
                })),
                self.request_timeout_ms,
                cancel,
            )
            .await?;
        Ok(raw.unwrap_or(Value::Null))
    }

    async fn read_resource(
        &self,
        request: McpClientResourceReadRequest,
    ) -> Result<McpResourceReadResult, McpError> {
        let (http, endpoint, origin, headers, has_static_auth, pending) =
            self.snapshot_session().await?;
        let id = self.next_request_id.fetch_add(1, Ordering::Relaxed);
        let cancel = request.context.as_ref().map(|c| &c.cancellation_token);
        let raw = self
            .send_rpc(
                &http,
                &endpoint,
                &origin,
                &headers,
                has_static_auth,
                &pending,
                "resources/read",
                Some(id),
                Some(json!({ "uri": request.uri })),
                self.request_timeout_ms,
                cancel,
            )
            .await?
            .unwrap_or(Value::Null);
        parse_resource_read_result(&self.registration.name, raw)
    }
}

async fn run_with_timeout_and_cancel<F, T>(
    fut: F,
    server_name: &str,
    method: &str,
    timeout_ms: u64,
    cancel: Option<&CancellationToken>,
) -> Result<T, McpError>
where
    F: std::future::Future<Output = Result<T, McpError>>,
{
    if let Some(token) = cancel
        && token.is_cancelled()
    {
        return Err(McpError::Aborted(format!(
            "MCP request aborted for \"{server_name}\" ({method})."
        )));
    }
    let sleep = tokio::time::sleep(Duration::from_millis(timeout_ms));
    tokio::pin!(sleep);
    tokio::pin!(fut);

    if let Some(token) = cancel {
        tokio::select! {
            res = &mut fut => res,
            _ = &mut sleep => Err(McpError::Timeout(format_mcp_timeout_error_message(
                server_name,
                timeout_ms,
                Some(method),
            ))),
            _ = token.cancelled() => Err(McpError::Aborted(format!(
                "MCP request aborted for \"{server_name}\" ({method})."
            ))),
        }
    } else {
        tokio::select! {
            res = &mut fut => res,
            _ = &mut sleep => Err(McpError::Timeout(format_mcp_timeout_error_message(
                server_name,
                timeout_ms,
                Some(method),
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn framed_parser_handles_split_chunks_and_multibyte_utf8() {
        let mut parser = FramedMessageParser::new();
        let body = "{\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{\"msg\":\"héllo\"}}";
        let frame = format!("Content-Length: {}\r\n\r\n{body}", body.len());
        let bytes = frame.as_bytes();
        assert!(parser.push(&bytes[..10]).unwrap().is_empty());
        assert!(parser.push(&bytes[10..30]).unwrap().is_empty());
        let msgs = parser.push(&bytes[30..]).unwrap();
        assert_eq!(msgs, vec![body.to_string()]);
    }

    #[test]
    fn newline_parser_splits_and_ignores_blank_lines() {
        let mut parser = NewlineMessageParser::new();
        assert!(parser.push(b"{\"id\":1").unwrap().is_empty());
        let msgs = parser.push(b"}\n\n  {\"id\":2}\r\n").unwrap();
        assert_eq!(msgs, vec!["{\"id\":1}", "{\"id\":2}"]);
    }

    #[test]
    fn sse_parser_parses_endpoint_and_message_events() {
        let mut parser = McpSseParser::default();
        let events = parser.push(
            b"event: endpoint\ndata: /messages?session=1\n\nevent: message\ndata: {\"id\":1}\n\n",
        );
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].event.as_deref(), Some("endpoint"));
        assert_eq!(events[0].data, "/messages?session=1");
        assert_eq!(events[1].event.as_deref(), Some("message"));
        assert_eq!(events[1].data, "{\"id\":1}");
    }
}
