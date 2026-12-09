//! Opt-in web content fetching tool (equivalent to `createWebFetchTool` and
//! `createWebFetchExecutor` in `@cline/core`).

use std::collections::HashMap;
use std::sync::OnceLock;
use std::time::Duration;

use futures::StreamExt;
use futures::future::join_all;
use regex::Regex;
use reqwest::header::{ACCEPT, ACCEPT_LANGUAGE, HeaderMap, HeaderName, HeaderValue, USER_AGENT};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

use crate::{AgentToolContext, FunctionTool, ToolError, create_tool};

const DEFAULT_TIMEOUT_MS: u64 = 30_000;
const DEFAULT_MAX_RESPONSE_BYTES: usize = 5_000_000;
const DEFAULT_MAX_OUTPUT_CHARS: usize = 50_000;
const DEFAULT_MAX_REDIRECTS: usize = 5;
const DEFAULT_USER_AGENT: &str = "Mozilla/5.0 (compatible; AgentBot/1.0)";
const DEFAULT_ACCEPT: &str =
    "text/html,application/xhtml+xml,application/xml;q=0.9,text/plain;q=0.8,*/*;q=0.7";
const DEFAULT_ACCEPT_LANGUAGE: &str = "en-US,en;q=0.9";

/// Configuration options for [`fetch_web_content_tool_with_options`]
/// (equivalent to `WebFetchExecutorOptions` in `@cline/core`).
#[derive(Debug, Clone)]
pub struct WebFetchOptions {
    /// Per-request fetch timeout (`30s` by default).
    pub timeout: Duration,
    /// Maximum raw response body size in bytes (`5_000_000` / 5 MB by default).
    pub max_response_bytes: usize,
    /// Maximum processed text characters included per response (`50_000` by default).
    pub max_output_chars: usize,
    /// `User-Agent` header value.
    pub user_agent: String,
    /// Additional HTTP headers sent with every request (overrides defaults on collision).
    pub headers: HashMap<String, String>,
    /// Whether to follow HTTP 3xx redirects (`true` by default).
    pub follow_redirects: bool,
    /// Maximum redirect hops when `follow_redirects` is `true` (`5` by default).
    pub max_redirects: usize,
}

impl Default for WebFetchOptions {
    fn default() -> Self {
        Self {
            timeout: Duration::from_millis(DEFAULT_TIMEOUT_MS),
            max_response_bytes: DEFAULT_MAX_RESPONSE_BYTES,
            max_output_chars: DEFAULT_MAX_OUTPUT_CHARS,
            user_agent: DEFAULT_USER_AGENT.to_string(),
            headers: HashMap::new(),
            follow_redirects: true,
            max_redirects: DEFAULT_MAX_REDIRECTS,
        }
    }
}

#[derive(Debug, Deserialize)]
struct FetchWebContentInput {
    requests: Vec<WebFetchRequest>,
}

#[derive(Debug, Deserialize)]
struct WebFetchRequest {
    url: String,
    prompt: String,
}

/// Create Cline's batched `fetch_web_content` host tool with default options.
pub fn fetch_web_content_tool() -> FunctionTool {
    fetch_web_content_tool_with_options(WebFetchOptions::default())
}

/// Create Cline's batched `fetch_web_content` host tool with custom [`WebFetchOptions`].
pub fn fetch_web_content_tool_with_options(options: WebFetchOptions) -> FunctionTool {
    let schema = json!({
        "type": "object",
        "properties": {
            "requests": {
                "type": "array",
                "description": "Array of the URLs for the web fetch requests",
                "items": {
                    "type": "object",
                    "properties": {
                        "url": {
                            "type": "string",
                            "description": "The URL to fetch"
                        },
                        "prompt": {
                            "type": "string",
                            "minLength": 2,
                            "description": "Analysis prompt for the fetched content"
                        }
                    },
                    "required": ["url", "prompt"]
                }
            }
        },
        "required": ["requests"]
    });

    let description = concat!(
        "Fetch content from URLs and analyze them using the provided prompts. ",
        "Use for retrieving documentation, API references, or any web content. ",
        "Each request includes a URL and a prompt describing what information to extract. ",
        "Fetch independent URLs together in one call, and call this tool in the same response as other independent tool calls."
    );

    let outer_timeout = options.timeout.saturating_mul(2);

    create_tool(
        "fetch_web_content",
        description,
        schema,
        move |input: FetchWebContentInput, ctx: AgentToolContext| {
            let options = options.clone();
            async move { run_batch(input, &options, &ctx).await }
        },
    )
    .timeout(outer_timeout)
    .retryable(true)
    .max_retries(2)
}

async fn run_batch(
    input: FetchWebContentInput,
    options: &WebFetchOptions,
    ctx: &AgentToolContext,
) -> Result<Vec<Value>, ToolError> {
    // Match Cline's Zod schema validation (`prompt: z.string().min(2)`) before issuing requests.
    for (idx, req) in input.requests.iter().enumerate() {
        if req.prompt.chars().count() < 2 {
            return Err(ToolError::new(format!(
                "Invalid arguments for tool 'fetch_web_content': requests[{idx}].prompt must be at least 2 characters"
            )));
        }
    }

    let client = build_http_client(options).map_err(ToolError::new)?;
    let token = ctx.cancellation_token.child_token();
    let _guard = token.clone().drop_guard();

    let futures = input.requests.into_iter().map(|req| {
        let client = &client;
        let token = token.clone();
        async move {
            let url = req.url.clone();
            match fetch_single_with_timeout(client, &req.url, &req.prompt, options, &token).await {
                Ok(content) => json!({
                    "query": url,
                    "result": content,
                    "success": true,
                }),
                Err(err) => json!({
                    "query": url,
                    "result": "",
                    "error": format!("Error fetching web content: {err}"),
                    "success": false,
                }),
            }
        }
    });

    Ok(join_all(futures).await)
}

fn build_http_client(options: &WebFetchOptions) -> Result<reqwest::Client, String> {
    let mut headers = HeaderMap::new();
    let ua = HeaderValue::from_str(&options.user_agent)
        .map_err(|e| format!("Invalid User-Agent header: {e}"))?;
    headers.insert(USER_AGENT, ua);
    headers.insert(ACCEPT, HeaderValue::from_static(DEFAULT_ACCEPT));
    headers.insert(
        ACCEPT_LANGUAGE,
        HeaderValue::from_static(DEFAULT_ACCEPT_LANGUAGE),
    );

    for (k, v) in &options.headers {
        let name = HeaderName::from_bytes(k.as_bytes())
            .map_err(|e| format!("Invalid header name '{k}': {e}"))?;
        let val =
            HeaderValue::from_str(v).map_err(|e| format!("Invalid header value for '{k}': {e}"))?;
        headers.insert(name, val);
    }

    let redirect_policy = if options.follow_redirects {
        reqwest::redirect::Policy::limited(options.max_redirects)
    } else {
        reqwest::redirect::Policy::none()
    };

    reqwest::Client::builder()
        .default_headers(headers)
        .redirect(redirect_policy)
        .build()
        .map_err(|e| format!("Failed to build HTTP client: {e}"))
}

async fn fetch_single_with_timeout(
    client: &reqwest::Client,
    url: &str,
    prompt: &str,
    options: &WebFetchOptions,
    token: &CancellationToken,
) -> Result<String, String> {
    let timeout_ms = options.timeout.as_millis();
    tokio::select! {
        biased;
        _ = token.cancelled() => Err("Request aborted".to_string()),
        res = tokio::time::timeout(
            options.timeout,
            fetch_single(client, url, prompt, options, token),
        ) => match res {
            Ok(inner) => inner,
            Err(_) => Err(format!("Web fetch timed out after {timeout_ms}ms")),
        }
    }
}

async fn fetch_single(
    client: &reqwest::Client,
    url: &str,
    prompt: &str,
    options: &WebFetchOptions,
    token: &CancellationToken,
) -> Result<String, String> {
    let parsed = parse_and_validate_http_url(url)?;

    let response = client
        .get(parsed)
        .send()
        .await
        .map_err(|e| format!("Fetch failed: {e}"))?;

    let status = response.status();
    if !options.follow_redirects && status.is_redirection() {
        let location = response
            .headers()
            .get(reqwest::header::LOCATION)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        return Ok(format!("Redirect to: {location}"));
    }

    if !status.is_success() {
        let reason = status.canonical_reason().unwrap_or("");
        return if reason.is_empty() {
            Err(format!("HTTP {}", status.as_u16()))
        } else {
            Err(format!("HTTP {}: {reason}", status.as_u16()))
        };
    }

    let content_type = response
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();

    let mut buffer = Vec::new();
    let mut stream = response.bytes_stream();
    while let Some(chunk_res) = stream.next().await {
        if token.is_cancelled() {
            return Err("Request aborted".into());
        }
        let chunk = chunk_res.map_err(|e| format!("Failed to read response body: {e}"))?;
        if buffer.len().saturating_add(chunk.len()) > options.max_response_bytes {
            return Err(format!(
                "Response too large: exceeded {} bytes",
                options.max_response_bytes
            ));
        }
        buffer.extend_from_slice(&chunk);
    }

    let total_size = buffer.len();
    let raw_text = String::from_utf8_lossy(&buffer);
    let ct_lower = content_type.to_ascii_lowercase();

    let processed = if ct_lower.contains("text/html") || ct_lower.contains("application/xhtml") {
        html_to_text(&raw_text)
    } else if ct_lower.contains("application/json") {
        match serde_json::from_str::<Value>(&raw_text) {
            Ok(val) => serde_json::to_string_pretty(&val).unwrap_or_else(|_| raw_text.into_owned()),
            Err(_) => raw_text.into_owned(),
        }
    } else {
        raw_text.into_owned()
    };

    Ok(format_fetched_output(
        url,
        &content_type,
        total_size,
        &processed,
        prompt,
        options.max_output_chars,
    ))
}

fn parse_and_validate_http_url(url: &str) -> Result<reqwest::Url, String> {
    let trimmed = url.trim();
    if trimmed.is_empty() {
        return Err(format!("Invalid URL: {url}"));
    }
    // Check explicit scheme prefix first so unsupported protocols like `ftp://` or `javascript:`
    // report Cline's protocol error even if URL parsing differs across schemes.
    if let Some((scheme, rest)) = trimmed.split_once(':')
        && !scheme.is_empty()
        && scheme
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
    {
        let lower = scheme.to_ascii_lowercase();
        if lower != "http" && lower != "https" {
            // Ensure it actually looks like a URI scheme rather than `localhost:8080` without scheme.
            let is_host_port = !rest.is_empty()
                && rest
                    .bytes()
                    .take_while(|&b| b != b'/')
                    .all(|b| b.is_ascii_digit());
            if !is_host_port {
                return Err(format!(
                    "Invalid protocol: {lower}:. Only http and https are supported."
                ));
            }
        }
    }

    let parsed = reqwest::Url::parse(trimmed).map_err(|_| format!("Invalid URL: {url}"))?;
    match parsed.scheme() {
        "http" | "https" => Ok(parsed),
        other => Err(format!(
            "Invalid protocol: {other}:. Only http and https are supported."
        )),
    }
}

fn format_fetched_output(
    url: &str,
    content_type: &str,
    total_size: usize,
    content: &str,
    prompt: &str,
    max_chars: usize,
) -> String {
    let total_chars = content.chars().count();
    let displayed: String = if total_chars > max_chars {
        content.chars().take(max_chars).collect()
    } else {
        content.to_string()
    };

    let mut lines = vec![
        format!("URL: {url}"),
        format!("Content-Type: {content_type}"),
        format!("Size: {total_size} bytes"),
        String::new(),
        "--- Content ---".to_string(),
        displayed,
    ];

    if total_chars > max_chars {
        lines.push(format!(
            "\n[Content truncated: showing first {max_chars} of {total_chars} characters]"
        ));
    }

    lines.push(String::new());
    lines.push("--- Analysis Request ---".to_string());
    lines.push(format!("Prompt: {prompt}"));
    lines.join("\n")
}

/// Extract readable text from HTML (stripping `<script>`, `<style>`, comments, and tags,
/// decoding common and numeric entities, and normalizing whitespace).
pub(crate) fn html_to_text(html: &str) -> String {
    static SCRIPT_RE: OnceLock<Regex> = OnceLock::new();
    static STYLE_RE: OnceLock<Regex> = OnceLock::new();
    static COMMENT_RE: OnceLock<Regex> = OnceLock::new();
    static BLOCK_RE: OnceLock<Regex> = OnceLock::new();
    static TAG_RE: OnceLock<Regex> = OnceLock::new();
    static ENTITY_RE: OnceLock<Regex> = OnceLock::new();
    static HSPACE_RE: OnceLock<Regex> = OnceLock::new();
    static NL_SPACE_RE: OnceLock<Regex> = OnceLock::new();
    static MULTI_NL_RE: OnceLock<Regex> = OnceLock::new();

    let script_re =
        SCRIPT_RE.get_or_init(|| Regex::new(r"(?is)<script\b[^>]*>.*?</script>").unwrap());
    let style_re = STYLE_RE.get_or_init(|| Regex::new(r"(?is)<style\b[^>]*>.*?</style>").unwrap());
    let comment_re = COMMENT_RE.get_or_init(|| Regex::new(r"(?s)<!--.*?-->").unwrap());
    let block_re = BLOCK_RE
        .get_or_init(|| Regex::new(r"(?i)</?(?:p|div|br|hr|h[1-6]|li|tr)\b[^>]*>").unwrap());
    let tag_re = TAG_RE.get_or_init(|| Regex::new(r"<[^>]+>").unwrap());
    let entity_re =
        ENTITY_RE.get_or_init(|| Regex::new(r"&(?:#(\d+)|#x([0-9a-fA-F]+)|([a-zA-Z]+));").unwrap());
    let hspace_re = HSPACE_RE.get_or_init(|| Regex::new(r"[^\S\n]+").unwrap());
    let nl_space_re = NL_SPACE_RE.get_or_init(|| Regex::new(r" *\n *").unwrap());
    let multi_nl_re = MULTI_NL_RE.get_or_init(|| Regex::new(r"\n{3,}").unwrap());

    let s = script_re.replace_all(html, "");
    let s = style_re.replace_all(&s, "");
    let s = comment_re.replace_all(&s, "");
    let s = block_re.replace_all(&s, "\n");
    let s = tag_re.replace_all(&s, " ");

    let decoded = entity_re.replace_all(&s, |caps: &regex::Captures<'_>| {
        if let Some(dec) = caps.get(1) {
            dec.as_str()
                .parse::<u32>()
                .ok()
                .and_then(char::from_u32)
                .map(|c| c.to_string())
                .unwrap_or_else(|| caps[0].to_string())
        } else if let Some(hex) = caps.get(2) {
            u32::from_str_radix(hex.as_str(), 16)
                .ok()
                .and_then(char::from_u32)
                .map(|c| c.to_string())
                .unwrap_or_else(|| caps[0].to_string())
        } else if let Some(named) = caps.get(3) {
            match named.as_str() {
                "nbsp" => " ".to_string(),
                "amp" => "&".to_string(),
                "lt" => "<".to_string(),
                "gt" => ">".to_string(),
                "quot" => "\"".to_string(),
                "apos" => "'".to_string(),
                _ => caps[0].to_string(),
            }
        } else {
            caps[0].to_string()
        }
    });

    let s = hspace_re.replace_all(&decoded, " ");
    let s = nl_space_re.replace_all(&s, "\n");
    let s = multi_nl_re.replace_all(&s, "\n\n");
    s.trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn html_to_text_strips_scripts_styles_comments_and_decodes_entities() {
        let html = r#"
            <html>
                <head>
                    <style>body { color: red; }</style>
                    <script type="text/javascript">alert("secret");</script>
                </head>
                <body>
                    <!-- hidden comment -->
                    <h1>Title &amp; Intro</h1>
                    <p>Hello&nbsp;&lt;world&gt; &#65; &#x42; &quot;ok&quot;</p>
                </body>
            </html>
        "#;
        let text = html_to_text(html);
        assert!(!text.contains("alert"));
        assert!(!text.contains("color: red"));
        assert!(!text.contains("hidden comment"));
        assert!(text.contains("Title & Intro"));
        assert!(text.contains("Hello <world> A B \"ok\""));
    }

    #[test]
    fn validates_url_and_rejects_non_http_protocols() {
        assert!(parse_and_validate_http_url("https://example.com/docs").is_ok());
        assert!(parse_and_validate_http_url("http://127.0.0.1:8080/api").is_ok());
        assert_eq!(
            parse_and_validate_http_url("file:///etc/passwd").unwrap_err(),
            "Invalid protocol: file:. Only http and https are supported."
        );
        assert_eq!(
            parse_and_validate_http_url("ftp://files.example.com/a.zip").unwrap_err(),
            "Invalid protocol: ftp:. Only http and https are supported."
        );
        assert_eq!(
            parse_and_validate_http_url("not a url").unwrap_err(),
            "Invalid URL: not a url"
        );
    }

    #[test]
    fn formats_and_truncates_utf8_safely() {
        let body = "α".repeat(60);
        let formatted = format_fetched_output(
            "https://example.com",
            "text/plain",
            120,
            &body,
            "Summarize Greek letters",
            25,
        );
        assert!(formatted.contains("URL: https://example.com"));
        assert!(formatted.contains("Size: 120 bytes"));
        assert!(formatted.contains(&"α".repeat(25)));
        assert!(formatted.contains("[Content truncated: showing first 25 of 60 characters]"));
        assert!(formatted.contains("Prompt: Summarize Greek letters"));
    }
}
