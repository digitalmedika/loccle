//! Opt-in local filesystem reader. By default, local paths must resolve inside the agent cwd;
//! use [`read_files_tool_with_options`] to configure a broader [`FsToolOptions`] scope.
use super::edit_fs::{FsToolOptions, PathScope};
use crate::{AgentToolContext, FunctionTool, ToolError, create_tool};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    fs,
    io::{BufRead, BufReader, Read},
    path::{Path, PathBuf},
    time::Duration,
};
use tokio_util::sync::CancellationToken;

const BATCH_LIMIT: usize = 16;
const BATCH_BYTES: usize = 16_000_000;
const MAX_BYTES: u64 = 100_000_000;
const MAX_LINES: usize = 2_000;
const MAX_LINE: usize = 2_000;
const MAX_CHARS: usize = 48_000;

#[derive(Deserialize)]
struct Batch {
    files: Vec<Request>,
}
#[derive(Deserialize)]
struct Request {
    path: String,
    start_line: Option<u64>,
    end_line: Option<u64>,
}

/// Create Cline's batched `read_files` tool. Relative paths use the tool context's cwd.
/// Absolute paths and symlinks are accepted only when their resolved target is inside the cwd.
pub fn read_files_tool() -> FunctionTool {
    read_files_tool_with_options(FsToolOptions::workspace_only())
}

/// Create the batched `read_files` tool with a custom [`FsToolOptions`] path scope.
pub fn read_files_tool_with_options(options: FsToolOptions) -> FunctionTool {
    let bound = json!({"type":["integer","null"],"minimum":1});
    let schema = json!({"type":"object","required":["files"],"properties":{"files":{"type":"array","maxItems":BATCH_LIMIT,"items":{"type":"object","required":["path"],"properties":{"path":{"type":"string"},"start_line":bound,"end_line":bound}}}}});
    let description = match options.scope {
        PathScope::WorkspaceOnly => {
            "Read workspace text or supported image files. Supply inclusive one-based line bounds on the same entry as its path. Text output is limited to 2000 lines and approximately 48000 characters per file."
        }
        PathScope::AllowedRoots(_) | PathScope::Unrestricted => {
            "Read local text or supported image files (relative to cwd or absolute paths). Supply inclusive one-based line bounds on the same entry as its path. Text output is limited to 2000 lines and approximately 48000 characters per file."
        }
    };
    create_tool("read_files", description, schema, move |batch: Batch, ctx| {
        let options = options.clone();
        async move {
            let token = ctx.cancellation_token.child_token();
            let _guard = token.clone().drop_guard();
            tokio::task::spawn_blocking(move || run_batch(batch, ctx, token, &options))
                .await
                .map_err(|e| ToolError::new(e.to_string()))?
        }
    }).timeout(Duration::from_secs(20)).max_retries(1)
}

fn run_batch(
    batch: Batch,
    mut ctx: AgentToolContext,
    token: CancellationToken,
    options: &FsToolOptions,
) -> Result<Vec<Value>, ToolError> {
    ctx.cancellation_token = token;
    if batch.files.len() > BATCH_LIMIT {
        return Err(format!("At most {BATCH_LIMIT} files may be read at once").into());
    }
    let root = fs::canonicalize(ctx.cwd.as_deref().unwrap_or(Path::new(".")))?;
    let mut remaining = BATCH_BYTES;
    let mut results = Vec::new();
    for req in batch.files {
        check(&ctx.cancellation_token)?;
        let start = req.start_line.unwrap_or(1);
        let query = if req.start_line.is_some() || req.end_line.is_some() {
            format!(
                "{}:{}-{}",
                req.path,
                start,
                req.end_line.map_or_else(|| "EOF".into(), |n| n.to_string())
            )
        } else {
            req.path.clone()
        };
        let result = if start == 0 || req.end_line == Some(0) {
            Err("Invalid file range: line numbers must be positive".into())
        } else if req.end_line.is_some_and(|end| end < start) {
            Err("Invalid file range: start_line must be less than or equal to end_line".into())
        } else {
            read(&req, &ctx, &root, remaining, options)
                .map_err(|e| format!("Error reading file: {e}"))
        };
        check(&ctx.cancellation_token)?;
        let result = result.and_then(|value| {
            let size = value
                .as_str()
                .or_else(|| value.pointer("/1/data").and_then(Value::as_str))
                .map_or(0, str::len);
            remaining = remaining
                .checked_sub(size)
                .ok_or("Batch output limit exceeded")?;
            Ok(value)
        });
        let entry = match result {
            Ok(value) => json!({"query":query,"result":value,"success":true}),
            Err(error) => json!({"query":query,"result":"","success":false,"error":error}),
        };
        results.push(entry);
    }
    Ok(results)
}

fn check(token: &CancellationToken) -> Result<(), ToolError> {
    if token.is_cancelled() {
        Err("File read was aborted".into())
    } else {
        Ok(())
    }
}

fn resolve(path: PathBuf) -> PathBuf {
    if path.exists() {
        return path;
    }
    // Match common macOS screenshot names pasted with plain spaces/apostrophes.
    fn key(name: &str) -> String {
        name.chars()
            .map(|c| match c {
                '\u{a0}' | '\u{2000}'..='\u{200a}' | '\u{202f}' | '\u{205f}' | '\u{3000}' => ' ',
                '’' => '\'',
                other => other,
            })
            .collect()
    }
    if let (Some(parent), Some(name)) = (path.parent(), path.file_name().and_then(|n| n.to_str())) {
        let wanted = key(name);
        if let Ok(entries) = fs::read_dir(parent) {
            for entry in entries.flatten() {
                if entry.file_name().to_str().is_some_and(|n| key(n) == wanted) {
                    return entry.path();
                }
            }
        }
    }
    path
}

fn read(
    req: &Request,
    ctx: &AgentToolContext,
    root: &Path,
    remaining: usize,
    options: &FsToolOptions,
) -> Result<Value, ToolError> {
    if req.path.starts_with("cline://") {
        return Err("Cache not found. Make a new tool call for the latest result again if needed. DO NOT repeat side-effecting actions to recover output.".into());
    }
    let path = resolve(root.join(&req.path)).canonicalize()?;
    if !options.allows_canonical_read(root, &path) {
        return Err("Path is outside the workspace".into());
    }
    if !fs::metadata(&path)?.is_file() {
        return Err(format!("Path is not a file: {}", path.display()).into());
    }
    let file = fs::File::open(&path)?;
    if let Some(mime) = super::read_image::media_type(&path) {
        let supported = ctx
            .metadata
            .as_ref()
            .and_then(|m| m.get("modelSupportsImages"))
            .and_then(Value::as_bool)
            == Some(true);
        return super::read_image::read_image(
            file,
            mime,
            10_000_000.min((remaining as u64 / 4) * 3),
            supported,
        )
        .map_err(Into::into);
    }
    let size = file.metadata()?.len();
    if size > MAX_BYTES {
        return Err(format!(
            "Text file too large to stream safely: {size} bytes (max: {MAX_BYTES} bytes)."
        )
        .into());
    }
    Ok(Value::String(window(
        BufReader::new(file.take(MAX_BYTES)),
        req.start_line.unwrap_or(1),
        req.end_line,
        &ctx.cancellation_token,
    )?))
}

fn window(
    mut reader: impl BufRead,
    start: u64,
    end: Option<u64>,
    token: &CancellationToken,
) -> Result<String, ToolError> {
    let mut rows = Vec::new();
    let mut total = 0u64;
    let mut chars = 0;
    let mut capped = false;
    let mut approximate = false;
    let prefix = start
        .saturating_add(MAX_LINES as u64 - 1)
        .min(end.unwrap_or(u64::MAX))
        .to_string()
        .len()
        + 3;
    let mut line = Vec::new();
    let mut skip_lf = false;
    let mut pending_utf8 = Vec::with_capacity(8192 + 4);
    loop {
        check(token)?;
        let buf = reader.fill_buf()?;
        if skip_lf && buf.first() == Some(&b'\n') {
            reader.consume(1);
            skip_lf = false;
            continue;
        }
        skip_lf = false;
        if buf.is_empty() && line.is_empty() {
            break;
        }
        let split = buf.iter().position(|&b| b == b'\n' || b == b'\r');
        let n = split.unwrap_or(buf.len());
        if buf[..n].contains(&0) {
            return Err("Unsupported binary file".into());
        }
        pending_utf8.extend_from_slice(&buf[..n]);
        match std::str::from_utf8(&pending_utf8) {
            Ok(_) => pending_utf8.clear(),
            Err(e) if e.error_len().is_none() && split.is_none() && !buf.is_empty() => {
                pending_utf8.drain(..e.valid_up_to());
            }
            Err(_) => return Err("Unsupported binary file: invalid UTF-8".into()),
        }
        // Preserve enough bytes for any 2000 UTF-16 units plus a truncation sentinel.
        let keep = n.min((4 * MAX_LINE + 4usize).saturating_sub(line.len()));
        line.extend_from_slice(&buf[..keep]);
        let complete = split.is_some() || buf.is_empty();
        if let Some(i) = split {
            skip_lf = buf[i] == b'\r'
        }
        reader.consume(n + usize::from(split.is_some()));
        if !complete {
            continue;
        }
        total += 1;
        if total >= start && !capped {
            let raw = match std::str::from_utf8(&line) {
                Ok(s) => s,
                Err(e) if e.error_len().is_none() && line.len() == 4 * MAX_LINE + 4 => {
                    std::str::from_utf8(&line[..e.valid_up_to()]).expect("valid prefix")
                }
                Err(_) => return Err("Unsupported binary file: invalid UTF-8".into()),
            };
            let mut text = String::new();
            let mut units = 0;
            for c in raw.chars() {
                if units + c.len_utf16() > MAX_LINE {
                    text.push_str(" [line truncated]");
                    units += 17;
                    break;
                }
                units += c.len_utf16();
                text.push(c)
            }
            let cost = units + prefix + 1;
            if rows.len() == MAX_LINES || chars + cost > MAX_CHARS {
                capped = true
            } else {
                rows.push(text);
                chars += cost
            }
        }
        line.clear();
        if end == Some(total) {
            break;
        }
        if capped && end.is_none() && total >= start.saturating_add(49_999) {
            approximate = true;
            break;
        }
    }
    if rows.is_empty() {
        return Ok(String::new());
    }
    let last = start + rows.len() as u64 - 1;
    let width = last.to_string().len();
    let mut body = rows
        .into_iter()
        .enumerate()
        .map(|(i, s)| format!("{:width$} | {s}", start + i as u64))
        .collect::<Vec<_>>()
        .join("\n");
    if capped {
        let suffix = if approximate { "+ lines" } else { "" };
        body.push_str(&format!("\n\n[Showing lines {start}-{last} of {total}{suffix}. Use start_line/end_line to read other sections.]"))
    }
    Ok(body)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn text(bytes: &[u8], start: u64, end: Option<u64>) -> Result<String, ToolError> {
        window(
            BufReader::with_capacity(3, bytes),
            start,
            end,
            &CancellationToken::new(),
        )
    }
    #[test]
    fn inclusive_window_and_line_endings() {
        assert_eq!(
            text("α\r\nβ\r🚀\n\n".as_bytes(), 2, Some(4)).unwrap(),
            "2 | β\n3 | 🚀\n4 | "
        );
        assert_eq!(text(b"abc", 2, None).unwrap(), "");
    }
    #[test]
    fn rejects_binary_and_malformed_utf8_even_on_skipped_lines() {
        for bytes in [b"a\0\nx".as_slice(), b"abcd\xff\nx", b"\xe2\x82"] {
            assert!(text(bytes, 2, None).is_err())
        }
    }
    #[test]
    fn line_and_window_limits() {
        let line = "🚀".repeat(1100);
        assert_eq!(
            text(line.as_bytes(), 1, None).unwrap(),
            format!("1 | {} [line truncated]", "🚀".repeat(1000))
        );
        let body = text("a\n".repeat(2_010).as_bytes(), 1, None).unwrap();
        assert!(body.starts_with("   1 | a\n"));
        assert!(body.contains("2000 | a\n\n[Showing lines 1-2000 of 2010."));
        assert!(!body.contains("2001 |"));
    }
}
