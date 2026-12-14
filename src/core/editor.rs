//! Create, replace and insert operations on text files.
use super::edit_fs::{FsToolOptions, PathScope, read_text, resolve_with_options, write_text};
use crate::{FunctionTool, ToolError, ToolExecutionMode, create_tool};
use serde::{Deserialize, Deserializer};
use serde_json::json;
use std::{path::Path, time::Duration};
use tokio_util::sync::CancellationToken;

#[derive(Deserialize)]
struct Input {
    path: String,
    new_text: String,
    old_text: Option<String>,
    #[serde(default, deserialize_with = "line_number")]
    insert_line: Option<i64>,
}
fn line_number<'de, D: Deserializer<'de>>(d: D) -> Result<Option<i64>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Line {
        Number(i64),
        String(String),
    }
    Option::<Line>::deserialize(d)?
        .map(|v| match v {
            Line::Number(n) => Ok(n),
            Line::String(s) => s.trim().parse().map_err(serde::de::Error::custom),
        })
        .transpose()
}

/// Create an opt-in editor for precise edits within the tool context's cwd.
pub fn editor_tool() -> FunctionTool {
    editor_tool_with_options(FsToolOptions::workspace_only())
}

/// Create an opt-in editor with a custom [`FsToolOptions`] path scope.
pub fn editor_tool_with_options(options: FsToolOptions) -> FunctionTool {
    let description = match options.scope {
        PathScope::WorkspaceOnly => {
            "Create a missing file with new_text, replace exactly one occurrence of old_text, or insert before a one-based insert_line (line count + 1 appends). Limit each text argument to 6000 characters."
        }
        PathScope::AllowedRoots(_) | PathScope::Unrestricted => {
            "Create a missing file with new_text, replace exactly one occurrence of old_text, or insert before a one-based insert_line (line count + 1 appends). Supports paths relative to cwd or absolute paths. Limit each text argument to 6000 characters."
        }
    };
    create_tool("editor", description, json!({"type":"object","properties":{"path":{"type":"string","minLength":1},"new_text":{"type":"string"},"old_text":{"type":"string"},"insert_line":{"type":"integer"}},"required":["path","new_text"]}), move |input:Input,ctx| {
        let options = options.clone();
        async move {
            let query=format!("{}:{}",if input.insert_line.is_some(){"insert"}else{"edit"}, input.path);
            if let Some(error)=size_error(&input){return Ok(json!({"query":query,"result":"","success":false,"error":error}));}
            let token=ctx.cancellation_token.child_token(); let _guard=token.clone().drop_guard();
            let result=tokio::task::spawn_blocking(move || execute_with_options(ctx.cwd.as_deref().unwrap_or(Path::new(".")),input,&token,&options)).await.map_err(|e|ToolError::new(e.to_string()))?;
            Ok::<_,ToolError>(match result { Ok(result)=>json!({"query":query,"result":result,"success":true}),Err(e)=>json!({"query":query,"result":"","error":format!("Editor operation failed: {e}"),"success":false}) })
        }
    }).timeout(Duration::from_secs(30)).execution_mode(ToolExecutionMode::Sequential).retryable(false).max_retries(0)
}
fn size_error(input: &Input) -> Option<String> {
    for (field, text) in [
        ("old_text", input.old_text.as_deref().unwrap_or("")),
        ("new_text", input.new_text.as_str()),
    ] {
        let count = text.encode_utf16().count();
        if count > 6000 {
            return Some(format!(
                "Editor input too large: {field} was {count} characters, exceeding the recommended limit of 6000. Split the edit into smaller tool calls."
            ));
        }
    }
    None
}
#[cfg(test)]
fn execute(cwd: &Path, input: Input, token: &CancellationToken) -> Result<String, ToolError> {
    execute_with_options(cwd, input, token, &FsToolOptions::workspace_only())
}
fn execute_with_options(
    cwd: &Path,
    input: Input,
    token: &CancellationToken,
    options: &FsToolOptions,
) -> Result<String, ToolError> {
    let _lock = super::edit_fs::lock()?;
    let check = || {
        if token.is_cancelled() {
            Err(ToolError::new("Editor operation aborted"))
        } else {
            Ok(())
        }
    };
    check()?;
    let path = resolve_with_options(cwd, &input.path, options)?;
    let name = path.display();
    if input.insert_line.is_none() && !path.try_exists()? {
        let text = if cfg!(windows) && !input.new_text.contains('\r') {
            input.new_text.replace('\n', "\r\n")
        } else {
            input.new_text
        };
        check()?;
        write_text(&path, &text)?;
        return Ok(format!("File created successfully at: {name}"));
    }
    let content = read_text(&path)?;
    let eol = if content.contains("\r\n") {
        "\r\n"
    } else {
        "\n"
    };
    let normalize = |s: &str| s.replace("\r\n", "\n").replace('\n', eol);
    let new = normalize(&input.new_text);
    if let Some(n) = input.insert_line {
        let normalized = normalize(&content);
        let boundaries = normalized.matches(eol).count() + 2;
        if n < 1 || n as u64 > boundaries as u64 {
            return Err(format!("Invalid insert_line: {n}. Expected 1-{boundaries}; use {boundaries} to append at EOF.").into());
        }
        let mut updated = normalized;
        if n as usize == boundaries {
            updated.push_str(eol);
            updated.push_str(&new);
        } else {
            let pos = if n == 1 {
                0
            } else {
                updated.match_indices(eol).nth(n as usize - 2).unwrap().0 + eol.len()
            };
            updated.insert_str(pos, &format!("{new}{eol}"));
        }
        check()?;
        write_text(&path, &updated)?;
        return Ok(format!("Inserted content at line {n} in {name}."));
    }
    let old=normalize(input.old_text.as_deref().ok_or_else(||format!("{name} already exists. Set `old_text` to the exact text to replace or provide `insert_line`. Do not re-send this call unchanged."))?);
    let mut matches = content.match_indices(&old);
    if old.is_empty() || matches.next().is_none() {
        return Err(format!("No replacement performed: text not found in {name}.").into());
    }
    if matches.next().is_some() {
        return Err(format!(
            "No replacement performed: multiple occurrences of text found in {name}."
        )
        .into());
    }
    let updated = content.replacen(&old, &new, 1);
    let diff = line_diff(&content, &updated);
    check()?;
    write_text(&path, &updated)?;
    Ok(format!("Edited {name}\n{diff}"))
}
fn line_diff(old: &str, new: &str) -> String {
    fn lines(s: &str) -> impl DoubleEndedIterator<Item = &str> + Clone {
        s.split('\n').map(|s| s.strip_suffix('\r').unwrap_or(s))
    }
    let prefix = lines(old)
        .zip(lines(new))
        .take_while(|(a, b)| a == b)
        .count();
    let a = lines(old).count() - prefix;
    let b = lines(new).count() - prefix;
    let suffix = lines(old)
        .rev()
        .zip(lines(new).rev())
        .take(a.min(b))
        .take_while(|(a, b)| a == b)
        .count();
    let (a, b) = (a - suffix, b - suffix);
    let removed = a.min(100.max(200usize.saturating_sub(b)));
    let added = b.min(200 - removed);
    let mut out = vec!["```diff".to_string()];
    for (sign, text, n) in [("-", old, removed), ("+", new, added)] {
        for (idx, line) in lines(text).enumerate().skip(prefix).take(n) {
            out.push(format!("{sign}{}: {line}", idx + 1));
        }
    }
    if removed < a || added < b {
        out.push(format!(
            "... diff truncated ({} more removed, {} more added lines) ...",
            a - removed,
            b - added
        ));
    }
    out.push("```".into());
    out.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::AgentTool;
    fn run(root: &Path, args: serde_json::Value) -> Result<String, ToolError> {
        execute(
            root,
            serde_json::from_value(args).unwrap(),
            &CancellationToken::new(),
        )
    }
    #[test]
    fn metadata_and_size_limit() {
        let tool = editor_tool();
        assert_eq!(
            AgentTool::execution_mode(&tool),
            Some(ToolExecutionMode::Sequential)
        );
        assert!(!AgentTool::retryable(&tool));
        let mut input: Input =
            serde_json::from_value(json!({"path":"a","new_text":"😀".repeat(3000)})).unwrap();
        assert!(size_error(&input).is_none());
        input.new_text.push('!');
        assert!(size_error(&input).unwrap().contains("6001"));
    }
    #[test]
    fn create_insert_replace_preserve_crlf() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        run(
            root,
            json!({"path":"sub/file","new_text":"a\r\nc","old_text":null}),
        )
        .unwrap();
        run(
            root,
            json!({"path":"sub/file","insert_line":"2","old_text":"ignored","new_text":"b"}),
        )
        .unwrap();
        let report = run(
            root,
            json!({"path":"sub/file","old_text":"a\nb","new_text":"$&\nx"}),
        )
        .unwrap();
        assert!(report.ends_with("```diff\n-1: a\n-2: b\n+1: $&\n+2: x\n```"));
        run(
            root,
            json!({"path":"sub/file","insert_line":4,"new_text":"d"}),
        )
        .unwrap();
        assert_eq!(
            std::fs::read_to_string(root.join("sub/file")).unwrap(),
            "$&\r\nx\r\nc\r\nd"
        );
    }
    #[test]
    fn failed_operations_leave_workspace_unchanged() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::write(root.join("a"), "same\nsame").unwrap();
        for (opts, error) in [
            (json!({"old_text":null}), "already exists"),
            (json!({"old_text":"same"}), "multiple occurrences"),
            (json!({"old_text":""}), "not found"),
            (json!({"old_text":"absent"}), "not found"),
            (json!({"insert_line":0}), "Invalid insert_line"),
            (json!({"insert_line":4}), "Invalid insert_line"),
        ] {
            let mut opts = opts;
            opts["path"] = json!("a");
            opts["new_text"] = json!("other");
            assert!(run(root, opts).unwrap_err().to_string().contains(error));
        }
        assert!(
            run(
                root,
                json!({"path":"missing","insert_line":1,"new_text":"x"})
            )
            .is_err()
        );
        assert!(!root.join("missing").exists());
        assert_eq!(
            std::fs::read_to_string(root.join("a")).unwrap(),
            "same\nsame"
        );
    }
    #[test]
    fn large_diff_shows_both_sides() {
        let diff = line_diff(&"a\n".repeat(150), &"b\n".repeat(130));
        assert!(diff.contains("-100: a\n+1: b"));
        assert!(
            diff.contains("+100: b\n... diff truncated (50 more removed, 30 more added lines)")
        );
    }
}
