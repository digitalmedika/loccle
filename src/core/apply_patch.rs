//! Preflight all hunks against the filesystem before applying ordered changes.
use super::edit_fs::{FsToolOptions, PathScope, read_text, resolve_with_options, write_text};
use super::patch_parser::{PatchAction, apply_hunks, parse_patch};
use crate::{FunctionTool, ToolError, ToolExecutionMode, create_tool};
use serde::Deserialize;
use serde_json::json;
use std::{
    collections::HashSet,
    fs,
    path::{Path, PathBuf},
};
use tokio_util::sync::CancellationToken;

#[derive(Deserialize)]
#[serde(untagged)]
enum Input {
    Object { input: String },
    Text(String),
}

/// Create the opt-in workspace patch tool restricted to `ctx.cwd`.
/// Hunk errors cause no writes; an I/O failure during commit may leave earlier changes in place.
pub fn apply_patch_tool() -> FunctionTool {
    apply_patch_tool_with_options(FsToolOptions::workspace_only())
}

/// Create the opt-in patch tool with a custom [`FsToolOptions`] path scope.
pub fn apply_patch_tool_with_options(options: FsToolOptions) -> FunctionTool {
    let description = match options.scope {
        PathScope::WorkspaceOnly => {
            "Apply a freeform patch between *** Begin Patch and *** End Patch. Use *** Add File:, *** Delete File:, or *** Update File: headers; updates may include *** Move to:. Prefix added lines with +, removed lines with -, and context with a space."
        }
        PathScope::AllowedRoots(_) | PathScope::Unrestricted => {
            "Apply a freeform patch between *** Begin Patch and *** End Patch (relative to cwd or absolute paths). Use *** Add File:, *** Delete File:, or *** Update File: headers; updates may include *** Move to:. Prefix added lines with +, removed lines with -, and context with a space."
        }
    };
    create_tool(
        "apply_patch",
        description,
        json!({"type":"object","properties":{"input":{"type":"string","minLength":1}},"required":["input"]}),
        move |req: Input, ctx| {
            let options = options.clone();
            async move {
                let (Input::Object { input } | Input::Text(input)) = req;
                if input.is_empty() { return Err(ToolError::new("Expected a non-empty patch")); }
                let token = ctx.cancellation_token.child_token();
                let _guard = token.clone().drop_guard();
                let outcome = tokio::task::spawn_blocking(move || {
                    execute_with_options(
                        ctx.cwd.as_deref().unwrap_or(Path::new(".")),
                        &input,
                        &token,
                        &options,
                    )
                }).await.map_err(|e| ToolError::new(e.to_string()))?;
                Ok::<_,ToolError>(match outcome {
                    Ok(result) => json!({"query":"apply_patch","result":result,"success":true}),
                    Err(e) => json!({"query":"apply_patch","result":"","error":format!("apply_patch failed: {e}"),"success":false}),
                })
            }
        },
    )
    .timeout(std::time::Duration::from_secs(30))
    .execution_mode(ToolExecutionMode::Sequential)
    .retryable(false)
    .max_retries(0)
}

enum Change {
    Write(PathBuf, String),
    Delete(PathBuf),
    Move(PathBuf, PathBuf, String),
}

#[cfg(test)]
fn execute(cwd: &Path, input: &str, token: &CancellationToken) -> Result<String, ToolError> {
    execute_with_options(cwd, input, token, &FsToolOptions::workspace_only())
}

fn execute_with_options(
    cwd: &Path,
    input: &str,
    token: &CancellationToken,
    options: &FsToolOptions,
) -> Result<String, ToolError> {
    let _lock = super::edit_fs::lock()?;
    let check = || {
        if token.is_cancelled() {
            Err(ToolError::new("Patch was aborted"))
        } else {
            Ok(())
        }
    };
    check()?;
    let mut paths = HashSet::new();
    let mut reserve = |name: &str| -> Result<PathBuf, ToolError> {
        let path = resolve_with_options(cwd, name, options)?;
        if !paths.insert(path.clone()) {
            return Err(format!("Conflicting patch paths: {name}").into());
        }
        Ok(path)
    };
    let mut changes = Vec::new();
    let mut report = vec!["Successfully applied patch to the following files:".to_owned()];
    let mut fuzz = 0;
    for action in parse_patch(input)? {
        check()?;
        let (change, label) = match action {
            PatchAction::Add { path, content } => {
                let target = reserve(&path)?;
                if target.try_exists()? {
                    return Err(format!("File already exists: {path}").into());
                }
                let content = if cfg!(windows) && !content.contains('\r') {
                    content.replace('\n', "\r\n")
                } else {
                    content
                };
                (Change::Write(target, content), path)
            }
            PatchAction::Delete { path } => {
                let target = reserve(&path)?;
                read_text(&target)?;
                (Change::Delete(target), format!("{path}: [deleted]"))
            }
            PatchAction::Update {
                path,
                move_to,
                hunks,
            } => {
                let source = reserve(&path)?;
                let old = read_text(&source)?;
                let (mut text, score) = apply_hunks(&old.replace("\r\n", "\n"), &hunks, &path)?;
                fuzz += score;
                if old.contains("\r\n") {
                    text = text.replace('\n', "\r\n");
                }
                if let Some(dest) = move_to {
                    let target = reserve(&dest)?;
                    if target.try_exists()? {
                        return Err(format!("File already exists: {dest}").into());
                    }
                    (
                        Change::Move(source, target, text),
                        format!("{path} -> {dest}"),
                    )
                } else {
                    (Change::Write(source, text), path)
                }
            }
        };
        if let Change::Write(_, text) | Change::Move(_, _, text) = &change {
            super::edit_fs::check_text(text)?;
        }
        changes.push(change);
        report.push(label);
    }
    for change in changes {
        check()?;
        match change {
            Change::Write(p, text) => write_text(&p, &text)?,
            Change::Delete(p) => fs::remove_file(p)?,
            Change::Move(from, to, text) => {
                write_text(&to, &text)?;
                fs::remove_file(from)?;
            }
        }
    }
    if fuzz > 0 {
        report.push(format!("Note: Patch applied with fuzz factor {fuzz}"));
    }
    Ok(report.join("\n"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::AgentTool;

    #[test]
    fn tool_is_sequential_and_never_retried() {
        let tool = apply_patch_tool();
        assert_eq!(
            AgentTool::execution_mode(&tool),
            Some(ToolExecutionMode::Sequential)
        );
        assert!(!AgentTool::retryable(&tool));
    }

    #[test]
    fn patch_applies_and_reports_ordered_file_changes() {
        let dir = tempfile::tempdir().unwrap();
        let cwd = dir.path();
        fs::write(cwd.join("old"), "before\r\n").unwrap();
        fs::write(cwd.join("obsolete"), "unused").unwrap();
        let output = execute(cwd, "*** Begin Patch\n*** Add File: sub/new\n+new\n*** Update File: old\n*** Move to: sub/renamed\n@@\n-before\n+after\n*** Delete File: obsolete\n*** End Patch", &CancellationToken::new()).unwrap();
        assert_eq!(
            output,
            "Successfully applied patch to the following files:\nsub/new\nold -> sub/renamed\nobsolete: [deleted]"
        );
        assert_eq!(
            fs::read_to_string(cwd.join("sub/renamed")).unwrap(),
            "after\r\n"
        );
        assert!(cwd.join("sub/new").is_file());
        assert!(!cwd.join("old").exists());
        assert!(!cwd.join("obsolete").exists());
    }

    #[test]
    fn preflight_errors_leave_other_files_untouched() {
        let dir = tempfile::tempdir().unwrap();
        let cwd = dir.path();
        fs::write(cwd.join("original"), "old\n").unwrap();
        for bad in [
            "*** Add File: original\n+overwrite",
            "*** Delete File: ../outside",
            "*** Update File: original\n@@\n-missing\n+new",
            "*** Update File: original\n*** Move to: ../outside\n@@\n-old\n+new",
        ] {
            let patch =
                format!("*** Begin Patch\n*** Add File: new\n+example\n{bad}\n*** End Patch");
            assert!(execute(cwd, &patch, &CancellationToken::new()).is_err());
            assert!(!cwd.join("new").exists());
            assert_eq!(fs::read_to_string(cwd.join("original")).unwrap(), "old\n");
        }
    }
}
