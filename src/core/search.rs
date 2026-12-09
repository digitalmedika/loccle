use crate::{FunctionTool, ToolError, create_tool};
use futures::{StreamExt, stream};
use ignore::WalkBuilder;
use regex::RegexBuilder;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{fmt::Write, fs, io::Read, path::Path, time::Duration};
use tokio_util::sync::CancellationToken;

#[derive(Deserialize)]
#[serde(untagged)]
enum Queries {
    One(String),
    Many(Vec<String>),
}
#[derive(Deserialize)]
#[serde(untagged)]
enum Input {
    Object { queries: Queries },
    Bare(Queries),
}

/// Register explicitly with `AgentConfig::tools`. Searches UTF-8 workspace files
/// up to 4 MiB using Rust regex syntax; does not require a ripgrep executable.
pub fn search_codebase_tool() -> FunctionTool {
    create_tool("search_codebase", "Search workspace files with case-insensitive regular expressions. Batch independent patterns in queries. Output beyond ~48000 characters per query is middle-truncated.", json!({"type":"object","properties":{"queries":{"type":"array","items":{"type":"string"},"maxItems":16}},"required":["queries"]}), |input: Input, ctx| async move {
        let (Input::Object{queries} | Input::Bare(queries)) = input;
        let queries = match queries { Queries::One(q)=>vec![q], Queries::Many(q)=>q };
        if queries.len()>16 {return Err(ToolError::new("At most 16 queries per batch"));}
        let root=fs::canonicalize(ctx.cwd.as_deref().unwrap_or(Path::new(".")))?;
        if !root.is_dir(){return Err(ToolError::new("Workspace must be a directory"));}
        let token=ctx.cancellation_token.child_token();
        let _guard=token.clone().drop_guard();
        Ok(stream::iter(queries).map(|query| {
            let (root,token,q)=(root.clone(),token.clone(),query.clone());
            async move {
                let result=tokio::task::spawn_blocking(move || search(&root,&q,&token)).await;
                match result.unwrap_or_else(|e|Err(e.to_string())) {
                    Ok(s)=>json!({"query":query,"success":true,"result":s}),
                    Err(e)=>json!({"query":query,"success":false,"result":"","error":format!("Search failed: {e}")})
                }
            }
        }).buffered(4).collect::<Vec<Value>>().await)
    }).timeout(Duration::from_secs(60)).max_retries(1)
}

fn search(root: &Path, q: &str, token: &CancellationToken) -> Result<String, String> {
    let re = RegexBuilder::new(q)
        .case_insensitive(true)
        .build()
        .map_err(|e| e.to_string())?;
    let walk = WalkBuilder::new(root)
        .follow_links(false)
        .max_depth(Some(20))
        .sort_by_file_path(|a, b| a.cmp(b))
        .filter_entry(|e| {
            e.depth() == 0
                || !matches!(
                    e.file_name().to_str(),
                    Some(
                        "node_modules"
                            | "vendor"
                            | "dist"
                            | "build"
                            | "coverage"
                            | "__pycache__"
                            | "venv"
                            | "out"
                            | "target"
                            | "bin"
                            | "obj"
                    )
                )
        })
        .build();
    let mut body = String::new();
    let (mut hits, mut files) = (0, 0);
    const SIZE: u64 = 4 * 1024 * 1024;
    'files: for entry in walk {
        if token.is_cancelled() {
            return Err("Search aborted".into());
        }
        let Ok(e) = entry else { continue };
        if !e.file_type().is_some_and(|t| t.is_file())
            || !e.metadata().is_ok_and(|m| m.len() <= SIZE)
        {
            continue;
        }
        let Ok(file) = fs::File::open(e.path()) else {
            continue;
        };
        let mut text = String::new();
        if file.take(SIZE + 1).read_to_string(&mut text).is_err()
            || text.len() > SIZE as usize
            || text.contains('\0')
        {
            continue;
        }
        files += 1;
        let mut lines = text.lines().enumerate();
        let mut before = std::collections::VecDeque::new();
        while let Some((i, line)) = lines.next() {
            if token.is_cancelled() {
                return Err("Search aborted".into());
            }
            for m in re.find_iter(line) {
                writeln!(
                    body,
                    "{}:{}:{}",
                    e.path().strip_prefix(root).unwrap().display(),
                    i + 1,
                    line[..m.start()].chars().count() + 1
                )
                .unwrap();
                for (n, l) in before
                    .iter()
                    .copied()
                    .chain(std::iter::once((i, line)))
                    .chain(lines.clone().take(2))
                {
                    writeln!(
                        body,
                        "{} {}: {}",
                        if n == i { '>' } else { ' ' },
                        n + 1,
                        l.chars().take(2000).collect::<String>()
                    )
                    .unwrap();
                }
                body.push('\n');
                hits += 1;
                if hits == 100 {
                    break 'files;
                }
            }
            if before.len() == 2 {
                before.pop_front();
            }
            before.push_back((i, line));
        }
    }
    if hits == 0 {
        return Ok(format!(
            "No results found for pattern: {q}\nSearched {files} files."
        ));
    }
    if hits == 100 {
        body.push_str("(Showing first 100 results. Refine your search.)");
    }
    let out = format!("Found {hits} result(s) for pattern: {q}\nSearched {files} files.\n\n{body}");
    if out.chars().count() <= 48000 {
        return Ok(out);
    }
    let tail = out.char_indices().rev().nth(23999).unwrap().0;
    Ok(format!(
        "{}\n[... search output truncated; narrow the pattern ...]\n{}",
        out.chars().take(24000).collect::<String>(),
        &out[tail..]
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reports_context_and_ignores_build_outputs() {
        let root = std::env::temp_dir().join(format!("sontoloyo-search-{}", std::process::id()));
        fs::create_dir_all(root.join("target")).unwrap();
        fs::write(root.join("target/generated.rs"), "needle").unwrap();
        fs::write(root.join("main.rs"), "before\nα Needle\nafter").unwrap();
        let token = CancellationToken::new();
        let output = search(&root, "need.e", &token).unwrap();
        assert!(output.contains("main.rs:2:3\n  1: before\n> 2: α Needle\n  3: after"));
        assert!(!output.contains("generated.rs"));
        assert!(
            search(&root, "absent", &token)
                .unwrap()
                .starts_with("No results")
        );
        assert!(search(&root, "[", &token).is_err());
        token.cancel();
        assert!(search(&root, "needle", &token).is_err());
        fs::remove_dir_all(root).unwrap();
    }
}
