//! Restore a compact trace of work dropped after surviving user prompts.
use super::basic::typed;
use crate::{AgentMessage, AgentMessagePart as Part, AgentMessageRole as Role};
use serde_json::Value;

fn push(entries: &mut Vec<String>, s: &str) {
    let s = s.trim();
    if !s.is_empty() && !entries.iter().any(|entry| entry == s) {
        entries.push(s.into());
    }
}

fn paths(v: &Value, out: &mut Vec<String>) {
    match v {
        Value::String(s) => push(out, s),
        Value::Array(a) => a.iter().for_each(|v| paths(v, out)),
        Value::Object(_) => {
            for key in [
                "path",
                "file_path",
                "target_file",
                "new_file_path",
                "old_file_path",
            ] {
                paths(&v[key], out);
            }
            if let Some(files) = v["files"].as_array() {
                for file in files {
                    paths(&file["path"], out);
                }
            }
            if v["file_paths"].is_array() {
                paths(&v["file_paths"], out);
            }
        }
        _ => (),
    }
}

fn diff_range(output: &Value) -> Option<(u64, u64)> {
    let text = if let Some(blocks) = output.as_array() {
        blocks
            .iter()
            .filter_map(|b| match b["type"].as_str()? {
                "text" => b["text"].as_str(),
                "file" => b["content"].as_str(),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n")
    } else {
        output
            .as_str()
            .or_else(|| output["result"].as_str())?
            .to_owned()
    };
    let decoded = serde_json::from_str::<Value>(&text).ok();
    let text = decoded
        .as_ref()
        .and_then(|v| v["result"].as_str())
        .unwrap_or(&text);
    let mut nums = text.lines().flat_map(|s| s.split("\\n")).filter_map(|s| {
        let (digits, _) = s.strip_prefix(['-', '+'])?.split_once(": ")?;
        digits
            .bytes()
            .all(|b| b.is_ascii_digit())
            .then(|| digits.parse::<u64>().ok())
            .flatten()
    });
    let n = nums.next()?;
    Some(nums.fold((n, n), |(lo, hi), n| (lo.min(n), hi.max(n))))
}

fn notice(gap: &[AgentMessage], responses: Vec<&str>) -> Option<Part> {
    let (mut reads, mut edits, mut commands) = (vec![], vec![], vec![]);
    let mut pending: Vec<(&str, String)> = vec![];
    for part in gap.iter().flat_map(|m| &m.content) {
        match part {
            Part::ToolCall(call) => {
                let input = &call.input;
                match call.tool_name.as_str() {
                    "read_files" => {
                        if let Some(files) = input["files"].as_array() {
                            for f in files {
                                if let Some(path) =
                                    f["path"].as_str().map(str::trim).filter(|p| !p.is_empty())
                                {
                                    if f["start_line"].is_number() && f["end_line"].is_number() {
                                        push(
                                            &mut reads,
                                            &format!(
                                                "{path}:{}-{}",
                                                f["start_line"], f["end_line"]
                                            ),
                                        );
                                    } else {
                                        push(&mut reads, path);
                                    }
                                }
                            }
                        } else {
                            paths(input, &mut reads);
                        }
                    }
                    "editor" | "apply_patch" => {
                        let mut p = vec![];
                        paths(input, &mut p);
                        if let Some(path) = p.into_iter().next() {
                            pending.push((&call.tool_call_id, path));
                        }
                    }
                    "run_commands" => {
                        if let Some(a) = input["commands"].as_array() {
                            for cmd in a.iter().filter_map(Value::as_str).map(str::trim) {
                                let mut s = String::new();
                                for c in cmd.chars() {
                                    if s.encode_utf16().count() + c.len_utf16() > 100 {
                                        s.push_str("...");
                                        break;
                                    }
                                    s.push(c);
                                }
                                push(&mut commands, &s);
                            }
                        }
                    }
                    _ => (),
                }
            }
            Part::ToolResult(r) => {
                if let Some(i) = pending.iter().position(|(id, _)| *id == r.tool_call_id) {
                    let (_, mut path) = pending.remove(i);
                    if let Some((a, b)) = diff_range(&r.output) {
                        path.push_str(&format!(":{a}-{b}"));
                    }
                    push(&mut edits, &path);
                }
            }
            _ => (),
        }
    }
    for (_, path) in pending {
        push(&mut edits, &path);
    }
    if reads.is_empty() && edits.is_empty() && commands.is_empty() && responses.is_empty() {
        return None;
    }
    let recent = if responses.is_empty() {
        String::new()
    } else {
        format!("\n\nYour recent responses:\n{}", responses.join("\n---\n"))
    };
    Some(Part::text(format!(
        "<SYSTEM_NOTICE>\nEarlier context was compacted. Summary of your actions after the request above:\nFiles read:\n{}\n\nFiles edited:\n{}\n\nCommands ran:\n{}{recent}</SYSTEM_NOTICE>",
        reads.join("\n"),
        edits.join("\n"),
        commands.join("\n")
    )))
}

fn span(m: &AgentMessage) -> u64 {
    m.metadata
        .as_ref()
        .and_then(|v| v.get("userRunSpan"))
        .and_then(Value::as_u64)
        .unwrap_or(1)
}

pub(super) fn merge(
    original: &[AgentMessage],
    kept: Vec<(usize, AgentMessage)>,
) -> Vec<AgentMessage> {
    let mut recent: Vec<_> = original
        .iter()
        .enumerate()
        .rev()
        .filter(|(_, m)| m.role == Role::Assistant)
        .filter_map(|(i, m)| {
            let text = m
                .content
                .iter()
                .filter_map(|p| match p {
                    Part::Text { text } if !text.trim().is_empty() => Some(text.trim()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join("\n");
            (!text.is_empty()).then_some((i, text))
        })
        .take(3)
        .collect();
    recent.reverse();
    let mut out: Vec<AgentMessage> = vec![];
    let mut kept = kept.into_iter().peekable();
    let mut in_run = false;
    while let Some((i, mut m)) = kept.next() {
        if !typed(&m) {
            in_run = false;
            out.push(m);
            continue;
        }
        let end = kept.peek().map_or(original.len(), |(j, _)| *j);
        if end > i + 1 {
            let responses = recent
                .iter()
                .filter(|(j, _)| i < *j && *j < end)
                .map(|(_, s)| s.as_str())
                .collect();
            if let Some(p) = notice(&original[i + 1..end], responses) {
                m.content.push(p);
            }
        }
        if in_run {
            let first = out.last_mut().unwrap();
            let n = span(first).saturating_add(span(&m));
            first
                .metadata
                .get_or_insert_with(Default::default)
                .insert("userRunSpan".into(), n.into());
            first.content.extend(m.content);
        } else {
            out.push(m);
            in_run = true;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    fn assistant(parts: Vec<Part>) -> AgentMessage {
        AgentMessage::new(Role::Assistant, parts)
    }
    #[test]
    fn merges_gaps_in_order_and_preserves_only_three_recent_responses() {
        let mut first = AgentMessage::user("first");
        first
            .metadata
            .get_or_insert_with(Default::default)
            .insert("userRunSpan".into(), 2.into());
        let original = vec![
            first,
            assistant(vec![Part::text("oldest")]),
            assistant(vec![Part::text(" two ")]),
            AgentMessage::user("next"),
            assistant(vec![Part::text("three")]),
            assistant(vec![Part::text("four")]),
        ];
        let result = merge(
            &original,
            vec![(0, original[0].clone()), (3, original[3].clone())],
        );
        assert_eq!(result.len(), 1);
        assert_eq!(span(&result[0]), 3);
        assert_eq!(result[0].id, original[0].id);
        let parts = &result[0].content;
        assert_eq!(parts.len(), 4);
        assert_eq!(parts[2], Part::text("next"));
        assert!(
            matches!(&parts[1],Part::Text{text} if text.ends_with("responses:\ntwo</SYSTEM_NOTICE>") && !text.contains("oldest"))
        );
        assert!(
            matches!(&parts[3],Part::Text{text} if text.ends_with("responses:\nthree\n---\nfour</SYSTEM_NOTICE>"))
        );
    }
    #[test]
    fn summarizes_tools_before_surviving_assistant() {
        let original = vec![
            AgentMessage::user("prompt"),
            assistant(vec![
                Part::tool_call(
                    "r",
                    "read_files",
                    json!({"files":[{"path":" a ","start_line":1,"end_line":3},{"path":"a","start_line":1,"end_line":3}]}),
                ),
                Part::tool_call("e", "editor", json!({"file_path":"b"})),
                Part::tool_call("c", "run_commands", json!({"commands":[" cargo test "]})),
            ]),
            AgentMessage::new(
                Role::Tool,
                vec![Part::tool_result(
                    "e",
                    "editor",
                    json!({"result":"+9: new\n-2: old"}),
                    None,
                )],
            ),
            assistant(vec![Part::text("done")]),
            AgentMessage::user("next"),
        ];
        let result = merge(
            &original,
            [0, 3, 4].map(|i| (i, original[i].clone())).into(),
        );
        assert_eq!(result[1..], original[3..]);
        assert_eq!(
            result[0].content[1],
            Part::text(
                "<SYSTEM_NOTICE>\nEarlier context was compacted. Summary of your actions after the request above:\nFiles read:\na:1-3\n\nFiles edited:\nb:2-9\n\nCommands ran:\ncargo test</SYSTEM_NOTICE>"
            )
        );
    }
}
