//! Cline freeform patches. File loading and EOL conversion belong to the executor.
use std::collections::HashSet;

#[derive(Debug)]
pub(crate) enum PatchAction {
    Add {
        path: String,
        content: String,
    },
    Delete {
        path: String,
    },
    Update {
        path: String,
        move_to: Option<String>,
        hunks: Vec<Hunk>,
    },
}

#[derive(Default, Debug)]
pub(crate) struct Hunk {
    anchor: Option<String>,
    lines: Vec<(char, String)>,
    eof: bool,
}

pub(crate) fn parse_patch(input: &str) -> Result<Vec<PatchAction>, String> {
    let lines: Vec<_> = input
        .split('\n')
        .map(|s| s.strip_suffix('\r').unwrap_or(s))
        .collect();
    let begin = lines.iter().position(|s| s.starts_with("*** Begin Patch"));
    let end = lines.iter().rposition(|s| s.starts_with("*** End Patch"));
    let mut body =
        match (begin, end) {
            (Some(b), Some(e)) if b < e => &lines[b + 1..e],
            (None, None) => {
                let wrapper = |s: &str| {
                    s.is_empty()
                        || ["%%bash", "apply_patch", "EOF", "```"]
                            .iter()
                            .any(|p| s.starts_with(p))
                };
                let mut slice = &lines[..];
                while slice.first().is_some_and(|s| wrapper(s)) {
                    slice = &slice[1..];
                }
                while slice.last().is_some_and(|s| wrapper(s)) {
                    slice = &slice[..slice.len() - 1];
                }
                slice
            }
            _ => return Err(
                "Invalid patch text - incomplete sentinels. Try breaking it into smaller patches."
                    .into(),
            ),
        };
    let mut seen = HashSet::new();
    let mut actions = vec![];
    while let Some((&header, rest)) = body.split_first() {
        let (op, path) = [
            ("add", "*** Add File: "),
            ("delete", "*** Delete File: "),
            ("update", "*** Update File: "),
        ]
        .iter()
        .find_map(|(op, p)| header.strip_prefix(p).map(|s| (*op, s.trim())))
        .ok_or_else(|| format!("Unknown line while parsing: {header}"))?;
        if !seen.insert(path) {
            return Err(format!("Duplicate {op} for file: {path}"));
        }
        body = rest;
        let path = path.to_owned();
        actions.push(match op {
            "delete" => PatchAction::Delete { path },
            "add" => {
                let mut contents = vec![];
                while let Some((&line, rest)) = body.split_first() {
                    if line.starts_with("***") {
                        break;
                    };
                    contents.push(
                        line.strip_prefix('+').ok_or_else(|| {
                            format!("Invalid Add File line (missing '+'): {line}")
                        })?,
                    );
                    body = rest;
                }
                PatchAction::Add {
                    path,
                    content: contents.join("\n"),
                }
            }
            _ => {
                let move_to = body
                    .first()
                    .and_then(|s| s.strip_prefix("*** Move to: "))
                    .map(|s| s.trim().to_owned());
                if move_to.is_some() {
                    body = &body[1..];
                }
                let mut hunks = vec![];
                while let Some(&line) = body.first() {
                    if line.starts_with("***") {
                        break;
                    }
                    let mut h = Hunk::default();
                    if line == "@@" || line.starts_with("@@ ") {
                        h.anchor = line.strip_prefix("@@ ").map(|s| s.trim().to_owned());
                        body = &body[1..];
                    } else if line.starts_with("@@") || !hunks.is_empty() {
                        return Err(format!("Invalid Line:\n{line}"));
                    }
                    while let Some((&s, rest)) = body.split_first() {
                        if s.starts_with("@@") || s.starts_with("***") {
                            break;
                        }
                        if s.is_empty() {
                            return Err("Invalid empty patch line".into());
                        }
                        let (kind, text) = match s.as_bytes()[0] {
                            b'+' | b'-' | b' ' => (s.as_bytes()[0] as char, &s[1..]),
                            _ => (' ', s),
                        };
                        h.lines.push((kind, text.to_owned()));
                        body = rest;
                    }
                    h.eof = body.first() == Some(&"*** End of File");
                    if h.eof {
                        body = &body[1..];
                    }
                    hunks.push(h);
                }
                PatchAction::Update {
                    path,
                    move_to,
                    hunks,
                }
            }
        });
    }
    Ok(actions)
}
fn canonical(s: &str) -> String {
    icu_normalizer::ComposingNormalizer::new_nfc()
        .normalize(s)
        .chars()
        .map(|c| match c {
            '‐' | '‑' | '‒' | '–' | '—' | '−' => '-',
            '“' | '”' | '„' | '«' | '»' => '"',
            '‘' | '’' | '‛' => '\'',
            '\u{a0}' | '\u{202f}' => ' ',
            _ => c,
        })
        .collect::<String>()
        .replace("\\`", "`")
        .replace("\\'", "'")
        .replace("\\\"", "\"")
}

// Rolling-row Levenshtein, over UTF-16 units like the reference implementation.
fn similarity(a: &str, b: &str) -> f64 {
    let a: Vec<_> = a.encode_utf16().collect();
    let b: Vec<_> = b.encode_utf16().collect();
    let n = a.len().max(b.len());
    if n == 0 {
        return 1.;
    }
    let mut row: Vec<_> = (0..=b.len()).collect();
    for (i, x) in a.iter().enumerate() {
        let mut prev = row[0];
        row[0] = i + 1;
        for (j, y) in b.iter().enumerate() {
            let old = row[j + 1];
            row[j + 1] = (prev + usize::from(x != y)).min(old.min(row[j]) + 1);
            prev = old;
        }
    }
    1. - row[b.len()] as f64 / n as f64
}

fn find(lines: &[&str], ctx: &[&str], start: usize, eof: bool) -> (Option<(usize, usize)>, f64) {
    if ctx.is_empty() {
        return (Some((start, 0)), 1.);
    }
    // Avoid unbounded quadratic work when a generated hunk does not match.
    // Exhaustion disables approximate matches, never the exact/trimmed passes.
    let mut cells_left: usize = 16_000_000;
    let mut best: f64 = 0.;
    let Some(last) = lines.len().checked_sub(ctx.len()) else {
        return (None, 0.);
    };
    let mut search = |first: usize, best: &mut f64| {
        for pass in 0..4 {
            let norm = |s: &str| {
                canonical(match pass {
                    1 => s.trim_end(),
                    2 => s.trim(),
                    _ => s,
                })
            };
            let target: Vec<_> = ctx.iter().map(|s| norm(s)).collect();
            let joined = target.join("\n");
            for i in first..=last {
                let segment = &lines[i..i + ctx.len()];
                if pass < 3 {
                    if segment.iter().zip(&target).all(|(s, t)| norm(s) == *t) {
                        return Some((i, [0, 1, 100, 1000][pass]));
                    }
                } else {
                    let candidate = canonical(&segment.join("\n"));
                    let cost = candidate.len().max(1).saturating_mul(joined.len().max(1));
                    if cost > cells_left {
                        continue;
                    }
                    cells_left -= cost;
                    let score = similarity(&candidate, &joined);
                    *best = best.max(score);
                    if score >= 0.66 {
                        return Some((i, [0, 1, 100, 1000][pass]));
                    }
                }
            }
        }
        None
    };
    if eof
        && last >= start
        && let Some(i) = search(last, &mut best)
    {
        return (Some(i), best);
    }
    (
        search(start, &mut best).map(|(i, f)| (i, f + if eof { 10000 } else { 0 })),
        best,
    )
}

pub(crate) fn apply_hunks(
    original: &str,
    hunks: &[Hunk],
    path: &str,
) -> Result<(String, usize), String> {
    let lines: Vec<_> = original.split('\n').collect();
    let mut out = vec![];
    let mut pos = 0;
    let mut fuzz = 0;
    let mut failures = vec![];
    for (idx, h) in hunks.iter().enumerate() {
        let mut start = pos;
        if let Some(anchor) = &h.anchor
            && !anchor.is_empty()
        {
            let a = canonical(anchor);
            if let Some(i) = lines[start..].iter().position(|s| canonical(s.trim()) == a) {
                fuzz += usize::from(canonical(lines[start + i]) != a);
                start += i + 1;
            }
        }
        let ctx: Vec<_> = h
            .lines
            .iter()
            .filter(|(k, _)| *k != '+')
            .map(|(_, s)| s.as_str())
            .collect();
        let (at, score) = find(&lines, &ctx, start, h.eof);
        let Some((at, extra)) = at else {
            let evidence = ctx.join("\n");
            let excerpt: String = evidence.chars().take(200).collect();
            let suffix = if excerpt.len() < evidence.len() {
                "..."
            } else {
                ""
            };
            let number = idx + 1;
            failures.push(format!("{path}: hunk {number}: Could not find matching context (similarity: {score:.2}). Chunk skipped.\nContext:\n{excerpt}{suffix}"));
            continue;
        };
        fuzz += extra;
        out.extend_from_slice(&lines[pos..at]);
        pos = at;
        for (k, s) in &h.lines {
            match k {
                ' ' => {
                    out.push(lines[pos]);
                    pos += 1;
                }
                '-' => pos += 1,
                _ => out.push(s),
            }
        }
    }
    if !failures.is_empty() {
        let n = failures.len();
        return Err(format!(
            "Patch could not be applied because {n} hunk{} did not match the current file content.\n{}",
            if n == 1 { "" } else { "s" },
            failures.join("\n")
        ));
    }
    out.extend_from_slice(&lines[pos..]);
    Ok((out.join("\n"), fuzz))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn update(src: &str, body: &str) -> Result<(String, usize), String> {
        let mut actions = parse_patch(&format!("*** Update File: x\n{body}"))?;
        let PatchAction::Update { hunks, .. } = actions.remove(0) else {
            panic!()
        };
        apply_hunks(src, &hunks, "x")
    }
    #[test]
    fn wrapped_crlf_patch() {
        let actions=parse_patch("%%bash\r\n*** Begin Patch\r\n*** Add File: x\r\n+EOF\r\n+\r\n*** Delete File: y\r\n*** Update File: z\r\n*** Move to: w\r\n*** End Patch   \r\nEOF").unwrap();
        assert!(
            matches!(&actions[..],[PatchAction::Add{path,content},PatchAction::Delete{path:y},PatchAction::Update{path:z,move_to:Some(w),..}] if path=="x" && content=="EOF\n" && y=="y" && z=="z" && w=="w")
        );
    }
    #[test]
    fn malformed_inputs() {
        for s in [
            "*** Begin Patch",
            "*** Add File: x\nnot prefixed",
            "*** Update File: x\n@@bad",
            "*** Delete File: x\n*** Add File: x",
        ] {
            assert!(parse_patch(s).is_err(), "{s}");
        }
    }
    #[test]
    fn matching_preserves_original_context() {
        assert_eq!(
            update("a\n  sec\n  –\nold\nz\n", "@@ sec\n -\n-old\n+new").unwrap(),
            ("a\n  sec\n  –\nnew\nz\n".into(), 101)
        );
    }
    #[test]
    fn fuzzy_and_exact_precedence() {
        assert_eq!(
            update("wordx\nwords", "@@\n-words\n+yes").unwrap(),
            ("wordx\nyes".into(), 0)
        );
        assert_eq!(
            update("wordx", "@@\n-words\n+yes").unwrap(),
            ("yes".into(), 1000)
        );
    }
    #[test]
    fn eof_and_mismatch() {
        assert_eq!(
            update("a\na", "@@\n-a\n+x\n*** End of File").unwrap(),
            ("a\nx".into(), 0)
        );
        assert!(
            update("a\nb", "@@\n-a\n+x\n@@\n-absent")
                .unwrap_err()
                .contains("x: hunk 2: Could not find matching context")
        );
    }
}
