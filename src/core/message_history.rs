//! Local message history: canonical reads, paging, and search.
//!
//! Modeled on Cline's `ClineCore` (`readMessages`, `readLiveMessages`,
//! `listHistory`) and `session/search/session-history-search.ts`.
//!
//! Cline ranks with SQLite FTS5 (`bm25()`); this store is JSON files, so
//! ranking, snippets, and titles are computed on read. Scores keep FTS5's
//! convention (lower is better) but their absolute values are not comparable
//! across implementations. The local format is not Cline's storage format:
//! there is no session manifest, so workspace scoping, stored titles, and
//! provider metadata are not available yet.
use super::{RecentSession, SessionStore};
use crate::{AgentMessage, AgentMessagePart, AgentMessageRole};
use serde_json::Value;
use std::{collections::HashMap, io, time::SystemTime};

/// Cline's `normalizeHistoryLimit` default.
const DEFAULT_HISTORY_LIMIT: usize = 200;
/// Cline's `search()` default and clamp (`Math.min(Math.max(limit, 1), 200)`).
const DEFAULT_SEARCH_LIMIT: usize = 50;
const MAX_SEARCH_LIMIT: usize = 200;
/// Cline's `MAX_SEARCH_CANDIDATES` / `MAX_SESSIONS` bounds.
const MAX_SEARCH_CANDIDATES: usize = 2_000;
const MAX_SEARCH_SESSIONS: usize = 100_000;
/// Cline's `snippet(..., 24)` token window.
const SNIPPET_TOKENS: usize = 24;
/// Cline's `SESSION_SEARCH_TITLE_MAX_LENGTH` / `..._PREVIEW_MAX_LENGTH`.
const TITLE_MAX_LENGTH: usize = 240;
const PREVIEW_MAX_LENGTH: usize = 480;
/// Cline's `inferTitleFromMessages` truncation.
const INFERRED_TITLE_MAX_LENGTH: usize = 50;
/// Cline's `MAX_INDEXED_TEXT_LENGTH` per message.
const MAX_SEARCHABLE_TEXT_LENGTH: usize = 128 * 1024;
const BM25_K1: f64 = 1.2;
const BM25_B: f64 = 0.75;

/// Cline `SessionSearchInput`. A blank query matches nothing.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SessionSearchInput {
    pub query: String,
    /// Defaults to 50 and is clamped to 1–200, as in Cline.
    pub limit: Option<usize>,
}

impl SessionSearchInput {
    pub fn new(query: impl Into<String>) -> Self {
        Self {
            query: query.into(),
            limit: None,
        }
    }
}

/// Cline `SessionSearchHit`: the best-ranked message in one session. `score`
/// follows FTS5 `bm25()` (negative, lower is better). `updated_at` is the
/// publication time of the transcript, the closest local analogue of Cline's
/// `startedAt`; `title` is inferred from the first user message because the
/// local format stores no title.
#[derive(Debug, Clone, PartialEq)]
pub struct SessionSearchHit {
    pub session_id: String,
    pub document_id: String,
    pub ordinal: usize,
    pub role: String,
    pub updated_at: SystemTime,
    pub title: String,
    pub snippet: String,
    pub score: f64,
}

/// One page of canonical history (`readMessages` limited by `offset`/`limit`).
#[derive(Debug, Clone, PartialEq)]
pub struct SessionMessagePage {
    pub offset: usize,
    pub messages: Vec<AgentMessage>,
    /// Number of messages in the whole transcript, before paging.
    pub total: usize,
}

impl SessionMessagePage {
    pub fn has_more(&self) -> bool {
        self.offset + self.messages.len() < self.total
    }
}

struct Token {
    start: usize,
    end: usize,
    lower: String,
}

struct Document {
    session_id: String,
    ordinal: usize,
    role: &'static str,
    updated_at: SystemTime,
    title: String,
    text: String,
    tokens: Vec<Token>,
}

struct Ranked<'a> {
    score: f64,
    document: &'a Document,
}

fn role_name(role: AgentMessageRole) -> &'static str {
    match role {
        AgentMessageRole::User => "user",
        AgentMessageRole::Assistant => "assistant",
        AgentMessageRole::Tool => "tool",
    }
}

/// At most `max` characters, never splitting a UTF-8 code point.
fn truncate_chars(text: &str, max: usize) -> &str {
    match text.char_indices().nth(max) {
        Some((end, _)) => &text[..end],
        None => text,
    }
}

/// Cline's `compactSessionSearchText`: collapse whitespace, then elide.
fn compact_text(text: &str, max_length: usize) -> String {
    let compact = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if compact.chars().count() <= max_length {
        return compact;
    }
    format!(
        "{}…",
        truncate_chars(&compact, max_length.saturating_sub(1)).trim_end()
    )
}

fn push_text(out: &mut String, text: &str) {
    let text = text.trim();
    if text.is_empty() || out.len() >= MAX_SEARCHABLE_TEXT_LENGTH {
        return;
    }
    if !out.is_empty() {
        out.push('\n');
    }
    let remaining = MAX_SEARCHABLE_TEXT_LENGTH.saturating_sub(out.len());
    out.push_str(truncate_chars(text, remaining));
}

/// Cline's `appendSearchableText`: index text, skip binary and reasoning
/// payloads, and stop at `MAX_INDEXED_TEXT_LENGTH`.
fn push_json_text(out: &mut String, value: &Value) {
    if out.len() >= MAX_SEARCHABLE_TEXT_LENGTH {
        return;
    }
    match value {
        Value::String(text) => push_text(out, text),
        Value::Array(items) => items.iter().for_each(|item| push_json_text(out, item)),
        Value::Object(map) => {
            for (key, item) in map {
                if matches!(
                    key.as_str(),
                    "data" | "image" | "images" | "reasoning" | "thinking" | "metadata"
                ) {
                    continue;
                }
                push_json_text(out, item);
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
}

/// Cline's `messageText`: the searchable projection of one message.
fn searchable_text(message: &AgentMessage) -> String {
    let mut out = String::new();
    for part in &message.content {
        match part {
            AgentMessagePart::Text { text } => push_text(&mut out, text),
            AgentMessagePart::ToolCall(call) => {
                push_text(&mut out, &call.tool_name);
                push_json_text(&mut out, &call.input);
            }
            AgentMessagePart::ToolResult(result) => {
                push_text(&mut out, &result.tool_name);
                push_json_text(&mut out, &result.output);
            }
            // Cline skips reasoning/thinking when indexing.
            AgentMessagePart::Reasoning { .. } => {}
        }
    }
    out
}

/// Cline's `unicode61` tokenizer with `tokenchars '_-@'`, lowercased.
fn tokenize(text: &str) -> Vec<Token> {
    fn is_token_char(c: char) -> bool {
        c.is_alphanumeric() || matches!(c, '_' | '-' | '@')
    }
    let mut tokens = Vec::new();
    let mut start: Option<usize> = None;
    for (index, c) in text.char_indices() {
        if is_token_char(c) {
            start.get_or_insert(index);
        } else if let Some(begin) = start.take() {
            tokens.push(Token {
                start: begin,
                end: index,
                lower: text[begin..index].to_lowercase(),
            });
        }
    }
    if let Some(begin) = start {
        tokens.push(Token {
            start: begin,
            end: text.len(),
            lower: text[begin..].to_lowercase(),
        });
    }
    tokens
}

/// Cline's `ftsQuery`, without FTS5 phrase syntax: whitespace-separated
/// tokens, each matched as a prefix.
fn query_tokens(query: &str) -> Vec<String> {
    let mut tokens: Vec<String> = Vec::new();
    for word in query.split_whitespace() {
        for token in tokenize(word) {
            if !tokens.contains(&token.lower) {
                tokens.push(token.lower);
            }
        }
    }
    tokens
}

fn matches_query(token: &str, query: &[String]) -> bool {
    query
        .iter()
        .any(|prefix| token.starts_with(prefix.as_str()))
}

/// Cline's `inferTitleFromMessages`: the first non-empty user, then assistant,
/// line, truncated to 50 characters.
fn infer_title(messages: &[AgentMessage]) -> Option<String> {
    for role in [AgentMessageRole::User, AgentMessageRole::Assistant] {
        for message in messages.iter().filter(|message| message.role == role) {
            let text = message.text();
            let line = text.lines().next().unwrap_or_default().trim();
            if !line.is_empty() {
                return Some(truncate_chars(line, INFERRED_TITLE_MAX_LENGTH).to_owned());
            }
        }
    }
    None
}

/// Cline's `stripModeNotices`, which removes runtime notices from user text.
pub(super) fn strip_mode_notices(input: &str) -> String {
    let (open, close) = ("<mode_notice>", "</mode_notice>");
    let mut result = input.to_owned();
    while let Some(start) = result.find(open) {
        let Some(offset) = result[start + open.len()..].find(close) else {
            break;
        };
        let end = start + open.len() + offset + close.len();
        result.replace_range(start..end, "");
    }
    result
}

/// Cline's `formatSessionSearchPreview`.
fn search_preview(role: &str, text: &str) -> String {
    let text = text.trim();
    let display = if matches!(role, "user" | "session") {
        strip_mode_notices(text)
    } else {
        text.to_owned()
    };
    compact_text(&display, PREVIEW_MAX_LENGTH)
}

/// Cline's `formatSessionSearchTitle`.
fn search_title(text: &str) -> String {
    compact_text(&strip_mode_notices(text), TITLE_MAX_LENGTH)
}

/// Cline's `snippet(..., '[', ']', '…', 24)`: up to 24 tokens around the first
/// match, with matched tokens highlighted and elided edges marked.
fn snippet(document: &Document, query: &[String]) -> String {
    let Some(first) = document
        .tokens
        .iter()
        .position(|token| matches_query(&token.lower, query))
    else {
        return String::new();
    };
    let start = first.saturating_sub(SNIPPET_TOKENS / 2);
    let end = (start + SNIPPET_TOKENS).min(document.tokens.len());
    let mut out = String::new();
    if start > 0 {
        out.push('…');
    }
    let mut cursor = document.tokens[start].start;
    for token in &document.tokens[start..end] {
        out.push_str(&document.text[cursor..token.start]);
        let raw = &document.text[token.start..token.end];
        if matches_query(&token.lower, query) {
            out.push('[');
            out.push_str(raw);
            out.push(']');
        } else {
            out.push_str(raw);
        }
        cursor = token.end;
    }
    if end < document.tokens.len() {
        out.push('…');
    }
    out
}

impl SessionStore {
    /// Cline `readMessages`: the canonical history used for replay. A missing
    /// session reads as empty, as in Cline; a malformed local file is an error
    /// rather than an empty session.
    pub fn read_messages(&self, id: &str) -> io::Result<Vec<AgentMessage>> {
        match self.load(id) {
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(Vec::new()),
            loaded => loaded,
        }
    }

    /// One page of canonical history. An `offset` past the end reads as empty.
    pub fn read_message_page(
        &self,
        id: &str,
        offset: usize,
        limit: usize,
    ) -> io::Result<SessionMessagePage> {
        let messages = self.read_messages(id)?;
        let total = messages.len();
        Ok(SessionMessagePage {
            offset,
            messages: messages.into_iter().skip(offset).take(limit).collect(),
            total,
        })
    }

    /// Cline `listHistory`: most recently saved sessions first, defaulting to
    /// 200 rows.
    pub fn list_history(&self, limit: Option<usize>) -> io::Result<Vec<RecentSession>> {
        self.list_recent(limit.unwrap_or(DEFAULT_HISTORY_LIMIT))
    }

    /// Cline `SessionHistorySearchService::search` over the stored transcripts.
    /// Unreadable sessions are skipped, as in Cline's indexer. Each session
    /// contributes at most one hit, so chatty sessions cannot crowd the list.
    pub fn search_messages(&self, input: &SessionSearchInput) -> io::Result<Vec<SessionSearchHit>> {
        let query = query_tokens(&input.query);
        if query.is_empty() {
            return Ok(Vec::new());
        }
        let limit = input
            .limit
            .unwrap_or(DEFAULT_SEARCH_LIMIT)
            .clamp(1, MAX_SEARCH_LIMIT);
        let candidate_limit = (limit * 20).clamp(200, MAX_SEARCH_CANDIDATES);
        let documents = self.index_documents()?;
        Ok(rank(&documents, &query, candidate_limit)
            .into_iter()
            .take(limit)
            .map(|hit| SessionSearchHit {
                document_id: format!("{}:{}", hit.document.session_id, hit.document.ordinal),
                session_id: hit.document.session_id.clone(),
                ordinal: hit.document.ordinal,
                role: hit.document.role.to_owned(),
                updated_at: hit.document.updated_at,
                title: hit.document.title.clone(),
                snippet: search_preview(hit.document.role, &snippet(hit.document, &query)),
                score: hit.score,
            })
            .collect())
    }

    /// Local equivalent of Cline's derived FTS index: every non-empty message
    /// of every session, read on demand.
    fn index_documents(&self) -> io::Result<Vec<Document>> {
        let mut documents = Vec::new();
        for recent in self.list_recent(MAX_SEARCH_SESSIONS)? {
            let Ok(messages) = self.read_messages(&recent.id) else {
                continue;
            };
            if messages.is_empty() {
                continue;
            }
            let title = search_title(&infer_title(&messages).unwrap_or_else(|| recent.id.clone()));
            for (ordinal, message) in messages.iter().enumerate() {
                let text = searchable_text(message);
                let tokens = tokenize(&text);
                if tokens.is_empty() {
                    continue;
                }
                documents.push(Document {
                    session_id: recent.id.clone(),
                    ordinal,
                    role: role_name(message.role),
                    updated_at: recent.updated_at,
                    title: title.clone(),
                    text,
                    tokens,
                });
            }
        }
        Ok(documents)
    }
}

/// Cline's `bm25()` ranking followed by per-session deduplication. Documents
/// are ordered by score (lower is better), then by publication time, and only
/// the best-ranked document of each session survives.
fn rank<'a>(
    documents: &'a [Document],
    query: &[String],
    candidate_limit: usize,
) -> Vec<Ranked<'a>> {
    let total = documents.len() as f64;
    if total == 0.0 {
        return Vec::new();
    }
    let average_length = documents.iter().map(|doc| doc.tokens.len()).sum::<usize>() as f64 / total;
    let idf: Vec<f64> = query
        .iter()
        .map(|token| {
            let frequency = documents
                .iter()
                .filter(|doc| {
                    doc.tokens
                        .iter()
                        .any(|t| t.lower.starts_with(token.as_str()))
                })
                .count() as f64;
            // BM25+ keeps single-document terms from scoring negatively, and the
            // sign is flipped to match FTS5, where lower is better.
            (1.0 + (total - frequency + 0.5) / (frequency + 0.5)).ln()
        })
        .collect();
    let mut candidates: Vec<Ranked<'a>> = documents
        .iter()
        .filter_map(|document| {
            let length = document.tokens.len() as f64;
            let mut score = 0.0;
            let mut matched = false;
            for (token, idf) in query.iter().zip(&idf) {
                let frequency = document
                    .tokens
                    .iter()
                    .filter(|t| t.lower.starts_with(token.as_str()))
                    .count() as f64;
                if frequency == 0.0 {
                    continue;
                }
                matched = true;
                score += idf * (frequency * (BM25_K1 + 1.0))
                    / (frequency + BM25_K1 * (1.0 - BM25_B + BM25_B * length / average_length));
            }
            matched.then_some(Ranked {
                score: -score,
                document,
            })
        })
        .collect();
    candidates.sort_by(|left, right| {
        left.score
            .total_cmp(&right.score)
            .then_with(|| right.document.updated_at.cmp(&left.document.updated_at))
    });
    candidates.truncate(candidate_limit);
    let mut best: HashMap<&str, usize> = HashMap::new();
    for (index, candidate) in candidates.iter().enumerate() {
        let session = candidate.document.session_id.as_str();
        match best.get(session) {
            Some(&current) => {
                let current = &candidates[current];
                if (candidate.score, candidate.document.ordinal)
                    < (current.score, current.document.ordinal)
                {
                    best.insert(session, index);
                }
            }
            None => {
                best.insert(session, index);
            }
        }
    }
    let mut hits: Vec<Ranked<'a>> = best
        .into_values()
        .map(|index| Ranked {
            score: candidates[index].score,
            document: candidates[index].document,
        })
        .collect();
    hits.sort_by(|left, right| {
        left.score
            .total_cmp(&right.score)
            .then_with(|| right.document.updated_at.cmp(&left.document.updated_at))
    });
    hits
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AgentMessagePart, AgentMessageRole};
    use std::fs;

    fn assistant(text: &str) -> AgentMessage {
        AgentMessage::new(
            AgentMessageRole::Assistant,
            vec![AgentMessagePart::text(text)],
        )
    }

    fn store_with(root: &std::path::Path, id: &str, messages: &[AgentMessage]) -> SessionStore {
        let store = SessionStore::new(root);
        store.save(id, messages).unwrap();
        store
    }

    #[test]
    fn missing_sessions_read_as_empty_but_invalid_ids_fail() {
        let dir = tempfile::tempdir().unwrap();
        let store = SessionStore::new(dir.path());
        assert!(store.read_messages("absent").unwrap().is_empty());
        assert_eq!(
            store.read_messages("../escape").unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
        fs::write(dir.path().join("session-broken.json"), "{not json").unwrap();
        assert_eq!(
            store.read_messages("broken").unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
    }

    #[test]
    fn pages_walk_the_canonical_transcript_once() {
        let dir = tempfile::tempdir().unwrap();
        let messages: Vec<_> = (0..5)
            .map(|index| AgentMessage::user(index.to_string()))
            .collect();
        let store = store_with(dir.path(), "chat", &messages);
        let first = store.read_message_page("chat", 0, 2).unwrap();
        assert_eq!(first.total, 5);
        assert_eq!(first.messages, messages[..2]);
        assert!(first.has_more());
        let last = store.read_message_page("chat", 4, 2).unwrap();
        assert_eq!(last.messages, messages[4..]);
        assert!(!last.has_more());
        let past_end = store.read_message_page("chat", 9, 2).unwrap();
        assert_eq!(past_end.total, 5);
        assert!(past_end.messages.is_empty());
        assert!(
            store
                .read_message_page("absent", 0, 2)
                .unwrap()
                .messages
                .is_empty()
        );
    }

    #[test]
    fn search_returns_one_highlighted_hit_per_session() {
        let dir = tempfile::tempdir().unwrap();
        let store = SessionStore::new(dir.path());
        store
            .save(
                "alpha",
                &[
                    AgentMessage::user("tolong baca read_files di src"),
                    assistant("done"),
                ],
            )
            .unwrap();
        store
            .save(
                "beta",
                &[
                    AgentMessage::user("halo"),
                    assistant("read read read"),
                    assistant("read_files"),
                ],
            )
            .unwrap();
        let hits = store
            .search_messages(&SessionSearchInput::new("read"))
            .unwrap();
        assert_eq!(hits.len(), 2, "one hit per session");
        assert_eq!(hits[0].session_id, "beta", "chatty session ranks first");
        assert_eq!(hits[0].role, "assistant");
        assert!(hits[0].score < 0.0);
        assert_eq!(hits[0].document_id, "beta:1");
        assert_eq!(hits[0].title, "halo");
        assert_eq!(hits[1].session_id, "alpha");
        assert_eq!(hits[1].snippet, "tolong baca [read_files] di src");
        assert_eq!(hits[1].ordinal, 0);
    }

    #[test]
    fn search_matches_prefixes_and_elides_long_messages() {
        let dir = tempfile::tempdir().unwrap();
        let long = (0..40)
            .map(|index| format!("w{index}"))
            .collect::<Vec<_>>()
            .join(" ");
        let store = store_with(
            dir.path(),
            "long",
            &[
                AgentMessage::user("a"),
                assistant(&format!("{long} needle tail")),
            ],
        );
        let hits = store
            .search_messages(&SessionSearchInput::new("needle"))
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert!(hits[0].snippet.starts_with('…'), "{}", hits[0].snippet);
        assert!(hits[0].snippet.contains("[needle]"));
        assert!(!hits[0].snippet.ends_with('…'), "{}", hits[0].snippet);
        let prefix = store
            .search_messages(&SessionSearchInput::new("need"))
            .unwrap();
        assert_eq!(prefix[0].snippet, hits[0].snippet);
    }

    #[test]
    fn search_skips_reasoning_and_binary_payloads() {
        let dir = tempfile::tempdir().unwrap();
        let message = AgentMessage::new(
            AgentMessageRole::Tool,
            vec![
                AgentMessagePart::Reasoning {
                    text: "secret-plan".into(),
                    redacted: None,
                    metadata: None,
                },
                AgentMessagePart::text("visible-result"),
            ],
        );
        let store = store_with(dir.path(), "reasoning", std::slice::from_ref(&message));
        assert!(
            store
                .search_messages(&SessionSearchInput::new("secret"))
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            store
                .search_messages(&SessionSearchInput::new("visible"))
                .unwrap()[0]
                .role,
            "tool"
        );
    }

    #[test]
    fn blank_queries_and_limit_clamping() {
        let dir = tempfile::tempdir().unwrap();
        let store = store_with(dir.path(), "chat", &[AgentMessage::user("alpha beta")]);
        assert!(
            store
                .search_messages(&SessionSearchInput::new("   "))
                .unwrap()
                .is_empty()
        );
        assert!(
            store
                .search_messages(&SessionSearchInput::new("gamma"))
                .unwrap()
                .is_empty()
        );
        let clamped = store
            .search_messages(&SessionSearchInput {
                query: "alpha".into(),
                limit: Some(0),
            })
            .unwrap();
        assert_eq!(clamped.len(), 1, "limit is clamped to at least one");
    }

    #[test]
    fn history_defaults_to_most_recently_saved_sessions() {
        let dir = tempfile::tempdir().unwrap();
        let store = SessionStore::new(dir.path());
        store.create("a").unwrap();
        store.create("z").unwrap();
        fs::File::options()
            .write(true)
            .open(dir.path().join("session-a.json"))
            .unwrap()
            .set_modified(SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(10))
            .unwrap();
        let history = store.list_history(None).unwrap();
        assert_eq!(
            history
                .iter()
                .map(|row| row.id.as_str())
                .collect::<Vec<_>>(),
            ["z", "a"]
        );
        assert!(store.list_history(Some(0)).unwrap().is_empty());
    }
}
