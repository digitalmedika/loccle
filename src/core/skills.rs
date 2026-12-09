//! Opt-in `skills` host tool and `SKILL.md` discovery/parsing
//! (equivalent to `createSkillsTool`, `user-instruction-config-loader`,
//! `user-instruction-plugin`, `agent-skill`, and `skill-root` in `@cline/core`).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use async_trait::async_trait;
use icu_normalizer::ComposingNormalizerBorrowed;
use regex::Regex;
use serde::Deserialize;
use serde_json::{Map, Value, json};

use crate::{AgentTool, AgentToolContext, AgentToolDefinition, ToolError};

const SKILL_FILE_NAME: &str = "SKILL.md";
const MANAGED_PLUGIN_MANIFEST_FILE_NAME: &str = "managed.json";
const AGENT_PLUGIN_MANIFEST_FILE_NAME: &str = "plugin.json";

const DEFAULT_SKILLS_TIMEOUT_MS: u64 = 15_000;
const MAX_AGENT_SKILL_NAME_LENGTH: usize = 64;
const MAX_AGENT_SKILL_DESCRIPTION_LENGTH: usize = 1024;
const MAX_AGENT_SKILL_COMPATIBILITY_LENGTH: usize = 500;

const AGENT_SKILL_FIELDS: &[&str] = &[
    "name",
    "description",
    "license",
    "compatibility",
    "metadata",
    "allowed-tools",
];

pub const SKILLS_BASE_DESCRIPTION: &str = concat!(
    "Execute a skill within the main conversation. ",
    "When users ask you to perform tasks, check if any available skills match. ",
    "When users reference a slash command, invoke it with this tool. ",
    "Input: `skill` (required) and optional `args`. Example: `skill: \"pdf\"`, `skill: \"commit\", args: \"-m \\\"Fix bug\\\"\"`, `skill: \"review-pr\", args: \"123\"`, `skill: \"ms-office-suite:pdf\"`. ",
    "When a skill matches the user's request, invoking this tool is a blocking requirement before any other response. ",
    "Resolve paths referenced by the loaded skill relative to its <skill-root>. ",
    "Never mention a skill without invoking this tool."
);

// =============================================================================
// Public Data Types
// =============================================================================

/// Origin metadata for a skill contributed by an Agent Plugin (`plugin.json`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentPluginSkillSource {
    pub plugin_name: String,
    pub plugin_root: PathBuf,
}

/// Parsed configuration of a single `SKILL.md` file
/// (equivalent to `SkillConfig` in `@cline/core`).
#[derive(Debug, Clone, PartialEq)]
pub struct SkillConfig {
    pub name: String,
    pub description: Option<String>,
    pub disabled: bool,
    pub instructions: String,
    pub frontmatter: Map<String, Value>,
    pub source: Option<AgentPluginSkillSource>,
}

/// Strict Agent Skills specification metadata (`agent-skill.ts`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentSkillMetadata {
    pub name: String,
    pub description: String,
    pub license: Option<String>,
    pub compatibility: Option<String>,
    pub metadata: Option<BTreeMap<String, String>>,
    pub allowed_tools: Option<String>,
}

/// Parsed strict Agent Plugin skill document (`parseAgentSkillMarkdown` in `@cline/core`).
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedAgentSkill {
    pub metadata: AgentSkillMetadata,
    pub instructions: String,
    pub frontmatter: Map<String, Value>,
}

/// Resolved skill record indexed by its canonical lowercase ID (`<name>` or `<plugin>:<name>`).
#[derive(Debug, Clone, PartialEq)]
pub struct ConfiguredSkill {
    pub id: String,
    pub name: String,
    pub description: Option<String>,
    pub disabled: bool,
    pub file_path: PathBuf,
    pub skill: SkillConfig,
}

impl ConfiguredSkill {
    /// Construct a [`ConfiguredSkill`] directly (useful for programmatic/in-memory skills).
    pub fn new(
        name: impl Into<String>,
        description: Option<String>,
        instructions: impl Into<String>,
        file_path: impl Into<PathBuf>,
    ) -> Self {
        let name_str = name.into().trim().to_string();
        let desc = description
            .map(|d| d.trim().to_string())
            .filter(|d| !d.is_empty());
        let skill = SkillConfig {
            name: name_str.clone(),
            description: desc.clone(),
            disabled: false,
            instructions: instructions.into().trim().to_string(),
            frontmatter: Map::new(),
            source: None,
        };
        let id = normalize_skill_name(&name_str);
        Self {
            id,
            name: name_str,
            description: desc,
            disabled: false,
            file_path: file_path.into(),
            skill,
        }
    }

    pub fn with_disabled(mut self, disabled: bool) -> Self {
        self.disabled = disabled;
        self.skill.disabled = disabled;
        self
    }

    pub fn with_plugin_namespace(
        mut self,
        plugin_name: impl Into<String>,
        plugin_root: impl Into<PathBuf>,
    ) -> Self {
        let plugin_name = plugin_name.into();
        let id = format!(
            "{}:{}",
            normalize_skill_name(&plugin_name),
            normalize_skill_name(&self.name)
        );
        self.id = id;
        self.skill.source = Some(AgentPluginSkillSource {
            plugin_name,
            plugin_root: plugin_root.into(),
        });
        self
    }
}

/// Configuration options for [`skills_tool_with_options`].
#[derive(Debug, Clone)]
pub struct SkillsOptions {
    /// Explicit list of skill directories to scan. When `Some`, overrides default search paths.
    pub directories: Option<Vec<PathBuf>>,
    /// Workspace root directory. When `None`, falls back to `AgentToolContext::cwd` (or `current_dir`).
    pub workspace_path: Option<PathBuf>,
    /// Whether to include global user skill directories (`~/.cline/skills`, `~/.agents/skills`)
    /// when `directories` is `None`. Defaults to `true`.
    pub include_global_dirs: bool,
    /// Whether to discover Agent Plugin skills (`plugin.json` + `skills/<name>/SKILL.md`).
    /// Defaults to `true`.
    pub include_plugin_skills: bool,
    /// Explicit Agent Plugin package roots (directories containing `plugin.json`).
    pub plugin_paths: Vec<PathBuf>,
    /// Optional allowlist of skill names or IDs (matches full ID, name, or bare `:suffix`).
    pub allowed_skill_names: Option<Vec<String>>,
    /// Additional programmatic skills merged after filesystem discovery.
    pub skills: Vec<ConfiguredSkill>,
    /// Execution timeout (`15s` by default, matching Cline).
    pub timeout: Duration,
}

impl Default for SkillsOptions {
    fn default() -> Self {
        Self {
            directories: None,
            workspace_path: None,
            include_global_dirs: true,
            include_plugin_skills: true,
            plugin_paths: Vec::new(),
            allowed_skill_names: None,
            skills: Vec::new(),
            timeout: Duration::from_millis(DEFAULT_SKILLS_TIMEOUT_MS),
        }
    }
}

// =============================================================================
// Tool Implementation (`SkillsTool`)
// =============================================================================

#[derive(Debug, Deserialize)]
struct SkillsInput {
    skill: String,
    #[serde(default)]
    args: Option<String>,
}

/// Opt-in `skills` host tool (equivalent to `createSkillsTool` in `@cline/core`).
///
/// Recomputes its `Available skills:` summary dynamically from the configured skill
/// directories and programmatic skills whenever `Agent` builds a model request.
#[derive(Clone)]
pub struct SkillsTool {
    options: SkillsOptions,
    running_skills: Arc<Mutex<HashSet<String>>>,
}

impl SkillsTool {
    pub fn new(options: SkillsOptions) -> Self {
        Self {
            options,
            running_skills: Arc::new(Mutex::new(HashSet::new())),
        }
    }

    pub fn arced(self) -> Arc<dyn AgentTool> {
        Arc::new(self)
    }

    fn effective_options(&self, ctx_cwd: Option<&Path>) -> SkillsOptions {
        let mut opts = self.options.clone();
        if opts.workspace_path.is_none() {
            opts.workspace_path = ctx_cwd
                .map(Path::to_path_buf)
                .or_else(|| std::env::current_dir().ok());
        }
        opts
    }

    fn build_description(&self, ctx_cwd: Option<&Path>) -> String {
        let opts = self.effective_options(ctx_cwd);
        let configured = discover_configured_skills(&opts);
        format_skills_tool_description(&configured)
    }
}

impl From<SkillsTool> for Arc<dyn AgentTool> {
    fn from(tool: SkillsTool) -> Self {
        Arc::new(tool)
    }
}

#[async_trait]
impl AgentTool for SkillsTool {
    fn definition(&self) -> AgentToolDefinition {
        let schema = json!({
            "type": "object",
            "properties": {
                "skill": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Name of the skill to execute."
                },
                "args": {
                    "type": ["string", "null"],
                    "description": "Arguments for the skill; use null when omitted"
                }
            },
            "required": ["skill"]
        });
        AgentToolDefinition::new("skills", self.build_description(None), schema)
    }

    fn description_for_cwd(&self, cwd: Option<&Path>) -> String {
        self.build_description(cwd)
    }

    fn name(&self) -> &str {
        "skills"
    }

    fn timeout(&self) -> Option<Duration> {
        Some(self.options.timeout)
    }

    fn retryable(&self) -> bool {
        false
    }

    fn max_retries(&self) -> u32 {
        0
    }

    async fn execute(&self, input: Value, context: AgentToolContext) -> Result<Value, ToolError> {
        let parsed: SkillsInput = serde_json::from_value(input)
            .map_err(|e| ToolError::new(format!("Invalid arguments for tool 'skills': {e}")))?;

        // Match Cline's `SkillsInputSchema` (`skill: z.string().min(1)`).
        if parsed.skill.is_empty() {
            return Err(ToolError::new(
                "Invalid arguments for tool 'skills': 'skill' must be a non-empty string",
            ));
        }

        let opts = self.effective_options(context.cwd.as_deref());
        let configured = discover_configured_skills(&opts);
        let args = parsed.args.as_deref().filter(|s| !s.is_empty());

        let resolved = match resolve_skill_record(&configured, &parsed.skill) {
            Ok(skill) => skill,
            Err(diagnostic) => return Ok(Value::String(diagnostic)),
        };

        {
            let mut active = self.running_skills.lock().unwrap();
            if !active.insert(resolved.id.clone()) {
                return Ok(Value::String(format!(
                    "Skill \"{}\" is already running.",
                    resolved.skill.name
                )));
            }
        }

        struct RunningGuard<'a> {
            set: &'a Mutex<HashSet<String>>,
            id: String,
        }
        impl Drop for RunningGuard<'_> {
            fn drop(&mut self) {
                self.set.lock().unwrap().remove(&self.id);
            }
        }
        let _guard = RunningGuard {
            set: &self.running_skills,
            id: resolved.id.clone(),
        };

        let output = format_skill_invocation(&resolved.skill, &resolved.file_path, args);
        Ok(Value::String(output))
    }
}

/// Create Cline's `skills` host tool with default discovery options.
pub fn skills_tool() -> SkillsTool {
    SkillsTool::new(SkillsOptions::default())
}

/// Create Cline's `skills` host tool scoped to a specific workspace root.
pub fn skills_tool_for_workspace(workspace_path: impl Into<PathBuf>) -> SkillsTool {
    SkillsTool::new(SkillsOptions {
        workspace_path: Some(workspace_path.into()),
        ..Default::default()
    })
}

/// Create Cline's `skills` host tool with custom [`SkillsOptions`].
pub fn skills_tool_with_options(options: SkillsOptions) -> SkillsTool {
    SkillsTool::new(options)
}

// =============================================================================
// Formatting & Resolution Helpers (matching `skill-root.ts` & `user-instruction-plugin.ts`)
// =============================================================================

/// Format `<skill-root>...</skill-root>` with XML-escaped parent directory path
/// (equivalent to `formatSkillRoot` in `@cline/core`).
pub fn format_skill_root(file_path: &Path) -> String {
    let dir = file_path.parent().unwrap_or_else(|| Path::new("."));
    let escaped = dir
        .to_string_lossy()
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;");
    format!("<skill-root>{escaped}</skill-root>")
}

/// Strip `<skill-root>...</skill-root>` tags from text (equivalent to `stripSkillRoots` in `@cline/core`).
pub fn strip_skill_roots(text: &str) -> String {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"<skill-root>[^<]*</skill-root>").unwrap());
    re.replace_all(text, "").into_owned()
}

/// Format a skill invocation payload into Cline's canonical XML block
/// (equivalent to `formatSkillInvocation` in `@cline/core`).
pub fn format_skill_invocation(
    skill: &SkillConfig,
    file_path: &Path,
    args: Option<&str>,
) -> String {
    let args_tag = args
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| format!("\n<command-args>{s}</command-args>"))
        .unwrap_or_default();
    let skill_root = format_skill_root(file_path);
    let description_prefix = skill
        .description
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|d| format!("Description: {d}\n\n"))
        .unwrap_or_default();

    format!(
        "<command-name>{}</command-name>{args_tag}\n{skill_root}\n<command-instructions>\n{description_prefix}{}\n</command-instructions>",
        skill.name, skill.instructions
    )
}

pub(crate) fn format_skills_tool_description(configured: &[ConfiguredSkill]) -> String {
    let lines: Vec<String> = configured
        .iter()
        .filter(|s| !s.disabled)
        .map(|s| {
            let display_name = if s.id.contains(':') { &s.id } else { &s.name };
            let summary = s
                .description
                .as_deref()
                .map(|d| d.split_whitespace().collect::<Vec<_>>().join(" "))
                .filter(|d| !d.is_empty());
            match summary {
                Some(desc) => format!("- {display_name}: {desc}"),
                None => format!("- {display_name}"),
            }
        })
        .collect();

    if lines.is_empty() {
        SKILLS_BASE_DESCRIPTION.to_string()
    } else {
        format!(
            "{SKILLS_BASE_DESCRIPTION}\n\nAvailable skills:\n{}",
            lines.join("\n")
        )
    }
}

fn normalize_skill_name(name: &str) -> String {
    name.trim().to_lowercase()
}

fn normalize_skill_token(token: &str) -> String {
    token.trim().trim_start_matches('/').to_lowercase()
}

fn to_allowed_skill_set(allowed: Option<&[String]>) -> Option<HashSet<String>> {
    let list = allowed?;
    let set: HashSet<String> = list
        .iter()
        .map(|s| normalize_skill_token(s))
        .filter(|s| !s.is_empty())
        .collect();
    (!set.is_empty()).then_some(set)
}

fn is_skill_allowed(skill_id: &str, skill_name: &str, allowed: Option<&HashSet<String>>) -> bool {
    let Some(allowed) = allowed else {
        return true;
    };
    let norm_id = normalize_skill_token(skill_id);
    let norm_name = normalize_skill_token(skill_name);
    let bare_id = norm_id
        .rsplit_once(':')
        .map_or(norm_id.as_str(), |(_, b)| b);
    let bare_name = norm_name
        .rsplit_once(':')
        .map_or(norm_name.as_str(), |(_, b)| b);
    allowed.contains(&norm_id)
        || allowed.contains(&norm_name)
        || allowed.contains(bare_id)
        || allowed.contains(bare_name)
}

fn resolve_skill_record<'a>(
    configured_skills: &'a [ConfiguredSkill],
    requested_skill: &str,
) -> Result<&'a ConfiguredSkill, String> {
    let normalized = normalize_skill_token(requested_skill);
    if normalized.is_empty() {
        return Err("Missing skill name.".into());
    }

    if let Some(exact) = configured_skills.iter().find(|s| s.id == normalized) {
        if exact.disabled {
            return Err(format!(
                "Skill \"{}\" is configured but disabled.",
                exact.skill.name
            ));
        }
        return Ok(exact);
    }

    let bare_name = normalized
        .rsplit_once(':')
        .map_or(normalized.as_str(), |(_, b)| b);
    let suffix_end = format!(":{bare_name}");
    let suffix_matches: Vec<&ConfiguredSkill> = configured_skills
        .iter()
        .filter(|s| s.id == bare_name || s.id.ends_with(&suffix_end))
        .collect();

    let enabled_suffix: Vec<&ConfiguredSkill> = suffix_matches
        .iter()
        .copied()
        .filter(|s| !s.disabled)
        .collect();

    if enabled_suffix.len() == 1 {
        return Ok(enabled_suffix[0]);
    }
    if enabled_suffix.len() > 1 {
        let ids: Vec<&str> = enabled_suffix.iter().map(|s| s.id.as_str()).collect();
        return Err(format!(
            "Skill \"{requested_skill}\" is ambiguous. Use one of: {}",
            ids.join(", ")
        ));
    }
    if suffix_matches.len() == 1 {
        return Err(format!(
            "Skill \"{}\" is configured but disabled.",
            suffix_matches[0].skill.name
        ));
    }
    if suffix_matches.len() > 1 {
        let ids: Vec<&str> = suffix_matches.iter().map(|s| s.id.as_str()).collect();
        return Err(format!(
            "Skill \"{requested_skill}\" is ambiguous, and all matches are disabled: {}",
            ids.join(", ")
        ));
    }

    let mut available: Vec<String> = configured_skills
        .iter()
        .filter(|s| !s.disabled)
        .map(|s| s.name.trim().to_string())
        .filter(|n| !n.is_empty())
        .collect();
    available.sort();

    if !available.is_empty() {
        Err(format!(
            "Skill \"{requested_skill}\" not found. Available skills: {}",
            available.join(", ")
        ))
    } else {
        Err("No skills are currently available.".into())
    }
}

// =============================================================================
// Skill Discovery (matching `resolveSkillsConfigSearchPaths` & `createSkillsConfigDefinition`)
// =============================================================================

/// Resolve default Cline skill search directories for an optional `workspace_path`.
///
/// Order (later entries override earlier ones on duplicate skill IDs, matching Cline's
/// `UnifiedConfigFileWatcher`):
/// 1. `<workspace>/.clinerules/skills`
/// 2. `<workspace>/.cline/skills`
/// 3. `<workspace>/.claude/skills`
/// 4. `<workspace>/.agents/skills`
/// 5. `<cline_dir>/skills` (`$CLINE_DIR/skills` or `~/.cline/skills`) — if `include_global_dirs`
/// 6. `~/.agents/skills` — if `include_global_dirs`
/// 7. `<workspace>/.cline` (scanned for managed plugin `<subdir>/managed.json` -> `<subdir>/skills`)
pub fn resolve_skills_search_paths(
    workspace_path: Option<&Path>,
    include_global_dirs: bool,
) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(ws) = workspace_path {
        for config_dir in [".clinerules", ".cline", ".claude", ".agents"] {
            dirs.push(ws.join(config_dir).join("skills"));
        }
    }
    if include_global_dirs {
        if let Some(cline_dir) = resolve_cline_dir() {
            dirs.push(cline_dir.join("skills"));
        }
        if let Some(home) = resolve_home_dir() {
            dirs.push(home.join(".agents").join("skills"));
        }
    }
    if let Some(ws) = workspace_path {
        dirs.push(ws.join(".cline"));
    }
    dedupe_paths(dirs)
}

fn resolve_home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .filter(|p| !p.as_os_str().is_empty() && p != Path::new("~"))
}

fn resolve_cline_dir() -> Option<PathBuf> {
    if let Some(custom) = std::env::var_os("CLINE_DIR") {
        let path = PathBuf::from(custom);
        if !path.as_os_str().is_empty() {
            return Some(path);
        }
    }
    resolve_home_dir().map(|h| h.join(".cline"))
}

fn dedupe_paths(paths: Vec<PathBuf>) -> Vec<PathBuf> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for p in paths {
        let key = fs::canonicalize(&p).unwrap_or_else(|_| p.clone());
        if seen.insert(key) {
            out.push(p);
        }
    }
    out
}

/// Discover and parse all configured skills according to `options`.
pub fn discover_configured_skills(options: &SkillsOptions) -> Vec<ConfiguredSkill> {
    let allowed = to_allowed_skill_set(options.allowed_skill_names.as_deref());

    // Preserve insertion order while letting later entries overwrite earlier ones by ID
    // (exact behavior of JS `Map.set(id, record)` in Cline's `UnifiedConfigFileWatcher`).
    let mut order: Vec<String> = Vec::new();
    let mut records: HashMap<String, ConfiguredSkill> = HashMap::new();

    let mut upsert = |entry: ConfiguredSkill| {
        if entry.id.is_empty() {
            return;
        }
        if !records.contains_key(&entry.id) {
            order.push(entry.id.clone());
        }
        records.insert(entry.id.clone(), entry);
    };

    let search_dirs = match &options.directories {
        Some(explicit) => dedupe_paths(explicit.clone()),
        None => resolve_skills_search_paths(
            options.workspace_path.as_deref(),
            options.include_global_dirs,
        ),
    };

    for dir in &search_dirs {
        for candidate in discover_skill_files(dir) {
            let Ok(content) = fs::read_to_string(&candidate.file_path) else {
                continue;
            };
            let fallback = candidate
                .directory_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("");
            let Ok(skill) = parse_skill_config_from_markdown(&content, fallback) else {
                continue;
            };
            let id = normalize_skill_name(&skill.name);
            upsert(ConfiguredSkill {
                id,
                name: skill.name.trim().to_string(),
                description: skill.description.clone(),
                disabled: skill.disabled,
                file_path: candidate.file_path,
                skill,
            });
        }
    }

    // Discover strict Agent Plugin skills (`plugin.json` -> `skills/<dir>/SKILL.md`).
    if options.include_plugin_skills || !options.plugin_paths.is_empty() {
        for plugin_skill in discover_agent_plugin_skills(options) {
            upsert(plugin_skill);
        }
    }

    // Programmatic skills take final precedence.
    for extra in &options.skills {
        upsert(extra.clone());
    }

    order
        .into_iter()
        .filter_map(|id| records.remove(&id))
        .filter(|s| is_skill_allowed(&s.id, &s.name, allowed.as_ref()))
        .collect()
}

struct FileCandidate {
    directory_path: PathBuf,
    file_path: PathBuf,
}

fn discover_skill_files(directory_path: &Path) -> Vec<FileCandidate> {
    if directory_path.file_name().and_then(|n| n.to_str()) == Some(".cline") {
        let mut out = Vec::new();
        for plugin_root in discover_managed_plugin_roots(directory_path) {
            out.extend(discover_skill_files(&plugin_root.join("skills")));
        }
        return out;
    }

    let Ok(read_dir) = fs::read_dir(directory_path) else {
        return Vec::new();
    };

    let mut entries: Vec<_> = read_dir.flatten().collect();
    entries.sort_by_key(|e| e.file_name());

    let mut candidates = Vec::new();
    for entry in entries {
        let entry_path = entry.path();
        let file_name = entry.file_name();
        if file_name == SKILL_FILE_NAME && entry_path.is_file() {
            candidates.push(FileCandidate {
                directory_path: directory_path.to_path_buf(),
                file_path: entry_path,
            });
            continue;
        }
        if entry_path.is_dir() {
            let skill_file = entry_path.join(SKILL_FILE_NAME);
            if skill_file.is_file() {
                candidates.push(FileCandidate {
                    directory_path: entry_path,
                    file_path: skill_file,
                });
            }
        }
    }
    candidates
}

fn discover_managed_plugin_roots(cline_dir: &Path) -> Vec<PathBuf> {
    let Ok(read_dir) = fs::read_dir(cline_dir) else {
        return Vec::new();
    };
    let mut roots = Vec::new();
    for entry in read_dir.flatten() {
        let path = entry.path();
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if !ft.is_dir() {
            continue;
        }
        let manifest_path = path.join(MANAGED_PLUGIN_MANIFEST_FILE_NAME);
        if let Ok(raw) = fs::read_to_string(&manifest_path)
            && let Ok(Value::Object(_)) = serde_json::from_str::<Value>(&raw)
        {
            roots.push(path);
        }
    }
    roots.sort();
    roots
}

fn discover_agent_plugin_skills(options: &SkillsOptions) -> Vec<ConfiguredSkill> {
    let mut plugin_roots: Vec<PathBuf> = Vec::new();

    if options.include_plugin_skills && options.directories.is_none() {
        let mut container_dirs = Vec::new();
        if let Some(ws) = &options.workspace_path {
            container_dirs.push(ws.join(".agents").join("plugins"));
        }
        if options.include_global_dirs
            && let Some(home) = resolve_home_dir()
        {
            container_dirs.push(home.join(".agents").join("plugins"));
        }
        for container in dedupe_paths(container_dirs) {
            let Ok(entries) = fs::read_dir(&container) else {
                continue;
            };
            let mut subdirs: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.is_dir() && p.join(AGENT_PLUGIN_MANIFEST_FILE_NAME).is_file())
                .collect();
            subdirs.sort();
            plugin_roots.extend(subdirs);
        }
    }

    for explicit in &options.plugin_paths {
        let resolved = match (&options.workspace_path, explicit.is_relative()) {
            (Some(ws), true) => ws.join(explicit),
            _ => explicit.clone(),
        };
        if resolved.join(AGENT_PLUGIN_MANIFEST_FILE_NAME).is_file() {
            plugin_roots.push(resolved);
        }
    }

    let mut seen_plugins = HashSet::new();
    let mut out = Vec::new();

    for root in dedupe_paths(plugin_roots) {
        let Ok(canonical_root) = fs::canonicalize(&root) else {
            continue;
        };
        let Ok(manifest_raw) =
            fs::read_to_string(canonical_root.join(AGENT_PLUGIN_MANIFEST_FILE_NAME))
        else {
            continue;
        };
        let Ok(manifest_json) = serde_json::from_str::<Value>(&manifest_raw) else {
            continue;
        };
        let Some(plugin_name) = manifest_json
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };
        let plugin_key = normalize_skill_name(plugin_name);
        if !seen_plugins.insert(plugin_key.clone()) {
            // Higher-precedence plugin package with the same manifest name wins.
            continue;
        }

        let skills_dir = canonical_root.join("skills");
        let Ok(entries) = fs::read_dir(&skills_dir) else {
            continue;
        };
        let mut skill_dirs: Vec<_> = entries.flatten().collect();
        skill_dirs.sort_by_key(|e| e.file_name());

        for entry in skill_dirs {
            let dir_path = entry.path();
            let Some(dir_name) = dir_path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let file_path = dir_path.join(SKILL_FILE_NAME);
            let (Ok(canon_dir), Ok(canon_file)) =
                (fs::canonicalize(&dir_path), fs::canonicalize(&file_path))
            else {
                continue;
            };
            // Enforce confinement within `canonical_root` (rejecting escaping symlinks,
            // matching Cline's `discoverAgentPluginSkillFile`).
            if !canon_dir.starts_with(&canonical_root)
                || !canon_file.starts_with(&canonical_root)
                || !canon_dir.is_dir()
                || !canon_file.is_file()
            {
                continue;
            }
            let Ok(content) = fs::read_to_string(&canon_file) else {
                continue;
            };
            // Invalid Agent Plugin skills are skipped in isolation per the Agent Plugins spec.
            let Ok(parsed) = parse_agent_skill_markdown(&content, dir_name) else {
                continue;
            };

            let id = format!(
                "{plugin_key}:{}",
                normalize_skill_name(&parsed.metadata.name)
            );
            let skill = SkillConfig {
                name: parsed.metadata.name.clone(),
                description: Some(parsed.metadata.description.clone()),
                disabled: false,
                instructions: parsed.instructions,
                frontmatter: parsed.frontmatter,
                source: Some(AgentPluginSkillSource {
                    plugin_name: plugin_name.to_string(),
                    plugin_root: canonical_root.clone(),
                }),
            };
            out.push(ConfiguredSkill {
                id,
                name: parsed.metadata.name,
                description: Some(parsed.metadata.description),
                disabled: false,
                file_path: canon_file,
                skill,
            });
        }
    }

    out
}

// =============================================================================
// Markdown & YAML Frontmatter Parsers (`parseSkillConfigFromMarkdown` & `parseAgentSkillMarkdown`)
// =============================================================================

/// Parse a Cline `SKILL.md` document (permissive frontmatter, optional `name`, `description`,
/// `disabled`, and `enabled: false`; equivalent to `parseSkillConfigFromMarkdown` in `@cline/core`).
pub fn parse_skill_config_from_markdown(
    content: &str,
    fallback_name: &str,
) -> Result<SkillConfig, String> {
    let fm = parse_markdown_frontmatter(content);
    if let Some(err) = fm.parse_error {
        return Err(format!("Failed to parse YAML frontmatter: {err}"));
    }

    let instructions = fm.body.trim().to_string();
    if instructions.is_empty() {
        return Err("Missing instructions body in skill file.".into());
    }

    let parsed_name = parse_string_field(fm.data.get("name"), "name", false, None)?;
    let name = parsed_name.unwrap_or_else(|| fallback_name.trim().to_string());
    if name.is_empty() {
        return Err("Missing skill name.".into());
    }

    let description = parse_string_field(fm.data.get("description"), "description", false, None)?;
    let disabled_field = parse_boolean_field(fm.data.get("disabled"), "disabled")?;
    let enabled_field = parse_boolean_field(fm.data.get("enabled"), "enabled")?;
    let disabled = disabled_field.unwrap_or(enabled_field == Some(false));

    Ok(SkillConfig {
        name,
        description,
        disabled,
        instructions,
        frontmatter: fm.data,
        source: None,
    })
}

/// Strictly parse and validate an Agent Skills specification `SKILL.md` document
/// (equivalent to `parseAgentSkillMarkdown` in `@cline/core/extensions/agent-plugin/agent-skill.ts`).
pub fn parse_agent_skill_markdown(
    content: &str,
    directory_name: &str,
) -> Result<ParsedAgentSkill, String> {
    let normalized_content = strip_utf8_bom(content);
    let Some((yaml_raw, body)) = split_frontmatter_fence(normalized_content) else {
        return Err("SKILL.md must start with YAML frontmatter delimited by '---'.".into());
    };

    let data = parse_yaml_mapping(yaml_raw)
        .map_err(|e| format!("Failed to parse YAML frontmatter: {e}"))?;

    let mut unknown: Vec<&str> = data
        .keys()
        .map(String::as_str)
        .filter(|k| !AGENT_SKILL_FIELDS.contains(k))
        .collect();
    unknown.sort_unstable();
    if !unknown.is_empty() {
        let plural = if unknown.len() == 1 { "" } else { "s" };
        return Err(format!(
            "Unexpected frontmatter field{plural}: {}.",
            unknown.join(", ")
        ));
    }

    let raw_name = parse_string_field(
        data.get("name"),
        "name",
        true,
        Some(MAX_AGENT_SKILL_NAME_LENGTH),
    )?
    .expect("required name");
    let name = validate_agent_skill_name(&raw_name, directory_name)?;

    let description = parse_string_field(
        data.get("description"),
        "description",
        true,
        Some(MAX_AGENT_SKILL_DESCRIPTION_LENGTH),
    )?
    .expect("required description");

    let license = parse_string_field(data.get("license"), "license", false, None)?;

    let compatibility = if data.contains_key("compatibility") {
        let val = parse_string_field(
            data.get("compatibility"),
            "compatibility",
            false,
            Some(MAX_AGENT_SKILL_COMPATIBILITY_LENGTH),
        )?;
        if val.is_none() {
            return Err("Frontmatter field 'compatibility' cannot be empty.".into());
        }
        val
    } else {
        None
    };

    let allowed_tools =
        parse_string_field(data.get("allowed-tools"), "allowed-tools", false, None)?;
    let metadata = parse_metadata_map(data.get("metadata"))?;

    Ok(ParsedAgentSkill {
        metadata: AgentSkillMetadata {
            name,
            description,
            license,
            compatibility,
            metadata,
            allowed_tools,
        },
        instructions: body.trim().to_string(),
        frontmatter: data,
    })
}

fn validate_agent_skill_name(name: &str, directory_name: &str) -> Result<String, String> {
    let normalizer = ComposingNormalizerBorrowed::new_nfkc();
    let normalized = normalizer.normalize(name);
    let char_len = normalized.chars().count();
    if char_len == 0 || char_len > MAX_AGENT_SKILL_NAME_LENGTH {
        return Err(format!(
            "Skill name must be between 1 and {MAX_AGENT_SKILL_NAME_LENGTH} characters."
        ));
    }
    if normalized != normalized.to_lowercase() {
        return Err(format!("Skill name '{normalized}' must be lowercase."));
    }
    if normalized.starts_with('-') || normalized.ends_with('-') || normalized.contains("--") {
        return Err(format!(
            "Skill name '{normalized}' cannot start or end with a hyphen or contain consecutive hyphens."
        ));
    }
    for ch in normalized.chars() {
        if ch != '-' && !ch.is_alphanumeric() {
            return Err(format!(
                "Skill name '{normalized}' may contain only lowercase letters, numbers, and hyphens."
            ));
        }
    }
    let norm_dir = normalizer.normalize(directory_name);
    if norm_dir != normalized {
        return Err(format!(
            "Skill directory '{directory_name}' must match frontmatter name '{normalized}'."
        ));
    }
    Ok(normalized.into_owned())
}

fn parse_metadata_map(value: Option<&Value>) -> Result<Option<BTreeMap<String, String>>, String> {
    let Some(val) = value else {
        return Ok(None);
    };
    let Some(obj) = val.as_object() else {
        return Err("Frontmatter field 'metadata' must be an object.".into());
    };
    let mut out = BTreeMap::new();
    for (k, v) in obj {
        let Some(s) = v.as_str() else {
            return Err(format!(
                "Frontmatter metadata value '{k}' must be a string."
            ));
        };
        out.insert(k.clone(), s.to_string());
    }
    Ok(Some(out))
}

fn parse_string_field(
    value: Option<&Value>,
    field_name: &str,
    required: bool,
    max_length: Option<usize>,
) -> Result<Option<String>, String> {
    match value {
        None | Some(Value::Null) => {
            if required {
                Err(format!(
                    "Missing required frontmatter field '{field_name}'."
                ))
            } else {
                Ok(None)
            }
        }
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                if required {
                    return Err(format!("Frontmatter field '{field_name}' cannot be empty."));
                }
                return Ok(None);
            }
            if let Some(limit) = max_length
                && trimmed.chars().count() > limit
            {
                return Err(format!(
                    "Frontmatter field '{field_name}' exceeds {limit} characters."
                ));
            }
            Ok(Some(trimmed.to_string()))
        }
        Some(_) => Err(format!(
            "Frontmatter field '{field_name}' must be a string."
        )),
    }
}

fn parse_boolean_field(value: Option<&Value>, field_name: &str) -> Result<Option<bool>, String> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(_) => Err(format!(
            "Frontmatter field '{field_name}' must be a boolean."
        )),
    }
}

struct FrontmatterExtract {
    data: Map<String, Value>,
    body: String,
    parse_error: Option<String>,
}

fn strip_utf8_bom(content: &str) -> &str {
    content.strip_prefix('\u{feff}').unwrap_or(content)
}

fn split_frontmatter_fence(normalized: &str) -> Option<(&str, &str)> {
    let after_open = normalized
        .strip_prefix("---\r\n")
        .or_else(|| normalized.strip_prefix("---\n"))?;

    // Empty frontmatter: `---\n---\n<body>`
    if let Some(body) = after_open
        .strip_prefix("---\r\n")
        .or_else(|| after_open.strip_prefix("---\n"))
    {
        return Some(("", body));
    }
    if after_open == "---" {
        return Some(("", ""));
    }

    let mut search_offset = 0;
    while let Some(pos) = after_open[search_offset..].find("\n---") {
        let idx = search_offset + pos;
        let yaml_end = if idx > 0 && after_open.as_bytes()[idx - 1] == b'\r' {
            idx - 1
        } else {
            idx
        };
        let after_dashes = &after_open[idx + 4..];
        if let Some(body) = after_dashes.strip_prefix("\r\n") {
            return Some((&after_open[..yaml_end], body));
        }
        if let Some(body) = after_dashes.strip_prefix('\n') {
            return Some((&after_open[..yaml_end], body));
        }
        if after_dashes.is_empty() {
            return Some((&after_open[..yaml_end], ""));
        }
        search_offset = idx + 4;
    }
    None
}

fn parse_markdown_frontmatter(content: &str) -> FrontmatterExtract {
    let normalized = strip_utf8_bom(content);
    let Some((yaml_raw, body)) = split_frontmatter_fence(normalized) else {
        return FrontmatterExtract {
            data: Map::new(),
            body: normalized.to_string(),
            parse_error: None,
        };
    };

    match parse_yaml_mapping(yaml_raw) {
        Ok(data) => FrontmatterExtract {
            data,
            body: body.to_string(),
            parse_error: None,
        },
        Err(err) => FrontmatterExtract {
            data: Map::new(),
            body: normalized.to_string(),
            parse_error: Some(err),
        },
    }
}

/// Lightweight YAML frontmatter mapping parser supporting comments, quoted/plain scalars,
/// booleans, numbers, nulls, literal (`|`) and folded (`>`) block scalars, multi-line
/// continuations, nested string mappings (`metadata:`), sequences, and inline JSON flow values.
fn parse_yaml_mapping(yaml: &str) -> Result<Map<String, Value>, String> {
    let lines: Vec<&str> = yaml
        .split('\n')
        .map(|l| l.strip_suffix('\r').unwrap_or(l))
        .collect();
    parse_mapping_block(&lines, 0, lines.len(), 0)
}

fn line_indent(line: &str) -> Result<usize, String> {
    let mut count = 0;
    for b in line.bytes() {
        match b {
            b' ' => count += 1,
            b'\t' => return Err("tabs are not allowed for YAML indentation".into()),
            _ => break,
        }
    }
    Ok(count)
}

fn is_blank_or_comment(line: &str) -> bool {
    let trimmed = line.trim();
    trimmed.is_empty() || trimmed.starts_with('#')
}

fn parse_mapping_block(
    lines: &[&str],
    start: usize,
    end: usize,
    expected_min_indent: usize,
) -> Result<Map<String, Value>, String> {
    let mut map = Map::new();
    let mut idx = start;
    let mut block_indent: Option<usize> = None;

    while idx < end {
        let line = lines[idx];
        if is_blank_or_comment(line) {
            idx += 1;
            continue;
        }

        let indent = line_indent(line)?;
        if indent < expected_min_indent {
            return Err(format!("unexpected indentation on line '{}'", line.trim()));
        }
        let base_indent = *block_indent.get_or_insert(indent);
        if indent != base_indent {
            return Err(format!(
                "inconsistent indentation on line '{}'",
                line.trim()
            ));
        }

        let trimmed = &line[indent..];
        if trimmed.starts_with("- ") || trimmed == "-" {
            return Err("SKILL.md frontmatter must be a YAML mapping.".into());
        }

        let (key, raw_rest) = split_yaml_key_value(trimmed)?;
        let rest = strip_inline_yaml_comment(raw_rest).trim();
        idx += 1;

        // Collect child block lines indented strictly more than `base_indent`.
        let child_start = idx;
        while idx < end {
            if is_blank_or_comment(lines[idx]) {
                idx += 1;
                continue;
            }
            let next_indent = line_indent(lines[idx])?;
            if next_indent <= base_indent {
                break;
            }
            idx += 1;
        }
        let child_end = idx;
        let has_nonblank_children = (child_start..child_end).any(|i| !lines[i].trim().is_empty());

        if let Some((folded, chomp)) = parse_block_scalar_header(rest) {
            let text =
                collect_block_scalar(&lines[child_start..child_end], base_indent, folded, chomp)?;
            map.insert(key, Value::String(text));
            continue;
        }

        if rest.is_empty() {
            if !has_nonblank_children {
                map.insert(key, Value::Null);
            } else {
                let first_child = (child_start..child_end)
                    .map(|i| lines[i])
                    .find(|l| !is_blank_or_comment(l))
                    .unwrap();
                let child_trimmed = first_child.trim_start();
                if child_trimmed.starts_with("- ") || child_trimmed == "-" {
                    let seq = parse_sequence_block(lines, child_start, child_end, base_indent + 1)?;
                    map.insert(key, Value::Array(seq));
                } else if split_yaml_key_value(child_trimmed).is_ok() {
                    let sub = parse_mapping_block(lines, child_start, child_end, base_indent + 1)?;
                    map.insert(key, Value::Object(sub));
                } else {
                    let joined = (child_start..child_end)
                        .map(|i| lines[i].trim())
                        .filter(|s| !s.is_empty())
                        .collect::<Vec<_>>()
                        .join(" ");
                    map.insert(key, parse_yaml_scalar(&joined)?);
                }
            }
            continue;
        }

        if has_nonblank_children {
            // Plain multi-line continuation lines under `key: first line`.
            if rest.starts_with('"')
                || rest.starts_with('\'')
                || rest.starts_with('{')
                || rest.starts_with('[')
            {
                return Err(format!(
                    "unexpected indented block after scalar key '{key}'"
                ));
            }
            let mut parts = vec![rest.to_string()];
            for &child in &lines[child_start..child_end] {
                let c = strip_inline_yaml_comment(child.trim()).trim();
                if !c.is_empty() {
                    parts.push(c.to_string());
                }
            }
            map.insert(key, Value::String(parts.join(" ")));
        } else {
            map.insert(key, parse_yaml_scalar(raw_rest.trim())?);
        }
    }

    Ok(map)
}

fn parse_sequence_block(
    lines: &[&str],
    start: usize,
    end: usize,
    expected_min_indent: usize,
) -> Result<Vec<Value>, String> {
    let mut items = Vec::new();
    let mut block_indent: Option<usize> = None;
    for &line in &lines[start..end] {
        if is_blank_or_comment(line) {
            continue;
        }
        let indent = line_indent(line)?;
        if indent < expected_min_indent {
            return Err("unexpected sequence indentation".into());
        }
        let base = *block_indent.get_or_insert(indent);
        if indent != base {
            return Err("inconsistent sequence indentation".into());
        }
        let trimmed = &line[indent..];
        let Some(after_dash) = trimmed
            .strip_prefix("- ")
            .or_else(|| (trimmed == "-").then_some(""))
        else {
            return Err("expected YAML sequence item starting with '-'".into());
        };
        items.push(parse_yaml_scalar(after_dash.trim())?);
    }
    Ok(items)
}

fn split_yaml_key_value(trimmed: &str) -> Result<(String, &str), String> {
    if let Some(after_quote) = trimmed.strip_prefix('"') {
        let mut escaped = false;
        for (i, ch) in after_quote.char_indices() {
            if escaped {
                escaped = false;
                continue;
            }
            if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                let key = parse_double_quoted(&trimmed[..=i + 1])?;
                let rest = after_quote[i + 1..].trim_start();
                let Some(val) = rest.strip_prefix(':') else {
                    return Err("expected ':' after quoted YAML key".into());
                };
                return Ok((key, val));
            }
        }
        return Err("unterminated double-quoted YAML key".into());
    }

    if let Some(after_quote) = trimmed.strip_prefix('\'') {
        let bytes = after_quote.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'\'' {
                if bytes.get(i + 1) == Some(&b'\'') {
                    i += 2;
                    continue;
                }
                let key = parse_single_quoted(&trimmed[..=i + 1])?;
                let rest = after_quote[i + 1..].trim_start();
                let Some(val) = rest.strip_prefix(':') else {
                    return Err("expected ':' after single-quoted YAML key".into());
                };
                return Ok((key, val));
            }
            i += 1;
        }
        return Err("unterminated single-quoted YAML key".into());
    }

    // Bare key: find `:` followed by whitespace or end-of-line.
    let bytes = trimmed.as_bytes();
    for i in 0..bytes.len() {
        if bytes[i] == b':' && (i + 1 == bytes.len() || bytes[i + 1] == b' ') {
            let key = trimmed[..i].trim();
            if key.is_empty() {
                return Err("empty YAML mapping key".into());
            }
            return Ok((key.to_string(), &trimmed[i + 1..]));
        }
    }
    Err(format!(
        "expected YAML 'key: value' entry, found '{trimmed}'"
    ))
}

#[derive(Clone, Copy)]
enum BlockChomp {
    Clip,
    Strip,
    Keep,
}

fn parse_block_scalar_header(rest: &str) -> Option<(bool, BlockChomp)> {
    let mut chars = rest.chars();
    let first = chars.next()?;
    let folded = match first {
        '|' => false,
        '>' => true,
        _ => return None,
    };
    let tail = chars.as_str().trim();
    let chomp = match tail {
        "" => BlockChomp::Clip,
        "-" => BlockChomp::Strip,
        "+" => BlockChomp::Keep,
        _ => return None,
    };
    Some((folded, chomp))
}

fn collect_block_scalar(
    lines: &[&str],
    parent_indent: usize,
    folded: bool,
    chomp: BlockChomp,
) -> Result<String, String> {
    let mut content_indent: Option<usize> = None;
    for &line in lines {
        if line.trim().is_empty() {
            continue;
        }
        let ind = line_indent(line)?;
        if ind <= parent_indent {
            return Err("invalid block scalar indentation".into());
        }
        content_indent = Some(content_indent.map_or(ind, |cur| cur.min(ind)));
    }
    let Some(indent) = content_indent else {
        return Ok(String::new());
    };

    let stripped: Vec<&str> = lines
        .iter()
        .map(|l| if l.len() >= indent { &l[indent..] } else { "" })
        .collect();

    let mut last_non_empty = stripped.len();
    while last_non_empty > 0 && stripped[last_non_empty - 1].is_empty() {
        last_non_empty -= 1;
    }
    let body_lines = &stripped[..last_non_empty];
    let trailing_empty_count = stripped.len() - last_non_empty;

    let mut out = if !folded {
        body_lines.join("\n")
    } else {
        let mut acc = String::new();
        let mut prev_empty = false;
        for (idx, &l) in body_lines.iter().enumerate() {
            if l.is_empty() {
                acc.push('\n');
                prev_empty = true;
            } else {
                if idx > 0 && !prev_empty {
                    acc.push(' ');
                }
                acc.push_str(l);
                prev_empty = false;
            }
        }
        acc
    };

    match chomp {
        BlockChomp::Strip => {}
        BlockChomp::Clip => {
            if !out.is_empty() {
                out.push('\n');
            }
        }
        BlockChomp::Keep => {
            if !out.is_empty() {
                out.push('\n');
            }
            for _ in 0..trailing_empty_count {
                out.push('\n');
            }
        }
    }
    Ok(out)
}

fn strip_inline_yaml_comment(raw: &str) -> &str {
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let bytes = raw.as_bytes();

    for (i, ch) in raw.char_indices() {
        if in_double {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            }
            continue;
        }
        if in_single {
            if ch == '\'' {
                in_single = false;
            }
            continue;
        }
        match ch {
            '"' => in_double = true,
            '\'' => in_single = true,
            '#' if i == 0 || bytes[i - 1].is_ascii_whitespace() => return &raw[..i],
            _ => {}
        }
    }
    raw
}

fn parse_yaml_scalar(raw: &str) -> Result<Value, String> {
    let cleaned = strip_inline_yaml_comment(raw).trim();
    if cleaned.is_empty() || matches!(cleaned, "null" | "Null" | "NULL" | "~") {
        return Ok(Value::Null);
    }
    if cleaned.starts_with('"') {
        return parse_double_quoted(cleaned).map(Value::String);
    }
    if cleaned.starts_with('\'') {
        return parse_single_quoted(cleaned).map(Value::String);
    }
    if cleaned.starts_with('{') || cleaned.starts_with('[') {
        return parse_flow_value(cleaned);
    }
    match cleaned {
        "true" | "True" | "TRUE" => return Ok(Value::Bool(true)),
        "false" | "False" | "FALSE" => return Ok(Value::Bool(false)),
        _ => {}
    }
    if let Ok(int_val) = cleaned.parse::<i64>() {
        return Ok(Value::Number(int_val.into()));
    }
    if let Ok(float_val) = cleaned.parse::<f64>()
        && let Some(num) = serde_json::Number::from_f64(float_val)
    {
        return Ok(Value::Number(num));
    }
    Ok(Value::String(cleaned.to_string()))
}

fn parse_flow_value(cleaned: &str) -> Result<Value, String> {
    if let Ok(v) = serde_json::from_str::<Value>(cleaned) {
        return Ok(v);
    }
    if let Some(inner) = cleaned.strip_prefix('{').and_then(|s| s.strip_suffix('}')) {
        let mut obj = Map::new();
        if inner.trim().is_empty() {
            return Ok(Value::Object(obj));
        }
        for pair in split_top_level_commas(inner)? {
            let (k, v) = split_yaml_key_value(pair.trim())?;
            obj.insert(k, parse_yaml_scalar(v.trim())?);
        }
        return Ok(Value::Object(obj));
    }
    if let Some(inner) = cleaned.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
        let mut arr = Vec::new();
        if inner.trim().is_empty() {
            return Ok(Value::Array(arr));
        }
        for item in split_top_level_commas(inner)? {
            arr.push(parse_yaml_scalar(item.trim())?);
        }
        return Ok(Value::Array(arr));
    }
    Err(format!("invalid flow YAML value: {cleaned}"))
}

fn split_top_level_commas(s: &str) -> Result<Vec<&str>, String> {
    let mut parts = Vec::new();
    let mut depth = 0i32;
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let mut start = 0;

    for (i, ch) in s.char_indices() {
        if in_double {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            }
            continue;
        }
        if in_single {
            if ch == '\'' {
                in_single = false;
            }
            continue;
        }
        match ch {
            '"' => in_double = true,
            '\'' => in_single = true,
            '{' | '[' => depth += 1,
            '}' | ']' => {
                depth -= 1;
                if depth < 0 {
                    return Err("unbalanced closing delimiter in YAML flow collection".into());
                }
            }
            ',' if depth == 0 => {
                parts.push(&s[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    if in_single || in_double || depth != 0 {
        return Err("unterminated quote or delimiter in YAML flow collection".into());
    }
    parts.push(&s[start..]);
    Ok(parts)
}

fn parse_double_quoted(raw: &str) -> Result<String, String> {
    let Some(inner) = raw.strip_prefix('"').and_then(|s| s.strip_suffix('"')) else {
        return Err(format!("unterminated double-quoted string: {raw}"));
    };
    if raw.len() < 2 {
        return Err(format!("unterminated double-quoted string: {raw}"));
    }
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(ch) = chars.next() {
        if ch != '\\' {
            out.push(ch);
            continue;
        }
        match chars.next() {
            Some('n') => out.push('\n'),
            Some('r') => out.push('\r'),
            Some('t') => out.push('\t'),
            Some('\\') => out.push('\\'),
            Some('"') => out.push('"'),
            Some('/') => out.push('/'),
            Some('0') => out.push('\0'),
            Some('u') => {
                let hex: String = chars.by_ref().take(4).collect();
                if hex.len() != 4 {
                    return Err("invalid \\uXXXX escape in YAML string".into());
                }
                let code = u32::from_str_radix(&hex, 16)
                    .map_err(|_| "invalid \\uXXXX escape in YAML string".to_string())?;
                let decoded = char::from_u32(code)
                    .ok_or_else(|| "invalid Unicode scalar in \\uXXXX escape".to_string())?;
                out.push(decoded);
            }
            Some(other) => {
                out.push('\\');
                out.push(other);
            }
            None => return Err("trailing backslash in double-quoted YAML string".into()),
        }
    }
    Ok(out)
}

fn parse_single_quoted(raw: &str) -> Result<String, String> {
    if raw.len() < 2 || !raw.starts_with('\'') || !raw.ends_with('\'') {
        return Err(format!("unterminated single-quoted string: {raw}"));
    }
    let inner = &raw[1..raw.len() - 1];
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\'' {
            if chars.peek() == Some(&'\'') {
                chars.next();
                out.push('\'');
            } else {
                return Err("unescaped single quote inside single-quoted YAML string".into());
            }
        } else {
            out.push(ch);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_permissive_skill_markdown_with_bom_block_scalars_and_enabled_toggle() {
        let md = "\u{feff}---\nname: review-pr\ndescription: >-\n  Review a pull request\n  and summarize risks.\nenabled: false\n---\n\nCheck tests and security.\n";
        let parsed = parse_skill_config_from_markdown(md, "fallback").unwrap();
        assert_eq!(parsed.name, "review-pr");
        assert_eq!(
            parsed.description.as_deref(),
            Some("Review a pull request and summarize risks.")
        );
        assert!(parsed.disabled);
        assert_eq!(parsed.instructions, "Check tests and security.");

        // Fallback directory name when frontmatter is absent.
        let bare = parse_skill_config_from_markdown("Run all checks.", "lint").unwrap();
        assert_eq!(bare.name, "lint");
        assert!(!bare.disabled);
        assert_eq!(bare.instructions, "Run all checks.");
    }

    #[test]
    fn validates_strict_agent_plugin_skill_markdown() {
        let valid = "---\nname: pdf-export\ndescription: Export documents to PDF\nmetadata:\n  author: \"acme\"\nallowed-tools: read_files\n---\nExport instructions.";
        let parsed = parse_agent_skill_markdown(valid, "pdf-export").unwrap();
        assert_eq!(parsed.metadata.name, "pdf-export");
        assert_eq!(
            parsed.metadata.metadata.as_ref().unwrap().get("author"),
            Some(&"acme".to_string())
        );

        // Directory mismatch rejected.
        assert!(
            parse_agent_skill_markdown(valid, "wrong-dir")
                .unwrap_err()
                .contains("must match frontmatter name")
        );

        // Uppercase or consecutive hyphens rejected.
        let bad_name = "---\nname: Bad--Name\ndescription: desc\n---\nBody";
        assert!(parse_agent_skill_markdown(bad_name, "Bad--Name").is_err());

        // Unknown frontmatter field rejected.
        let extra = "---\nname: demo\ndescription: desc\ncustom: true\n---\nBody";
        assert!(
            parse_agent_skill_markdown(extra, "demo")
                .unwrap_err()
                .contains("Unexpected frontmatter field: custom.")
        );
    }

    #[test]
    fn formats_skill_invocation_and_escapes_skill_root() {
        let skill = SkillConfig {
            name: "commit".into(),
            description: Some("Draft a conventional commit".into()),
            disabled: false,
            instructions: "Inspect staged diff first.".into(),
            frontmatter: Map::new(),
            source: None,
        };
        let path = Path::new("/tmp/a&b<c>/.cline/skills/commit/SKILL.md");
        let rendered = format_skill_invocation(&skill, path, Some(" -m \"fix\" "));
        assert_eq!(
            rendered,
            concat!(
                "<command-name>commit</command-name>\n",
                "<command-args>-m \"fix\"</command-args>\n",
                "<skill-root>/tmp/a&amp;b&lt;c&gt;/.cline/skills/commit</skill-root>\n",
                "<command-instructions>\n",
                "Description: Draft a conventional commit\n\n",
                "Inspect staged diff first.\n",
                "</command-instructions>"
            )
        );
        assert!(
            !strip_skill_roots(&rendered).contains("<skill-root>"),
            "strip_skill_roots should remove skill-root tags"
        );
    }
}
