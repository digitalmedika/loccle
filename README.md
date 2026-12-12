# loccle

A Rust AI agent SDK modeled after the [Cline](https://github.com/cline/cline) SDK harness.
Cline is TypeScript; loccle mirrors its contracts, event model, hook stages, and host tools in Rust.

Loccle is an SDK, not an application: you supply the model provider, the tools, and the policies.

## Features

- **In-memory agent loop** — multi-turn conversations, streaming events, tool execution, abort + steering handles.
- **OpenAI-compatible provider** — Chat Completions over SSE, includes the `openai` alias. Text, reasoning deltas, tool-call deltas, usage, and finish reason are parsed.
- **Anthropic provider** — native Messages API over SSE, with client tool calls, image tool results, and prompt-cache usage.
- **Gemini and OpenAI Responses providers** — native SSE, local function calls, image tool results, reasoning replay, and optional provider web search.
- **Typed tools** — `create_tool` / `try_create_tool` with schema normalization and JSON argument repair.
- **7 hook stages** — `before_run`, `after_run`, `before_model`, `after_model`, `before_tool`, `after_tool`, `on_event`, with stop/skip/override/append-context controls.
- **Plugins** — lazy one-time setup contributing tools and hooks, preserved across `restore()`.
- **Robustness** — retry with cancellable backoff, provider error classification, context-window and max-tokens recovery, live user steering.
- **Stateful core** — session store with atomic writes, managed sessions, message history with BM25-style search, per-turn checkpoints (git refs), crash recovery via PID reconciliation.
- **Compaction** — basic and agentic strategies, persisted sidecar, auto-compaction aware of input budget and tool schemas.
- **Opt-in host tools** — `read_files` (text + images), `search_codebase`, `run_commands`, `apply_patch`, `editor`, `fetch_web_content`, `skills`, `ask_question`, `submit_and_exit`, `spawn_agent`.
- **MCP (Model Context Protocol)** — native `stdio` (newline + `Content-Length` fallback), `streamableHttp` (JSON + SSE + `Mcp-Session-Id`), and legacy `sse` clients, `InMemoryMcpManager`, `mcp_settings.json` loader (including `npx mcp-remote` native upgrade), `create_mcp_tools`, `mcp_plugin`, and MCP Apps visibility/runtime.

## Install

```toml
[dependencies]
loccle = "0.1"
tokio = { version = "1", features = ["full"] }
serde = { version = "1", features = ["derive"] }
serde_json = "1"
```

Requires Rust 1.85 or newer (edition 2024).

| Cargo feature | What it includes |
| --- | --- |
| `core` (default) | `loccle::core`: sessions, persistence, compaction, and opt-in host tools. |
| `sqlite` | Enables `core` and adds SQLite session records. |
| No default features | In-memory runtime, typed tools, hooks, and provider adapters. Set `default-features = false` on the `loccle` dependency. |

## API guide

| Need | Start here |
| --- | --- |
| Send messages and follow-ups | `Agent::new(AgentConfig)`, then `Agent::run(input)` for each message. `continue_run()` adds no user message. |
| Consume streaming output | `Agent::subscribe` for `AgentEvent`; use the returned ID with `unsubscribe`. `AgentModelEvent` is the provider stream contract. |
| Use a custom provider | Implement `AgentModel` and pass it via `AgentConfig::model`. |
| Extend or constrain the runtime | Register typed tools via `create_tool`, hooks via `AgentRuntimeHooks`, and approval through `ToolPolicy` and `AgentConfig::request_tool_approval`. |
| Save and reopen conversations | With `core`, use `ManagedSession::create` or `resume`. For host-managed persistence, take `Agent::messages()` and restore with `Agent::restore`. |

See the [Rust API reference](https://docs.rs/loccle). `Agent::run` returns an
`AgentRunResult` even when execution fails or is aborted. Check `result.status`.
For `ManagedSession::run`, an `Ok(result)` means persistence succeeded; still
check the run status. A `SessionSaveError` retains the original run result.

## Quick start

```rust,no_run
use loccle::{Agent, AgentConfig, AgentEvent, AgentRunStatus};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut agent = Agent::new(AgentConfig {
        provider_id: "openai-compatible".into(),
        model_id: "gpt-4o-mini".into(),
        api_key: std::env::var("OPENAI_API_KEY").ok(),
        base_url: Some("https://api.openai.com/v1".into()),
        system_prompt: Some("You are a concise assistant.".into()),
        ..Default::default()
    })?;

    agent.subscribe(|event| {
        if let AgentEvent::AssistantTextDelta { text, .. } = event {
            print!("{text}");
        }
    });

    let result = agent.run("Explain Rust ownership in two sentences.").await;
    assert!(matches!(result.status, AgentRunStatus::Completed));
    Ok(())
}
```

### Gemini and OpenAI Responses

Set `provider_id` and credentials in `AgentConfig`, or use `examples/simple.rs`
with `PROVIDER_ID`, `PROVIDER_MODEL`, and `PROVIDER_API_KEY` in `.env`.
Leave `PROVIDER_BASE_URL` empty to use the default endpoint.

| Provider ID | Default endpoint | Native `model_options` examples |
| --- | --- | --- |
| `gemini` | `https://generativelanguage.googleapis.com/v1beta/models/{model}:streamGenerateContent?alt=sse` | `generationConfig: {"maxOutputTokens": 4096, "thinkingConfig": {"includeThoughts": true}}` |
| `openai-responses` (alias `openai-native`) | `https://api.openai.com/v1/responses` | `max_output_tokens: 4096`, `reasoning: {"effort": "low", "summary": "auto"}` |

For a proxy, Gemini appends `/v1beta` unless the base already ends in an API
version. OpenAI Responses appends `/responses` to the base API prefix. The
existing `openai` ID still uses Chat Completions.

Gemini preserves signed parts and Responses replays supported output items from
the local transcript. Responses defaults to `store: false` and requests encrypted
reasoning. No server-side conversation ID is needed. Reasoning and tool support
depend on the selected model.

Both providers accept `ModelTool::WebSearch(WebSearchModelTool::default())` on
supported models. Gemini does not accept additional search options; Responses
supports `allowed_domains` and `user_location`, not `blocked_domains` or
`max_uses`. A local tool named `web_search` takes precedence. Native searches are
executed and potentially billed by the provider, not run through local tool approval.

### Anthropic

```rust,no_run
use loccle::{Agent, AgentConfig};
use serde_json::{Map, json};

# fn main() -> Result<(), Box<dyn std::error::Error>> {
let agent = Agent::new(AgentConfig {
    provider_id: "anthropic".into(),
    model_id: std::env::var("ANTHROPIC_MODEL")?,
    api_key: Some(std::env::var("ANTHROPIC_API_KEY")?),
    model_options: Map::from_iter([("max_tokens".into(), json!(8192))]),
    ..Default::default()
})?;
# Ok(())
# }
```

The default endpoint is `https://api.anthropic.com/v1/messages`. For a proxy,
set `base_url` to its API root or a prefix ending in `/v1`. `max_tokens`
defaults to `4096`.

To enable Anthropic's native web search, add this field to `AgentConfig`:

```rust
use loccle::{AgentConfig, ModelTool, WebSearchModelTool};

let config = AgentConfig {
    model_tools: vec![ModelTool::WebSearch(WebSearchModelTool {
        max_uses: Some(3),
        ..Default::default()
    })],
    ..Default::default()
};
```

Anthropic runs the search without invoking local tools or their approval hooks.
Searches may incur provider charges. Set `allowed_domains` or `blocked_domains`
to restrict results. Tool activity appears in `ToolStarted` and `ToolFinished`
events and in `metadata.modelToolActivities`; citations are available in
`metadata.citations`. Display citations alongside Claude's answer. Keep canonical
message metadata intact when resuming a conversation: it contains the encrypted
search results required for replay. A local tool with the same name takes precedence.
Native search is not supported by Loccle's OpenAI Chat Completions adapter.

## Tools

```rust,no_run
# use std::convert::Infallible;
use loccle::{Agent, AgentConfig, create_tool};
use serde::{Deserialize, Serialize};
use serde_json::json;

#[derive(Deserialize)]
struct WeatherInput { city: String }

#[derive(Serialize)]
struct WeatherOutput { forecast: String }

# fn main() -> Result<(), Box<dyn std::error::Error>> {
let get_weather = create_tool(
    "get_weather",
    "Return the current weather for a city.",
    json!({
        "type": "object",
        "properties": { "city": { "type": "string" } },
        "required": ["city"],
    }),
    |input: WeatherInput, _ctx| async move {
        Ok::<_, Infallible>(WeatherOutput { forecast: format!("sunny in {}", input.city) })
    },
)
.arced();

let agent = Agent::new(AgentConfig {
    provider_id: "openai".into(),
    model_id: "gpt-4o-mini".into(),
    api_key: std::env::var("OPENAI_API_KEY").ok(),
    tools: vec![get_weather],
    ..Default::default()
})?;
# Ok(())
# }
```

Host tools are registered explicitly. `cwd` is not a security sandbox; pair writing tools with policies or approval:

```rust,no_run
# #[cfg(feature = "core")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
use loccle::{AgentConfig, core::{editor_tool, read_files_tool, search_codebase_tool}};

let config = AgentConfig {
    cwd: Some(std::env::current_dir()?),
    tools: vec![
        read_files_tool().arced(),
        search_codebase_tool().arced(),
        editor_tool().arced(),
    ],
    ..Default::default()
};
# Ok(())
}
# #[cfg(not(feature = "core"))]
# fn main() {}
```

## Sessions, persistence, and history

```rust,no_run
# #[cfg(feature = "core")]
#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
use loccle::{AgentConfig, AgentMessage};
use loccle::core::{ManagedSession, SessionSearchInput, SessionStore};

let store = SessionStore::new("agent-sessions");
let config = AgentConfig {
    provider_id: "openai".into(),
    model_id: "gpt-4o-mini".into(),
    api_key: std::env::var("OPENAI_API_KEY").ok(),
    ..Default::default()
};
let mut session = ManagedSession::create(store.clone(), "chat", config)?;

let result = session.run("Help me review src/lib.rs").await?;
assert_eq!(result.status, loccle::AgentRunStatus::Completed);
let messages: Vec<AgentMessage> = session.read_live_messages()?;

let hits = store.search_messages(&SessionSearchInput::new("review"))?;
println!("{} messages, {} hits", messages.len(), hits.len());
# Ok(())
}
# #[cfg(not(feature = "core"))]
# fn main() {}
```

Persisted formats (session manifest, compaction sidecar, checkpoint refs) are specific to loccle,
not Cline's on-disk format.

Use `read_messages` for canonical replay, and `read_display_messages` for UI presentation.
The display projection renders recorded model-tool activities as tool blocks without
changing the persisted transcript. Use `list_history_records` for titles, prompts, and
usage metadata alongside the lightweight `list_history` API.

To branch a persisted conversation, call `store.fork_session(ForkSessionInput::new(source, target))`
and resume the target with `ManagedSession::resume`. Use `store.session_graph()` to read fork lineage.
Forks copy conversation history, not the workspace or the active runtime.

Session records are file-backed by default. With the `sqlite` feature, use
`SessionStore::with_persistence_adapter(root, SqliteSessionPersistence::open(db_path)?)`
to keep session records in SQLite while transcripts and sidecars remain files. Pass
`SessionManifestStore::from_store(&store)` to checkpoint options so they use the
same backend. Selecting an adapter does not migrate existing file manifests.

## Sub-agent delegation

Register `spawn_agent` on the parent to delegate focused tasks, as in Cline. Calls
in the same parallel batch can overlap, but the parent waits for their results.
The host explicitly selects the child model, tools, and approval policy; the child
does not inherit the parent's messages or tools. Parent cancellation stops the child.

```rust
# #[cfg(feature = "core")]
# fn main() {
use loccle::{AgentConfig, core::{SpawnAgentOptions, read_files_tool, spawn_agent_tool}};

let model_config = AgentConfig {
    provider_id: "openai".into(),
    model_id: "gpt-4o-mini".into(),
    api_key: std::env::var("OPENAI_API_KEY").ok(),
    ..Default::default()
};
let child = AgentConfig {
    tools: vec![read_files_tool().arced()],
    max_iterations: Some(8),
    ..model_config.clone()
};
let parent = AgentConfig {
    tools: vec![spawn_agent_tool(SpawnAgentOptions::new(child)).arced()],
    ..model_config
};
# }
# #[cfg(not(feature = "core"))]
# fn main() {}
```

Use `SpawnAgentOptions::with_config_provider` to select settings per call, or set
`session_store` to persist each child's transcript and terminal status under its
conversation ID. `on_sub_agent_start` exposes that ID. Without a store the child
is ephemeral. Child token usage is returned in the tool result, not added to the
parent's usage.

## Hooks and policies

```rust,no_run
use loccle::{AgentConfig, AgentRuntimeHooks, ToolPolicy};

let hooks = AgentRuntimeHooks::new();

let mut config = AgentConfig::default();
config.hooks = Some(hooks);
config.tool_policies.insert("*".into(), ToolPolicy {
    enabled: Some(true),
    auto_approve: Some(true),
});
```

See `examples/hooks_and_plugins.rs` for stop/skip/override behavior and
`examples/robustness_and_steering.rs` for retries and mid-run steering.

## Examples

```bash
cp .env.example .env   # fill in PROVIDER_API_KEY, PROVIDER_BASE_URL, PROVIDER_MODEL
cargo run --example simple
cargo run --example tools
cargo run --example hooks_and_plugins
cargo run --example robustness_and_steering
MCP_SETTINGS_PATH=./mcp_settings.json cargo run --example mcp
```

## Architecture

Dependency direction mirrors Cline: `core` builds on the runtime (`agent`,
`hooks`, `tool`); the runtime uses shared `types` and the provider gateway.
Provider adapters depend on shared contracts (`types`, `error`), not the
runtime or `core`. No lower layer depends on `core`.

| Module | Responsibility |
| --- | --- |
| `loccle::types` | Shared contracts: messages, parts, usage, model events/requests, `AgentModel`, `AgentEvent`, `CompletionPolicy` |
| `loccle::llms` | Provider gateway, `create_model`, OpenAI-compatible and Anthropic SSE streaming, error classification |
| `loccle::agent` | In-memory loop: iterations, events, tool execution, retry, steering |
| `loccle::hooks` | Hook stages, plugins, tool policy/approval, `prepare_turn`, steering handlers |
| `loccle::tool` | `AgentTool` trait, typed builders, schema/argument normalization |
| `loccle::core` | Stateful layer: sessions, persistence, history, checkpoints, compaction, host tools, MCP |

The crate remains a single package. The `core` feature is the first packaging
boundary; a Cargo workspace split is deferred.

## Not implemented yet

- Native providers: OpenRouter, Ollama.
- Model catalog (`ModelInfo`: context window, pricing, capabilities) and cost accounting.
- Sub-agents / spawn.

## Testing

```bash
cargo test
cargo test --test openai_compatible_http
cargo test --test anthropic_http
cargo test --test native_providers_http
cargo test --test mcp_integration
cargo test --no-default-features
cargo test --all-features
```

Tests do not require network access; HTTP integration tests use local mock SSE servers.

## Security notes

- Keep credentials out of source and out of git; read them at runtime and pass via `AgentConfig`.
- Writing tools (`editor`, `apply_patch`) and command execution (`run_commands`) act with your
  process privileges. Enable them deliberately, scope `cwd`, and use tool approval for review.
- `read_files` with image support forwards file bytes to the model provider. Only enable it for
  workspaces where that is acceptable.

## License

MIT. See [LICENSE](LICENSE).

