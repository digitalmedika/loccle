# loccle

A Rust AI agent SDK modeled after the [Cline](https://github.com/cline/cline) SDK harness.
Cline is TypeScript; loccle mirrors its contracts, event model, hook stages, and host tools in Rust.

Loccle is an SDK, not an application: you supply the model provider, the tools, and the policies.

## Features

- **Stateless agent loop** — iterations, streaming events, tool execution, abort + steering handles.
- **OpenAI-compatible provider** — Chat Completions over SSE, includes the `openai` alias. Text, reasoning deltas, tool-call deltas, usage, and finish reason are parsed.
- **Typed tools** — `create_tool` / `try_create_tool` with schema normalization and JSON argument repair.
- **7 hook stages** — `before_run`, `after_run`, `before_model`, `after_model`, `before_tool`, `after_tool`, `on_event`, with stop/skip/override/append-context controls.
- **Plugins** — lazy one-time setup contributing tools and hooks, preserved across `restore()`.
- **Robustness** — retry with cancellable backoff, provider error classification, context-window and max-tokens recovery, live user steering.
- **Stateful core** — session store with atomic writes, managed sessions, message history with BM25-style search, per-turn checkpoints (git refs), crash recovery via PID reconciliation.
- **Compaction** — basic and agentic strategies, persisted sidecar, auto-compaction aware of input budget and tool schemas.
- **Opt-in host tools** — `read_files` (text + images), `search_codebase`, `run_commands`, `apply_patch`, `editor`, `fetch_web_content`, `skills`, `ask_question`, `submit_and_exit`.

## Install

```toml
[dependencies]
loccle = "0.1"
tokio = { version = "1", features = ["full"] }
serde = { version = "1", features = ["derive"] }
serde_json = "1"
```

Requires Rust 1.85 or newer (edition 2024).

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
    tools: vec![get_weather],
    ..Default::default()
})?;
# Ok(())
# }
```

Host tools are registered explicitly. `cwd` is not a security sandbox; pair writing tools with policies or approval:

```rust,no_run
use loccle::{AgentConfig, core::{editor_tool, read_files_tool, search_codebase_tool}};

# fn main() -> Result<(), Box<dyn std::error::Error>> {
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
# }
```

## Sessions, persistence, and history

```rust,no_run
use loccle::{AgentConfig, AgentMessage};
use loccle::core::{ManagedSession, SessionSearchInput, SessionStore};

# #[tokio::main]
# async fn main() -> Result<(), Box<dyn std::error::Error>> {
let store = SessionStore::new("agent-sessions");
let mut session = ManagedSession::create(store.clone(), "chat", AgentConfig::default())?;

session.run("read_files src/lib.rs").await;
let messages: Vec<AgentMessage> = session.read_live_messages()?;

let hits = store.search_messages(&SessionSearchInput::new("read_files"))?;
println!("{} hits", hits.len());
# Ok(())
# }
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
```

## Architecture

Dependency direction mirrors Cline: `types ← llms ← agent ← core`. No cycles.

| Module | Responsibility |
| --- | --- |
| `loccle::types` | Shared contracts: messages, parts, usage, model events/requests, `AgentModel`, `AgentEvent`, `CompletionPolicy` |
| `loccle::llms` | Provider gateway, `create_model`, OpenAI-compatible SSE streaming, error classification |
| `loccle::agent` | Stateless loop: iterations, events, tool execution, retry, steering |
| `loccle::hooks` | Hook stages, plugins, tool policy/approval, `prepare_turn`, steering handlers |
| `loccle::tool` | `AgentTool` trait, typed builders, schema/argument normalization |
| `loccle::core` | Stateful layer: sessions, persistence, history, checkpoints, compaction, host tools |

The crate is currently a single package; a cargo workspace split (`loccle-shared`, `-llms`,
`-agents`, `-core`) is planned.

## Not implemented yet

- Native providers: Anthropic, Gemini, OpenAI Responses, OpenRouter, Ollama.
- Model catalog (`ModelInfo`: context window, pricing, capabilities) and cost accounting.
- Sub-agents / spawn, MCP.
- Session fork/graph, rich history metadata, alternate storage backends.

## Testing

```bash
cargo test
cargo test --test openai_compatible_http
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

