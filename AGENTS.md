# AGENTS.md

## Project

Loccle is a Rust-based AI Agent SDK that mirrors the harness of the open source Cline project located at /home/digitalmedika/Documents/project/cline.

## Layout

- `src/lib.rs` — crate root and public re-exports.
- `src/types.rs` — shared type contracts: `AgentMessage`, `AgentMessagePart`, `AgentUsage`, `AgentModelEvent`, `AgentModelRequest`, `AgentModel` trait, `AgentRunResult`, `AgentEvent`.
- `src/agent.rs` — stateless agent loop (iterations, events, tool execution, hooks).
- `src/hooks.rs` — `AgentRuntimeHooks` (7 stages), plugins, tool policy/approval, `prepare_turn`.
- `src/tool.rs` — `AgentTool` trait and typed `create_tool` / `try_create_tool` builders.
- `src/llms/` — provider gateway: `create_model`, `openai-compatible` (alias `openai`) streaming over SSE, error classification.
- `src/core/` — stateful layer: sessions, persistence, message history, checkpoints, compaction, and host tools (`read_files` including image input, `search_codebase`, `run_commands`, `apply_patch`, `editor`, `fetch_web_content`, `skills`, `ask_question`, `submit_and_exit`).
- `examples/` — runnable examples (`simple.rs`, `tools.rs`, `hooks_and_plugins.rs`, `robustness_and_steering.rs`).
- `tests/` — unit and HTTP SSE integration tests plus fixtures.
- `PLAN.md` — architecture mapping (cline → loccle) and development stages.
- `README.md` — published crate overview; its code blocks are compiled as doctests.

## Conventions

- Dependency direction follows Cline: `types ← llms ← agent ← core`. Do not introduce cycles.
- Keep the crate single-package for now; a cargo workspace split (`loccle-shared`, `-llms`, `-agents`, `-core`) is a later stage.
- Public API mirrors Cline SDK naming and semantics where a counterpart exists. Document intentional deviations in `PLAN.md`.
- Async code uses `tokio`. Fallible public functions return `Result` with the crate `Error` type from `src/error.rs`.
- Host tools are opt-in, do not retry on failure, and inject `<hook_context source="ToolSuccess">` on success.
- Persisted formats (session manifest, compaction sidecar, checkpoint refs) are specific to this SDK, not Cline's on-disk format.

## Commands

```bash
cargo build
cargo test
cargo test --test openai_compatible_http
cargo run --example simple
```

## Environment

- `.env` is gitignored and must not be committed. Provider credentials are read at runtime and passed via `AgentConfig`.
- Copy `.env.example` to `.env` and fill in `PROVIDER_API_KEY`, `PROVIDER_BASE_URL`, `PROVIDER_MODEL`.
- Tests must not require network access; use the local mock SSE servers in `tests/`.
