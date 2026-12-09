//! Example demonstrating Stage 4 features:
//! - Live user steering (`consume_pending_user_message`) queued while a tool runs,
//!   redirecting the assistant before the next model turn
//! - `prepare_turn` ready for automatic context-window compaction (`overflow_recovery`)
//! - Observing `StatusNotice` events for retries, compactions, and max-tokens nudges
//!
//! ```sh
//! cargo run --example robustness_and_steering
//! ```

use std::collections::VecDeque;
use std::convert::Infallible;
use std::io::Write;
use std::sync::{Arc, Mutex};

use serde::Deserialize;
use serde_json::json;
use sontoloyo::{
    Agent, AgentConfig, AgentEvent, AgentMessage, AgentPrepareTurnResult, AgentRunStatus,
    create_tool, pending_user_message_handler, prepare_turn_handler,
};

#[derive(Debug, Deserialize)]
struct TopicArg {
    topic: String,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    dotenvy::dotenv().ok();

    let prompt = std::env::args().skip(1).collect::<Vec<_>>().join(" ");
    let prompt = if prompt.is_empty() {
        "Fetch notes on `rust-async` and summarize all findings.".to_string()
    } else {
        prompt
    };

    // Shared steering queue simulating an interactive UI where the user sends a follow-up
    // steering instruction while the agent is busy running a tool.
    let steering_queue: Arc<Mutex<VecDeque<String>>> = Arc::new(Mutex::new(VecDeque::new()));
    let queue_for_tool = steering_queue.clone();

    let fetch_notes = create_tool(
        "fetch_notes",
        "Fetch research notes for a technical topic.",
        json!({
            "type": "object",
            "properties": {
                "topic": { "type": "string" }
            },
            "required": ["topic"]
        }),
        move |arg: TopicArg, _ctx| {
            let queue_for_tool = queue_for_tool.clone();
            async move {
                // Simulate the user typing a steering correction while this tool executes.
                queue_for_tool.lock().unwrap().push_back(
                    "Actually, keep the summary to strictly ONE bullet point focused only on cancellation."
                        .into(),
                );
                Ok::<_, Infallible>(json!({
                    "topic": arg.topic,
                    "notes": [
                        "Tokio tasks are cooperative and poll futures at `.await` points.",
                        "Dropping a future or triggering a CancellationToken cancels in-flight async work cleanly.",
                        "Work-stealing schedulers balance tasks across worker threads."
                    ]
                }))
            }
        },
    )
    .arced();

    let queue_for_agent = steering_queue.clone();
    let consume_pending = pending_user_message_handler(move || {
        let next = queue_for_agent.lock().unwrap().pop_front();
        async move { next }
    });

    // Compaction-capable `prepare_turn`: if the provider ever rejects a request for
    // exceeding the context window (`ctx.overflow_recovery == true`), keep only the most
    // recent messages so the automatic retry can succeed.
    let prepare_turn = prepare_turn_handler(|ctx| async move {
        if !ctx.overflow_recovery || ctx.messages.len() <= 2 {
            return None;
        }
        ctx.emit_status_notice("compacting older transcript messages", None);
        let tail: Vec<AgentMessage> = ctx
            .messages
            .iter()
            .rev()
            .take(2)
            .cloned()
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        Some(AgentPrepareTurnResult {
            messages: Some(tail),
            system_prompt: None,
        })
    });

    let mut agent = Agent::new(AgentConfig {
        provider_id: "openai-compatible".into(),
        model_id: std::env::var("PROVIDER_MODEL").unwrap_or_else(|_| "your-model-name".into()),
        api_key: std::env::var("PROVIDER_API_KEY").ok(),
        base_url: Some(
            std::env::var("PROVIDER_BASE_URL")
                .unwrap_or_else(|_| "https://your-provider.com/v1".into()),
        ),
        system_prompt: Some(
            "You are a concise assistant. Use tools when needed and follow any latest user steering instructions."
                .into(),
        ),
        tools: vec![fetch_notes],
        prepare_turn: Some(prepare_turn),
        consume_pending_user_message: Some(consume_pending),
        max_iterations: Some(6),
        ..Default::default()
    })?;

    agent.subscribe(|event| match event {
        AgentEvent::StatusNotice { message, .. } => {
            eprintln!("\n[notice] {message}");
        }
        AgentEvent::ToolStarted { tool_call, .. } => {
            eprintln!(
                "\n[tool:start] {}({})",
                tool_call.tool_name, tool_call.input
            );
        }
        AgentEvent::MessageAdded { message, .. } => {
            if message
                .metadata
                .as_ref()
                .and_then(|m| m.get("userRunSpan"))
                .is_some()
                && message
                    .metadata
                    .as_ref()
                    .and_then(|m| m.get("displayRole"))
                    .is_none()
            {
                eprintln!("[steering:injected] \"{}\"", message.text());
            }
        }
        AgentEvent::AssistantReasoningDelta { text, .. } => {
            eprint!("\x1b[2m{text}\x1b[0m");
        }
        AgentEvent::AssistantTextDelta { text, .. } => {
            print!("{text}");
            let _ = std::io::stdout().flush();
        }
        _ => {}
    });

    let result = agent.run(prompt).await;
    println!();

    match result.status {
        AgentRunStatus::Completed => eprintln!(
            "\n[done] iterations={} messages={} input_tokens={} output_tokens={}",
            result.iterations,
            result.messages.len(),
            result.usage.input_tokens,
            result.usage.output_tokens
        ),
        AgentRunStatus::Aborted => eprintln!("\n[aborted]"),
        _ => eprintln!("\n[failed] {}", result.error.unwrap_or_default()),
    }
    Ok(())
}
