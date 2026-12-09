//! Simple agent example using an OpenAI-compatible provider.
//!
//! `PROVIDER_API_KEY`, `PROVIDER_BASE_URL`, and `PROVIDER_MODEL` are read from
//! the environment or a `.env` file at the project root:
//!
//! ```sh
//! cargo run --example simple -- "Explain Rust in one sentence"
//! ```

use std::io::Write;

use sontoloyo::{Agent, AgentConfig, AgentEvent, AgentRunStatus};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Load `.env` if present; existing environment variables take precedence.
    dotenvy::dotenv().ok();

    let prompt = std::env::args().skip(1).collect::<Vec<_>>().join(" ");
    let prompt = if prompt.is_empty() {
        "Hello! Introduce yourself briefly.".to_string()
    } else {
        prompt
    };

    let mut agent = Agent::new(AgentConfig {
        provider_id: "openai-compatible".into(),
        model_id: std::env::var("PROVIDER_MODEL").unwrap_or_else(|_| "your-model-name".into()),
        api_key: std::env::var("PROVIDER_API_KEY").ok(),
        base_url: Some(
            std::env::var("PROVIDER_BASE_URL")
                .unwrap_or_else(|_| "https://your-provider.com/v1".into()),
        ),
        system_prompt: Some("You are a concise assistant.".into()),
        ..Default::default()
    })?;

    // Stream text to stdout as the model generates output.
    agent.subscribe(|event| match event {
        AgentEvent::AssistantReasoningDelta { text, .. } => {
            eprint!("\x1b[2m{text}\x1b[0m");
        }
        AgentEvent::AssistantTextDelta { text, .. } => {
            print!("{text}");
            let _ = std::io::stdout().flush();
        }
        _ => {}
    });

    // Cancel the active run on Ctrl+C.
    let abort = agent.abort_handle();
    tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            abort.abort();
        }
    });

    let result = agent.run(prompt).await;
    println!();

    match result.status {
        AgentRunStatus::Completed => eprintln!(
            "\n[done] iterations={} input_tokens={} output_tokens={}",
            result.iterations, result.usage.input_tokens, result.usage.output_tokens
        ),
        AgentRunStatus::Aborted => eprintln!("\n[aborted]"),
        _ => eprintln!("\n[failed] {}", result.error.unwrap_or_default()),
    }
    Ok(())
}
