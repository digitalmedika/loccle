//! Contoh agent sederhana dengan provider OpenAI-compatible.
//!
//! Variabel `PROVIDER_API_KEY`, `PROVIDER_BASE_URL`, dan `PROVIDER_MODEL`
//! dibaca dari environment atau file `.env` di root proyek:
//!
//! ```sh
//! cargo run --example simple -- "Jelaskan Rust dalam satu kalimat"
//! ```

use std::io::Write;

use sontoloyo::{Agent, AgentConfig, AgentEvent, AgentRunStatus};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Muat `.env` bila ada; variabel environment yang sudah di-set tetap diutamakan.
    dotenvy::dotenv().ok();

    let prompt = std::env::args().skip(1).collect::<Vec<_>>().join(" ");
    let prompt = if prompt.is_empty() {
        "Halo! Perkenalkan dirimu secara singkat.".to_string()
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

    // Stream teks ke stdout saat model menghasilkan output.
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

    // Ctrl+C membatalkan run.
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
            "\n[selesai] iterasi={} input_tokens={} output_tokens={}",
            result.iterations, result.usage.input_tokens, result.usage.output_tokens
        ),
        AgentRunStatus::Aborted => eprintln!("\n[dibatalkan]"),
        _ => eprintln!("\n[gagal] {}", result.error.unwrap_or_default()),
    }
    Ok(())
}
