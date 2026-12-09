//! Agent example with tool calling (mirroring the `@cline/agents` Quick Start),
//! using an OpenAI-compatible provider from environment variables or `.env`.
//!
//! ```sh
//! cargo run --example tools
//! cargo run --example tools -- "Compare the weather in Jakarta and Tokyo, then compute the temperature difference"
//! ```

use std::convert::Infallible;
use std::io::Write;

use serde::{Deserialize, Serialize};
use serde_json::json;
use sontoloyo::{Agent, AgentConfig, AgentEvent, AgentRunStatus, ToolExecutionMode, create_tool};

#[derive(Debug, Deserialize)]
struct WeatherInput {
    city: String,
}

#[derive(Debug, Serialize)]
struct WeatherOutput {
    city: String,
    forecast: &'static str,
    temp_celsius: i32,
}

#[derive(Debug, Deserialize)]
struct CalcInput {
    op: String,
    a: f64,
    b: f64,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    dotenvy::dotenv().ok();

    let prompt = std::env::args().skip(1).collect::<Vec<_>>().join(" ");
    let prompt = if prompt.is_empty() {
        "Compare the current weather in Jakarta and Bandung, then calculate the temperature difference in Celsius."
            .to_string()
    } else {
        prompt
    };

    let get_weather = create_tool(
        "get_weather",
        "Return the current weather and temperature (Celsius) for a city.",
        json!({
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "description": "City name, e.g. Jakarta or Bandung"
                }
            },
            "required": ["city"]
        }),
        |input: WeatherInput, ctx| async move {
            ctx.emit_update(json!({ "status": format!("fetching weather for {}", input.city) }));
            let lower = input.city.to_lowercase();
            let (forecast, temp_celsius) = match lower.as_str() {
                s if s.contains("jakarta") => ("partly cloudy", 33),
                s if s.contains("bandung") => ("cool and cloudy", 24),
                s if s.contains("tokyo") => ("sunny", 18),
                _ => ("sunny", 28),
            };
            Ok::<_, Infallible>(WeatherOutput {
                city: input.city,
                forecast,
                temp_celsius,
            })
        },
    )
    .execution_mode(ToolExecutionMode::Parallel)
    .arced();

    let calculate = create_tool(
        "calculate",
        "Evaluate a basic arithmetic operation (`add`, `sub`, `mul`, `div`) on two numbers.",
        json!({
            "type": "object",
            "properties": {
                "op": {
                    "type": "string",
                    "enum": ["add", "sub", "mul", "div"]
                },
                "a": { "type": "number" },
                "b": { "type": "number" }
            },
            "required": ["op", "a", "b"]
        }),
        |input: CalcInput, _ctx| async move {
            let result = match input.op.as_str() {
                "add" => input.a + input.b,
                "sub" => input.a - input.b,
                "mul" => input.a * input.b,
                "div" => {
                    if input.b == 0.0 {
                        return Err("division by zero is not allowed");
                    }
                    input.a / input.b
                }
                _ => return Err("unknown operation; use add, sub, mul, or div"),
            };
            Ok(json!({ "result": result }))
        },
    )
    .arced();

    let mut agent = Agent::new(AgentConfig {
        provider_id: "openai-compatible".into(),
        model_id: std::env::var("PROVIDER_MODEL").unwrap_or_else(|_| "your-model-name".into()),
        api_key: std::env::var("PROVIDER_API_KEY").ok(),
        base_url: Some(
            std::env::var("PROVIDER_BASE_URL")
                .unwrap_or_else(|_| "https://your-provider.com/v1".into()),
        ),
        system_prompt: Some(
            "You are a concise assistant. Use the available tools to answer accurately.".into(),
        ),
        tools: vec![get_weather, calculate],
        max_iterations: Some(8),
        ..Default::default()
    })?;

    agent.subscribe(|event| match event {
        AgentEvent::TurnStarted { iteration, .. } => {
            eprintln!("\n--- [turn {iteration}] ---");
        }
        AgentEvent::AssistantReasoningDelta { text, .. } => {
            eprint!("\x1b[2m{text}\x1b[0m");
        }
        AgentEvent::AssistantTextDelta { text, .. } => {
            print!("{text}");
            let _ = std::io::stdout().flush();
        }
        AgentEvent::ToolStarted { tool_call, .. } => {
            eprintln!(
                "\n[tool:start] {}({}) id={}",
                tool_call.tool_name, tool_call.input, tool_call.tool_call_id
            );
        }
        AgentEvent::ToolUpdated {
            tool_call, update, ..
        } => {
            eprintln!("[tool:update] {}: {update}", tool_call.tool_name);
        }
        AgentEvent::ToolFinished {
            tool_call, message, ..
        } => {
            if let Some(res) = message.tool_results().next() {
                eprintln!(
                    "[tool:done] {} -> {} (error={})",
                    tool_call.tool_name,
                    res.output,
                    res.is_error.unwrap_or(false)
                );
            }
        }
        _ => {}
    });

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
