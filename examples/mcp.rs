//! Example: connect to an MCP server (settings file or explicit registration),
//! discover its tools, and run them with `Agent`.
//!
//! Run with:
//! ```bash
//! MCP_SETTINGS_PATH=./mcp_settings.json cargo run --example mcp
//! ```

use loccle::core::mcp::{
    LoadMcpToolsOptions, McpServerRegistration, McpServerTransportConfig, load_mcp_tools,
    load_mcp_tools_from_settings_file,
};
use loccle::{Agent, AgentConfig, AgentEvent};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let _ = dotenvy::dotenv();

    let runtime = if let Ok(settings_path) = std::env::var("MCP_SETTINGS_PATH") {
        load_mcp_tools_from_settings_file(settings_path, LoadMcpToolsOptions::default()).await?
    } else if let Ok(mcp_url) = std::env::var("MCP_SERVER_URL") {
        load_mcp_tools(LoadMcpToolsOptions {
            registrations: vec![McpServerRegistration::new(
                "remote",
                McpServerTransportConfig::streamable_http(mcp_url),
            )],
            ..Default::default()
        })
        .await?
    } else {
        eprintln!(
            "Set MCP_SETTINGS_PATH (path to mcp_settings.json) or MCP_SERVER_URL to run this example."
        );
        return Ok(());
    };

    for (server, err) in &runtime.errors {
        eprintln!("[mcp] skipped server \"{server}\": {err}");
    }
    println!(
        "Loaded {} MCP tool(s): {:?}",
        runtime.tools.len(),
        runtime.tools.iter().map(|t| t.name()).collect::<Vec<_>>()
    );

    let provider_id = std::env::var("PROVIDER_ID").unwrap_or_else(|_| "openai-compatible".into());
    let model_id = std::env::var("PROVIDER_MODEL")?;
    let api_key = std::env::var("PROVIDER_API_KEY").ok();
    let base_url = std::env::var("PROVIDER_BASE_URL")
        .ok()
        .filter(|s| !s.is_empty());

    let mut agent = Agent::new(AgentConfig {
        provider_id,
        model_id,
        api_key,
        base_url,
        tools: runtime.tools.clone(),
        ..Default::default()
    })?;

    agent.subscribe(|event| match event {
        AgentEvent::AssistantTextDelta { text, .. } => print!("{text}"),
        AgentEvent::ToolStarted { tool_call, .. } => {
            eprintln!("\n[tool start] {}", tool_call.tool_name)
        }
        AgentEvent::ToolFinished { tool_call, .. } => {
            eprintln!("[tool done]  {}", tool_call.tool_name)
        }
        _ => {}
    });

    let result = agent
        .run("List the available MCP tools and briefly describe what each one can do.")
        .await;
    println!("\n\nStatus: {:?}", result.status);

    runtime.shutdown().await?;
    Ok(())
}
