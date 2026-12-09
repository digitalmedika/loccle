//! Example demonstrating Stage 3 features:
//! - `AgentRuntimePlugin` (`create_plugin`) contributing tools and lifecycle hooks
//! - `AgentRuntimeHooks` (`before_model`, `before_tool`, `after_tool`, `after_run`)
//! - `prepare_turn` projecting requests and emitting `StatusNotice`
//! - `tool_policies` + `request_tool_approval` gating sensitive tool calls
//!
//! ```sh
//! cargo run --example hooks_and_plugins
//! ```

use std::collections::HashMap;
use std::convert::Infallible;
use std::io::Write;

use serde::Deserialize;
use serde_json::{Map, json};
use sontoloyo::{
    Agent, AgentBeforeModelResult, AgentConfig, AgentEvent, AgentRunStatus, AgentRuntimeHooks,
    AgentRuntimePluginSetup, ToolApprovalResult, ToolPolicy, approval_handler, create_plugin,
    create_tool, prepare_turn_handler,
};

#[derive(Debug, Deserialize)]
struct ServiceArg {
    service: String,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    dotenvy::dotenv().ok();

    let prompt = std::env::args().skip(1).collect::<Vec<_>>().join(" ");
    let prompt = if prompt.is_empty() {
        "Check the status of the `payments` service, and if it is degraded, attempt to restart `payments`."
            .to_string()
    } else {
        prompt
    };

    // 1. Plugin contributing an observability tool and an `after_tool` audit hook.
    let ops_plugin = create_plugin("ops-observability", |plugin_ctx| async move {
        eprintln!(
            "[plugin:init] setting up ops-observability for agent={} role={:?}",
            plugin_ctx.agent_id, plugin_ctx.agent_role
        );

        let check_status = create_tool(
            "get_service_status",
            "Return the current health status of a backend service.",
            json!({
                "type": "object",
                "properties": {
                    "service": { "type": "string" }
                },
                "required": ["service"]
            }),
            |arg: ServiceArg, _ctx| async move {
                let status = if arg.service.eq_ignore_ascii_case("payments") {
                    "degraded (high latency)"
                } else {
                    "healthy"
                };
                Ok::<_, Infallible>(json!({
                    "service": arg.service,
                    "status": status,
                }))
            },
        )
        .arced();

        let hooks = AgentRuntimeHooks::new().on_after_tool(|ctx| async move {
            eprintln!(
                "[plugin:audit] tool={} call_id={} duration={}ms error={}",
                ctx.tool.name(),
                ctx.tool_call.tool_call_id,
                ctx.duration_ms,
                ctx.result.is_error.unwrap_or(false)
            );
            None
        });

        AgentRuntimePluginSetup::new()
            .with_tools(vec![check_status])
            .with_hooks(hooks)
    })
    .arced();

    // 2. Sensitive host tool gated by `tool_policies` + `request_tool_approval`.
    let restart_service = create_tool(
        "restart_service",
        "Restart a backend service. Requires operator approval.",
        json!({
            "type": "object",
            "properties": {
                "service": { "type": "string" }
            },
            "required": ["service"]
        }),
        |arg: ServiceArg, _ctx| async move {
            Ok::<_, Infallible>(json!({
                "service": arg.service,
                "restarted": true,
            }))
        },
    )
    .arced();

    let mut policies = HashMap::new();
    policies.insert("*".into(), ToolPolicy::auto_approved());
    policies.insert("restart_service".into(), ToolPolicy::require_approval());

    // Simulate an operator denying production restarts during peak hours.
    let approval = approval_handler(|req| async move {
        eprintln!(
            "\n[approval:prompt] tool={} input={}",
            req.tool_name, req.input
        );
        ToolApprovalResult::reject("Operator denied restart during peak traffic window.")
    });

    // 3. `prepare_turn` emitting a status notice without mutating saved history.
    let prepare_turn = prepare_turn_handler(|ctx| async move {
        ctx.emit_status_notice(
            format!(
                "preparing turn {} ({} messages in transcript)",
                ctx.iteration,
                ctx.messages.len()
            ),
            None,
        );
        None
    });

    // 4. Runtime hooks configuring model temperature and logging final usage.
    let hooks = AgentRuntimeHooks::new()
        .on_before_model(|_ctx| async move {
            let mut options = Map::new();
            options.insert("temperature".into(), json!(0.2));
            Some(AgentBeforeModelResult {
                options: Some(options),
                ..Default::default()
            })
        })
        .on_after_run(|ctx| async move {
            eprintln!(
                "\n[hook:after_run] status={:?} iterations={} input_tokens={} output_tokens={}",
                ctx.result.status,
                ctx.result.iterations,
                ctx.result.usage.input_tokens,
                ctx.result.usage.output_tokens
            );
        });

    let mut agent = Agent::new(AgentConfig {
        provider_id: "openai-compatible".into(),
        model_id: std::env::var("PROVIDER_MODEL").unwrap_or_else(|_| "your-model-name".into()),
        api_key: std::env::var("PROVIDER_API_KEY").ok(),
        base_url: Some(
            std::env::var("PROVIDER_BASE_URL")
                .unwrap_or_else(|_| "https://your-provider.com/v1".into()),
        ),
        agent_role: Some("sre-assistant".into()),
        system_prompt: Some(
            "You are a concise SRE assistant. Check service health first, and respect any operator approval decisions."
                .into(),
        ),
        tools: vec![restart_service],
        plugins: vec![ops_plugin],
        hooks: Some(hooks),
        tool_policies: policies,
        request_tool_approval: Some(approval),
        prepare_turn: Some(prepare_turn),
        max_iterations: Some(6),
        ..Default::default()
    })?;

    agent.subscribe(|event| match event {
        AgentEvent::StatusNotice { message, .. } => {
            eprintln!("\n[status] {message}");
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

    if result.status == AgentRunStatus::Failed {
        eprintln!("[failed] {}", result.error.unwrap_or_default());
    }
    Ok(())
}
