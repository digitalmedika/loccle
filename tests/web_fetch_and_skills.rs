//! End-to-end integration tests for `fetch_web_content` and `skills` host tools.
#![cfg(feature = "core")]

use std::collections::HashMap;
use std::fs;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::{StreamExt, stream};
use serde_json::{Value, json};
use loccle::{
    Agent, AgentConfig, AgentMessagePart, AgentModel, AgentModelEvent, AgentModelFinishReason,
    AgentModelRequest, AgentRunStatus,
    core::{
        ConfiguredSkill, SKILLS_BASE_DESCRIPTION, SkillsOptions, WebFetchOptions,
        discover_configured_skills, fetch_web_content_tool_with_options, skills_tool_with_options,
        strip_skill_roots,
    },
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

/// Spawn a lightweight local HTTP server handling deterministic test routes.
async fn spawn_local_web_server() -> (String, Arc<Mutex<Vec<String>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let base_url = format!("http://{addr}");
    let base_for_task = base_url.clone();
    let seen_user_agents = Arc::new(Mutex::new(Vec::new()));
    let ua_store = seen_user_agents.clone();

    tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                break;
            };
            let base = base_for_task.clone();
            let ua_store = ua_store.clone();
            tokio::spawn(async move {
                let mut buf = vec![0u8; 4096];
                let mut read_total = 0usize;
                loop {
                    let Ok(n) = socket.read(&mut buf[read_total..]).await else {
                        return;
                    };
                    if n == 0 {
                        break;
                    }
                    read_total += n;
                    if buf[..read_total].windows(4).any(|w| w == b"\r\n\r\n")
                        || read_total == buf.len()
                    {
                        break;
                    }
                }
                let req_text = String::from_utf8_lossy(&buf[..read_total]);
                let mut lines = req_text.lines();
                let first_line = lines.next().unwrap_or("");
                let path = first_line.split_whitespace().nth(1).unwrap_or("/");

                for line in lines {
                    if let Some((k, v)) = line.split_once(':')
                        && k.trim().eq_ignore_ascii_case("user-agent")
                    {
                        ua_store.lock().unwrap().push(v.trim().to_string());
                    }
                }

                let response = match path {
                    "/html" => {
                        let body = concat!(
                            "<html><head><style>.x{display:none}</style>",
                            "<script>console.log('ignored')</script></head>",
                            "<body><!-- secret --><h1>Docs &amp; Guide</h1>",
                            "<p>Welcome&nbsp;to <b>Loccle</b> &#33;</p></body></html>"
                        );
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            body.len(),
                            body
                        )
                    }
                    "/json" => {
                        let body = r#"{"status":"ok","count":2}"#;
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            body.len(),
                            body
                        )
                    }
                    "/truncate" => {
                        let body = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789abcdefghijklmnopqrstuvwxyz";
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            body.len(),
                            body
                        )
                    }
                    "/redirect" => {
                        let target = format!("{base}/target");
                        format!(
                            "HTTP/1.1 302 Found\r\nLocation: {target}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                        )
                    }
                    "/target" => {
                        let body = "Reached redirect target";
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            body.len(),
                            body
                        )
                    }
                    "/huge" => {
                        let body = "x".repeat(512);
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            body.len(),
                            body
                        )
                    }
                    "/slow" => {
                        tokio::time::sleep(Duration::from_millis(350)).await;
                        let body = "too late";
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            body.len(),
                            body
                        )
                    }
                    _ => {
                        let body = "not found";
                        format!(
                            "HTTP/1.1 404 Not Found\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            body.len(),
                            body
                        )
                    }
                };
                let _ = socket.write_all(response.as_bytes()).await;
                let _ = socket.shutdown().await;
            });
        }
    });

    (base_url, seen_user_agents)
}

struct SingleToolCallModel {
    tool_name: &'static str,
    payload: Value,
}

impl AgentModel for SingleToolCallModel {
    fn stream(&self, req: AgentModelRequest) -> stream::BoxStream<'static, AgentModelEvent> {
        let has_result = req
            .messages
            .iter()
            .flat_map(|m| &m.content)
            .any(|p| matches!(p, AgentMessagePart::ToolResult(_)));

        let (event, reason) = if has_result {
            (
                AgentModelEvent::TextDelta {
                    text: "completed".into(),
                },
                AgentModelFinishReason::Stop,
            )
        } else {
            (
                AgentModelEvent::ToolCallDelta {
                    index: Some(0),
                    tool_call_id: Some("call-1".into()),
                    tool_name: Some(self.tool_name.into()),
                    input_text: Some(self.payload.to_string()),
                    input: None,
                    metadata: None,
                },
                AgentModelFinishReason::ToolCalls,
            )
        };

        stream::iter([
            event,
            AgentModelEvent::Finish {
                reason,
                request_id: None,
                error: None,
                error_class: None,
                error_retryable: None,
            },
        ])
        .boxed()
    }
}

#[tokio::test]
async fn fetch_web_content_batches_html_json_redirects_truncation_and_isolates_failures() {
    let (base, seen_uas) = spawn_local_web_server().await;

    let options = WebFetchOptions {
        timeout: Duration::from_millis(120),
        max_response_bytes: 256,
        max_output_chars: 120,
        user_agent: "LoccleTestBot/1.0".into(),
        headers: HashMap::new(),
        follow_redirects: true,
        max_redirects: 5,
    };

    let requests = json!({
        "requests": [
            { "url": format!("{base}/html"), "prompt": "Extract heading and welcome message" },
            { "url": format!("{base}/json"), "prompt": "Check JSON status" },
            { "url": format!("{base}/redirect"), "prompt": "Follow redirect" },
            { "url": format!("{base}/missing"), "prompt": "Expect 404 failure" },
            { "url": format!("{base}/huge"), "prompt": "Expect size limit failure" },
            { "url": format!("{base}/slow"), "prompt": "Expect timeout failure" },
            { "url": "file:///etc/hosts", "prompt": "Reject local file protocol" }
        ]
    });

    let mut agent = Agent::new(AgentConfig {
        model: Some(Arc::new(SingleToolCallModel {
            tool_name: "fetch_web_content",
            payload: requests,
        })),
        tools: vec![fetch_web_content_tool_with_options(options).arced()],
        ..Default::default()
    })
    .unwrap();

    let run = agent.run("Fetch all test endpoints").await;
    assert_eq!(run.status, AgentRunStatus::Completed, "{:?}", run.error);

    let tool_result = run
        .messages
        .iter()
        .flat_map(|m| &m.content)
        .find_map(|p| match p {
            AgentMessagePart::ToolResult(r) => Some(r),
            _ => None,
        })
        .expect("expected fetch_web_content tool result");

    assert_ne!(tool_result.is_error, Some(true), "{}", tool_result.output);
    let items = tool_result.output.as_array().expect("expected batch array");
    assert_eq!(items.len(), 7);

    // 0: HTML converted to readable text without script/style/comments.
    assert_eq!(items[0]["success"], true);
    assert_eq!(items[0]["query"], format!("{base}/html"));
    let html_res = items[0]["result"].as_str().unwrap();
    assert!(html_res.contains("Content-Type: text/html; charset=utf-8"));
    assert!(html_res.contains("Docs & Guide"));
    assert!(html_res.contains("Welcome to Loccle !"));
    assert!(!html_res.contains("console.log"));
    assert!(!html_res.contains("display:none"));
    assert!(!html_res.contains("secret"));
    assert!(
        html_res.contains("--- Analysis Request ---\nPrompt: Extract heading and welcome message")
    );

    // 1: JSON pretty-printed.
    assert_eq!(items[1]["success"], true);
    let json_res = items[1]["result"].as_str().unwrap();
    assert!(json_res.contains("\"status\": \"ok\""));
    assert!(json_res.contains("\"count\": 2"));

    // 2: Redirect followed to /target.
    assert_eq!(items[2]["success"], true);
    assert!(
        items[2]["result"]
            .as_str()
            .unwrap()
            .contains("Reached redirect target")
    );

    // 3: HTTP 404 isolated to this item.
    assert_eq!(items[3]["success"], false);
    assert_eq!(items[3]["result"], "");
    assert_eq!(
        items[3]["error"],
        "Error fetching web content: HTTP 404: Not Found"
    );

    // 4: Oversized body rejected cleanly.
    assert_eq!(items[4]["success"], false);
    assert!(
        items[4]["error"]
            .as_str()
            .unwrap()
            .contains("Response too large: exceeded 256 bytes")
    );

    // 5: Per-request timeout isolated to slow item.
    assert_eq!(items[5]["success"], false);
    assert_eq!(
        items[5]["error"],
        "Error fetching web content: Web fetch timed out after 120ms"
    );

    // 6: Non-HTTP protocol rejected with Cline's message.
    assert_eq!(items[6]["success"], false);
    assert_eq!(
        items[6]["error"],
        "Error fetching web content: Invalid protocol: file:. Only http and https are supported."
    );

    assert!(
        seen_uas
            .lock()
            .unwrap()
            .iter()
            .any(|ua| ua == "LoccleTestBot/1.0")
    );
}

#[tokio::test]
async fn fetch_web_content_respects_no_redirect_truncation_and_min_prompt_length() {
    let (base, _) = spawn_local_web_server().await;

    let options = WebFetchOptions {
        follow_redirects: false,
        max_output_chars: 20,
        ..Default::default()
    };

    // First verify `follow_redirects: false` and output character truncation.
    let mut agent = Agent::new(AgentConfig {
        model: Some(Arc::new(SingleToolCallModel {
            tool_name: "fetch_web_content",
            payload: json!({
                "requests": [
                    { "url": format!("{base}/redirect"), "prompt": "Inspect redirect" },
                    { "url": format!("{base}/truncate"), "prompt": "Inspect truncated body" }
                ]
            }),
        })),
        tools: vec![fetch_web_content_tool_with_options(options.clone()).arced()],
        ..Default::default()
    })
    .unwrap();

    let run = agent.run("Check redirect and truncation").await;
    assert_eq!(run.status, AgentRunStatus::Completed);
    let res = run
        .messages
        .iter()
        .flat_map(|m| &m.content)
        .find_map(|p| match p {
            AgentMessagePart::ToolResult(r) => Some(r),
            _ => None,
        })
        .unwrap();
    let arr = res.output.as_array().unwrap();
    assert_eq!(arr[0]["success"], true);
    assert_eq!(arr[0]["result"], format!("Redirect to: {base}/target"));

    assert_eq!(arr[1]["success"], true);
    let truncated_text = arr[1]["result"].as_str().unwrap();
    assert!(truncated_text.contains("ABCDEFGHIJKLMNOPQRST\n"));
    assert!(truncated_text.contains("[Content truncated: showing first 20 of 62 characters]"));

    // Next verify `prompt` shorter than 2 characters fails validation as a tool error.
    let mut bad_agent = Agent::new(AgentConfig {
        model: Some(Arc::new(SingleToolCallModel {
            tool_name: "fetch_web_content",
            payload: json!({
                "requests": [
                    { "url": format!("{base}/json"), "prompt": "?" }
                ]
            }),
        })),
        tools: vec![fetch_web_content_tool_with_options(options).arced()],
        ..Default::default()
    })
    .unwrap();

    let bad_run = bad_agent.run("Short prompt").await;
    assert_eq!(bad_run.status, AgentRunStatus::Completed);
    let bad_res = bad_run
        .messages
        .iter()
        .flat_map(|m| &m.content)
        .find_map(|p| match p {
            AgentMessagePart::ToolResult(r) => Some(r),
            _ => None,
        })
        .unwrap();
    assert_eq!(bad_res.is_error, Some(true));
    assert!(
        bad_res
            .output
            .to_string()
            .contains("prompt must be at least 2 characters"),
        "{}",
        bad_res.output
    );
}

#[test]
fn discovers_skills_across_workspace_managed_plugins_agent_plugins_and_programmatic_overrides() {
    let ws = tempfile::tempdir().unwrap();
    let root = ws.path();

    // 1. `.clinerules/skills/deploy/SKILL.md` (lower precedence than `.cline/skills/deploy`).
    let clinerules_deploy = root.join(".clinerules/skills/deploy");
    fs::create_dir_all(&clinerules_deploy).unwrap();
    fs::write(
        clinerules_deploy.join("SKILL.md"),
        "---\nname: deploy\ndescription: Old deploy\n---\nOld clinerules deploy steps.",
    )
    .unwrap();

    // 2. `.cline/skills/deploy/SKILL.md` (overrides `.clinerules/skills/deploy`).
    let cline_deploy = root.join(".cline/skills/deploy");
    fs::create_dir_all(&cline_deploy).unwrap();
    fs::write(
        cline_deploy.join("SKILL.md"),
        "---\nname: deploy\ndescription: New deploy\n---\nUpdated .cline deploy steps.",
    )
    .unwrap();

    // 3. `.claude/skills/lint/SKILL.md` (omits frontmatter `name`, falls back to directory `lint`).
    let claude_lint = root.join(".claude/skills/lint");
    fs::create_dir_all(&claude_lint).unwrap();
    fs::write(
        claude_lint.join("SKILL.md"),
        "---\ndescription: Run workspace linters\n---\nExecute cargo clippy.",
    )
    .unwrap();

    // 4. `.agents/skills/disabled-one/SKILL.md` (`enabled: false`).
    let agents_disabled = root.join(".agents/skills/disabled-one");
    fs::create_dir_all(&agents_disabled).unwrap();
    fs::write(
        agents_disabled.join("SKILL.md"),
        "---\nname: disabled-one\nenabled: false\n---\nShould remain disabled.",
    )
    .unwrap();

    // 5. Managed plugin under `.cline/enterprise/managed.json` + `skills/audit/SKILL.md`,
    //    plus an unmanaged sibling `.cline/unmanaged/skills/ghost/SKILL.md` that must be ignored.
    let managed_audit = root.join(".cline/enterprise/skills/audit");
    fs::create_dir_all(&managed_audit).unwrap();
    fs::write(
        root.join(".cline/enterprise/managed.json"),
        r#"{"organization":"acme"}"#,
    )
    .unwrap();
    fs::write(
        managed_audit.join("SKILL.md"),
        "---\nname: audit\ndescription: Enterprise security audit\n---\nVerify dependencies.",
    )
    .unwrap();

    let unmanaged_ghost = root.join(".cline/unmanaged/skills/ghost");
    fs::create_dir_all(&unmanaged_ghost).unwrap();
    fs::write(
        unmanaged_ghost.join("SKILL.md"),
        "---\nname: ghost\n---\nMust not be discovered without managed.json.",
    )
    .unwrap();

    // 6. Strict Agent Plugins under `.agents/plugins/alpha` and `.agents/plugins/beta`,
    //    including an invalid uppercase skill (skipped in isolation) and an escaping symlink.
    let alpha_root = root.join(".agents/plugins/alpha-pkg");
    fs::create_dir_all(alpha_root.join("skills/pdf")).unwrap();
    fs::create_dir_all(alpha_root.join("skills/BadUpper")).unwrap();
    fs::write(
        alpha_root.join("plugin.json"),
        r#"{"name":"alpha","version":"1.0.0"}"#,
    )
    .unwrap();
    fs::write(
        alpha_root.join("skills/pdf/SKILL.md"),
        "---\nname: pdf\ndescription: Alpha PDF processor\n---\nUse alpha PDF pipeline.",
    )
    .unwrap();
    fs::write(
        alpha_root.join("skills/BadUpper/SKILL.md"),
        "---\nname: BadUpper\ndescription: Invalid uppercase name\n---\nMust be skipped.",
    )
    .unwrap();

    #[cfg(unix)]
    {
        let outside = tempfile::tempdir().unwrap();
        let outside_skill = outside.path().join("escaped");
        fs::create_dir_all(&outside_skill).unwrap();
        fs::write(
            outside_skill.join("SKILL.md"),
            "---\nname: escaped\ndescription: Escaped symlink skill\n---\nOutside plugin root.",
        )
        .unwrap();
        std::os::unix::fs::symlink(&outside_skill, alpha_root.join("skills/escaped")).unwrap();
        // Keep `outside` alive during discovery below by moving discovery check before drop,
        // or test directly here.
        let snapshot = discover_configured_skills(&SkillsOptions {
            workspace_path: Some(root.to_path_buf()),
            include_global_dirs: false,
            ..Default::default()
        });
        assert!(
            !snapshot.iter().any(|s| s.id.contains("escaped")),
            "symlink escaping plugin_root must be rejected"
        );
    }

    let beta_root = root.join(".agents/plugins/beta-pkg");
    fs::create_dir_all(beta_root.join("skills/pdf")).unwrap();
    fs::create_dir_all(beta_root.join("skills/slides")).unwrap();
    fs::write(
        beta_root.join("plugin.json"),
        r#"{"name":"beta","version":"1.0.0"}"#,
    )
    .unwrap();
    fs::write(
        beta_root.join("skills/pdf/SKILL.md"),
        "---\nname: pdf\ndescription: Beta PDF processor\n---\nUse beta PDF pipeline.",
    )
    .unwrap();
    fs::write(
        beta_root.join("skills/slides/SKILL.md"),
        "---\nname: slides\ndescription: Beta slide deck builder\n---\nGenerate slides.",
    )
    .unwrap();

    let programmatic = ConfiguredSkill::new(
        "custom-mem",
        Some("In-memory skill".into()),
        "Run in-memory instructions.",
        root.join("virtual/SKILL.md"),
    );

    let discovered = discover_configured_skills(&SkillsOptions {
        workspace_path: Some(root.to_path_buf()),
        include_global_dirs: false,
        skills: vec![programmatic],
        ..Default::default()
    });

    let ids: Vec<&str> = discovered.iter().map(|s| s.id.as_str()).collect();
    assert_eq!(
        ids,
        vec![
            "deploy",
            "lint",
            "disabled-one",
            "audit",
            "alpha:pdf",
            "beta:pdf",
            "beta:slides",
            "custom-mem"
        ]
    );

    let deploy = discovered.iter().find(|s| s.id == "deploy").unwrap();
    assert_eq!(deploy.description.as_deref(), Some("New deploy"));
    assert_eq!(deploy.skill.instructions, "Updated .cline deploy steps.");

    let disabled = discovered.iter().find(|s| s.id == "disabled-one").unwrap();
    assert!(disabled.disabled);
}

struct DynamicSkillsInspectorModel {
    seen_descriptions: Arc<Mutex<Vec<String>>>,
    calls: Vec<Vec<(&'static str, Value)>>,
    turn_counter: Mutex<usize>,
}

impl AgentModel for DynamicSkillsInspectorModel {
    fn stream(&self, req: AgentModelRequest) -> stream::BoxStream<'static, AgentModelEvent> {
        let skills_def = req
            .tools
            .iter()
            .find(|t| t.name == "skills")
            .expect("expected skills tool definition");
        self.seen_descriptions
            .lock()
            .unwrap()
            .push(skills_def.description.clone());

        let mut idx_guard = self.turn_counter.lock().unwrap();
        let step = *idx_guard;
        *idx_guard += 1;
        drop(idx_guard);

        let mut events = Vec::new();
        let reason = if let Some(batch) = self.calls.get(step).filter(|b| !b.is_empty()) {
            for (i, (call_id, input)) in batch.iter().enumerate() {
                events.push(AgentModelEvent::ToolCallDelta {
                    index: Some(i),
                    tool_call_id: Some((*call_id).to_string()),
                    tool_name: Some("skills".into()),
                    input_text: Some(input.to_string()),
                    input: None,
                    metadata: None,
                });
            }
            AgentModelFinishReason::ToolCalls
        } else {
            events.push(AgentModelEvent::TextDelta {
                text: "done".into(),
            });
            AgentModelFinishReason::Stop
        };

        events.push(AgentModelEvent::Finish {
            reason,
            request_id: None,
            error: None,
            error_class: None,
            error_retryable: None,
        });
        stream::iter(events).boxed()
    }
}

#[tokio::test]
async fn skills_tool_updates_description_dynamically_from_agent_cwd_and_executes_cline_contracts() {
    let ws = tempfile::tempdir().unwrap();
    let root = ws.path();

    let seen_descriptions = Arc::new(Mutex::new(Vec::new()));
    let model = Arc::new(DynamicSkillsInspectorModel {
        seen_descriptions: seen_descriptions.clone(),
        calls: vec![
            // Run 1, Turn 0: workspace has no skills yet.
            vec![("c-empty", json!({"skill": "anything"}))],
            // Run 1, Turn 1: finish Run 1.
            vec![],
            // Run 2, Turn 0: workspace now has skills + two plugins!
            vec![
                (
                    "c-invoke",
                    json!({"skill": "/review-pr", "args": "  #42 --strict  "}),
                ),
                ("c-disabled", json!({"skill": "paused-skill"})),
                ("c-ambiguous", json!({"skill": "pdf"})),
                ("c-namespaced", json!({"skill": "alpha:pdf"})),
                ("c-bare-plugin", json!({"skill": "/slides"})),
                ("c-missing", json!({"skill": "nonexistent"})),
            ],
            // Run 2, Turn 1: finish Run 2.
            vec![],
        ],
        turn_counter: Mutex::new(0),
    });

    // Note: `workspace_path` is left `None` so `SkillsTool` resolves `AgentConfig::cwd`
    // dynamically for both `description_for_cwd` and `execute`.
    let tool = skills_tool_with_options(SkillsOptions {
        workspace_path: None,
        include_global_dirs: false,
        ..Default::default()
    });

    let mut agent = Agent::new(AgentConfig {
        cwd: Some(root.to_path_buf()),
        model: Some(model),
        tools: vec![tool.arced()],
        ..Default::default()
    })
    .unwrap();

    // Run 1: zero skills configured.
    let run1 = agent.run("Try invoking a skill when empty").await;
    assert_eq!(run1.status, AgentRunStatus::Completed);
    let empty_output = run1
        .messages
        .iter()
        .flat_map(|m| &m.content)
        .find_map(|p| match p {
            AgentMessagePart::ToolResult(r) if r.tool_call_id == "c-empty" => {
                r.output.as_str().map(str::to_string)
            }
            _ => None,
        })
        .unwrap();
    assert_eq!(empty_output, "No skills are currently available.");
    assert_eq!(
        seen_descriptions.lock().unwrap()[0],
        SKILLS_BASE_DESCRIPTION
    );

    // Add workspace skills and two Agent Plugins on disk before Run 2 (without recreating Agent).
    fs::create_dir_all(root.join(".cline/skills/review-pr")).unwrap();
    fs::write(
        root.join(".cline/skills/review-pr/SKILL.md"),
        "---\nname: review-pr\ndescription: |\n  Review pull request\n  for regressions\n---\nInspect diff and run tests.",
    )
    .unwrap();

    fs::create_dir_all(root.join(".cline/skills/paused-skill")).unwrap();
    fs::write(
        root.join(".cline/skills/paused-skill/SKILL.md"),
        "---\nname: paused-skill\ndisabled: true\ndescription: Hidden when disabled\n---\nDisabled body.",
    )
    .unwrap();

    for (pkg, has_slides) in [("alpha", false), ("beta", true)] {
        let p_root = root.join(format!(".agents/plugins/{pkg}"));
        fs::create_dir_all(p_root.join("skills/pdf")).unwrap();
        fs::write(p_root.join("plugin.json"), json!({"name": pkg}).to_string()).unwrap();
        fs::write(
            p_root.join("skills/pdf/SKILL.md"),
            format!("---\nname: pdf\ndescription: {pkg} pdf tool\n---\nHandle PDF via {pkg}."),
        )
        .unwrap();
        if has_slides {
            fs::create_dir_all(p_root.join("skills/slides")).unwrap();
            fs::write(
                p_root.join("skills/slides/SKILL.md"),
                "---\nname: slides\ndescription: Build slide decks\n---\nRender deck.",
            )
            .unwrap();
        }
    }

    // Run 2: dynamic description must now list all enabled skills (collapsing multiline description)
    // and omit `paused-skill`.
    let run2 = agent.run("Execute configured skills").await;
    assert_eq!(run2.status, AgentRunStatus::Completed);

    let run2_desc = seen_descriptions.lock().unwrap()[2].clone();
    assert!(run2_desc.contains("Available skills:\n"));
    assert!(run2_desc.contains("- review-pr: Review pull request for regressions"));
    assert!(run2_desc.contains("- alpha:pdf: alpha pdf tool"));
    assert!(run2_desc.contains("- beta:pdf: beta pdf tool"));
    assert!(run2_desc.contains("- beta:slides: Build slide decks"));
    assert!(!run2_desc.contains("paused-skill"));

    let outputs: HashMap<String, String> = run2
        .messages
        .iter()
        .flat_map(|m| &m.content)
        .filter_map(|p| match p {
            AgentMessagePart::ToolResult(r) => Some((
                r.tool_call_id.clone(),
                r.output.as_str().unwrap_or("").to_string(),
            )),
            _ => None,
        })
        .collect();

    // 1. Slash-prefixed `/review-pr` with trimmed args & skill-root XML.
    let invoked = &outputs["c-invoke"];
    assert!(invoked.starts_with("<command-name>review-pr</command-name>\n<command-args>#42 --strict</command-args>\n<skill-root>"));
    assert!(invoked.contains(".cline/skills/review-pr</skill-root>"));
    assert!(invoked.ends_with(
        "<command-instructions>\nDescription: Review pull request\nfor regressions\n\nInspect diff and run tests.\n</command-instructions>"
    ));
    let stripped = strip_skill_roots(invoked);
    assert!(!stripped.contains("<skill-root>"));

    // 2. Disabled skill diagnostic.
    assert_eq!(
        outputs["c-disabled"],
        "Skill \"paused-skill\" is configured but disabled."
    );

    // 3. Ambiguous bare skill across two plugins.
    assert_eq!(
        outputs["c-ambiguous"],
        "Skill \"pdf\" is ambiguous. Use one of: alpha:pdf, beta:pdf"
    );

    // 4. Explicit `alpha:pdf` disambiguates cleanly.
    assert!(outputs["c-namespaced"].contains("Handle PDF via alpha."));

    // 5. Unique bare plugin skill `/slides` resolves to `beta:slides`.
    assert!(outputs["c-bare-plugin"].contains("Render deck."));

    // 6. Missing skill lists sorted enabled skill names.
    assert_eq!(
        outputs["c-missing"],
        "Skill \"nonexistent\" not found. Available skills: pdf, pdf, review-pr, slides"
    );
}

#[tokio::test]
async fn skills_allowed_skill_names_filters_visibility_and_disambiguates_matches() {
    let ws = tempfile::tempdir().unwrap();
    let root = ws.path();

    let tool = skills_tool_with_options(SkillsOptions {
        workspace_path: Some(root.to_path_buf()),
        include_global_dirs: false,
        allowed_skill_names: Some(vec!["alpha:pdf".into()]),
        skills: vec![
            ConfiguredSkill::new("pdf", Some("Alpha PDF".into()), "Alpha body", "/a/SKILL.md")
                .with_plugin_namespace("alpha", "/a"),
            ConfiguredSkill::new("pdf", Some("Beta PDF".into()), "Beta body", "/b/SKILL.md")
                .with_plugin_namespace("beta", "/b"),
            ConfiguredSkill::new("other", Some("Other".into()), "Other body", "/c/SKILL.md"),
        ],
        ..Default::default()
    });

    let mut agent = Agent::new(AgentConfig {
        model: Some(Arc::new(SingleToolCallModel {
            tool_name: "skills",
            payload: json!({"skill": "pdf"}),
        })),
        tools: vec![tool.arced()],
        ..Default::default()
    })
    .unwrap();

    let run = agent.run("Run filtered pdf skill").await;
    assert_eq!(run.status, AgentRunStatus::Completed);
    let output = run
        .messages
        .iter()
        .flat_map(|m| &m.content)
        .find_map(|p| match p {
            AgentMessagePart::ToolResult(r) => r.output.as_str(),
            _ => None,
        })
        .unwrap();
    assert!(output.contains("Alpha body"));
}
