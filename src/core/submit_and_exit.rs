//! Opt-in `submit_and_exit` terminal completion host tool
//! (equivalent to `createSubmitAndExitTool`, `SubmitInputSchema`, and
//! `VerifySubmitExecutor` in `@cline/core`).

use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::{AgentToolContext, FunctionTool, ToolError, create_tool};

const DEFAULT_SUBMIT_TIMEOUT_MS: u64 = 15_000;
const MIN_SUMMARY_CHARS: usize = 10;

/// Model-facing description for `submit_and_exit` (matching `createSubmitAndExitTool` in `@cline/core`).
pub const SUBMIT_AND_EXIT_DESCRIPTION: &str = concat!(
    "Submit the final answer and exit the conversation. ",
    "For example, submit a summary of the investigation and confirm the issue is resolved. ",
    "You should only submit once all necessary steps are completed AND you have verified the result by execution. ",
    "Before calling this, re-read the task, then confirm from your own tool output that every required file exists at the specified path and that its contents match the expected format, data types, and values. ",
    "If the task provides tests, run them and confirm they pass; if it does not, run your own solution end to end and read the output back as evidence. ",
    "Do not submit on the assumption that your solution works — submit because you have observed evidence that it does. ",
    "Provide a summary of the investigation and confirm the issue is resolved."
);

const SUMMARY_FIELD_DESCRIPTION: &str = concat!(
    "Summarization of the investigation, steps taken, and resolution status to submit at the end of the session. ",
    "Before submitting, re-read the task requirements together with any provided tests or assertions, ",
    "and confirm from your own tool output — not from assumption — that your solution produces the expected results at the expected file locations."
);

const VERIFIED_FIELD_DESCRIPTION: &str = concat!(
    "Have you verified that the issue is resolved to the best of your knowledge, including updating and creating all the requested files and items? ",
    "'True' if you have completed the investigation and gathered concrete evidence that every requirement is met.\n",
    "'False' if you have done all you can but cannot resolve the issue or if you are stuck and cannot proceed further.\n",
    "IMPORTANT: verify by EXECUTION, not by assumption. Before setting 'true' you must have observed evidence in this session that your solution works:\n",
    "- If the task provides or references specific tests, run those exact test(s) and include the passing output in your reasoning. If they still fail, revise and re-run.\n",
    "- If no tests are provided, construct your own check: actually run the program, script, or command you produced; confirm every required output file exists at the exact path requested; and confirm its contents match the required format, data types, and values. Read the output back as evidence.\n",
    "Phrases like \"assume it works\", \"should be correct\", or \"probably fine\" are NOT verification. ",
    "Do NOT set 'true' unless your tool output shows the requirements are met; if you cannot obtain such evidence, set 'false'."
);

/// Validated input payload for `submit_and_exit` (equivalent to `SubmitInput` in `@cline/core`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubmitInput {
    pub summary: String,
    pub verified: bool,
}

/// Configuration options for [`submit_and_exit_tool_with_options`]
/// (equivalent to `Pick<DefaultToolsConfig, "submitTimeoutMs">` in `@cline/core`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubmitAndExitOptions {
    /// Execution timeout for the submit verifier (`15s` by default, matching Cline).
    pub timeout: Duration,
}

impl Default for SubmitAndExitOptions {
    fn default() -> Self {
        Self {
            timeout: Duration::from_millis(DEFAULT_SUBMIT_TIMEOUT_MS),
        }
    }
}

/// Boxed async executor signature for `submit_and_exit`
/// (equivalent to `VerifySubmitExecutor` in `@cline/core`).
pub type VerifySubmitExecutor = Arc<
    dyn Fn(
            String,
            bool,
            AgentToolContext,
        ) -> Pin<Box<dyn Future<Output = Result<String, String>> + Send>>
        + Send
        + Sync,
>;

fn validate_submit_input(input: &SubmitInput) -> Result<(), ToolError> {
    if input.summary.chars().count() < MIN_SUMMARY_CHARS {
        return Err(ToolError::new(format!(
            "Invalid arguments for tool 'submit_and_exit': 'summary' must be at least {MIN_SUMMARY_CHARS} characters"
        )));
    }
    Ok(())
}

/// Create Cline's `submit_and_exit` terminal completion tool with a default executor
/// that returns `summary` as the run's final output text (matching Cline's autonomous
/// scheduled-run executor `(summary) => summary`).
///
/// Pair with [`crate::CompletionPolicy::require_tool()`] on [`crate::AgentConfig`] when
/// autonomous runs must not stop without explicitly calling `submit_and_exit`, and omit
/// [`super::ask_question_tool`] on non-interactive runs (matching Cline's `createDefaultTools`).
///
/// ```
/// use sontoloyo::{AgentConfig, CompletionPolicy, core::submit_and_exit_tool};
///
/// let config = AgentConfig {
///     tools: vec![submit_and_exit_tool().arced()],
///     completion_policy: Some(CompletionPolicy::require_tool()),
///     ..Default::default()
/// };
/// ```
pub fn submit_and_exit_tool() -> FunctionTool {
    submit_and_exit_tool_with_handler(|summary, _verified, _ctx| async move { summary })
}

/// Create Cline's `submit_and_exit` tool with a custom infallible async callback
/// `(summary, verified, ctx) -> impl Into<String>`.
pub fn submit_and_exit_tool_with_handler<F, Fut, S>(handler: F) -> FunctionTool
where
    F: Fn(String, bool, AgentToolContext) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = S> + Send + 'static,
    S: Into<String> + Send + 'static,
{
    try_submit_and_exit_tool(move |summary, verified, ctx| {
        let fut = handler(summary, verified, ctx);
        async move { Ok::<String, std::convert::Infallible>(fut.await.into()) }
    })
}

/// Create Cline's `submit_and_exit` tool with a fallible async verifier
/// `(summary, verified, ctx) -> Result<S, E>`.
///
/// Returning `Err(e)` records a tool error (`isError: true`) without completing the run,
/// allowing the assistant to address the verification failure and call `submit_and_exit` again.
pub fn try_submit_and_exit_tool<F, Fut, S, E>(handler: F) -> FunctionTool
where
    F: Fn(String, bool, AgentToolContext) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = Result<S, E>> + Send + 'static,
    S: Into<String> + Send + 'static,
    E: fmt::Display + Send + 'static,
{
    let executor: VerifySubmitExecutor = Arc::new(move |summary, verified, ctx| {
        let fut = handler(summary, verified, ctx);
        Box::pin(async move { fut.await.map(Into::into).map_err(|err| err.to_string()) })
    });
    submit_and_exit_tool_with_options(executor, SubmitAndExitOptions::default())
}

/// Create Cline's `submit_and_exit` tool from a pre-boxed [`VerifySubmitExecutor`]
/// and custom [`SubmitAndExitOptions`].
pub fn submit_and_exit_tool_with_options(
    executor: VerifySubmitExecutor,
    options: SubmitAndExitOptions,
) -> FunctionTool {
    let schema = json!({
        "type": "object",
        "properties": {
            "summary": {
                "type": "string",
                "minLength": MIN_SUMMARY_CHARS,
                "description": SUMMARY_FIELD_DESCRIPTION
            },
            "verified": {
                "type": "boolean",
                "description": VERIFIED_FIELD_DESCRIPTION
            }
        },
        "required": ["summary", "verified"]
    });

    let timeout = options.timeout;
    let timeout_ms = timeout.as_millis();

    create_tool(
        "submit_and_exit",
        SUBMIT_AND_EXIT_DESCRIPTION,
        schema,
        move |input: SubmitInput, ctx: AgentToolContext| {
            let executor = executor.clone();
            async move {
                validate_submit_input(&input)?;
                let cancel = ctx.cancellation_token.clone();
                tokio::select! {
                    biased;
                    _ = cancel.cancelled() => Err(ToolError::new("submit_and_exit aborted")),
                    timed = tokio::time::timeout(
                        timeout,
                        executor(input.summary, input.verified, ctx),
                    ) => match timed {
                        Ok(Ok(output)) => Ok(output),
                        Ok(Err(err)) => Err(ToolError::new(err)),
                        Err(_) => Err(ToolError::new(format!(
                            "submit_and_exit timed out after {timeout_ms}ms"
                        ))),
                    }
                }
            }
        },
    )
    .completes_run(true)
    .timeout(timeout)
    .retryable(false)
    .max_retries(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_minimum_summary_length() {
        assert!(
            validate_submit_input(&SubmitInput {
                summary: "1234567890".into(),
                verified: true,
            })
            .is_ok()
        );
        assert!(
            validate_submit_input(&SubmitInput {
                summary: "αβγδεζηθικ".into(),
                verified: false,
            })
            .is_ok()
        );
        let err = validate_submit_input(&SubmitInput {
            summary: "too short".into(),
            verified: true,
        })
        .unwrap_err();
        assert!(err.message.contains("at least 10 characters"));
    }

    #[test]
    fn exposes_cline_lifecycle_timeout_and_retry_metadata() {
        let tool = submit_and_exit_tool().arced();
        let def = tool.definition();
        assert_eq!(def.name, "submit_and_exit");
        assert_eq!(
            def.lifecycle.map(|l| l.completes_run),
            Some(true),
            "submit_and_exit must advertise completesRun = true"
        );
        assert_eq!(tool.timeout(), Some(Duration::from_secs(15)));
        assert!(!tool.retryable());
        assert_eq!(tool.max_retries(), 0);
    }
}
