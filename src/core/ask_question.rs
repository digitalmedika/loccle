//! Opt-in `ask_question` host tool (equivalent to `createAskQuestionTool`,
//! `AskQuestionInputSchema`, and `validateAskQuestionAnswer` in `@cline/core`).

use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::{AgentToolContext, FunctionTool, ToolError, create_tool};

/// Model-facing description for `ask_question` (matching `createAskQuestionTool` in `@cline/core`).
pub const ASK_QUESTION_DESCRIPTION: &str = concat!(
    "Ask user a question for clarifying or gathering information needed to complete the task. ",
    "For example, ask the user clarifying questions about a key implementation decision. ",
    "You should only ask one question. ",
    "Provide an array of 2-5 options for the user to choose from. ",
    "Never include an option to toggle to Act mode. ",
    "The run continues after the user answers: keep working on the task using their answer."
);

/// Continuation reminder injected as `<hook_context source="ToolSuccess">` when the user answers
/// (matching `successContext` on `createAskQuestionTool` in `@cline/core`).
pub const ASK_QUESTION_SUCCESS_CONTEXT: &str =
    "The user has answered the question. Continue working on their task using that answer.";

/// Error returned when the user dismisses or submits an empty answer
/// (matching `validateAskQuestionAnswer` in `@cline/core`).
pub const ASK_QUESTION_EMPTY_ANSWER_ERROR: &str = concat!(
    "The user did not answer. Do not assume an answer: ",
    "make a reasonable choice and say so, or stop and report what you need."
);

const MIN_OPTIONS: usize = 2;
const MAX_OPTIONS: usize = 5;

/// Validated input payload for `ask_question` (equivalent to `AskQuestionInput` in `@cline/core`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AskQuestionInput {
    pub question: String,
    pub options: Vec<String>,
}

/// A single text or base64-encoded image block in a multimodal [`AskQuestionAnswer`]
/// (equivalent to `TextContent | ImageContent` in `@cline/shared`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum AskQuestionContentPart {
    Text {
        text: String,
    },
    #[serde(rename_all = "camelCase")]
    Image {
        media_type: String,
        data: String,
    },
}

impl AskQuestionContentPart {
    /// Construct a text content part (`{"type": "text", "text": ...}`).
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text { text: text.into() }
    }

    /// Construct a base64 image content part (`{"type": "image", "mediaType": ..., "data": ...}`).
    pub fn image(media_type: impl Into<String>, data: impl Into<String>) -> Self {
        Self::Image {
            media_type: media_type.into(),
            data: data.into(),
        }
    }
}

/// User answer returned by an `ask_question` executor
/// (equivalent to `string | Array<TextContent | ImageContent>` in `@cline/core`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum AskQuestionAnswer {
    /// Plain text answer (preserved verbatim, including `$` patterns and quotes).
    Text(String),
    /// Multimodal answer containing text and/or attached image blocks.
    Parts(Vec<AskQuestionContentPart>),
}

impl AskQuestionAnswer {
    /// Construct a plain-text answer.
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text(text.into())
    }

    /// Construct a multimodal content-part answer.
    pub fn parts(parts: impl Into<Vec<AskQuestionContentPart>>) -> Self {
        Self::Parts(parts.into())
    }

    /// Construct an empty answer (representing a dismissed prompt, which fails validation
    /// with [`ASK_QUESTION_EMPTY_ANSWER_ERROR`]).
    pub fn dismissed() -> Self {
        Self::Text(String::new())
    }
}

impl From<String> for AskQuestionAnswer {
    fn from(value: String) -> Self {
        Self::Text(value)
    }
}

impl From<&str> for AskQuestionAnswer {
    fn from(value: &str) -> Self {
        Self::Text(value.to_string())
    }
}

impl From<Vec<AskQuestionContentPart>> for AskQuestionAnswer {
    fn from(parts: Vec<AskQuestionContentPart>) -> Self {
        Self::Parts(parts)
    }
}

/// Boxed async executor signature for `ask_question`
/// (equivalent to `AskQuestionExecutor` in `@cline/core`).
pub type AskQuestionExecutor = Arc<
    dyn Fn(
            String,
            Vec<String>,
            AgentToolContext,
        ) -> Pin<Box<dyn Future<Output = Result<AskQuestionAnswer, String>> + Send>>
        + Send
        + Sync,
>;

/// Validate an [`AskQuestionAnswer`], rejecting empty or whitespace-only responses
/// so the model never assumes an answer the user did not give
/// (equivalent to `validateAskQuestionAnswer` in `@cline/core`).
pub fn validate_ask_question_answer(
    answer: AskQuestionAnswer,
) -> Result<AskQuestionAnswer, ToolError> {
    let answered = match &answer {
        AskQuestionAnswer::Text(text) => !text.trim().is_empty(),
        AskQuestionAnswer::Parts(parts) => parts.iter().any(|part| match part {
            AskQuestionContentPart::Image { .. } => true,
            AskQuestionContentPart::Text { text } => !text.trim().is_empty(),
        }),
    };
    if !answered {
        return Err(ToolError::new(ASK_QUESTION_EMPTY_ANSWER_ERROR));
    }
    Ok(answer)
}

fn validate_ask_question_input(input: &AskQuestionInput) -> Result<(), ToolError> {
    if input.question.is_empty() {
        return Err(ToolError::new(
            "Invalid arguments for tool 'ask_question': 'question' must be a non-empty string",
        ));
    }
    if !(MIN_OPTIONS..=MAX_OPTIONS).contains(&input.options.len()) {
        return Err(ToolError::new(format!(
            "Invalid arguments for tool 'ask_question': 'options' must contain between {MIN_OPTIONS} and {MAX_OPTIONS} items (got {})",
            input.options.len()
        )));
    }
    for (idx, option) in input.options.iter().enumerate() {
        if option.is_empty() {
            return Err(ToolError::new(format!(
                "Invalid arguments for tool 'ask_question': options[{idx}] must be a non-empty string"
            )));
        }
    }
    Ok(())
}

/// Create Cline's `ask_question` host tool from an async callback returning an answer
/// (`String`, `&str`, or [`AskQuestionAnswer`]).
///
/// Matches `createAskQuestionTool` in `@cline/core`:
/// - asks a single question with 2–5 non-empty selectable options,
/// - waits without an execution timeout (`timeout = None`) while still respecting `Agent::abort()`,
/// - is non-retryable (`retryable = false`, `max_retries = 0`),
/// - injects [`ASK_QUESTION_SUCCESS_CONTEXT`] as `<hook_context source="ToolSuccess">` when answered,
/// - rejects empty/dismissed answers with [`ASK_QUESTION_EMPTY_ANSWER_ERROR`].
///
/// ```
/// use sontoloyo::{AgentConfig, core::ask_question_tool};
///
/// let ask = ask_question_tool(|_question, options, _ctx| async move {
///     options[0].clone()
/// });
/// let config = AgentConfig {
///     tools: vec![ask.arced()],
///     ..Default::default()
/// };
/// ```
pub fn ask_question_tool<F, Fut, A>(handler: F) -> FunctionTool
where
    F: Fn(String, Vec<String>, AgentToolContext) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = A> + Send + 'static,
    A: Into<AskQuestionAnswer> + Send + 'static,
{
    try_ask_question_tool(move |question, options, ctx| {
        let fut = handler(question, options, ctx);
        async move { Ok::<AskQuestionAnswer, std::convert::Infallible>(fut.await.into()) }
    })
}

/// Fallible variant of [`ask_question_tool`] for host callbacks whose UI/IPC transport
/// can fail with `Err(E)`.
pub fn try_ask_question_tool<F, Fut, A, E>(handler: F) -> FunctionTool
where
    F: Fn(String, Vec<String>, AgentToolContext) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = Result<A, E>> + Send + 'static,
    A: Into<AskQuestionAnswer> + Send + 'static,
    E: fmt::Display + Send + 'static,
{
    let executor: AskQuestionExecutor = Arc::new(move |question, options, ctx| {
        let fut = handler(question, options, ctx);
        Box::pin(async move { fut.await.map(Into::into).map_err(|err| err.to_string()) })
    });
    ask_question_tool_with_executor(executor)
}

/// Create Cline's `ask_question` host tool from a pre-boxed [`AskQuestionExecutor`].
pub fn ask_question_tool_with_executor(executor: AskQuestionExecutor) -> FunctionTool {
    let schema = json!({
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "minLength": 1,
                "description": "The single question to ask the user. E.g. \"How can I help you?\""
            },
            "options": {
                "type": "array",
                "minItems": MIN_OPTIONS,
                "maxItems": MAX_OPTIONS,
                "items": {
                    "type": "string",
                    "minLength": 1
                },
                "description": "Array of 2-5 user-selectable answer options for the single question"
            }
        },
        "required": ["question", "options"]
    });

    create_tool(
        "ask_question",
        ASK_QUESTION_DESCRIPTION,
        schema,
        move |input: AskQuestionInput, ctx: AgentToolContext| {
            let executor = executor.clone();
            async move {
                validate_ask_question_input(&input)?;
                let cancel = ctx.cancellation_token.clone();
                let answer = tokio::select! {
                    biased;
                    _ = cancel.cancelled() => return Err(ToolError::new("Question aborted")),
                    res = executor(input.question, input.options, ctx) => {
                        res.map_err(ToolError::new)?
                    }
                };
                validate_ask_question_answer(answer)
            }
        },
    )
    .without_timeout()
    .retryable(false)
    .max_retries(0)
    .success_context(ASK_QUESTION_SUCCESS_CONTEXT)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_input_question_and_option_bounds() {
        assert!(
            validate_ask_question_input(&AskQuestionInput {
                question: "Which storage engine?".into(),
                options: vec!["SQLite".into(), "PostgreSQL".into()],
            })
            .is_ok()
        );
        assert!(
            validate_ask_question_input(&AskQuestionInput {
                question: "Pick one".into(),
                options: vec!["a".into(), "b".into(), "c".into(), "d".into(), "e".into()],
            })
            .is_ok()
        );

        // Empty question rejected.
        assert!(
            validate_ask_question_input(&AskQuestionInput {
                question: String::new(),
                options: vec!["a".into(), "b".into()],
            })
            .is_err()
        );

        // Too few options (< 2) rejected.
        assert!(
            validate_ask_question_input(&AskQuestionInput {
                question: "Only one?".into(),
                options: vec!["a".into()],
            })
            .is_err()
        );

        // Too many options (> 5) rejected.
        assert!(
            validate_ask_question_input(&AskQuestionInput {
                question: "Too many?".into(),
                options: vec![
                    "1".into(),
                    "2".into(),
                    "3".into(),
                    "4".into(),
                    "5".into(),
                    "6".into(),
                ],
            })
            .is_err()
        );

        // Empty option string rejected.
        assert!(
            validate_ask_question_input(&AskQuestionInput {
                question: "Blank option?".into(),
                options: vec!["ok".into(), String::new()],
            })
            .is_err()
        );
    }

    #[test]
    fn rejects_empty_answers_and_preserves_verbatim_or_attachment_answers() {
        for empty in [
            AskQuestionAnswer::text(""),
            AskQuestionAnswer::text("   \n\t "),
            AskQuestionAnswer::dismissed(),
            AskQuestionAnswer::parts(vec![]),
            AskQuestionAnswer::parts(vec![AskQuestionContentPart::text("  ")]),
        ] {
            let err = validate_ask_question_answer(empty).unwrap_err();
            assert_eq!(err.message, ASK_QUESTION_EMPTY_ANSWER_ERROR);
        }

        // Preserves `$` patterns and quotes verbatim.
        let verbatim = validate_ask_question_answer(AskQuestionAnswer::text("use $& and \"$1\""))
            .expect("valid text answer");
        assert_eq!(
            serde_json::to_value(&verbatim).unwrap(),
            json!("use $& and \"$1\"")
        );

        // Attachment-only answer is accepted and serializes to Cline's ImageContent array.
        let image_only = validate_ask_question_answer(AskQuestionAnswer::parts(vec![
            AskQuestionContentPart::image("image/png", "abc"),
        ]))
        .expect("attachment-only answer should be valid");
        assert_eq!(
            serde_json::to_value(&image_only).unwrap(),
            json!([{ "type": "image", "mediaType": "image/png", "data": "abc" }])
        );
    }
}
