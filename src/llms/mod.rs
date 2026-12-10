//! Provider/model layer (equivalent to `@cline/llms`).
//!
//! `create_model` acts like `createGateway({ providerConfigs }).createAgentModel(...)`
//! in Cline: turning a `providerId` and credentials into an `Arc<dyn AgentModel>`.

pub mod anthropic;
pub mod error_classification;
pub mod gemini;
mod native;
pub mod openai_compatible;
pub mod openai_responses;
pub mod sse;

use std::collections::HashMap;
use std::sync::Arc;

use crate::error::AgentError;
use crate::types::AgentModel;

pub use anthropic::AnthropicModel;
pub use error_classification::{
    classify_http_error, classify_provider_error, classify_provider_error_value,
    is_retryable_http_status, is_retryable_provider_error, is_retryable_provider_error_value,
};
pub use gemini::GeminiModel;
pub use openai_compatible::OpenAICompatibleModel;
pub use openai_responses::OpenAIResponsesModel;

pub const OPENAI_DEFAULT_BASE_URL: &str = "https://api.openai.com/v1";
pub const ANTHROPIC_DEFAULT_BASE_URL: &str = "https://api.anthropic.com";
pub const GEMINI_DEFAULT_BASE_URL: &str = "https://generativelanguage.googleapis.com";

/// Configuration for a single provider.
#[derive(Debug, Clone, Default)]
pub struct ProviderConfig {
    pub provider_id: String,
    pub model_id: String,
    pub api_key: Option<String>,
    pub base_url: Option<String>,
    pub headers: HashMap<String, String>,
}

/// Currently supported provider IDs.
pub const SUPPORTED_PROVIDERS: &[&str] = &[
    "openai-compatible",
    "openai",
    "anthropic",
    "gemini",
    "openai-responses",
    "openai-native",
];

/// Build an `AgentModel` from a provider configuration.
pub fn create_model(config: ProviderConfig) -> Result<Arc<dyn AgentModel>, AgentError> {
    let model_id = config.model_id.trim().to_string();
    if model_id.is_empty() {
        return Err(AgentError::InvalidConfig("modelId is required".into()));
    }
    match config.provider_id.trim() {
        "gemini" => Ok(Arc::new(GeminiModel::new(
            config
                .base_url
                .filter(|url| !url.trim().is_empty())
                .unwrap_or_else(|| GEMINI_DEFAULT_BASE_URL.into()),
            model_id,
            config.api_key,
            config.headers,
        )?)),
        "openai-responses" | "openai-native" => Ok(Arc::new(OpenAIResponsesModel::new(
            config
                .base_url
                .filter(|url| !url.trim().is_empty())
                .unwrap_or_else(|| OPENAI_DEFAULT_BASE_URL.into()),
            model_id,
            config.api_key,
            config.headers,
        )?)),
        "anthropic" => {
            let base_url = config
                .base_url
                .filter(|u| !u.trim().is_empty())
                .unwrap_or_else(|| ANTHROPIC_DEFAULT_BASE_URL.to_string());
            Ok(Arc::new(AnthropicModel::new(
                base_url,
                model_id,
                config.api_key,
                config.headers,
            )?))
        }
        "openai-compatible" => {
            let base_url = config
                .base_url
                .filter(|u| !u.trim().is_empty())
                .ok_or_else(|| {
                    AgentError::InvalidConfig(
                        "baseUrl is required for the openai-compatible provider".into(),
                    )
                })?;
            Ok(Arc::new(OpenAICompatibleModel::new(
                base_url,
                model_id,
                config.api_key,
                config.headers,
            )?))
        }
        "openai" => {
            let base_url = config
                .base_url
                .filter(|u| !u.trim().is_empty())
                .unwrap_or_else(|| OPENAI_DEFAULT_BASE_URL.to_string());
            Ok(Arc::new(OpenAICompatibleModel::new(
                base_url,
                model_id,
                config.api_key,
                config.headers,
            )?))
        }
        other => Err(AgentError::UnknownProvider(other.to_string())),
    }
}
