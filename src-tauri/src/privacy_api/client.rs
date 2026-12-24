//! Provider-agnostic BYOK LLM client supporting Gemini, OpenAI, Anthropic,
//! OpenRouter, and 100% offline local Ollama. Always passes through the Privacy Firewall.

use super::firewall::{deanonymize_target, enforce_approved, inspect_and_prepare};
use super::metadata_profiles::MetadataProfile;
use super::offline_heuristics::ActionPlan;
use super::prompt_templates::{cleaning_system_prompt, feature_selection_system_prompt};
use anyhow::{bail, Context, Result};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::time::Duration;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum LlmProvider {
    Gemini,
    Openai,
    Anthropic,
    Openrouter,
    Ollama,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AdvisorRequest {
    pub provider: LlmProvider,
    pub model_name: String,
    pub endpoint_override: Option<String>,
    pub stage: String, // "cleaning" | "feature_selection"
    pub profile: MetadataProfile,
    pub anonymize_columns: bool,
    pub current_plan: Option<ActionPlan>,
    pub user_message: Option<String>,
}

/// Validates that every item in the returned ActionPlan includes a non-empty explanation.
pub fn validate_action_plan(plan: &ActionPlan) -> Result<()> {
    if plan.summary.trim().is_empty() {
        bail!("ActionPlan summary must be non-empty.");
    }
    for item in &plan.items {
        if item.explanation.trim().len() < 10 {
            bail!(
                "ActionPlan item '{}' violates mandatory explanation rule.",
                item.id
            );
        }
    }
    Ok(())
}

/// Stores an API key securely in Windows Credential Manager (never plaintext on disk).
pub fn store_api_key(provider: &str, api_key: &str) -> Result<()> {
    #[cfg(feature = "win-keyring")]
    {
        let entry = keyring::Entry::new("MLCraft", provider)?;
        entry.set_password(api_key)?;
        return Ok(());
    }
    #[cfg(not(feature = "win-keyring"))]
    {
        let _ = (provider, api_key);
        bail!("Build without 'win-keyring' feature: enable feature or set environment variable MLCRAFT_API_KEY.");
    }
}

pub fn read_api_key(provider: &str) -> Result<String> {
    if let Ok(env_key) = std::env::var(format!("MLCRAFT_{}_API_KEY", provider.to_uppercase())) {
        if !env_key.is_empty() {
            return Ok(env_key);
        }
    }
    #[cfg(feature = "win-keyring")]
    {
        let entry = keyring::Entry::new("MLCraft", provider)?;
        return Ok(entry.get_password()?);
    }
    #[cfg(not(feature = "win-keyring"))]
    {
        bail!(
            "No API key found for '{}'. Set MLCRAFT_{}_API_KEY or build with --features win-keyring.",
            provider,
            provider.to_uppercase()
        );
    }
}

/// Execute a metadata-only advisory or interactive chat refinement turn.
pub async fn request_action_plan(req: AdvisorRequest) -> Result<ActionPlan> {
    let inspection = inspect_and_prepare(&req.profile, req.anonymize_columns)?;
    enforce_approved(&inspection)?;

    let system_prompt = if req.stage == "cleaning" {
        cleaning_system_prompt(req.profile.profile_family)
    } else {
        feature_selection_system_prompt(req.profile.profile_family)
    };

    let mut user_content = format!("METADATA_ONLY_PROFILE:\n{}\n", inspection.exact_json_preview);
    if let Some(plan) = &req.current_plan {
        user_content.push_str(&format!(
            "\nCURRENT_PLAN:\n{}\n",
            serde_json::to_string_pretty(plan)?
        ));
    }
    if let Some(msg) = &req.user_message {
        user_content.push_str(&format!("\nUSER_REFINEMENT_MESSAGE:\n{}\n", msg));
    } else {
        user_content.push_str("\nGenerate the initial structured ActionPlan JSON.");
    }

    let client = Client::builder()
        .timeout(Duration::from_secs(60))
        .build()?;

    let raw_text = match req.provider {
        LlmProvider::Ollama => {
            let url = req
                .endpoint_override
                .unwrap_or_else(|| "http://127.0.0.1:11434/api/chat".into());
            let body = serde_json::json!({
                "model": req.model_name,
                "stream": false,
                "format": "json",
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content}
                ]
            });
            let resp: serde_json::Value = client.post(url).json(&body).send().await?.json().await?;
            resp["message"]["content"]
                .as_str()
                .context("Ollama response missing message.content")?
                .to_string()
        }
        LlmProvider::Gemini => {
            let key = read_api_key("gemini")?;
            let url = format!(
                "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent?key={}",
                req.model_name, key
            );
            let body = serde_json::json!({
                "system_instruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_content}]}],
                "generationConfig": {"responseMimeType": "application/json"}
            });
            let resp: serde_json::Value = client.post(url).json(&body).send().await?.json().await?;
            resp["candidates"][0]["content"]["parts"][0]["text"]
                .as_str()
                .context("Gemini response missing text candidate")?
                .to_string()
        }
        LlmProvider::Openai | LlmProvider::Openrouter => {
            let provider_name = if req.provider == LlmProvider::Openai { "openai" } else { "openrouter" };
            let key = read_api_key(provider_name)?;
            let url = req.endpoint_override.unwrap_or_else(|| {
                if req.provider == LlmProvider::Openai {
                    "https://api.openai.com/v1/chat/completions".into()
                } else {
                    "https://openrouter.ai/api/v1/chat/completions".into()
                }
            });
            let body = serde_json::json!({
                "model": req.model_name,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content}
                ]
            });
            let resp: serde_json::Value = client
                .post(url)
                .bearer_auth(key)
                .json(&body)
                .send()
                .await?
                .json()
                .await?;
            resp["choices"][0]["message"]["content"]
                .as_str()
                .context("OpenAI-compatible response missing choices[0].message.content")?
                .to_string()
        }
        LlmProvider::Anthropic => {
            let key = read_api_key("anthropic")?;
            let url = req
                .endpoint_override
                .unwrap_or_else(|| "https://api.anthropic.com/v1/messages".into());
            let body = serde_json::json!({
                "model": req.model_name,
                "max_tokens": 4096,
                "system": system_prompt,
                "messages": [{"role": "user", "content": user_content}]
            });
            let resp: serde_json::Value = client
                .post(url)
                .header("x-api-key", key)
                .header("anthropic-version", "2023-06-01")
                .json(&body)
                .send()
                .await?
                .json()
                .await?;
            resp["content"][0]["text"]
                .as_str()
                .context("Anthropic response missing content[0].text")?
                .to_string()
        }
    };

    let mut plan: ActionPlan = serde_json::from_str(&raw_text)
        .with_context(|| "LLM output did not conform to strict ActionPlan JSON schema")?;
    validate_action_plan(&plan)?;

    // Reverse column anonymization strictly inside local Rust memory
    if req.anonymize_columns {
        for item in &mut plan.items {
            item.target = deanonymize_target(&item.target, &inspection.anonymization_map);
        }
    }

    Ok(plan)
}
