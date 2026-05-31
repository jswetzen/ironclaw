//! Bridge implementation of the engine's [`PermissionClassifier`].
//!
//! The engine's [`LlmPermissionGate`] builds the classification prompt and
//! delegates the model round-trip to this host-side classifier, which wraps a
//! standalone `LlmProvider` (typically a cheap/fast model on its own backend —
//! see `ironclaw_llm::create_classifier_provider`). Keeping the provider here
//! preserves the engine's "no `ironclaw_llm` dependency" boundary.

use std::sync::Arc;

use async_trait::async_trait;
use ironclaw_engine::PermissionClassifier;
use ironclaw_llm::{ChatMessage, CompletionRequest, LlmProvider};

/// Host classifier backed by an `LlmProvider`.
pub struct LlmProviderClassifier {
    provider: Arc<dyn LlmProvider>,
}

impl LlmProviderClassifier {
    pub fn new(provider: Arc<dyn LlmProvider>) -> Self {
        Self { provider }
    }
}

#[async_trait]
impl PermissionClassifier for LlmProviderClassifier {
    async fn classify(&self, prompt: &str) -> Result<String, String> {
        // Deterministic, short, single-line verdict. Temperature 0 keeps the
        // decision stable; 64 tokens is ample for "DENY: <short reason>".
        let request = CompletionRequest::new(vec![ChatMessage::user(prompt)])
            .with_max_tokens(64)
            .with_temperature(0.0);

        match self.provider.complete(request).await {
            Ok(response) => Ok(response.content),
            Err(e) => Err(e.to_string()),
        }
    }
}
