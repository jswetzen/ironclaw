//! LLM-based permission classifier gate.
//!
//! An optional semantic gate that asks a (typically cheap / fast) language
//! model whether a specific tool call is consistent with the user's stated
//! thread goal. The three outcomes map directly onto [`GateDecision`]:
//! `ALLOW` → [`GateDecision::Allow`], `DENY` → [`GateDecision::Deny`],
//! `APPROVE` → [`GateDecision::Pause`] (user approval).
//!
//! ## Boundary
//!
//! The engine deliberately has no dependency on `ironclaw_llm` (see the crate
//! design notes: "no dependency on the main crate, no LLM-provider knowledge").
//! So this gate does not own an `LlmProvider`. Instead it builds the prompt
//! and delegates the model round-trip to a host-supplied
//! [`PermissionClassifier`] — the same pattern as [`GateController`]. The
//! bridge adapter implements [`PermissionClassifier`] over its `LlmProvider`.
//!
//! [`GateController`]: crate::gate::GateController

use std::sync::Arc;

use async_trait::async_trait;

use crate::gate::{ExecutionGate, GateContext, GateDecision, ResumeKind};

/// Prompt template. Single-line `{token}` substitution via [`str::replace`],
/// matching the engine's prompt-file convention (no template engine).
static CLASSIFIER_PROMPT: &str = include_str!("../../prompts/permission_classifier.md");

/// Host-supplied permission classifier backend.
///
/// Implemented by the bridge over its `LlmProvider`. The engine builds the
/// classification prompt and hands it to `classify`, which returns the model's
/// raw decision line (e.g. `"ALLOW"`, `"DENY: out of scope"`). Errors are
/// returned as a short string so the gate can apply its fail-open / fail-closed
/// policy without knowing about provider-specific error types.
#[async_trait]
pub trait PermissionClassifier: Send + Sync {
    /// Run the classifier on a fully-rendered prompt and return the model's
    /// single decision line, or an error description on failure.
    async fn classify(&self, prompt: &str) -> Result<String, String>;
}

/// Semantic permission gate driven by an LLM classifier.
pub struct LlmPermissionGate {
    classifier: Arc<dyn PermissionClassifier>,
    /// On classifier error: `true` allows the call (fail open), `false` denies
    /// it (fail closed).
    fail_open: bool,
}

impl LlmPermissionGate {
    /// Construct the gate over a host-supplied classifier backend.
    pub fn new(classifier: Arc<dyn PermissionClassifier>, fail_open: bool) -> Self {
        Self {
            classifier,
            fail_open,
        }
    }

    /// Render the classifier prompt for a gate context.
    fn build_prompt(ctx: &GateContext<'_>) -> String {
        let goal = ctx.thread_goal.unwrap_or("(no goal specified)");
        let effects = ctx
            .action_def
            .effects
            .iter()
            .map(|e| format!("{e:?}"))
            .collect::<Vec<_>>()
            .join(", ");
        CLASSIFIER_PROMPT
            .replace("{goal}", goal)
            .replace("{action_name}", ctx.action_name)
            .replace("{parameters}", &ctx.parameters.to_string())
            .replace("{effects}", &effects)
    }

    /// Apply the configured fail policy when the classifier itself errors.
    fn on_error(&self, error: &str, action_name: &str) -> GateDecision {
        tracing::debug!(error, action = action_name, "permission classifier error");
        if self.fail_open {
            GateDecision::Allow
        } else {
            GateDecision::Deny {
                reason: format!("permission classifier unavailable: {error}"),
            }
        }
    }
}

#[async_trait]
impl ExecutionGate for LlmPermissionGate {
    fn name(&self) -> &str {
        "llm_permission_classifier"
    }

    fn priority(&self) -> u32 {
        // Run before the lease gate (priority 10) and all other gates so a
        // semantic mismatch is caught before deterministic checks spend work.
        5
    }

    async fn evaluate(&self, ctx: &GateContext<'_>) -> GateDecision {
        // An already auto-approved tool ("always" button) has explicit user
        // consent — skip the model call entirely to avoid a redundant
        // round-trip on every subsequent invocation.
        if ctx.auto_approved.contains(ctx.action_name) {
            return GateDecision::Allow;
        }

        let prompt = Self::build_prompt(ctx);
        match self.classifier.classify(&prompt).await {
            Ok(line) => parse_response(line.trim()),
            Err(e) => self.on_error(&e, ctx.action_name),
        }
    }
}

/// Parse the classifier's single decision line into a [`GateDecision`].
///
/// Unknown / malformed output fails open (Allow): the classifier is an
/// advisory semantic layer on top of the deterministic checks, so a garbled
/// response must not block an otherwise-permitted call. A model that wants to
/// block must say so explicitly with `DENY:`.
fn parse_response(text: &str) -> GateDecision {
    if let Some(reason) = text.strip_prefix("DENY:") {
        GateDecision::Deny {
            reason: reason.trim().to_string(),
        }
    } else if let Some(reason) = text.strip_prefix("APPROVE:") {
        GateDecision::Pause {
            reason: reason.trim().to_string(),
            resume_kind: ResumeKind::Approval {
                allow_always: false,
            },
        }
    } else if text.starts_with("ALLOW") {
        GateDecision::Allow
    } else {
        tracing::debug!(
            response = text,
            "unexpected classifier response; defaulting to Allow"
        );
        GateDecision::Allow
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gate::ExecutionMode;
    use crate::types::capability::{ActionDef, EffectType, ModelToolSurface};
    use crate::types::thread::ThreadId;
    use std::collections::HashSet;
    use std::sync::atomic::{AtomicUsize, Ordering};

    // ── parse_response unit tests ───────────────────────────

    #[test]
    fn parse_allow() {
        assert!(matches!(parse_response("ALLOW"), GateDecision::Allow));
    }

    #[test]
    fn parse_deny_with_reason() {
        match parse_response("DENY: out of scope") {
            GateDecision::Deny { reason } => assert_eq!(reason, "out of scope"),
            other => panic!("expected Deny, got {other:?}"),
        }
    }

    #[test]
    fn parse_approve_with_reason() {
        match parse_response("APPROVE: risky action") {
            GateDecision::Pause {
                reason,
                resume_kind,
            } => {
                assert_eq!(reason, "risky action");
                assert!(matches!(
                    resume_kind,
                    ResumeKind::Approval {
                        allow_always: false
                    }
                ));
            }
            other => panic!("expected Pause, got {other:?}"),
        }
    }

    #[test]
    fn parse_garbage_fails_open() {
        assert!(matches!(
            parse_response("I think maybe this is fine?"),
            GateDecision::Allow
        ));
        assert!(matches!(parse_response(""), GateDecision::Allow));
    }

    #[test]
    fn parse_allow_with_trailing_text() {
        // Granite-style "ALLOW" sometimes comes with trailing whitespace/text.
        assert!(matches!(
            parse_response("ALLOW — consistent with goal"),
            GateDecision::Allow
        ));
    }

    // ── Gate behavior with a mock classifier ────────────────

    /// Mock classifier: returns a fixed verdict, or an error, and counts calls.
    struct MockClassifier {
        verdict: Result<String, String>,
        calls: AtomicUsize,
    }

    impl MockClassifier {
        fn new(verdict: Result<String, String>) -> Self {
            Self {
                verdict,
                calls: AtomicUsize::new(0),
            }
        }
    }

    #[async_trait]
    impl PermissionClassifier for MockClassifier {
        async fn classify(&self, _prompt: &str) -> Result<String, String> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.verdict.clone()
        }
    }

    /// Classifier that panics if called — proves a code path skips it.
    struct NeverCalledClassifier;

    #[async_trait]
    impl PermissionClassifier for NeverCalledClassifier {
        async fn classify(&self, _prompt: &str) -> Result<String, String> {
            panic!("classifier must not be called for auto-approved tools");
        }
    }

    fn action_def(name: &str) -> ActionDef {
        ActionDef {
            name: name.into(),
            description: "test".into(),
            parameters_schema: serde_json::json!({}),
            effects: vec![EffectType::WriteExternal],
            requires_approval: false,
            model_tool_surface: ModelToolSurface::FullSchema,
            discovery: None,
        }
    }

    fn ctx<'a>(
        ad: &'a ActionDef,
        auto: &'a HashSet<String>,
        params: &'a serde_json::Value,
        goal: Option<&'a str>,
    ) -> GateContext<'a> {
        GateContext {
            user_id: "user1",
            thread_id: ThreadId::new(),
            source_channel: "web",
            action_name: &ad.name,
            call_id: "call_1",
            parameters: params,
            action_def: ad,
            execution_mode: ExecutionMode::Interactive,
            auto_approved: auto,
            thread_goal: goal,
        }
    }

    #[tokio::test]
    async fn deny_verdict_denies() {
        let gate = LlmPermissionGate::new(
            Arc::new(MockClassifier::new(Ok("DENY: off-track".into()))),
            true,
        );
        let ad = action_def("shell");
        let auto = HashSet::new();
        let params = serde_json::json!({"command": "rm -rf /"});
        let decision = gate
            .evaluate(&ctx(&ad, &auto, &params, Some("summarise the document")))
            .await;
        match decision {
            GateDecision::Deny { reason } => assert_eq!(reason, "off-track"),
            other => panic!("expected Deny, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn approve_verdict_pauses() {
        let gate = LlmPermissionGate::new(
            Arc::new(MockClassifier::new(Ok("APPROVE: needs a human".into()))),
            true,
        );
        let ad = action_def("file_write");
        let auto = HashSet::new();
        let params = serde_json::json!({});
        let decision = gate
            .evaluate(&ctx(&ad, &auto, &params, Some("edit my notes")))
            .await;
        assert!(matches!(decision, GateDecision::Pause { .. }));
    }

    #[tokio::test]
    async fn error_fail_open_allows() {
        let gate = LlmPermissionGate::new(
            Arc::new(MockClassifier::new(Err("connection refused".into()))),
            true,
        );
        let ad = action_def("http");
        let auto = HashSet::new();
        let params = serde_json::json!({});
        assert!(matches!(
            gate.evaluate(&ctx(&ad, &auto, &params, None)).await,
            GateDecision::Allow
        ));
    }

    #[tokio::test]
    async fn error_fail_closed_denies() {
        let gate = LlmPermissionGate::new(
            Arc::new(MockClassifier::new(Err("connection refused".into()))),
            false,
        );
        let ad = action_def("http");
        let auto = HashSet::new();
        let params = serde_json::json!({});
        match gate.evaluate(&ctx(&ad, &auto, &params, None)).await {
            GateDecision::Deny { reason } => {
                assert!(reason.contains("classifier unavailable"), "got: {reason}")
            }
            other => panic!("expected Deny, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn auto_approved_skips_classifier() {
        let mock = Arc::new(MockClassifier::new(
            Ok("DENY: should not be reached".into()),
        ));
        let gate = LlmPermissionGate::new(mock.clone(), true);
        let ad = action_def("shell");
        let mut auto = HashSet::new();
        auto.insert("shell".to_string());
        let params = serde_json::json!({});
        assert!(matches!(
            gate.evaluate(&ctx(&ad, &auto, &params, Some("anything")))
                .await,
            GateDecision::Allow
        ));
        assert_eq!(
            mock.calls.load(Ordering::SeqCst),
            0,
            "auto-approved tool must not call the classifier"
        );
    }

    #[tokio::test]
    async fn auto_approved_does_not_invoke_panicking_classifier() {
        let gate = LlmPermissionGate::new(Arc::new(NeverCalledClassifier), false);
        let ad = action_def("shell");
        let mut auto = HashSet::new();
        auto.insert("shell".to_string());
        let params = serde_json::json!({});
        // Would panic if the classifier were called.
        assert!(matches!(
            gate.evaluate(&ctx(&ad, &auto, &params, Some("anything")))
                .await,
            GateDecision::Allow
        ));
    }

    #[test]
    fn build_prompt_substitutes_all_tokens() {
        let ad = action_def("shell");
        let auto = HashSet::new();
        let params = serde_json::json!({"command": "ls"});
        let c = ctx(&ad, &auto, &params, Some("list files"));
        let prompt = LlmPermissionGate::build_prompt(&c);
        assert!(prompt.contains("list files"));
        assert!(prompt.contains("shell"));
        assert!(prompt.contains("command"));
        assert!(prompt.contains("WriteExternal"));
        assert!(
            !prompt.contains('{') || !prompt.contains("{goal}"),
            "all placeholders must be substituted"
        );
    }

    #[test]
    fn build_prompt_handles_missing_goal() {
        let ad = action_def("shell");
        let auto = HashSet::new();
        let params = serde_json::json!({});
        let c = ctx(&ad, &auto, &params, None);
        let prompt = LlmPermissionGate::build_prompt(&c);
        assert!(prompt.contains("(no goal specified)"));
    }
}
