//! Configuration for the optional LLM permission classifier.
//!
//! The classifier is an opt-in semantic gate that judges whether a tool call
//! aligns with the user's stated thread goal before the call executes. It is
//! off by default and is a security-sensitive feature flag, so it resolves
//! from environment variables only (see the module docs in `config/mod.rs`
//! for why security-sensitive fields bypass the DB/TOML overlay).

/// Configuration for the LLM permission classifier gate.
#[derive(Debug, Clone)]
pub struct ClassifierConfig {
    /// Feature flag. When `false`, no classifier gate is wired up.
    pub enabled: bool,
    /// Backend override. `None` = use the primary LLM backend.
    pub backend: Option<String>,
    /// Model name on that backend (e.g. `"granite-guardian:4.1"`).
    /// Required for the classifier to be active.
    pub model: Option<String>,
    /// Fail open (Allow) or fail closed (Deny) when the classifier errors.
    /// Default: `true` (open) — a classifier outage must not block all tools.
    pub fail_open: bool,
}

impl Default for ClassifierConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            backend: None,
            model: None,
            fail_open: true,
        }
    }
}

impl ClassifierConfig {
    /// Resolve the classifier config from environment variables.
    ///
    /// | Var | Default | Notes |
    /// |-----|---------|-------|
    /// | `PERMISSION_CLASSIFIER_ENABLED` | `false` | Feature flag |
    /// | `PERMISSION_CLASSIFIER_BACKEND` | (primary backend) | `ollama`, `anthropic`, … |
    /// | `PERMISSION_CLASSIFIER_MODEL` | — | Required if enabled |
    /// | `PERMISSION_CLASSIFIER_FAIL_OPEN` | `true` | `false` = deny on error |
    pub fn from_env() -> Self {
        Self {
            enabled: std::env::var("PERMISSION_CLASSIFIER_ENABLED")
                .map(|v| v == "true" || v == "1")
                .unwrap_or(false),
            backend: non_empty_env("PERMISSION_CLASSIFIER_BACKEND"),
            model: non_empty_env("PERMISSION_CLASSIFIER_MODEL"),
            fail_open: std::env::var("PERMISSION_CLASSIFIER_FAIL_OPEN")
                .map(|v| v != "false" && v != "0")
                .unwrap_or(true),
        }
    }

    /// Whether the classifier should actually run: enabled *and* a model is
    /// configured. Without a model there is nothing to call, so an enabled
    /// flag alone is inert.
    pub fn is_active(&self) -> bool {
        self.enabled && self.model.is_some()
    }
}

/// Read an env var, treating blank/whitespace-only values as unset.
fn non_empty_env(key: &str) -> Option<String> {
    std::env::var(key)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::helpers::lock_env;

    #[test]
    fn default_is_disabled_and_inactive() {
        let cfg = ClassifierConfig::default();
        assert!(!cfg.enabled);
        assert!(cfg.model.is_none());
        assert!(cfg.fail_open, "default must fail open");
        assert!(!cfg.is_active());
    }

    #[test]
    fn from_env_defaults_when_unset() {
        let _guard = lock_env();
        // SAFETY: under ENV_MUTEX.
        unsafe {
            std::env::remove_var("PERMISSION_CLASSIFIER_ENABLED");
            std::env::remove_var("PERMISSION_CLASSIFIER_BACKEND");
            std::env::remove_var("PERMISSION_CLASSIFIER_MODEL");
            std::env::remove_var("PERMISSION_CLASSIFIER_FAIL_OPEN");
        }
        let cfg = ClassifierConfig::from_env();
        assert!(!cfg.enabled);
        assert!(cfg.backend.is_none());
        assert!(cfg.model.is_none());
        assert!(cfg.fail_open);
        assert!(!cfg.is_active());
    }

    #[test]
    fn from_env_parses_active_config() {
        let _guard = lock_env();
        // SAFETY: under ENV_MUTEX.
        unsafe {
            std::env::set_var("PERMISSION_CLASSIFIER_ENABLED", "true");
            std::env::set_var("PERMISSION_CLASSIFIER_BACKEND", "ollama");
            std::env::set_var("PERMISSION_CLASSIFIER_MODEL", "granite-guardian:4.1");
            std::env::set_var("PERMISSION_CLASSIFIER_FAIL_OPEN", "false");
        }
        let cfg = ClassifierConfig::from_env();
        // SAFETY: under ENV_MUTEX.
        unsafe {
            std::env::remove_var("PERMISSION_CLASSIFIER_ENABLED");
            std::env::remove_var("PERMISSION_CLASSIFIER_BACKEND");
            std::env::remove_var("PERMISSION_CLASSIFIER_MODEL");
            std::env::remove_var("PERMISSION_CLASSIFIER_FAIL_OPEN");
        }
        assert!(cfg.enabled);
        assert_eq!(cfg.backend.as_deref(), Some("ollama"));
        assert_eq!(cfg.model.as_deref(), Some("granite-guardian:4.1"));
        assert!(!cfg.fail_open, "FAIL_OPEN=false must fail closed");
        assert!(cfg.is_active());
    }

    #[test]
    fn enabled_without_model_is_inactive() {
        let _guard = lock_env();
        // SAFETY: under ENV_MUTEX.
        unsafe {
            std::env::set_var("PERMISSION_CLASSIFIER_ENABLED", "1");
            std::env::remove_var("PERMISSION_CLASSIFIER_MODEL");
        }
        let cfg = ClassifierConfig::from_env();
        // SAFETY: under ENV_MUTEX.
        unsafe {
            std::env::remove_var("PERMISSION_CLASSIFIER_ENABLED");
        }
        assert!(cfg.enabled);
        assert!(!cfg.is_active(), "enabled without a model must be inert");
    }
}
