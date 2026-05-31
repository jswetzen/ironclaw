# LLM Permission Classifier

## What

Add an optional LLM-based check to the tool-call permission pipeline. Before a
tool runs, a classifier model judges one thing: **does this tool call actually
match what the user asked for?**

## Why

Today's permission checks are purely deterministic — they verify leases and
effect types, but have no understanding of *intent*. A tool call can be
technically permitted yet still be off-track from the user's goal. This adds a
semantic layer that can allow, deny, or escalate-for-approval based on whether
the action fits the stated thread goal.

## How it behaves

- Off by default; enabled via a feature flag and a chosen classifier model.
- Runs as a new gate in the existing (but not-yet-wired) gate pipeline, before
  the current approval checks.
- Three outcomes: **allow**, **deny**, or **pause for user approval**.
- Configurable to fail open (allow) or fail closed (deny) if the classifier
  errors.
- Auto-approved tools skip the check to avoid redundant model calls.
- Can use a different/cheaper backend than the primary model.

## Model notes

- Granite Guardian 4.1 (via Ollama) was the initial reference model.
- Nemotron 3 Nano was also tried — noticeably better classification quality,
  but slower. Worth considering as a default or documented alternative pending
  a latency benchmark.

## Status

Implemented. Summary of the wiring as built:

- **Config** — `ClassifierConfig` (`src/config/classifier.rs`, env-only):
  `PERMISSION_CLASSIFIER_ENABLED` / `_BACKEND` / `_MODEL` / `_FAIL_OPEN`.
  `is_active()` = enabled && model set.
- **Provider** — `ironclaw_llm::create_classifier_provider()` builds a
  standalone provider (own backend/model, wrapped in retry + response cache).
  Built in `app.rs` (`AppComponents.classifier_llm`), threaded through
  `AgentDeps.classifier_llm` / `classifier_fail_open`.
- **Gate** — `ironclaw_engine::gate::llm_classifier::LlmPermissionGate`
  (priority 5, before the lease gate). It builds the prompt
  (`crates/ironclaw_engine/prompts/permission_classifier.md`) and delegates the
  model round-trip to a host-supplied `PermissionClassifier` trait — the engine
  crate does **not** depend on `ironclaw_llm`. The bridge implements that trait
  in `src/bridge/permission_classifier.rs` (`LlmProviderClassifier`).
- **Pipeline wiring** — `bridge::router::init_engine` attaches a `GatePipeline`
  with the gate to `EffectBridgeAdapter` via `with_gate_pipeline()`. The adapter
  evaluates it in `execute_action_internal` before the auth pre-flight; `Deny`
  → `EngineError::Effect`, `Pause` → an `Approval` `GatePaused` (same machinery
  as `enforce_tool_permission`). Auto-approved tools skip the classifier.
- **Decisions** — `ALLOW` / `DENY: <reason>` / `APPROVE: <reason>`; unknown
  output and (when `fail_open`) classifier errors default to Allow.

`PolicyEngine` is untouched.
