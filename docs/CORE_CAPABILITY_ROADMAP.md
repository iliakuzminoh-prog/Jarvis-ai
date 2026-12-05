# Jarvis Core Capability Roadmap

This document turns broad capability goals into modules with observable acceptance
criteria. Parameter-count claims and arbitrary code-line targets are not quality
metrics. Each feature must demonstrate working behavior, failure handling, and
repeatable tests before it is marked complete.

## Product boundaries

- Primary client: Windows desktop. The existing Android client is compatibility
  code, not the current development target.
- Default inference: local model only. Public web search is a separate, opt-in
  evidence source and never silently switches to a hosted language model.
- Free-first: prefer open standards, local runtimes, and APIs that do not require
  paid credentials. Any model, package, dataset, icon, font, voice, or soundtrack
  must have its licence and provenance recorded before distribution.
- User safety: file writes happen in a workspace; execution uses an allowlist,
  previews, explicit approval, timeouts, resource limits, and captured logs.
- Honesty: a capability is unavailable until a tested provider is configured.
  A placeholder page or a generated plan is not a completed capability.

## Capability tracks

| Track | Required implementation | Completion evidence |
|---|---|---|
| Live research | Multiple public-source providers, source dates, citations, timeouts, prompt-injection isolation, and opt-in controls | Mocked provider tests, source attribution tests, current-source integration test |
| Knowledge and memory | Separate durable user memory from an indexed reference library; deduplicate, tag provenance, support edit/export/delete | Restart persistence tests, retrieval tests, source/license audit |
| Reasoning | Task decomposition, deterministic tools, evidence checks, contradiction detection, calibrated abstention | Fixed Russian/English task benchmark and regression deltas |
| Coding | Workspace-scoped project reader/writer, language-aware build/test runners, structured diagnostics, patch review | Real sample projects compile and tests pass in isolated workspaces |
| EXE creation | Windows packaging pipeline with reproducible dependencies, manifests, hashes, and malware-scan guidance | Build a sample Windows app and launch the produced EXE in a clean test environment |
| APK creation | Android SDK/Gradle toolchain detection, project templates, offline build cache where possible, signing kept user-controlled | Build and inspect a sample APK; never embed or invent signing secrets |
| Image generation | Pluggable local image backend; model/runtime/licence checks; output metadata and safety checks | Generate, reopen, validate dimensions/format, and record model provenance |
| Video generation | Pluggable local video backend; explicit hardware and disk estimates; frame/audio provenance | Render a short test clip, decode every frame, validate duration and output container |
| Voice | Local speech-to-text and text-to-speech providers with push-to-talk and visible microphone state | Noise/latency tests, no hidden recording, cancel/stop controls |
| Windows control | Narrow permission-scoped actions, dry-run preview, confirmation for destructive changes, audit journal | VM-based Windows tests and recovery/rollback scenarios |

## Current stage: live research foundation

Implemented in brain/research.py:

- Wikimedia Wikipedia search in Russian and English, with CC BY-SA attribution
  metadata and source revision timestamps.
- Optional SearXNG provider for general web search. Plain HTTP is allowed only
  for loopback; non-local endpoints must use HTTPS.
- Result snippets stay ephemeral. They are not written into the training corpus.
- Provider errors are isolated so one failed source does not erase other results.
- Source text is treated as untrusted evidence before it reaches the local model.

The next tracks should build on this evidence layer, not bypass it. In particular,
image/video generators must be selected by measured hardware fit and model
licence rather than by a claim that a model is "free".
