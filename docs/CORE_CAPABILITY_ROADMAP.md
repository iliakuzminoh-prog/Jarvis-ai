# Jarvis Core Capability Roadmap

This document turns broad capability goals into modules with observable acceptance
criteria. Parameter-count claims and arbitrary code-line targets are not quality
metrics. Each feature must demonstrate working behavior, failure handling, and
repeatable tests before it is marked complete.

## Product boundaries

- Clients: Windows desktop and Android app share the same API and model runtime.
  Windows has the broader administration and fixed test-runner controls. Android
  now exposes chat, browser, capabilities, memory, private documents, read-only
  project inspection/file reading, and a reviewed coding-agent workflow. Full
  feature parity is still in progress.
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

## Completed foundation: live research

Implemented in brain/research.py:

- Wikimedia Wikipedia search in Russian and English, with CC BY-SA attribution
  metadata and source revision timestamps.
- Optional SearXNG provider for general web search. Plain HTTP is allowed only
  for loopback; non-local endpoints must use HTTPS.
- Result snippets stay ephemeral. They are not written into the training corpus.
- Provider errors are isolated so one failed source does not erase other results.
- Source text is treated as untrusted evidence before it reaches the local model.

The next tracks build on this evidence layer, not bypass it. Image/video generators
must be selected by measured hardware fit and model licence rather than by claims
that a model is "free".

## Current stage: durable context, private documents, and bounded coding-agent workflow

The capability branch adds three separate local services:

- Persistent memory stores only facts/preferences that the user explicitly confirms.
  It is searchable, exportable, expiring, and individually deletable. It is not
  automatically trained into model weights and is stored in local SQLite plaintext.
- The private document library imports approved UTF-8 text formats from one
  configured folder. Each record keeps its source, rights basis, optional licence,
  attribution, tags, and content hash. It is retrieval-only and never enters the
  training corpus. PDF/Office extraction is not yet included.
- The coding workspace is confined to a dedicated root folder. It can list/read,
  preview diffs, atomically write approved files with SHA-256 conflict checks,
  and run only fixed Python compile/test profiles after explicit confirmation.
  The runner is not an OS sandbox; pytest executes project code with the current
  user's permissions.

The local API exposes separate memory, library, workspace and coding-agent endpoints. The
Tkinter Windows UI exposes user-confirmed memory management, private document
add/import/search/delete, workspace browsing/editing with diff preview and
confirmation, plus a local-model workflow: plan, propose, review and apply.
Each stage is separate; malformed JSON is rejected, and the Python patch validator
uses AST syntax checks. Applying requires a prior successful review and explicit
user confirmation. The current model budget is deliberately narrow: up to three
files, existing files no larger than about 1.2 KiB, and 512 output tokens per stage.
Sessions remain in process memory and expire after 30 minutes. The My Commands
page stores up to 100 user-authored command recipes in a separate SQLite database.
Each can include a short description, up to eight trigger examples and a bounded
instruction. Recipes can be edited, disabled/enabled and deleted; disabled entries
remain stored but are excluded from matching. Candidate retrieval uses lexical/fuzzy
matching and provides a small fallback set for model-based semantic selection when
there is no useful word overlap. Recipes are contextual user instructions only; they
do not execute arbitrary OS commands. This is a bounded
first coding-agent workflow, not an autonomous repair loop or IDE replacement.

Acceptance evidence for this stage:
- restart persistence, explicit-confirmation, expiry, export, and deletion tests;
- path traversal, symlink, file-size, and document approval tests;
- workspace diff/hash checks and fixed command-profile tests;
- API tests through a loopback HTTP server, plus the full CI suite.

Subsequent stages: expand the coding agent with a stronger local coder model,
structured build/test diagnostics, iterative failure repair and rollback tests;
add a provider abstraction and measured hardware checks for local image/video
models; then integrate reproducible EXE/APK build pipelines with signing kept
under the user's control.


## Project intake and environment inventory

The project inspector is a read-only first pass for the Windows coding workspace.
It identifies common Python, .NET, Android/Gradle, Node.js, Rust, Go, Maven and
CMake project markers; reads bounded declarative manifests; omits common
credential and signing-key filenames; and reports locally installed developer
tools using fixed version commands. It never imports or runs the inspected
project's scripts, Gradle plugins, build files or tests.

The report deliberately separates project detection, toolchain availability,
and runner implementation. A detected .NET or Android project does not mean
Jarvis can build it yet. The workspace runner remains limited to explicit-
confirmation Python compileall and pytest profiles. Tests cover manifest parsing,
path traversal, links, sensitive-file omission, scan limits, fixed tool arguments,
and the loopback API response.

Next engineering gate: add language-specific build adapters one at a time,
beginning with real sample projects and CI environments, then persist structured
diagnostics and add bounded test-failure repair with diff review and rollback.


## Android multi-module project-root handling

Gradle project-root discovery treats a root-level settings file as the owner of
nested module build files. A multi-module Android project is reported as one
project root with its settings and module manifests, rather than duplicated
entries for the root and each module. Regression coverage asserts this shape.


## Grounded capability registry and extensible function inventory

The Windows client now has a dedicated capability catalogue backed by a server
registry. Each listed entry maps to an implemented API route and a real runtime
service. The catalogue reports live availability, category, purpose, endpoint,
operation class, network use, project-code execution and confirmation policy.
It excludes roadmap ideas and inactive providers from the available count.

The catalogue currently contains 34 implemented route/tool capabilities
listed in brain/capabilities.py. This is a starting point for the much larger
function-library target, not a claim that one thousand functions already exist.
New capabilities must register a stable ID, input/output contract, provider,
permission model, failure behaviour, audit information, and automated tests.
A registry entry is not counted as available merely because a button or label
exists.

Acceptance gates for each added capability:
- one stable registry ID and a typed request/response contract;
- actual runtime provider and explicit unavailable reason when missing;
- permission and confirmation policy matching server enforcement;
- unit tests and API integration tests, including negative cases;
- observable success/failure state in the client and useful diagnostics;
- independent benchmark or acceptance test for user-visible quality.



## Android workspace integration

The Android app now uses the shared API for more than chat and browsing.

- The capability page reads the live server registry and can test the actual API connection through `GET /api/v1/health`.
- Memory supports list, recall, confirmed save and confirmed delete through the same persistent SQLite service used by Windows.
- The private document library supports list, search, confirmed add/approval, and confirmed delete.
- Project intake supports read-only project inspection, workspace listing and file reading; it does not execute project code.
- The mobile coding-agent flow uses the server's existing plan/propose/review/apply endpoints. Apply is unavailable until a successful review and still requires a separate user confirmation.
- The Android UI keeps API credentials in the existing Android Keystore-backed store and requires HTTPS for remote endpoints.
- Android chat supports user-started dictation and manual speech playback. Microphone access is requested at point of use; recognition results remain editable and are not auto-sent. Recognition stops when the activity loses focus. The app requests offline recognition, but the system speech provider may not support it.
- The workspace text editor uses server-side `preview-write` followed by confirmed `write`; existing files include the preview's expected SHA-256 so concurrent changes are rejected. The API grants a larger bounded JSON body only to these two workspace routes to support the 2 MiB file limit.

This is meaningful cross-platform reuse, not yet full parity: Android now supports command-recipe administration and project diff/write editing, but does not expose the Windows desktop's fixed Python test runner or all administrative settings. The Android screens are still native programmatic views rather than a final visual redesign. Android UI behavior has been compile-checked through Gradle CI; physical-device interaction and remote HTTPS setup still need user-device validation.

## Cross-platform research browser

The new `brain.browser` service is shared by the Windows desktop and Android app.

- `POST /api/v1/browser/search` returns provider-aware public search results with source URLs and separate publication/revision dates.
- `POST /api/v1/browser/open` validates a public HTTPS URL, checks resolved IP addresses, validates redirects, and extracts bounded readable text and page metadata.
- Windows exposes a dedicated Browser workspace with query/search, result selection, extracted text, and system-browser handoff.
- Android exposes a separate Browser activity with search, address navigation, WebView rendering, browser history controls and external-browser handoff.
- The Android WebView has no JavaScript bridge, no file/content access, disabled mixed content, Safe Browsing, strict TLS-error cancellation and blocked downloads.
- The server-side reader does not execute page scripts or save retrieved text into training data. It accepts HTML, XHTML, plain text and JSON, up to 2 MB input and 36,000 extracted characters.

Search uses the already-configured research providers. Russian and English Wikipedia are available through the built-in provider when web research is enabled. General web coverage requires an independently configured SearXNG instance with JSON output enabled. The browser does not claim that a search snippet verifies a fact; it preserves links and dates so the original page can be inspected. This stage is a bounded research browser, not a full Chromium replacement and not a download manager.
