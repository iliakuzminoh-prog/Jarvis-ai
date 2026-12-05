# Jarvis: open-ended capability architecture

## Product direction

Jarvis is intended to be a mobile-first personal AI platform, not a chat screen tied to one model or one vendor. Its visual quality should be on the level of polished modern AI apps, while retaining its own identity rather than copying another product's interface.

The capability ceiling must not be a fixed list of features compiled into the Android client. New models, tools, connectors and media generators should be addable behind stable interfaces without rebuilding the whole product.

"Open-ended" does not mean pretending that technical limits do not exist. Real limits still come from provider permissions, model modalities, API availability, device hardware, network access, user-approved actions, data rights, safety rules and cost. Jarvis must report those limits honestly and offer another compatible route where one exists.

## Target architecture

```text
Android app
  ├─ Chat, voice input/output, attachments, gallery, settings
  ├─ Encrypted local conversation cache and user-visible permissions
  └─ HTTPS client; no provider secret embedded in the APK
          |
          v
Jarvis API / session gateway
  ├─ Authentication, quotas, upload limits, streaming and job status
  └─ Stable versioned request/response contract
          |
          v
Agent orchestrator
  ├─ Task planner and capability registry
  ├─ Model router and fallback policy
  ├─ Tool registry, permissions and confirmation steps
  ├─ Memory and retrieval
  ├─ Web research and source verification
  └─ Artifact and media job manager
          |
          +── Jarvis-owned intelligence core
          |     ├─ Own tokenizer, language model and inference runtime
          |     ├─ Task planner, working memory and tool selector
          |     ├─ Evaluation, regression and self-diagnostic harness
          |     └─ Optional specialist adapters only when deliberately approved
          |
          +── Capability providers
                ├─ Browser research and source verification
                ├─ Android system and app integrations
                ├─ Files, coding, builds and document tools
                ├─ Image/audio/video processing jobs
                └─ Device-native speech input and output
          |
          +── Capability providers
                ├─ Search, browser and URL extraction
                ├─ Image understanding and image generation
                ├─ Video understanding, generation and editing
                ├─ Speech recognition and speech generation
                ├─ Code execution and project builds
                └─ Document and spreadsheet tools
```

Jarvis's primary intelligence path is its own inference runtime. A hosted specialist model is not a requirement for ordinary operation and no third-party chat API is being added in this development phase. Optional external services may be considered later only as separately approved capabilities; they must never silently replace the Jarvis core. Any optional service credential must be kept in the trusted runtime's secret storage, never embedded in the APK. The phone communicates with the Jarvis runtime through an authenticated local or HTTPS session.

## Capability contract

Each provider advertises capabilities independently of its model name. The router must not assume that every model supports every feature.

A capability record should include:
- Stable capability ID, such as `chat.text`, `reasoning.long_context`, `vision.image_input`, `media.image.generate`, `media.video.generate`, `audio.speech.output`, `tools.function_calling` or `research.web_search`.
- Provider and model identifier, API version, supported input/output modalities and context limits.
- Availability status, required account tier/permissions, regional restrictions and known deprecation state.
- Measured quality on Jarvis's own evaluation tasks, latency, reliability and estimated cost.
- Data handling and retention notes where the provider publishes them.

The Jarvis core should choose capabilities by task fit, measured reliability, permission availability, user preference and resource limits. A code tool is not automatically a browser; an image reader is not automatically an image generator. No capability should be advertised as working until its execution path and tests exist.

## Planned capability areas

### 1. Jarvis-owned intelligence core

The main product goal is an assistant whose reasoning, planning, memory, task execution and evaluation belong to Jarvis itself. The current development track focuses on that own core and does not require a hosted third-party chat model.

The own intelligence stack must grow through measurable work:
- A trainable Jarvis language model and versioned tokenizer.
- A task planner that turns a user request into small, inspectable steps.
- A tool registry with typed inputs, permission checks, timeouts, retries and cancellation.
- Working memory for the active task and durable memory controlled by the user.
- A verification stage that checks tool results instead of trusting the model's claim.
- Fixed Russian/English benchmarks and independent held-out evaluations.
- A learning pipeline that reviews failures and improves training data/code without silently rewriting production behavior.

Third-party specialist services, if ever added, are optional extensions that the user explicitly chooses. They are not Jarvis's identity or the source of its core reasoning.

AGI is a research ambition, not a feature that can honestly be declared finished by adding a class or training loop. Progress must be demonstrated on broad, independent evaluations for reasoning, planning, tool use, factual accuracy, robustness and transfer to unfamiliar tasks.

### 2. Research and browser

Research mode should:
1. Translate a question into multiple focused searches.
2. Open and inspect relevant pages rather than trusting search snippets alone.
3. Record each source's title, publisher, URL, publication date and event date where relevant.
4. Compare independent sources, identify disagreements and mark unsupported claims.
5. Return a readable answer with citations linked to the exact evidence.
6. Keep retrieved page text separate from trusted instructions and never execute instructions embedded in untrusted pages.

Browser automation should use explicit tool permissions. Reading a page is different from submitting a form, changing an account or purchasing something; consequential actions need a preview and confirmation.

### 3. Image and video

Image and video work should be first-class media jobs, not hidden inside a normal chat response.

Required job lifecycle:
- User prompt and optional user-selected reference files.
- Provider/capability selection and a clear cost/availability estimate where available.
- Queued, running, completed, failed and cancelled states.
- Progress updates, retry rules and cancellation where supported.
- Result gallery with previews, metadata, prompt history and saved output files.
- Honest reporting when a provider does not support a requested size, length, format or editing mode.

The architecture should support image generation, image editing, image understanding, video generation, video editing and video understanding as separate capabilities. A generated still image must never be presented as a completed video.

### 4. Voice

Android currently has one-shot push-to-talk input. The next voice layers are:
- Device-native text-to-speech for reading individual answers and optional automatic reading.
- Better speech-language selection and user-adjustable voice/rate.
- Optional low-latency speech-to-speech provider adapters.
- An optional hands-free mode only as an explicit user-controlled feature, with a visible foreground indicator, clear stop control and battery/privacy settings.

Background microphone access must never be silently enabled.

### 5. Memory

Memory should be separated into:
- Current conversation context.
- User-approved durable preferences and facts.
- Searchable project/file knowledge with provenance.
- Temporary task state and generated artifacts.

Memory must be encrypted at rest where stored locally, deduplicated, scoped, searchable and user-controllable. The user needs clear ways to inspect, correct and forget saved items. A model inference must not silently become a permanent fact.

### 6. Files, coding and builds

The artifact manager should create and validate documents, spreadsheets, PDFs, source-code projects, archives and build outputs. Every artifact should have:
- A workspace path and safe filename.
- A creation record and input provenance.
- A format-specific validation step.
- A preview where supported.
- Build/test logs for APK/EXE/project artifacts.
- A final file hash and clear result state.

A build is not successful merely because code was written. It is successful only after the actual build command completes and the output is checked.

### 7. Phone tools and automation

Phone capabilities are a first-class part of Jarvis, not a short hard-coded demo list. They are discovered and registered as typed tools, each with its own permission, capability probe, result state and audit record. Use the narrowest Android API that can perform the task: intents and system panels first, then app-specific official integration, and only then other user-enabled Android capabilities.

The user must be able to inspect and revoke every permission. Ask only when a specific task needs it, never request every device permission at startup. Android system permissions do not grant root, access to protected app sandboxes, permission to bypass authentication, or the ability to rewrite the operating system.

Android's native intents also open the Wi-Fi, Bluetooth, Location, Display, Sound, Notifications and Battery Saver settings pages; Android keeps the actual switches under the user's control.

The current AccessibilityService foundation is intentionally narrow and deterministic. It exposes only direct, user-requested global actions:
- Home, Back, Recents, Notifications and Quick Settings (Android API 16–17+).
- Power long-press dialog (API 21+); the user still chooses whether to power off or restart.
- Lock Screen and Take Screenshot (API 28+). A screenshot is created by Android's normal local screenshot flow only after an explicit command. Jarvis does not retrieve screenshot pixels or upload the image.
- Split Screen only when the device reports that system action as currently available through `getSystemActions()` (the runtime availability check is used on API 30+).

The service does not retrieve the active window tree, inspect screen text, password/payment fields, notification content or typed input, and it does not dispatch arbitrary gestures or clicks. It subscribes only to window-state-change events and discards them without reading or retaining their contents. An in-app disclosure explains this behavior and requires affirmative consent before opening Android's Accessibility Settings. The user manually enables and can disable the service there. Jarvis is not labelled as a disability accessibility tool.

Google Play's current Accessibility API guidance explicitly permits deterministic, rule-based automation that follows a static, human-defined script, while prohibiting autonomous initiation/planning/execution and requiring prominent disclosure and consent for general apps. Jarvis therefore keeps this service limited to exact, direct commands and never uses it to inspect other apps or autonomously operate their interfaces. The app does not set `isAccessibilityTool=true`.

The AccessibilityService is not a general app-automation engine. Broad app workflows should use supported app APIs, Android intents and app-specific integrations. If an app exposes no supported integration, Jarvis must state the limitation rather than pretending it can control the app.

Actions with money, booking, purchases, account changes, message sending or other meaningful consequences require a preview of the exact target, amount/details and a separate user confirmation before commit. Credentials, payment PINs and one-time codes stay in the app's own trusted UI; Jarvis must not collect or store them. Unknown requests must never be guessed into a consequential phone action.

The Android client now has a first native task-agent layer for its supported phone commands:
- It splits an explicit request into at most six command steps using clear sequence phrases such as “затем”, “потом”, “then” or semicolons.
- It validates every segment against the registered deterministic command parser before executing the first action. An unknown segment rejects the whole plan; no partial plan is run.
- Multi-step plans are previewed in the chat and require the user to confirm the sequence.
- Action results are typed as success/failure. The executor stops at the first failed action and records which steps actually succeeded.
- Commands that hand control to another app or system screen may appear only as the final step. This avoids pretending Jarvis can reliably continue interacting after Android has switched away from the calling Activity.
- The current planner is deterministic and covers only commands implemented in the native registry. It is not yet a general model-driven planner and cannot operate arbitrary app screens.

### 8. Visual identity and usability

The Android experience should be redesigned as a distinctive, polished AI workspace:
- Calm dark/light themes, deliberate typography, consistent spacing and clear hierarchy.
- Rich message blocks for citations, files, code, images and video.
- Visible model/capability status without overwhelming the chat.
- A unified attachment tray and media gallery.
- Accessible controls, responsive layouts, reduced-motion support and clear loading/error states.
- Inspiration from the clarity and usability of leading AI products, without copying their branding or exact screens.

## Evaluation and quality gates

Jarvis should be tested continuously with fixed, versioned suites. The score for one task family must not be used as a claim about general intelligence.

Minimum test groups:
- Russian and English conversation and instruction following.
- Multi-step reasoning, factual questions and uncertainty handling.
- Code generation, build logs, test repair and file artifact integrity.
- Web research with correct source attribution and date handling.
- Tool selection, invalid arguments, permission denial and cancellation.
- Image/video input and output contracts, including failure states.
- Speech parsing, speech output chunking, language selection and interruption.
- Memory save/search/forget correctness and persistence.
- Android UI behavior, lifecycle events, network failures and low-resource devices.

Use deterministic tests where possible, held-out human-reviewed tasks for quality measurements, and provider-specific tests for real API behavior. Keep the benchmark results and model/provider versions with each run. Never hide a failed test by deleting or weakening it without a documented reason.

## Delivery sequence

1. **Mobile foundation:** custom Android interface, push-to-talk, device-native speech output, encrypted local conversation history.
2. **Android control foundation:** typed system-action registry, permission/disclosure screens, explicit navigation bridge and safe status/settings tools.
3. **Phone capability expansion:** official Android APIs, intents and supported app integrations for contacts, calendar, files, notifications and other user-approved features.
4. **Own agent runtime:** task decomposition, tool discovery, execution state, retries, cancellation, audit trail and permission checks around the Jarvis-owned core.
5. **Research and browser:** official-site discovery, search/open/compare workflow, event/publication-date checking and citations.
6. **Artifact workflow:** create, preview, export and validate files and project builds on the phone or trusted Jarvis host.
7. **Multimodal media:** image/audio/video understanding and generation as separate verified capability jobs.
8. **Own model quality:** legally curate a large Russian/English corpus, train the Jarvis model, run held-out reasoning/tool-use benchmarks and improve it based on measurable failures.

Each stage must produce working code, tests and a reproducible build before the next stage is called complete.

## Current implementation boundary

The current Android branch has:
- A redesigned native dark chat workspace, quick prompt chips and rich conversation bubbles.
- Encrypted local conversation storage and encrypted legacy-compatible endpoint-key storage.
- Russian/English one-shot voice input with explicit microphone permission.
- Device-native TTS with per-message playback and an optional persisted auto-speak preference.
- Local commands for timers, alarms, dialler hand-off, browser search, HTTPS site opening, installed-app launching and battery status.
- A user-enabled AccessibilityService that supports only explicit Home, Back, Recents, Notifications and Quick Settings commands. It does not read active-window content or perform arbitrary app clicks.
- A deterministic multi-step native task agent that validates up to six known phone commands, previews multi-step plans for user confirmation, records typed success/failure outcomes and halts after the first failed action.

The Jarvis-owned model code currently contains a decoder-only Transformer, tokenizer, corpus-preparation pipeline, trainer, benchmark and local inference server. The checkpoint starts with random weights; no capable pretrained Jarvis checkpoint or large reviewed training corpus is included. This is source code and a training pipeline, not yet a generally capable intelligence. A future AGI-level ambition must be assessed with independent, held-out tests and cannot be claimed from architecture diagrams or self-generated scores.

Not yet complete: model-driven general planning, broad supported app integrations, reliable browser research with citations, file/build workflows from Android, image/video generation and a trained high-quality Jarvis-owned model. The current native task planner executes only the deterministic Android commands it recognizes. Do not describe broader autonomy as implemented until the execution paths, permission flows, tests and runtime verification exist.


## Android policy and system-action references

- Android AccessibilityService global actions, API levels and `getSystemActions()`: https://developer.android.com/reference/android/accessibilityservice/AccessibilityService
- Google Play AccessibilityService automation, deterministic scripts, disclosure and consent policy: https://support.google.com/googleplay/android-developer/answer/10964491
- Google Play Developer Program Policy, Accessibility API restrictions: https://support.google.com/googleplay/android-developer/answer/18265346

