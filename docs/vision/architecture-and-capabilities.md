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
          +── Model adapters
          |     ├─ OpenAI Responses
          |     ├─ Anthropic Messages
          |     ├─ Google Gemini Interactions
          |     ├─ Local model servers
          |     └─ User-configured compatible endpoints
          |
          +── Capability providers
                ├─ Search, browser and URL extraction
                ├─ Image understanding and image generation
                ├─ Video understanding, generation and editing
                ├─ Speech recognition and speech generation
                ├─ Code execution and project builds
                └─ Document and spreadsheet tools
```

Provider credentials belong on the trusted Jarvis host, not in the Android APK. The phone should authenticate to Jarvis; the host selects providers and keeps their keys in server-side secret storage. Local-only deployments may keep all of this on the user's own computer or phone where the hardware allows it.

## Capability contract

Each provider advertises capabilities independently of its model name. The router must not assume that every model supports every feature.

A capability record should include:
- Stable capability ID, such as `chat.text`, `reasoning.long_context`, `vision.image_input`, `media.image.generate`, `media.video.generate`, `audio.speech.output`, `tools.function_calling` or `research.web_search`.
- Provider and model identifier, API version, supported input/output modalities and context limits.
- Availability status, required account tier/permissions, regional restrictions and known deprecation state.
- Measured quality on Jarvis's own evaluation tasks, latency, reliability and estimated cost.
- Data handling and retention notes where the provider publishes them.

The router should choose by task fit, quality evidence, availability, user preference, latency and budget. A model that can write code is not automatically suitable for video generation; a model that can read images is not automatically an image generator.

## Planned capability areas

### 1. General intelligence and model choice

Jarvis should support several independent providers rather than a single hard-coded model. The user should be able to select a provider/model explicitly or use automatic routing. The system should support fallback only when the alternative has the required capability and the user has enabled that fallback.

Target provider families:
- OpenAI: Responses API and supported tools.
- Anthropic: Messages API, tool use and available vision features.
- Google: Gemini API, multimodal inputs, tools, image and video capabilities.
- Local: compatible local inference engines and Jarvis-owned checkpoints.
- Custom: additional adapters that implement the Jarvis provider contract.

Model names and API surfaces change. Adapters need versioned schemas, compatibility tests and deprecation checks instead of scattering vendor-specific request formats through the mobile app.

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

Phone commands should be registered tools with typed arguments, explicit permissions, result states and audit records. Android intents are preferred when the operating system provides a safe system UI. Irreversible actions need a separate confirmation step. Unknown requests must not be guessed into a phone action.

### 8. Visual identity and usability

The Android experience should be redesigned as a distinctive, polished AI workspace:
- Calm dark/light themes, deliberate typography, consistent spacing and clear hierarchy.
- Rich message blocks for citations, files, code, images and video.
- Visible model/capability status without overwhelming the chat.
- A unified attachment tray and media gallery.
- Accessible controls, responsive layouts, reduced-motion support and clear loading/error states.
- Inspiration from the clarity and usability of ChatGPT, Gemini and Claude, without copying their branding or exact screens.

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

1. **Android voice foundation:** one-shot speech input plus device-native spoken responses and manual/automatic playback controls.
2. **Mobile UI foundation:** replace the primitive screen with a tested custom Android design and rich message components.
3. **Provider router:** stable server-side adapters, provider profiles, model discovery, capability checks and safe fallback.
4. **Research tools:** browser/search pipeline with source verification, dates and citations.
5. **Artifact workflow:** create, preview, export and validate files on the phone.
6. **Multimodal media:** image generation/editing and video generation/editing with job tracking and a result gallery.
7. **Agent runtime:** connect the mobile client to the checked Jarvis tool registry, memory, workspace and build runner.
8. **Own model quality:** train or fine-tune on legally usable data, measure against held-out tasks and retain stronger external/local models as optional specialists.

Each stage must produce working code, tests and a reproducible build before the next stage is called complete.

## Current implementation boundary

The current Android branch has:
- Encrypted local conversation storage and encrypted API-key storage.
- A configurable chat endpoint.
- Russian/English one-shot voice input with explicit microphone permission.
- Local Android commands for timer, alarm, dialler hand-off, browser search, HTTPS site opening, app launching and battery status.

The current Android branch includes device-native speech output: individual assistant replies can be read aloud, and an optional auto-speak preference is persisted locally. Speech uses the installed Android TTS engine; actual voice availability and offline behavior still require validation on target devices. Image generation, video generation, citation-verified browser research, a provider router and a trained Jarvis-owned general-purpose model are not yet complete. Do not describe them as implemented until their adapters, UI, tests and runtime verification exist.

## Upstream API references

- OpenAI Responses API migration and tool support: https://platform.openai.com/docs/guides/migrate-to-responses
- Anthropic model lifecycle and deprecation guidance: https://platform.claude.com/docs/en/about-claude/model-deprecations
- Google Gemini API capabilities and current guides: https://ai.google.dev/gemini-api/docs
