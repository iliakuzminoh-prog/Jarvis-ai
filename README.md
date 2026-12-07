# Jarvis

Jarvis is being developed as a cross-platform AI workspace backed by a shared local inference engine and API. It has a Windows desktop client and a separate Android client. The clients do not yet have full feature parity, but both can use the shared chat, research, and browser services.

## Repository structure

- brain/ — Jarvis's own decoder-only Transformer, tokenizer, reviewed OASST1 and Wikimedia importers, provenance-preserving corpus preparation, pretraining, assistant-only SFT, deterministic CC0 curriculum generator, read-only dataset auditor, offline benchmark, local tools, SQLite FTS5 knowledge retrieval, local REST API, Python console and Windows desktop workspace.
- app/ — Android client with chat, in-app browser, capability catalogue, persistent memory, private document library, read-only project inspection, workspace file reading, and a reviewed coding-agent workflow backed by the shared Jarvis API.
- tests/ — automated checks, including a complete miniature end-to-end train-and-infer test.
- .github/workflows/ — Android APK build and Python brain regression CI.

## Current development state

The Windows desktop is the primary client. Its workspace includes Overview, Chat, My Commands, Capabilities, Memory, Files and Projects, Project Checks, and Settings. Memory can be explicitly saved, listed, exported and deleted. The private document library supports approved UTF-8 text imports and search. The My Commands page lets the user create, edit, disable/enable and delete personal natural-language recipes with descriptions, example phrases and instructions. Disabled recipes remain stored but are excluded from matching. Jarvis retrieves likely candidates and asks the local model to decide which active recipe matches the user's wording. The Capabilities page displays a live registry of implemented routes and tools, their runtime availability, endpoints, and confirmation boundaries; it does not count roadmap-only ideas. The coding-agent panel can plan a small change, propose full-file patches, inspect diffs and Python syntax, and apply only after explicit review and confirmation. The dedicated coding workspace supports file listing/reading, diff preview, confirmed writes with SHA-256 conflict checks, fixed Python compile/test profiles, and read-only project intake for common language/build manifests. The chat connects only to a loopback Jarvis API, sends bounded conversation context, shows which local engine handled each answer, and opens source links only when they use HTTPS. The Android client has its own chat, browser and workspace screens. It exposes the shared capability catalogue, explicit-confirmation memory and document-library actions, read-only project inspection/file reading, and a plan/propose/review/confirm/apply coding-agent flow. Windows still has broader administration and fixed test-runner controls, so feature parity is not complete.

The from-scratch Jarvis Transformer still starts with random weights and is not a capable assistant by itself. A separate, tested import path now supports a real pretrained Qwen2.5-0.5B-Instruct checkpoint: it preserves the native Qwen tokenizer/chat format, maps the source weights into Jarvis's model, and retains upstream model provenance. This is a genuine pretrained Qwen model running inside Jarvis, not a model trained from scratch by this project. The project also includes a reproducible nine-category Russian/English curriculum, a read-only dataset auditor, source-aware retrieval, local tools, the shared question router, and Android/Windows clients.

To import the pinned pretrained model after installing the optional dependencies:

    python -m pip install -e ".[pretrained]"
    python -m brain.import_pretrained --output-dir runs/qwen2.5-0.5b-instruct --context-length 2048

Start the local Windows desktop client and API with:

    python -m brain.desktop --checkpoint runs/qwen2.5-0.5b-instruct/jarvis-pretrained.pt --tokenizer runs/qwen2.5-0.5b-instruct/tokenizer.json --device auto

See brain/README.md for the pinned model revision, license and tensor mapping, optional assistant fine-tuning, hardware/disk considerations, data formats, evaluation and known limitations.

The corpus pipeline can import Russian and English Wikimedia `pages-articles` XML dumps. It preserves revision URLs, source history, attribution and CC BY-SA 4.0 metadata through deduplication. Imported Wikimedia rows default to `approved=false`; they are not admitted to training unless explicitly approved after content and rights review. This importer does not automatically resolve third-party exceptions or replace that review.

## Data and security

- Never commit API keys, personal data, private conversations, unlicensed text, datasets, or model checkpoints.
- A legacy optional teacher/judge generator can contact an external provider, but it is not used by the local curriculum, inference or required training path. Use brain.curriculum for reproducible fully local CC0 exercises. The local API itself runs from Jarvis checkpoint weights and does not call hosted models.
- Remote inference must be exposed through HTTPS with a strong API key. The built-in inference server speaks HTTP and does not terminate TLS.
- The Android application does not modify Android system files or device settings.



## Windows portable EXE

The Windows x64 portable build is produced by .github/workflows/windows-exe.yml.
The downloadable GitHub Actions artifact is named Jarvis-Windows-x64.zip. Extract
the complete folder and run Jarvis.exe. The package includes the desktop runtime
and CPU PyTorch dependencies, but not model weights or tokenizer files. By
default, it connects to a local API at 127.0.0.1:8765. To start its own local API,
pass --checkpoint and --tokenizer paths to Jarvis.exe. See
docs/WINDOWS_PORTABLE_BUILD.md for details.


## Run Jarvis locally

Generate the local curriculum and audit the files before using them:

    python -m brain.curriculum --output datasets/generated/curriculum-ru-en.jsonl --count 10000 --seed 42
    python -m brain.audit_corpus --data datasets/generated/curriculum-ru-en.jsonl --output runs/data-audit.json

After reviewing the report and preparing a tokenizer/checkpoint, optionally build a local evidence index from reviewed JSONL sources:

    python -m brain.knowledge build --data datasets/reviewed/ru-en.jsonl --output datasets/knowledge.sqlite

Start the local API with that index:

    python -m brain.server --checkpoint runs/jarvis-sft-01/jarvis-best.pt --tokenizer datasets/processed/tokenizer.model --knowledge-index datasets/knowledge.sqlite

In another terminal, run the Python console:

    python -m brain.console --url http://127.0.0.1:8765

Or connect the Windows desktop chat window to an already-running local API:

    python -m brain.desktop --url http://127.0.0.1:8765

Or start the checkpoint, local API and desktop window together:

    python -m brain.desktop --checkpoint runs/jarvis-sft-01/jarvis-best.pt --tokenizer datasets/processed/tokenizer.model --knowledge-index datasets/knowledge.sqlite

The desktop workspace uses Tkinter from the standard Python installation and draws its own interface artwork at runtime. It does not depend on paid UI packages or bundled third-party image, font, voice, or music assets. Its self-hosted mode stops the local API when the window closes. Both desktop modes connect only to localhost, keep bounded conversation context, display the producing engine and list clickable HTTPS sources. The Windows panels manage separate local memory and document-library databases, a local custom-command library, and a dedicated project workspace. The coding agent uses the local model in bounded plan/propose/review/apply stages: at most three files per plan, existing files up to 1.2 KiB in model context, and 512 generated tokens per stage. Malformed JSON and changed files are rejected. Applying a patch requires a separate successful review and user confirmation. Static validation is not behavioral testing, and fixed Python checks are not an OS sandbox. The API abstains when a configured knowledge index lacks enough evidence unless Transformer fallback is explicitly enabled. Jarvis inference runs from the checkpoint on disk and does not call ChatGPT, Gemini, DeepSeek or another hosted model.


## Cross-platform browser

Windows desktop and Android share the same Jarvis browser API:

- `POST /api/v1/browser/search` searches the configured public-source providers and returns provider names, titles, URLs, snippets, publication dates and revision dates.
- `POST /api/v1/browser/open` reads a public HTTPS page into a bounded text view with title, description, fetch time and page metadata. The server-side reader does not execute page scripts, download files or add page text to the training corpus.
- The Windows desktop has a Browser page with search, result selection, extracted-page reading and an option to open the full website in the system browser.
- Android has a separate Browser activity with search, address bar, in-app WebView, back/forward/reload, and external-browser handoff. WebView file/content access and mixed content are disabled, downloads are blocked, TLS errors are rejected, and no JavaScript bridge is exposed to websites.
- Android also has a Workspace activity for the live capability registry, persistent-memory list/search/save/delete, private document-library list/search/add/delete, read-only project inspection and file reading, and coding-agent plan/propose/review/apply. Persistent writes, deletion, document approval and patch application each require an explicit confirmation in the UI.
- The Android workspace also manages user-defined command recipes (create/edit, enable/disable, delete and test phrase matching) and edits workspace files through read → diff preview → explicit confirmation → SHA-256-checked write. It does not expose a project test runner; Windows retains the fixed Python checks.
- The Workspace page has a live API health check that reports the loaded model, device, memory/library/workspace availability, and configured research providers.
- Android chat includes explicit speech-to-text input (the recognized phrase remains editable and is never auto-sent) and manual text-to-speech for the latest answer. Microphone permission is requested only when the user taps the mic; capture is cancelled when the chat loses focus. Offline recognition is requested but depends on the installed Android speech provider.

Start the Jarvis API with `--enable-web-research` to enable search. The built-in baseline searches Russian and English Wikipedia. For wider general-web coverage, configure a SearXNG instance with JSON output and pass `--searxng-url` (or set `JARVIS_SEARXNG_URL`). Without that provider, direct HTTPS page reading still works, but general search coverage is limited. Search snippets are leads rather than proof; inspect the original source and its date before treating a claim as confirmed.

The server-side page reader accepts public HTTPS on port 443, checks DNS answers for non-public addresses, validates redirects, and caps response size and extracted text. This is a conservative public-page reader, not a fully featured Chromium clone. The Android WebView renders regular websites locally; the read-only server reader is the common extraction path used by both clients. Neither client downloads arbitrary files in this browser stage.
