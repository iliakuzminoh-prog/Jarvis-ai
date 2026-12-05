# Jarvis

Jarvis is being developed as a mobile Android AI assistant with an independently trainable language-model stack.

## Repository structure

- app/ — Android application. Its chat transport can connect to a Jarvis inference endpoint. Recent dialogue is persisted in encrypted local storage, and API credentials use Android Keystore-backed AES/GCM encryption.
- brain/ — Jarvis's own decoder-only Transformer, tokenizer, reviewed OASST1 and Wikimedia importers, provenance-preserving corpus preparation, pretraining, assistant-only SFT, deterministic CC0 curriculum generator, read-only dataset auditor, offline benchmark, local tools, SQLite FTS5 knowledge retrieval, local REST API, Python console and Tkinter desktop UI.
- tests/ — automated checks, including a complete miniature end-to-end train-and-infer test.
- .github/workflows/ — Android APK build and Python brain regression CI.

## Current development state

The Android app builds in GitHub Actions. Its chat layer sends recent conversation context and stores that conversation locally in encrypted form. It now displays which local engine handled each answer and shows clickable HTTPS source references with license labels. Engine and source metadata are saved alongside the encrypted history. The previous plaintext API-key preference is migrated only after the encrypted write succeeds.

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

The desktop UI uses Tkinter from the standard Python installation. Its self-hosted mode stops the local API when the window closes. Both desktop modes connect only to localhost, keep conversation context, display the producing engine and list clickable HTTPS sources. The API abstains when a configured knowledge index lacks enough evidence unless Transformer fallback is explicitly enabled. Jarvis inference runs from the checkpoint on disk and does not call ChatGPT, Gemini, DeepSeek or another hosted model.
