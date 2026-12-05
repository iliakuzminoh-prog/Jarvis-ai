# Jarvis

Jarvis is being developed as a mobile Android AI assistant with an independently trainable language-model stack.

## Repository structure

- app/ — Android application. Its chat transport can connect to a Jarvis inference endpoint. Recent dialogue is persisted in encrypted local storage, and API credentials use Android Keystore-backed AES/GCM encryption.
- brain/ — Jarvis's own decoder-only Transformer, tokenizer, reviewed OASST1 and Wikimedia importers, provenance-preserving corpus preparation, pretraining, assistant-only SFT, offline benchmark, deterministic local tools, SQLite FTS5 knowledge retrieval, local REST API and Python console.
- tests/ — automated checks, including a complete miniature end-to-end train-and-infer test.
- .github/workflows/ — Android APK build and Python brain regression CI.

## Current development state

The Android app builds in GitHub Actions. Its chat layer now sends recent conversation context and stores that conversation locally in encrypted form. The previous plaintext API-key preference is migrated only after the encrypted write succeeds.

The brain package is an independently trainable software foundation. It does not include pretrained weights or a large training corpus; its initial random weights are not a capable assistant. The own-model training pipeline, checkpoint loader, benchmark tool and local inference server are implemented in code, but useful quality still depends on a substantial, diverse, legally usable dataset and measured training on suitable accelerator hardware.

See brain/README.md for the reproducible setup, data formats, training commands, evaluation process, and limitations.

The corpus pipeline can import Russian and English Wikimedia `pages-articles` XML dumps. It preserves revision URLs, source history, attribution and CC BY-SA 4.0 metadata through deduplication. Imported Wikimedia rows default to `approved=false`; they are not admitted to training unless explicitly approved after content and rights review. This importer does not automatically resolve third-party exceptions or replace that review.

## Data and security

- Never commit API keys, personal data, private conversations, unlicensed text, datasets, or model checkpoints.
- An optional synthetic-data generator can use a separate teacher/judge provider, but it is not part of Jarvis inference or the strict offline workflow. The local API itself runs from Jarvis checkpoint weights and does not call hosted models.
- Remote inference must be exposed through HTTPS with a strong API key. The built-in inference server speaks HTTP and does not terminate TLS.
- The Android application does not modify Android system files or device settings.


## Run Jarvis locally

After preparing a reviewed corpus and training a checkpoint, optionally build a local evidence index from reviewed JSONL sources:

    python -m brain.knowledge build --data datasets/reviewed/ru-en.jsonl --output datasets/knowledge.sqlite

Start the local API with that index:

    python -m brain.server --checkpoint runs/jarvis-sft-01/jarvis-best.pt --tokenizer datasets/processed/tokenizer.model --knowledge-index datasets/knowledge.sqlite

In another terminal:

    python -m brain.console

The console connects only to localhost. Jarvis inference runs from the checkpoint on disk and does not call ChatGPT, Gemini, DeepSeek or another hosted model.
