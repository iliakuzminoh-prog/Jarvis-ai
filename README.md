# Jarvis

Jarvis is being developed as a mobile Android AI assistant with an independently trainable language-model stack.

## Repository structure

- app/ — Android application. Its chat transport can connect to a Jarvis inference endpoint. Recent dialogue is persisted in encrypted local storage, and API credentials use Android Keystore-backed AES/GCM encryption.
- brain/ — Jarvis's own decoder-only Transformer, tokenizer, reviewed OASST1 dialogue importer, optional streaming Russian/English Wikimedia dump importer, provenance-preserving corpus preparation, synthetic-data pipeline, pretraining, benchmark evaluation and local inference server.
- tests/ — automated checks, including a complete miniature end-to-end train-and-infer test.
- .github/workflows/ — Android APK build and Python brain regression CI.

## Current development state

The Android app builds in GitHub Actions. Its chat layer now sends recent conversation context and stores that conversation locally in encrypted form. The previous plaintext API-key preference is migrated only after the encrypted write succeeds.

The brain package is an independently trainable software foundation. It does not include pretrained weights or a large training corpus; its initial random weights are not a capable assistant. The own-model training pipeline, checkpoint loader, benchmark tool and local inference server are implemented in code, but useful quality still depends on a substantial, diverse, legally usable dataset and measured training on suitable accelerator hardware.

See brain/README.md for the reproducible setup, data formats, training commands, evaluation process, and limitations.

The corpus pipeline can import Russian and English Wikimedia `pages-articles` XML dumps. It preserves revision URLs, source history, attribution and CC BY-SA 4.0 metadata through deduplication. Imported Wikimedia rows default to `approved=false`; they are not admitted to training unless explicitly approved after content and rights review. This importer does not automatically resolve third-party exceptions or replace that review.

## Data and security

- Never commit API keys, personal data, private conversations, unlicensed text, datasets, or model checkpoints.
- Gemini/teacher models are used only by the offline data-generation or optional evaluation tools. Jarvis inference generates from the checkpoint loaded by brain.server.
- Remote inference must be exposed through HTTPS with a strong API key. The built-in inference server speaks HTTP and does not terminate TLS.
- The Android application does not modify Android system files or device settings.
