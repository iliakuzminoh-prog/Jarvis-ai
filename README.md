# Jarvis

Jarvis is being developed as a mobile Android AI assistant with an independently trainable language-model stack.

## Repository structure

- app/ — Android application. Its chat transport can connect to a Jarvis inference endpoint. Recent dialogue is persisted in encrypted local storage, and API credentials use Android Keystore-backed AES/GCM encryption.
- brain/ — Jarvis's own decoder-only Transformer, tokenizer, OASST1 importer, provenance-aware data preparation, pretraining/evaluation pipeline, local inference server and a bounded tool-calling agent runtime.
- tests/ — automated checks, including a complete miniature end-to-end train-and-infer test.
- .github/workflows/ — Android APK build and Python brain regression CI.

## Current development state

The Android app builds in GitHub Actions. Its chat layer now sends recent conversation context and stores that conversation locally in encrypted form. The previous plaintext API-key preference is migrated only after the encrypted write succeeds.

The brain package is an independently trainable software foundation. It does not include pretrained weights or a large training corpus; its initial random weights are not a capable assistant. A separate agent-server prototype adds bounded function calling and workspace file tools through an explicitly configured OpenAI-compatible model provider. This is a tool-orchestration layer, not proof that the small randomly initialized Jarvis model can reason well. The provider must support tool/function calling. Browser search, image generation, isolated code execution and project builds are not implemented yet.

See brain/README.md for the reproducible setup, data formats, training commands, evaluation process, and limitations.

## Data and security

- Never commit API keys, personal data, private conversations, unlicensed text, datasets, or model checkpoints.
- Gemini/teacher models are used only by the offline data-generation or optional evaluation tools. Jarvis inference generates from the checkpoint loaded by brain.server.
- Remote inference must be exposed through HTTPS with a strong API key. The built-in inference server speaks HTTP and does not terminate TLS.
- The Android application does not modify Android system files or device settings.
