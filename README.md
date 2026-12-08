# Jarvis.pro v65

Jarvis is being developed as a mobile Android AI assistant with an independently trainable language-model stack.

## Repository structure

- app/ — Android application. Its chat transport can connect to a Jarvis inference endpoint. Recent dialogue is persisted in encrypted local storage, and API credentials use Android Keystore-backed AES/GCM encryption.
- brain/ — Jarvis's own decoder-only Transformer with optional top-k sparse MoE experts, KV-cache decoding, activation checkpointing, scale/memory planning, licensed corpus preparation, resumable training, checkpoint evaluation and local inference server.
- tests/ — automated checks, including a complete miniature end-to-end train-and-infer test.
- .github/workflows/ — Android APK build and Python brain regression CI.

## Current development state

The Android app builds in GitHub Actions. Its chat layer now sends recent conversation context and stores that conversation locally in encrypted form. The previous plaintext API-key preference is migrated only after the encrypted write succeeds.

The brain package is an independently trainable software foundation. It does not include trained checkpoint weights or a large training corpus; its initial random weights are not a capable assistant. Sparse MoE capacity increases parameter scale but does not automatically improve answer quality. The own-model training pipeline, checkpoint loader, benchmark tool and local inference server are implemented in code, but useful quality still depends on a substantial, diverse, legally usable dataset and measured training on suitable accelerator hardware.

See brain/README.md for the reproducible setup, data formats, training commands, evaluation process, and limitations.

## Data and security

- Never commit API keys, personal data, private conversations, unlicensed text, datasets, or model checkpoints.
- Jarvis inference uses only checkpoints trained by the Jarvis-owned Transformer. The web gateway rejects endpoints that do not identify themselves as Jarvis's own model.
- Remote inference must be exposed through HTTPS with a strong API key. The built-in inference server speaks HTTP and does not terminate TLS.
- The Android application does not modify Android system files or device settings.

## Jarvis.pro v65 website

The shared web client includes a model laboratory, live checkpoint health and
architecture diagnostics, smoke tests for instruction following, arithmetic,
Russian output and code-format generation, and a local test-history view. It
does not imply random weights are a trained model. Windows installer, Windows
portable ZIP and Android APK are published as separate GitHub Actions artifacts.

The product label "Jarvis.pro v65" identifies the active development target.
It is not a claim that a trained v65 checkpoint exists or outperforms another
model. That claim requires real training and independent benchmark results.
