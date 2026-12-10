# Jarvis.pro v65.2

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
portable ZIP and Android APK are published as separate public GitHub Release assets.

The product label "Jarvis.pro v65.2" identifies the current client development target.
It is not a claim that a trained v65 checkpoint exists or outperforms another
model. That claim requires real training and independent benchmark results.

## Verified v65 work

- Web assistant: separate task profiles for programming, research, conversation and idea generation; explicit failure reporting instead of fabricated answers.
- Automatic browser memory: extracts selected project context, stable preferences and workflow decisions from user messages, filters obvious sensitive details, merges repeated facts and retrieves relevant facts for later prompts.
- Conversation recall: search by message content across saved browser chats and include selected excerpts from relevant earlier chats in a new model request.
- Android memory: AES/GCM-encrypted local chat history and separate encrypted automatic facts, with search across previous conversations and controls to remove facts.
- Knowledge base: local text-file import and ranked chunk retrieval from anywhere in a document, rather than always sending the beginning of a file.
- Clients: Android APK build, self-contained Windows desktop wrapper and separate portable Windows package; package metadata is aligned to 65.2.0.
- Shared network hub: a rotating globe opens the module center, site/model health and user quick commands. Native Windows and Android clients expose the hub without showing website installation controls.
- Android chat: messages use separate sender labels, gradient bubbles and a subtle entry animation; text renders with correct line breaks.
- Shared server baseline: web, Windows and Android chat requests reach one gateway that prepends the same instruction contract. This is a shared behavior layer, not a trained model upgrade.

## Scope and limitations that remain

- Browser memory and chat history are local to that browser profile; Android has its own encrypted on-device history. They are not yet a unified cloud account or synchronized memory across devices.
- Automatic memory is a conservative rule-based extractor and lexical retrieval system, not a trained embedding model. It can miss implicit facts and should be editable by the user.
- The model laboratory reports server-provided state. No trained `jarvis-best.pt` checkpoint or tokenizer is currently connected to the public Render service. The approximately 27.7M-parameter default architecture is an experimental starting point, not a competent general assistant.
- Web search, document parsing, vision, image generation and an advanced custom voice are not enabled merely because their UI/status fields exist. They require their actual service modules and deployment configuration.
- The Windows application currently hosts the shared web interface in WebView2; its native bridge supports a limited allow-list of desktop actions, not unrestricted computer control.

Public web client: https://jarvis-web-uc99.onrender.com/

The product version 65.2.0 labels the client release. It does not imply a trained model of the same version or benchmark superiority.


## v65.2 client update and language settings

- A public `/api/version` manifest reports separate Windows and Android client versions and download routes. Android checks the manifest at startup and asks before opening the APK download; it never installs silently.
- The Windows WebView bridge reports the installed executable version. The shared web client compares it with the server manifest and points to the Windows installer when a newer build is available.
- Web and Android clients can select automatic language matching or Russian, English, French and Turkish. Speech recognition and on-device/browser speech synthesis use the selected language when the device provides a matching voice.
- The training corpus format includes explicit language tokens for RU/EN/FR/TR and the pinned OASST1 importer can select those languages. This prepares multilingual training; it does not itself produce fluent model weights.
- OASST1 has limited Turkish coverage compared with English and Russian. Additional legally usable Turkish and French corpora are required before claiming comparable quality in those languages.
