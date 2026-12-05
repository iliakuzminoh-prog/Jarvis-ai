# Jarvis

Jarvis is being developed as a mobile Android assistant with its own locally trained language model and local tool runtime.

## Repository structure

- app/ — Android application. Its chat transport can connect to a Jarvis host. Recent dialogue is encrypted locally and API credentials use Android Keystore-backed AES/GCM encryption.
- brain/ — local Transformer training/inference, nine-family offline procedural curriculum, rights-gated local document import, offline hardware preflight, a finite resumable self-improvement pipeline, local checkpoint evaluation, tool orchestration and workspace artifact/build tools.
- tests/ — automated checks for the model, training path, question generator, local evaluator, local tool protocol, file safety and artifact generation.
- .github/workflows/ — Android APK build and Python brain regression CI. GitHub Actions is only the code CI host; Jarvis does not connect to GitHub during inference.

## Current development state

The local model architecture, tokenizer, training pipeline, offline question generator and local checkpoint evaluator are implemented. The question generator can address up to one billion deterministic task indexes in nine procedural categories, including structured local tool calls, but that is generator capacity, not a claim that one billion tasks have been generated or evaluated.

The agent server now uses Jarvis's own checkpoint and tokenizer. It no longer requires a hosted chat model, web-search API or remote image API. If local model files are missing, the server refuses to start. Local registered tools include workspace file operations, native XLSX/DOCX/PDF generation and opt-in isolated EXE/APK build/test recipes.

The model starts with random weights and is not yet a capable general assistant. Procedural math/logic training alone cannot provide broad world knowledge or GPT-class reasoning. The next quality gate is training on a diverse, rights-cleared local corpus and measuring the actual checkpoint on held-out tasks.

Image generation is not yet implemented locally. It needs a separately trained local image model; the project does not treat an external image API as Jarvis's own capability.

See brain/README.md for commands, data formats, training, local evaluation and exact limitations.

## Data and security

- Never commit API keys, personal data, private conversations, unlicensed text, datasets or model checkpoints.
- Jarvis inference and tool selection use local checkpoint weights. Remote website/model integrations are not part of the agent runtime.
- The HTTP interface is a transport for the Android client. For access beyond localhost, use a trusted HTTPS reverse proxy and a strong client API key. The built-in server does not terminate TLS.
- The Android application does not modify Android system files or device settings.
