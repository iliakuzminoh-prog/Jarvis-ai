# Jarvis

Jarvis is being developed as a mobile Android AI assistant with an independently trainable language-model stack.

## Repository structure

- app/ — Android application. Its chat transport can connect to a Jarvis inference endpoint. Recent dialogue is persisted in encrypted local storage, and API credentials use Android Keystore-backed AES/GCM encryption.
- The Android app handles explicit native phone commands offline: timers, alarms, dialler hand-off, web search, HTTPS site opening, launcher-app opening and battery status.
- Native Android intents open Wi-Fi, Bluetooth, Location, Display, Sound, Notifications and Battery Saver settings pages; the user controls every actual setting.
- A user-enabled Android system-action service adds explicit Home, Back, Recents, Notifications, Quick Settings, Lock Screen, Power Menu, Screenshot and Split Screen commands (only when supported by Android). It does not read active screen content, inspect screenshot pixels or click arbitrary app controls. The screenshot action only asks Android to create its normal local screenshot; Jarvis does not receive or upload the image.
- Before opening Accessibility Settings, Jarvis shows a separate in-app disclosure describing the narrow service behavior and requires an explicit acceptance. The user enables or disables the service manually in Android settings.
- **Native task agent:** plans up to six explicitly recognized phone commands before execution. Multi-step plans are shown for confirmation, every step must validate before any step runs, failed actions stop the sequence, and an external app/system hand-off is allowed only as the final step. The service exposes only direct, user-requested global actions and never performs arbitrary UI clicks.
- **Push-to-talk voice input:** the microphone permission is requested only after the user taps the mic button. Android's speech service recognizes one phrase and places it in the chat input for review; Send is disabled while recording and the mic button becomes Stop. The user must press Send after reviewing the text. Recognition is cancelled when the app goes to the background. There is no background microphone listener.
- **Spoken answers:** each assistant reply has a speak/stop control. An optional auto-speak switch is saved locally. Speech uses the Android text-to-speech engine, with Russian/English language selection and long-message chunking. Voice availability and offline behavior depend on the speech engine and installed voice data.
- brain/ — Jarvis's own decoder-only Transformer, tokenizer, OASST1 importer, provenance-aware data preparation, teacher/judge synthetic-data pipeline, pretraining, benchmark evaluation and local inference server.
- tests/ — automated checks, including a complete miniature end-to-end train-and-infer test.
- .github/workflows/ — Android APK build and Python brain regression CI.

## Current development state

The Android app builds in GitHub Actions. Its chat layer now sends recent conversation context and stores that conversation locally in encrypted form. The previous plaintext API-key preference is migrated only after the encrypted write succeeds. The mobile client also includes explicit native phone commands, one-shot voice input, device-native speech output and a bounded multi-step Android task agent. The task agent validates every step before execution, asks for confirmation on multi-step plans, records typed action outcomes and stops after the first failed action. It currently executes the deterministic command vocabulary, not arbitrary model-generated app workflows. The Android workflow compiles the app, runs JVM unit tests and uploads a debug APK.

The brain package is an independently trainable software foundation. It does not include pretrained weights or a large training corpus; its initial random weights are not a capable assistant. The own-model training pipeline, checkpoint loader, benchmark tool and local inference server are implemented in code, but useful quality still depends on a substantial, diverse, legally usable dataset and measured training on suitable accelerator hardware.

See brain/README.md for the reproducible setup, data formats, training commands, evaluation process, and limitations.

See [the Jarvis architecture and capability roadmap](docs/vision/architecture-and-capabilities.md) for the own-intelligence core, Android tools, research, memory, media and artifact plans. The document distinguishes implemented features from planned work.

## Data and security

- Never commit API keys, personal data, private conversations, unlicensed text, datasets, or model checkpoints.
- No Gemini API integration is required by the Android client. The app retains an optional legacy-compatible endpoint setting, while the product roadmap prioritizes Jarvis's own model and native capabilities. The current own-model checkpoint is not yet a capable trained assistant.
- Remote inference must be exposed through HTTPS with a strong API key. The built-in inference server speaks HTTP and does not terminate TLS.
- The Android application does not modify Android system files or device settings.
