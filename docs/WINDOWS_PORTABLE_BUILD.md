# Jarvis Windows portable build

This is a Windows x64 desktop application built from the current Jarvis source. The build bundles CPython, Tkinter, the PyTorch CPU runtime, NumPy, SentencePiece and the Jarvis application code.

## Run

1. Extract the complete Jarvis-Windows-x64.zip archive.
2. Keep the Jarvis.exe file beside its _internal folder.
3. Run Jarvis.exe.

Without startup arguments, the desktop connects to a local Jarvis API at http://127.0.0.1:8765. The window can open without a model, but model-generated answers require a working local API.

## Start with a local checkpoint

Open Command Prompt in the extracted Jarvis folder and run:

    Jarvis.exe --checkpoint "C:\path\to\jarvis-pretrained.pt" --tokenizer "C:\path\to\tokenizer.json" --device auto

Optionally add --knowledge-index "C:\path\to\knowledge.sqlite" to connect a curated local knowledge database.

Self-hosted mode starts the local inference API inside the application and shuts it down when the window closes. The checkpoint and tokenizer remain external files and are not changed by the executable.

## Important limits

- This is a portable application folder, not a single-file installer. Keep the _internal folder beside Jarvis.exe.
- The build uses the CPU PyTorch runtime. CUDA libraries are not bundled.
- Model weights, tokenizer files, user documents, personal memory and API keys are not bundled.
- The package is unsigned. Windows SmartScreen may show a reputation warning for an unsigned executable.
- CI tests the application on a hosted Windows Server runner. The user's Windows 10 computer still needs its own first-run verification.
