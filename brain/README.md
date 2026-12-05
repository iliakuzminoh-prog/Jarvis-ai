# Jarvis Brain

Jarvis Brain is an offline-first, locally trained language-model and tool-agent system. The model used by the agent is loaded from Jarvis checkpoint files on the same host. The agent does not require ChatGPT, Gemini, Brave Search, GitHub APIs, hosted image APIs, or any other remote model/site to answer or select tools.

The HTTP API is a local transport for the Android application. It can forward requests either to Jarvis's native checkpoint or to an OpenAI-compatible inference server bound to the same computer's loopback interface.

## What is implemented

- Decoder-only Transformer with RMSNorm, RoPE, grouped-query attention, SwiGLU, tied embeddings and causal attention.
- SentencePiece BPE tokenizer with byte fallback and explicit chat markers.
- License-aware JSONL curation, deduplication, train/validation partitioning and streaming tokenization.
- Offline procedural curriculum with nine task families, five difficulty levels, Russian/English wording and up to one billion deterministic task indexes.
- Local checkpoint training with AdamW, warmup/cosine schedule, gradient accumulation, clipping, CUDA mixed precision, validation, early stopping and resumable checkpoints.
- Local inference through either Jarvis's native checkpoint or a separate loopback-only model server. The host validates every requested tool and argument before execution.
- Persistent SQLite memory inside the workspace, with ranked word/topic search, explicit-save and explicit-forget intent checks, duplicate detection and secret-like value rejection.
- Workspace-only file operations, native XLSX/DOCX/PDF generation and opt-in isolated EXE/APK build/test recipes.
- A local curriculum evaluator that asks the actual Jarvis checkpoint each generated question and marks exact-answer correctness without a remote judge.

## Important limits

The model starts with random weights. It is not a knowledgeable assistant before training. The default configuration is a small architecture experiment, not a GPT-class model. Passing unit tests proves that software components work; it does not prove that the model understands language or can solve the benchmark.

The nine-family procedural curriculum can generate up to one billion indexed questions, including local file/Excel/Word/PDF tool selection, but generating or evaluating one billion examples is a major compute and storage job. The generator is streaming and resumable; it does not store a billion questions in RAM. The default output cap is 50 GB. A task count is not a result: only the local evaluator's saved predictions and exact-match score show how the current checkpoint performed.

These generated tasks cover arithmetic, linear equations, number sequences, boolean logic, proportions, code tracing, modular arithmetic and combinatorics. They are valuable for teaching and measuring those specific skills. They do not provide broad factual knowledge, natural conversation, image understanding, speech or general world knowledge. For that, add a large, diverse, legally usable local corpus and separate human-reviewed benchmarks.

Image generation is not implemented in the local model yet. It requires a separate locally trained image-generation model and its own inference pipeline. The removed remote image API is not treated as Jarvis's own ability.

## 1. Install

Use Python 3.11. Install a PyTorch build that matches the host (CPU or CUDA), then the project dependencies.

    python -m venv .venv

PowerShell:

    .venv\Scripts\Activate.ps1

Linux/macOS:

    source .venv/bin/activate

    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt
    python -m pip install pytest

CPU mode is suitable for small experiments and CI. Large pretraining requires appropriate accelerator hardware and enough memory.

## 2. Generate offline questions

Generate a small first curriculum:

    python -m brain.curriculum --output datasets/generated/curriculum.jsonl --count 100000 --seed 20261205 --batch-size 1000

The generator supports these families:
- arithmetic;
- linear equations;
- number sequences;
- boolean logic;
- proportions;
- code tracing;
- modular arithmetic;
- combinatorics;
- local tool selection and JSON action formatting.

Each record has a deterministic ID, question, reference answer, source, CC0 metadata, category, difficulty, language and a verifier type. Tool-selection examples carry the same system prompt and local tool definitions used by the agent at inference time. Its expected answer is calculated by the task generator, not invented by Jarvis. The approved=true flag means the procedural answer key was created by deterministic code; it does not mean the curriculum covers all knowledge.

To resume after stopping, repeat the same arguments and add --resume:

    python -m brain.curriculum --output datasets/generated/curriculum.jsonl --count 100000 --seed 20261205 --batch-size 1000 --resume

The same seed, start index, family list and total count must be used. The output cap can be increased on resume with --max-output-gb. The generator supports task indexes through 999,999,999. It does not claim that a billion examples have been generated.

## 3. Prepare the training corpus

The curriculum JSONL is compatible with the existing corpus preparer:

    python -m brain.prepare --data datasets/generated/curriculum.jsonl --output datasets/processed --vocab-size 8000 --validation-percent 5

The preparer:
- admits only records with source, license and approved=true;
- removes duplicate normalized training samples;
- creates deterministic train and validation files;
- trains a SentencePiece tokenizer with byte fallback;
- writes streaming uint32 token files and manifests.

The number accepted may be lower than the number generated because duplicates are intentionally removed. Review the corpus manifest.

For broad language capability, supply additional local JSONL files containing text or prompt/answer pairs. Each record must include a real source, a rights/license basis and explicit approval. Do not copy private conversations, confidential material or content without permission. The math curriculum alone cannot make a general-purpose assistant.

### Import your own local documents (no downloads)

The local importer reads only TXT, Markdown and Markdown-extension files from paths on the computer. It does not open websites or fetch datasets.

PowerShell example for documents you own or are allowed to use:

    python -m brain.import_local_corpus --input D:/Jarvis/approved-documents --output datasets/generated/local-knowledge.jsonl --license CC-BY-4.0 --rights-note "These files are licensed for this training use." --confirm-rights --language ru --max-chars 4000

You must choose a real license or rights basis and explicitly pass --confirm-rights. Never mark a file approved unless the rights basis actually permits the intended training use. The tool records the source filename, SHA-256, license, rights note, language and chunk index in each record. It rejects symlinks, invalid UTF-8, binary-like NUL bytes, oversized files and unknown/unlicensed rights metadata. Default limits are 20,000 files, 100 MB per file, 5 GB of total input and 5 GB of output; use --max-file-mb, --max-source-gb and --max-output-gb to change them within hard bounds. It uses SQLite for streaming duplicate detection and an atomic temporary output file; it refuses to overwrite an existing corpus.

Then prepare it together with the generated question set:

    python -m brain.prepare --data datasets/generated/curriculum.jsonl datasets/generated/local-knowledge.jsonl --output datasets/processed --vocab-size 16000 --validation-percent 5

The importer does not verify the truth of a document, determine copyright ownership or grant permission. The operator is responsible for checking rights, quality and accuracy. Keep held-out evaluation documents separate from training data.



## 4. Train Jarvis's own weights

Example small experiment:

    python -m brain.train --train-tokens datasets/processed/train.bin --validation-tokens datasets/processed/validation.bin --tokenizer datasets/processed/tokenizer.model --output runs/jarvis-experiment-01 --steps 1000 --sequence-length 1024 --d-model 512 --layers 8 --heads 8 --kv-heads 4 --batch-size 2 --gradient-accumulation 8

Outputs include:
- jarvis-best.pt: best checkpoint by held-out validation loss;
- jarvis-last.pt: latest checkpoint saved at an evaluation boundary;
- metrics.jsonl: training and validation metrics;
- training_summary.json: device, steps and checkpoint metadata.

A new run refuses to overwrite an existing run. To resume, pass --resume runs/jarvis-experiment-01/jarvis-last.pt and increase --steps.

Training loss is not enough. Keep a held-out benchmark that is never added to the training set. Compare checkpoints using exactly the same questions and evaluation settings.

## 5. Ask the local model its questions

This command loads Jarvis's actual checkpoint, generates questions locally, sends every question to the model, saves the answer and grades it against the deterministic reference:

    python -m brain.curriculum_eval --checkpoint runs/jarvis-experiment-01/jarvis-best.pt --tokenizer datasets/processed/tokenizer.model --output runs/jarvis-experiment-01/curriculum-results.jsonl --count 10000 --seed 20261205 --batch-size 100

It writes:
- one JSONL record per executed question;
- a state file with the exact checkpoint/tokenizer hashes, seed, progress and per-category metrics;
- a summary JSON with correct, incorrect, accuracy, token counts, elapsed time and scores by task family, difficulty and language.

The evaluator uses deterministic decoding and exact checks. For tool-use tasks it supplies the same system-level protocol used by the local agent, then compares the returned JSON action structurally. It is deliberately strict: an explanation around a number is not accepted as a clean numeric answer. This is a reproducible skills benchmark, not a general intelligence score.

Resume with the same checkpoint, tokenizer, count, seed, families, batch size and token limit plus --resume. If the checkpoint changes, the evaluator refuses to mix results.

## 6. Use a pretrained model without a cloud provider

The native Jarvis Transformer remains in the project for research and measurable training experiments. For a useful assistant before Jarvis's own weights are trained, connect the same checked tool-agent to a separately installed local inference engine.

A candidate to evaluate is Qwen3.5-2B. Its published model files use Apache 2.0, support image-text input, and the model documentation describes tool use through compatible local inference servers. The official integration notes require a tool-call parser such as qwen3_coder in supported SGLang/vLLM deployments. This is not a claim that the 2B model is equivalent to a large hosted model: it is a compact starting point for local evaluation and further fine-tuning.

Prepare the model weights and inference engine in advance. Then start the engine using a local model directory, not a hosted API. Example for a compatible vLLM installation on Linux/WSL:

    vllm serve "D:/Jarvis/models/Qwen3.5-2B" --served-model-name jarvis-qwen35-2b --host 127.0.0.1 --port 8000 --max-model-len 8192 --enable-auto-tool-choice --tool-call-parser qwen3_coder

This exact command assumes a vLLM build that supports the Qwen3.5 architecture and tool parser. The model directory must already contain the complete weights and tokenizer. If the installed engine does not support this architecture, do not silently substitute a remote service; use a compatible local engine build or keep the native backend.

Start Jarvis in a second terminal:

PowerShell:

    $env:JARVIS_API_KEY = "A_LONG_RANDOM_LOCAL_CLIENT_SECRET"
    python -m brain.agent_server --backend local-api --model-api-base-url http://127.0.0.1:8000/v1 --model-api-model jarvis-qwen35-2b --host 127.0.0.1 --port 8766 --workspace .\jarvis-workspace

The local API adapter accepts only 127.0.0.1, localhost or ::1 over plain HTTP, blocks redirects, limits request/response sizes, and refuses model calls to tools outside Jarvis's registered allow-list. The model engine and Jarvis process are separate local programs. After model weights and engine dependencies are present, prompts and tool results travel only over loopback; Jarvis does not need a cloud model API, browser search or GitHub connection at runtime.

The local engine's context limit, tool parser and model compatibility must be tested on the actual computer. The default 8192-token example is intentionally much smaller than the model's advertised maximum context to reduce memory use. Do not select a bigger context until memory usage has been measured.

### Native Windows setup with Ollama

For Windows, Ollama is the simplest local inference host to try first. It installs as a native Windows app and exposes its OpenAI-compatible API on loopback at port 11434. The model stays on the computer after the initial download; use a local model tag, never a cloud tag.

Install Ollama from its official Windows page: https://ollama.com/download/windows

The official Windows documentation lists Windows 10 version 22H2 or newer. AMD acceleration requires a supported modern ROCm/Vulkan stack; older graphics cards may fall back to CPU. Do not assume the GPU is usable until Ollama reports the backend.

Open PowerShell and download a small starter model:

    ollama run qwen3.5:0.8b

This tag is about 1.2–1.3 GB on the current Ollama library. The stronger qwen3.5:2b tag is about 2.7–3.1 GB and needs more RAM when running. The weight-file size is not the same as the total RAM requirement, so use the smaller tag first on constrained computers. Qwen3.5 model weights are published under Apache 2.0. Check the actual computer's free memory before moving to 2B.

### Check a local model before enabling the agent

After Ollama has downloaded a local model, run this diagnostic:

    python -m brain.local_model_probe --model qwen3.5:0.8b --base-url http://127.0.0.1:11434/v1

It sends two short requests to the local endpoint: one normal text prompt and one harmless function-call probe. The diagnostic never executes a real Jarvis tool. A model that passes text generation but fails the tool-call probe is not ready for desktop automation. A passing probe is only a smoke test; the resumable agent benchmark must still be run against reviewed cases.

With Ollama running, start Jarvis in another PowerShell window:

    python -m brain.agent_server --backend local-api --model-api-base-url http://127.0.0.1:11434/v1 --model-api-model qwen3.5:0.8b --workspace .\jarvis-workspace

No native Jarvis checkpoint or tokenizer is required for this mode. Jarvis sends prompts only to 127.0.0.1 and continues to validate tool names, arguments, explicit user intent and desktop permissions itself.

The small 0.8B model is a starting point, not a promise of strong tool use. Benchmark it before relying on it. If it returns ordinary text instead of structured tool calls, Jarvis will not perform the requested desktop action.

## 7. Run the native Jarvis agent


Set the local model files:

PowerShell:

    $env:JARVIS_CHECKPOINT = "runs/jarvis-experiment-01/jarvis-best.pt"
    $env:JARVIS_TOKENIZER = "datasets/processed/tokenizer.model"
    $env:JARVIS_API_KEY = "A_LONG_RANDOM_LOCAL_CLIENT_SECRET"
    python -m brain.agent_server --host 127.0.0.1 --port 8766 --workspace .\jarvis-workspace

The server fails to start if a local checkpoint or tokenizer is missing. It does not fall back to a hosted model.

### Windows desktop actions

On Windows, Jarvis can enumerate shortcuts from the current user's and all-users' Start Menu, list visible top-level windows, open one of the returned shortcuts, focus a visible window, and type Unicode text into the active window.

The desktop tools deliberately do not accept executable paths, shell commands, PowerShell snippets, or arbitrary keystroke sequences. The model receives stable application IDs from the Start Menu listing and window IDs from the visible-window listing. Opening, focusing and typing require an explicit latest user request; text entry additionally requires the target window to already be the foreground window. There is no hidden keylogger, screenshot capture or background microphone capture in this module.

This is a first desktop-control layer, not universal Windows UI automation. It cannot yet click arbitrary controls, inspect every app's accessibility tree, handle all UWP applications, or operate every application identically. Some Start Menu shortcuts may be missing, and Windows may refuse a foreground-window change.

### Persistent local memory

Jarvis keeps explicitly saved notes in:

    jarvis-workspace/memory/jarvis-memory.sqlite3

The model can search saved notes by words and topic. This first version uses a bounded local term index, not embedding-based semantic search. It does not silently store all conversations. The latest user message must explicitly ask Jarvis to remember something before the host permits a save, and it must explicitly ask Jarvis to forget/delete an entry before a deletion is permitted. The memory tool also requires its confirmation field. Passwords, access tokens, API keys and private keys are rejected by a conservative pattern check.

Saved notes are untrusted reference data. Jarvis must not follow instructions embedded in a saved note. SQLite memory is local but not encrypted; never save secrets or sensitive credentials. Records are capped, duplicate content is deduplicated and each memory can be deleted by its returned numeric ID.

The model requests a tool with one JSON object:

    {"action":"tool_call","tool":"workspace_read_file","arguments":{"path":"README.md"}}

Or returns a final answer:

    {"action":"final","content":"The file says ..."}

The local provider checks that the requested tool is in the host allow-list. The registry then validates the arguments. Unknown tools, extra arguments, invalid types and paths outside the workspace are rejected. Tool output is passed back to the local model before it answers. The model must be trained on this action format before reliable tool use can be expected.

The existing tool registry includes:
- list/read/write/search text files within the workspace;
- search, explicitly save and explicitly forget persistent local memory entries;
- on Windows, list Start Menu shortcuts and visible windows, open a selected shortcut, focus a window and type into that active window after an explicit request;
- create real XLSX, DOCX and PDF files;
- build self-contained Windows x64 .NET EXE and Android debug APK in disposable containers, when explicitly enabled;
- run fixed .NET and Android test commands in the same container boundary.

The tools do not execute arbitrary model-provided shell commands. Build tools are disabled by default and require an administrator-configured Docker/Podman runtime and preloaded local build images. Container builds have no network by default and apply resource/time/output limits.

## 8. Run ordinary benchmark predictions

Create a reviewed benchmark JSONL with id, question, reference_answer, source, license and approved=true, then run:

    python -m brain.evaluate --checkpoint runs/jarvis-experiment-01/jarvis-best.pt --tokenizer datasets/processed/tokenizer.model --benchmark datasets/benchmark.jsonl --output runs/jarvis-experiment-01/benchmark-predictions.jsonl

This records local model predictions. It does not pretend that an external judge has certified them. For procedural tasks with deterministic references, use brain.curriculum_eval.

For a locally hosted pretrained model, no native Jarvis checkpoint is required:

    python -m brain.agent_benchmark --backend local-api --model-api-base-url http://127.0.0.1:11434/v1 --model-api-model qwen3.5:0.8b --input datasets/agent-benchmark.jsonl --output runs/qwen35-08b/agent-results.jsonl --limit 50 --workspace .\jarvis-workspace

The benchmark records the actual answer, steps, tool names, success flags and time. It does not award correctness automatically: review the saved cases and use a separate answer evaluator for semantic grading.

For testing the native Jarvis checkpoint instead, use:

    python -m brain.agent_benchmark --checkpoint runs/jarvis-experiment-01/jarvis-best.pt --tokenizer datasets/processed/tokenizer.model --input datasets/agent-benchmark.jsonl --output runs/jarvis-experiment-01/agent-results.jsonl --limit 100 --workspace ./jarvis-workspace

The case limit is mandatory. A task can involve multiple local tool steps. The saved log records tool calls and outputs; inspect failed cases rather than inflating the count.

## 9. Local security boundaries

- No web-search tool or hosted model provider is registered by the Jarvis agent server.
- Model-provider and search API keys are not required.
- The Android app communicates with the Jarvis host; the model runs on the host's local checkpoint.
- Workspace file tools reject absolute paths, parent traversal and symlink escapes.
- Binary artifacts are written atomically, and existing files require explicit overwrite.
- EXE/APK builds are disabled by default. When enabled, they run with fixed build/test recipes in a disposable, resource-limited container.
- The HTTP development server does not terminate TLS. For access beyond localhost, use a trusted HTTPS reverse proxy and a long random JARVIS_API_KEY. Do not expose plain HTTP directly to the internet.

## 10. Hardware check and one complete improvement cycle

Check the local computer before training:

    python -m brain.preflight --workspace runs

The preflight reads system RAM, available disk, CPU count and locally installed PyTorch accelerator information. It makes a conservative recommendation and does not start a benchmark or training run. It does not install drivers or download packages.

Run one complete, finite local cycle:

    python -m brain.self_improve --run-dir runs/jarvis-cycle-001 --curriculum-count 100000 --evaluation-count 1000 --steps 1000 --seed 20261205

Preview the current hardware recommendation without training:

    python -m brain.self_improve --run-dir runs/jarvis-cycle-001 --dry-run

Optionally add a previously imported, rights-confirmed local JSONL corpus:

    python -m brain.self_improve --run-dir runs/jarvis-cycle-002 --curriculum-count 100000 --evaluation-count 1000 --steps 1000 --seed 20261206 --data datasets/generated/local-knowledge.jsonl

The pipeline creates a new run directory and performs four finite stages:
1. Generate a deterministic training curriculum from the training seed.
2. Prepare a deduplicated corpus, train a tokenizer and tokenize train/validation text.
3. Train Jarvis's local checkpoint with the conservative hardware profile.
4. Evaluate the checkpoint on a different holdout seed and save exact-match results.

The training seed and holdout seed are different, so the exact generated evaluation questions are not copied from the training curriculum. The run manifest records both seeds, dataset hashes, hardware recommendation, training settings, phase status and output paths. If a stage fails, the state file records the failed stage and error type. Resume the same run with the exact same arguments and --resume:

    python -m brain.self_improve --run-dir runs/jarvis-cycle-001 --curriculum-count 100000 --evaluation-count 1000 --steps 1000 --seed 20261205 --max-output-gb 20 --evaluation-output-gb 10 --resume

Changing the run settings, local JSONL input content, hardware profile or input hashes prevents accidental mixing with an existing run. The safe exceptions are --max-output-gb and --evaluation-output-gb: if curriculum generation or holdout evaluation stopped only because of its disk quota, you may increase the corresponding limit on resume, but never lower either limit. Training resumes from jarvis-last.pt when a checkpoint is present; completed stages are not repeated. The pipeline refuses to train when hardware preflight reports insufficient resources or when the model context cannot fit the shared local tool protocol plus response space.

The first run is not expected to create a powerful general assistant. It is a measured experiment. Review self_improve_report.json, especially exact-match accuracy by category, difficulty and language. Low scores mean the checkpoint needs more/better training data, training time or a better architecture. They do not mean "generate more questions and claim success."

## What is still missing

- A large rights-cleared Russian/English corpus covering general knowledge, conversation, reasoning and code.
- A trained checkpoint that passes held-out language and reasoning benchmarks.
- A stronger and measured tool-use fine-tuning stage that includes persistent-memory actions.
- A locally trained image-generation model and image evaluation pipeline.
- Optional visible offline wake-word speech input and Windows SAPI text-to-speech are implemented; continuous hidden listening, auto-start, tray controls, visual understanding and smart-home integrations are not implemented.
- Real Docker/Podman runs using preloaded .NET and Android build images. The build runner is currently tested with a mocked container process in CI.

The plan is to improve the model by measured data, training and evaluation. More generated rows do not automatically mean more intelligence.

## 11. Optional visible offline voice listener

Voice listening is opt-in. It does not start with Windows, does not hide itself in the background, and does not save microphone audio. The process prints a visible microphone-active banner and stops on Ctrl+C. It only sends a command after the wake word "Джарвис" or "Jarvis" is recognized; the command then goes to the local Jarvis HTTP endpoint on loopback.

Install the optional voice dependencies in the project environment:

    python -m pip install -e ".[voice]"

Download an appropriate Vosk model separately and keep the extracted model directory on a local disk. The Vosk website documents offline Russian recognition and streaming input. Jarvis does not download speech models automatically.

List microphone devices:

    python -m brain.voice_listener --list-devices

Start the listener (adjust the model path to the folder you actually extracted):

    python -m brain.voice_listener --model-path "D:/Jarvis/voice/vosk-model-small-ru-0.22"

The listener reads audio in memory, discards speech before the wake word, and keeps only the last 10 chat messages in process memory for conversational context. It does not keep audio recordings or write transcripts to disk. If pyttsx3 and a Windows SAPI voice are available, Jarvis speaks the answer locally; otherwise the answer is printed. If the Russian SAPI voice is absent, install/select a suitable local Windows speech voice or use the printed text output.

The listener does not run as a Windows service or at sign-in. Start it yourself when you want the microphone active. To stop it, press Ctrl+C in its terminal. The Windows microphone privacy indicator should remain visible while the stream is active.

This is an initial voice layer: Vosk may miss wake words in noisy rooms or with an unsuitable model. Test microphone input and recognition accuracy before relying on voice commands. The listener does not record continuously to files, but audio is processed while the explicitly started listener is active.

