# Jarvis Brain

This folder contains Jarvis's own trainable language-model stack. At inference time, the local server loads Jarvis checkpoint weights and generates tokens with them. The OpenAI-shaped HTTP payload is only a transport contract for the Android app; it does not call ChatGPT, Gemini, or another hosted chat model.

## Implemented components

- Decoder-only Transformer with RMSNorm, RoPE, grouped-query attention, SwiGLU, tied embeddings and causal attention.
- SentencePiece BPE tokenizer with byte fallback and explicit chat markers.
- JSONL corpus curation with source/license metadata, an explicit approval gate, deduplication, deterministic train/validation partitions and streaming tokenization.
- Offline synthetic instruction generation: a teacher proposes examples, a separately selected judge checks factual support, and provenance/evidence quotes are retained.
- Next-token pretraining with AdamW, warmup/cosine schedule, gradient accumulation, clipping, CUDA mixed precision, deterministic validation windows, early stopping, metrics and resumable best/latest checkpoints.
- Local HTTP inference endpoint backed by a Jarvis checkpoint.
- Fixed benchmark runner that records Jarvis answers and can optionally use a separate offline judge.
- Integration tests including a complete miniature corpus → tokenizer → training → checkpoint → inference → resume cycle.

## Important: source code is not trained intelligence

The model starts with random weights. It is not currently a knowledgeable assistant, and the code alone does not produce ChatGPT-level quality. The miniature CPU training test validates program wiring only; it is not evidence of answer quality.

The default model configuration is a small approximately 27.7-million-parameter starting point. It exists for architecture experiments and pipeline checks, not as the final target. Useful language ability requires a substantial, diverse, legally usable training corpus and extensive accelerator compute. For scale, a 2026 research report describes a 350M-parameter model trained on roughly 199B tokens using 16 H100 GPUs for about 54 hours. That is not achievable on the phone or a low-end PC: https://arxiv.org/abs/2609.37891.

A responsible progression is: validate software using tiny fixtures; curate a licensed Russian/English corpus; maintain a fixed held-out benchmark; run reproducible experiments; increase model size only when compute, data and measured results justify it. Browser actions, speech, image generation/understanding and Android controls should be separate tool modules with explicit permission boundaries, not falsely represented as language-model weights.

## Data format and rights

Input is JSON Lines. Every accepted training record must contain:

- source: precise origin or source identifier;
- license: actual license or rights basis;
- approved: true only after review;
- either text, or both prompt and answer.

Example schema (placeholder content):

    {"source":"project-owned-example","license":"CC0-1.0","approved":true,"prompt":"Example question?","answer":"Example answer."}

Do not train on private, confidential or unlicensed content. Preserve source files and rights metadata. An approved flag is only a technical gate; it does not independently prove legality, truth or quality. Automated teacher/judge models can share blind spots, so review samples and retain an independently curated fixed benchmark. Avoid recursively training on unchecked model output.

## Environment setup

Python 3.11 is recommended. Install CPU or CUDA-matched PyTorch using the official PyTorch installation selector first, then install project dependencies:

    python -m venv .venv
    # PowerShell:
    .venv\Scripts\Activate.ps1
    # Linux/macOS:
    source .venv/bin/activate
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt
    python -m pip install pytest

CPU mode supports small experiments and CI tests, not large pretraining. The trainer selects CUDA when PyTorch can see a CUDA device.

## 1. Prepare teacher-generated candidate examples

Create a seed JSONL with approved source passages. Each seed must include text, source, license, and optionally source_id; the generator requires a passage of at least 500 characters.

PowerShell:

    $env:GEMINI_API_KEY = "YOUR_KEY"
    python -m brain.synthetic --seeds datasets/seeds.jsonl --output datasets/generated/teacher-examples.jsonl --teacher-model MODEL_ID --judge-model A_DIFFERENT_MODEL_ID --examples-per-seed 6

The teacher creates candidate question/answer pairs and a short exact evidence quote. A separate judge reviews support. Records that fail are written with approved=false, so the corpus preparation gate rejects them. The judge is not infallible; human review is still required. Gemini is used only in this offline data-preparation tool, never in the Jarvis inference server. The REST adapter uses Google's generateContent API and reads the key from the process environment: https://ai.google.dev/api/generate-content.

## 2. Import a reviewed assistant-dialogue dataset (optional)

OASST1 is a public Apache-2.0 dataset with 161,443 messages in 35 languages, including Russian and English. Its dataset card lists 9,089 Russian messages. It is useful for a small supervised-dialogue fine-tuning stage, not as the broad next-token pretraining corpus for a general language model. The Hugging Face card documents the schema, splits, languages and license: https://huggingface.co/datasets/OpenAssistant/oasst1.

Install the optional importer dependency:

    python -m pip install "datasets>=3.0,<5.0"

Import only reviewed human-authored direct prompter-to-assistant pairs from the pinned OASST1 train split:

    python -m brain.import_oasst1 --output datasets/generated/oasst1-ru-en.jsonl --languages ru en

The importer excludes deleted, unreviewed, synthetic, language-mismatched and safety/quality-flagged messages. It retains source IDs, language, review metadata and Apache-2.0 provenance. It refuses to overwrite an existing export unless --overwrite is explicitly supplied. The OASST1 validation split is not imported; Jarvis creates its own held-out validation partition from the selected training sources.

This dataset is small and dates from 2023. It cannot provide billions of tokens or current encyclopedic knowledge. It should be mixed with a much larger, separately rights-reviewed pretraining corpus and evaluated independently.

## 2. Curate, tokenize and split

    python -m brain.prepare --data datasets/generated/teacher-examples.jsonl --output datasets/processed --vocab-size 8000 --validation-percent 5

The command writes train.txt, validation.txt, a SentencePiece tokenizer, token streams and manifests. The validation partition is separate and sampled deterministically.

## 3. Train Jarvis weights

    python -m brain.train --train-tokens datasets/processed/train.bin --validation-tokens datasets/processed/validation.bin --tokenizer datasets/processed/tokenizer.model --output runs/jarvis-experiment-01 --steps 1000 --sequence-length 1024 --d-model 512 --layers 8 --heads 8 --kv-heads 4 --batch-size 2 --gradient-accumulation 8

Outputs:
- jarvis-best.pt: best held-out validation checkpoint;
- jarvis-last.pt: latest checkpoint saved at an evaluation boundary;
- metrics.jsonl: training and validation losses;
- training_summary.json: device, steps and checkpoint metadata.

A fresh run refuses to overwrite an existing output directory containing run artifacts. Resume explicitly with --resume runs/jarvis-experiment-01/jarvis-last.pt and increase --steps. Checkpoint presence is not proof of quality; use the benchmark and inspect metrics.

## 4. Evaluate

Create a benchmark JSONL with id, question, reference_answer, source, license, approved, and optionally category:

    {"id":"science-001","question":"Example question?","reference_answer":"Reference answer.","source":"project-owned-benchmark","license":"CC0-1.0","approved":true,"category":"science"}

Run Jarvis-generated predictions:

    python -m brain.evaluate --checkpoint runs/jarvis-experiment-01/jarvis-best.pt --tokenizer datasets/processed/tokenizer.model --benchmark datasets/benchmark.jsonl --output runs/jarvis-experiment-01/benchmark-predictions.jsonl

For offline grading only, set GEMINI_API_KEY and pass --judge-model MODEL_ID. The benchmark should remain fixed between checkpoints.

## 5. Run the Jarvis-owned inference server

Local-only:

    python -m brain.server --checkpoint runs/jarvis-experiment-01/jarvis-best.pt --tokenizer datasets/processed/tokenizer.model --host 127.0.0.1 --port 8765

GET /health reports runtime status; POST /v1/chat/completions generates from the loaded Jarvis weights.

For phone access over a network, do not expose the plain HTTP server directly to the internet. Place it behind a trusted HTTPS reverse proxy, set JARVIS_API_KEY to a random secret of at least 24 characters, and configure the Android client with the HTTPS endpoint. The built-in server does not terminate TLS.



## 6. Bounded agent runtime (prototype)

The brain.agent module adds a tool-calling loop with strict limits on model steps, tool calls and combined tool output. Tools must be explicitly registered by the host; model text is never evaluated as shell, Python or JavaScript. Tool arguments are checked against the registered JSON Schema before a handler runs.

The built-in tools operate inside one configured workspace:
- list regular files;
- read UTF-8 text files;
- create or explicitly overwrite UTF-8 text files;
- search text and report matching paths/line numbers;
- create real multi-sheet Excel .xlsx workbooks.

Absolute paths, parent traversal, escaping symlinks, binary reads and oversized files are rejected. The workspace tools do not execute code. A real build/debug feature requires a separate isolated runner with resource limits and a controlled build image; do not replace that boundary with unrestricted subprocess execution.

### Run the agent API

The agent server requires an OpenAI-compatible model endpoint that supports function/tool calling. For now, this endpoint is the reasoning model; it is not the small randomly initialized Jarvis checkpoint.

PowerShell example:

    $env:JARVIS_MODEL_BASE_URL = "https://YOUR_MODEL_PROVIDER/v1"
    $env:JARVIS_MODEL_NAME = "YOUR_TOOL_CAPABLE_MODEL"
    $env:JARVIS_MODEL_API_KEY = "PROVIDER_KEY"
    $env:JARVIS_API_KEY = "A_LONG_RANDOM_CLIENT_SECRET"
    python -m brain.agent_server --host 127.0.0.1 --port 8766 --workspace .\\jarvis-workspace

The provider key stays on the server. JARVIS_API_KEY is a separate client-to-Jarvis key. The Android app can point to the agent endpoint using its normal model endpoint setting; network access from a phone requires a trusted HTTPS reverse proxy and a valid certificate. Never expose the development HTTP listener directly to the internet.

### Optional web research tool

Set BRAVE_SEARCH_API_KEY in the server process environment to register the web_search tool:

    $env:BRAVE_SEARCH_API_KEY = "SERVER_SIDE_SEARCH_KEY"

When the variable is absent, the tool is not registered and Jarvis must not claim it searched the web. The integration uses Brave's LLM Context endpoint, which returns extracted source passages and URL/date metadata for an agent rather than arbitrary-page scraping. SafeSearch is fixed to strict, relevance filtering defaults to strict, context is capped at 8192 tokens, and web_search is limited to three calls per task. The model is instructed to cite only returned URLs, prefer primary sources and compare independent sources for important claims.

Official API documentation: https://api.search.brave.com/documentation/services/llm-context

Keep the search key on the server and never commit it or put it in the Android app. API usage may consume paid credits; configure an explicit provider budget before large-scale searches or benchmark runs. Search results are not automatically true: a source can be wrong, stale, incomplete or biased.


Current prototype limits: the optional Brave web-search tool exists, but there is no general interactive browser automation, image-generation provider or smart-home connector. Fixed EXE/APK build recipes and DOCX/PDF/XLSX artifact generators are implemented, but build tools are disabled unless an administrator explicitly provisions and enables an isolated container runtime. The server does not execute arbitrary model-provided commands. The runtime is designed so separately reviewed tools can be added, but an interface is not the same thing as an implemented capability.

### Generate original images through an Image API provider

Set these variables in the Jarvis server process to register generate_image:

    JARVIS_IMAGE_API_KEY=SERVER_SIDE_IMAGE_API_KEY
    JARVIS_IMAGE_MODEL=YOUR_IMAGE_MODEL
    JARVIS_IMAGE_BASE_URL=https://api.openai.com/v1

The base URL defaults to the OpenAI API. The configured model must support the OpenAI Images API request format and return base64 image data. The tool asks for one PNG per task and supports square, landscape, portrait or automatic size, quality and background options. It saves the actual PNG bytes under the workspace and returns the file path and dimensions.

The image key never goes to the reasoning model or Android app. The provider endpoint must use HTTPS unless it is loopback. Redirects are rejected; provider-returned image URLs are not fetched. PNG dimensions, chunk boundaries and CRC checks are validated before an atomic workspace write. Each agent task permits at most one image-generation call, and failed POST requests are not automatically retried because a retry could create a second billable image.

This is a configurable API integration, not the ChatGPT app's built-in image tool. A provider API key and a model that supports image generation are required; API usage may be billed separately. CI tests use a mocked API response, not a live paid image request. The generated-image feature is not verified against a real provider until an authorized key/model is configured and an actual image file is produced.

### Create native Excel workbooks

The server registers create_xlsx_workbook automatically. It writes an actual OOXML .xlsx file with openpyxl inside the configured workspace, not a CSV renamed to .xlsx. It supports multiple sheets, header styling, column widths, frozen panes, filters, number formats, text/numeric/boolean cells and explicitly requested formulas.

Example tool arguments:

    {
      "path": "reports/quarterly-sales.xlsx",
      "title": "Quarterly sales",
      "sheets": [
        {
          "name": "Summary",
          "headers": ["Month", "Revenue", "Margin"],
          "rows": [
            ["January", 1250.5, 0.25],
            ["February", 1875, 0.3],
            ["Total", {"formula": "=SUM(B2:B3)"}, null]
          ],
          "freeze_panes": "A2",
          "auto_filter": true,
          "column_widths": {"A": 18, "B": 16},
          "number_formats": {"B": "#,##0.00", "C": "0.0%"}
        }
      ]
    }

A formula must use an explicit object with the only property formula. The formula allow-list is deliberately limited to common spreadsheet functions; external links, DDE and unsafe formula functions are rejected. A string such as =HYPERLINK(...) stays text. Jarvis does not calculate formula results itself: Excel or LibreOffice recalculates them when the workbook is opened.

Current caps: 20 sheets, 100 columns per sheet, 10000 data rows per sheet, 50000 worksheet cells total and 20 MB generated workbook. It refuses to overwrite an existing workbook unless overwrite=true. The path must stay inside the Jarvis workspace. The file write is atomic, so a failed generation does not leave a half-written workbook.

### Build Windows EXE and Android APK files in isolated containers

The build tools are intentionally disabled by default. To expose them to the agent, an administrator must:
1. Install and configure Docker or Podman on the Jarvis host.
2. Preload a .NET 8 SDK container image and/or an Android build image containing a compatible JDK, Gradle and Android SDK.
3. Set the server environment:

    JARVIS_ENABLE_CONTAINER_BUILDS=1
    JARVIS_CONTAINER_RUNTIME=docker
    JARVIS_DOTNET_BUILD_IMAGE=local/jarvis-dotnet-sdk:8
    JARVIS_ANDROID_BUILD_IMAGE=local/jarvis-android-sdk:latest

The image names above are examples; images must already exist locally because builds use --pull=never. The Android image must be prepared by the operator. If one image is not configured, its associated build tool is not registered.

Build tool names are build_dotnet_windows_exe and build_android_debug_apk. Test tool names are run_dotnet_tests and run_android_unit_tests. All four receive a project_path and a new output_path, relative to the workspace. The test tools run only the fixed dotnet test and Gradle testDebugUnitTest tasks; they do not accept arbitrary commands. The .NET tool auto-detects one .csproj file or accepts a project_file when a project has multiple projects. It produces a self-contained Windows x64 single-file executable when the project supports .NET 8. The Android tool uses the installed Gradle executable to run assembleDebug and returns a debug APK; it does not sign a Play Store release.

The source project is copied to a temporary staging directory first. The original source tree is not mounted into the container. The container runs with no network by default, read-only root filesystem, dropped Linux capabilities, no-new-privileges, a non-root UID, 3 GB memory, 2 CPU cores, 256 process limit and a bounded temporary filesystem. Project size is capped at 500 MB/20000 files; build output logs at 5 MB; timeouts are configurable between 60 and 3600 seconds. No Jarvis model-provider or search API keys are passed into the container.

The model cannot select arbitrary shell commands or change the build/test recipes. Only the fixed build and test tasks are exposed. A project may still contain build scripts or test code that execute inside the container, so an administrator should treat untrusted projects as untrusted code and keep the container runtime patched.

Network access is disabled unless the task sets allow_network=true and the server administrator separately sets JARVIS_ALLOW_BUILD_NETWORK=1. Offline builds may fail when required NuGet/Gradle dependencies are not already cached in the image/project. Start with offline builds and only enable network for a project that genuinely needs dependency restore. Build outputs are kept under the requested output directory with build.log and build-report.json; actual artifacts include their SHA-256 digest and byte size.

This feature has been unit-tested with a mocked container process. It has not been run against a real Docker/Podman daemon or a real Android/.NET build image in this repository yet. Do not treat the tool being registered as proof that an APK or EXE has successfully built; the build report must contain success=true and the actual artifact file.

### Create Word documents and PDFs

The server also registers create_docx_document and create_pdf_document. Both tools create native binary files in the same restricted workspace. Supported blocks are headings (levels 1-3), paragraphs, bullets, numbered items, page breaks and tables. DOCX output is built with python-docx; PDF output is built with ReportLab.

Example blocks:

    {
      "path": "reports/project-summary.docx",
      "title": "Project summary",
      "author": "Jarvis",
      "blocks": [
        {"type": "heading", "level": 1, "text": "Overview"},
        {"type": "paragraph", "text": "This is the project summary."},
        {"type": "bullet", "text": "First requirement"},
        {"type": "numbered", "text": "First implementation step"},
        {
          "type": "table",
          "headers": ["Feature", "Status"],
          "rows": [["Workspace", "Implemented"], ["Build runner", "Not implemented"]]
        }
      ]
    }

For a PDF containing Russian/Cyrillic text, configure font_path to a licensed TrueType font file that is already inside the Jarvis workspace. font_bold_path may point to a matching bold face. Without a Unicode font, the PDF tool intentionally accepts ASCII-only content rather than silently producing missing-glyph boxes. DOCX stores Unicode text directly; final glyph appearance depends on fonts available in Word/LibreOffice.

Limits: 500 document blocks, 20000 table cells, 500000 text characters and 20 MB per output. Tables are limited to 20 columns and 2000 rows per table. Existing files are protected unless overwrite=true. Both formats are written atomically inside the workspace. The PDF generator does not fetch remote images or render arbitrary HTML; it accepts structured text and tables only.

### Agent regression tests

    python -m pytest -q

### Execute test cases against the connected model

After preparing a reviewed benchmark, or an exploratory stress-candidate file, run the agent on each case and preserve the actual answers/tool events:

    $env:JARVIS_MODEL_BASE_URL = "https://YOUR_MODEL_PROVIDER/v1"
    $env:JARVIS_MODEL_NAME = "YOUR_TOOL_CAPABLE_MODEL"
    $env:JARVIS_MODEL_API_KEY = "PROVIDER_KEY"
    python -m brain.agent_benchmark --input runs/stress-candidates.jsonl --output runs/stress-answers.jsonl --limit 1000 --include-unreviewed --workspace .\\jarvis-workspace

The case limit is mandatory. A single case can trigger multiple model requests when the agent calls tools, so provider billing may exceed the number of cases. Results are written in bounded batches to JSONL and a sidecar checkpoint; use the same input, model, limit and batch size with --resume after interruption. The runner records the original reference answer and whether the prompt was approved, but it does not grade the response or promote unreviewed cases. The benchmark file and result file are separate.

A test run is evidence only for the exact provider/model, tool registry, prompt set, settings and code revision recorded for that run. It is not proof of universal language understanding or a zero-hallucination guarantee.

The runner requires an explicit case limit. Each case can trigger several model requests and up to the configured tool-call limits, so the limit is not a guarantee of total provider request count or price. Use small samples first and inspect outputs before increasing the budget.


## 7. Streaming stress-test case generation

The stress generator creates deterministic variants of approved benchmark prompts without loading the complete dataset into memory. It currently covers character deletion/insertion/duplication, adjacent transposition, neighboring-key errors, Russian/English keyboard-layout mistakes, visually similar Cyrillic/Latin characters, case changes, whitespace and punctuation.

Example:

    python -m brain.stress --input datasets/benchmark.jsonl --output runs/stress-candidates.jsonl --variants-per-prompt 16 --seed 20261204 --batch-size 500 --limit 100000

Resume after interruption with the same input file, seed, variant count and limit:

    python -m brain.stress --input datasets/benchmark.jsonl --output runs/stress-candidates.jsonl --variants-per-prompt 16 --seed 20261204 --batch-size 500 --limit 100000 --resume

The generator writes JSONL in bounded batches, fsyncs each committed batch and atomically updates a sidecar state file. Resume validates the original input SHA-256 and generation configuration, truncates any uncommitted tail, and regenerates deterministically from the saved case count. It refuses to overwrite an existing output unless --resume is passed.

**Important evaluation rule:** a typo can change meaning (for example, deleting a negation, digit or unit). Therefore generated prompts are marked approved=false and review_status=needs_semantic_equivalence_review. The original source approval and reference answer are preserved, but the mutation itself is only a candidate until a human or independent semantic reviewer confirms that the intended task and reference answer are still valid. Do not silently promote generated variants into the trusted benchmark.

Generating a large number of variants does not mean Jarvis has answered or passed them. The generator is one part of a larger evaluation pipeline. Actual model runs, answer grading, error classification, regression tracking and compute-budget planning are separate steps. A billion generated rows are not a meaningful result unless the target model was run on them and the outputs were evaluated.

### Grade benchmark answers with a separate judge model

After running brain.agent_benchmark, the saved JSONL answers can be evaluated by a separately configured model:

    $env:JARVIS_JUDGE_MODEL_BASE_URL = "https://YOUR_JUDGE_PROVIDER/v1"
    $env:JARVIS_JUDGE_MODEL_NAME = "A_DIFFERENT_JUDGE_MODEL"
    $env:JARVIS_JUDGE_MODEL_API_KEY = "JUDGE_PROVIDER_KEY"
    python -m brain.grade_benchmark --input runs/answers.jsonl --output runs/judgments.jsonl --limit 1000 --batch-size 20

The judge model name must differ from every candidate model recorded in the input. The runner scans and validates the whole input before the first judge request, refuses unreviewed stress cases unless --include-unreviewed is explicitly supplied, and saves scores, issues, rationale, critical-error flags and provider/model provenance in a separate JSONL file. It supports checkpoint/resume; use the same source, judge model, limit and batch size when resuming.

Scores are 0-5. A score of 3 or any critical-error flag requires human review. Malformed judge output is stored as invalid and requires human review; it is never promoted to a pass. The judge model may itself be wrong or biased, and a reference answer may be incomplete or mistaken. Automated scores are triage signals, not ground truth or a guarantee of truthfulness. For high-stakes or disputed results, use independent sources and human review.

Each judgment is an additional model request and may incur provider charges. The batch checkpoint is committed after each batch; if the process crashes mid-batch, up to batch_size-1 already-issued judge requests may be repeated after resume. Start with a small limit.

## Quality gates

Before describing a checkpoint as useful, require finite training and validation losses, documented improvement over a baseline, a fixed benchmark with Russian/English and multiple task categories, independent grading, regression checks, and review for hallucinations, unsafe behavior and memorization. A single scalar loss is not a measure of assistant usefulness.
