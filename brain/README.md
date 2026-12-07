# Jarvis Brain

This folder contains Jarvis's own trainable language-model stack. At inference time, the local server loads Jarvis checkpoint weights and generates tokens with them. The OpenAI-shaped HTTP payload is only a transport contract for the Android app; it does not call ChatGPT, Gemini, or another hosted chat model.

## Implemented components

- Decoder-only Transformer with RMSNorm, RoPE, grouped-query attention, SwiGLU, tied embeddings and causal attention.
- SentencePiece BPE tokenizer with byte fallback and explicit chat markers.
- JSONL corpus curation with source/license metadata, an explicit approval gate, deduplication, deterministic train/validation partitions and streaming tokenization.
- Deterministic offline SFT curriculum generator with nine narrowly scoped Russian/English skill categories; each arithmetic, equation, sequence, translation, JSON and Python answer is checked by a local deterministic validator before writing, with CC0 provenance.
- Next-token pretraining with AdamW, warmup/cosine schedule, gradient accumulation, clipping, CUDA mixed precision, deterministic validation windows, early stopping, metrics and resumable best/latest checkpoints.
- Local HTTP inference endpoint backed by a Jarvis checkpoint.
- Deterministic offline tools for safe arithmetic, rectangle geometry, unambiguous arithmetic sequences, and basic time-unit conversion. The API reports whether each answer came from a local tool or the Transformer.
- License-aware local SQLite FTS5 knowledge index. It accepts only explicitly approved JSONL records with source and license metadata, chunks long documents, and preserves attribution and revision URLs.
- Extractive offline retrieval with source citations and an explicit insufficient-evidence result. The API exposes `/api/v1/knowledge/search`, `/api/v1/knowledge/answer`, and an orchestrating `/api/v1/ask` endpoint that routes supported questions through local tools, then local evidence, then the local Transformer.
- Fixed benchmark runner that records Jarvis answers, including the engine responsible for each answer.
- Integration tests including a complete miniature corpus → tokenizer → training → checkpoint → inference → resume cycle.

## Persistent memory, document library, and coding workspace

The local API starts with per-user stores by default:

- Memory: %LOCALAPPDATA%/Jarvis/memory.sqlite on Windows. The store is opt-in per
  entry: a confirmed=true flag is required for writes. Nothing from a conversation
  is automatically remembered. Entries can be searched, exported, expired, or
  deleted. The database is local SQLite plaintext, not encrypted.
- Document library: %LOCALAPPDATA%/Jarvis/documents.sqlite. Text files are imported
  only from the configured document import root (default: the user's Documents
  folder), with explicit retrieval approval and rights-basis metadata. Supported
  UTF-8 formats: TXT, Markdown, RST, JSONL, CSV, LOG, YAML, TOML and INI. PDF and
  Office parsing is not included in this stage. Indexed documents are private
  retrieval context and never become training data.
- Coding workspace: %USERPROFILE%/JarvisWorkspace. File writes require an explicit
  confirmation and a matching current SHA-256 for replacements. The API can preview
  diffs, read/list files and run only fixed Python compileall/pytest profiles. Every
  test run requires confirmation. The runner is not a security sandbox: pytest
  executes project code with the current Windows user's permissions.

Useful local endpoints:
- POST /api/v1/commands/list, /save, /delete, /match
- POST /api/v1/memory/remember, /list, /recall, /forget, /export
- POST /api/v1/library/add, /import, /list, /search, /get, /delete
- POST /api/v1/workspace/list, /read, /preview-write, /write, /check, /inspect
- POST /api/v1/capabilities/list
- POST /api/v1/browser/search, /open
- POST /api/v1/coding/plan, /propose, /review, /apply

A document import or memory write is not a training operation. The services are
separate from the model checkpoint, and all stored information remains local.
The Windows desktop exposes a My Commands page where the user can create/edit/delete and disable/enable personal recipes, define up to eight example phrases per command, and test recognition against a new phrase. Disabled recipes remain saved but are excluded from matching. Candidate matching first uses lexical/fuzzy matching; when wording differs, a few saved recipes are passed to the local model for semantic selection. The instruction is treated as user-level guidance and cannot grant arbitrary Windows execution. The command-recognition benchmark at `scripts/command_recognition_benchmark.py` reads labelled JSONL cases (`query` plus exact `expected_command` name, or `null` for no match), calls only `/api/v1/commands/match`, and reports exact accuracy, command precision/recall, no-match specificity and per-case predictions. It does not create, edit or delete saved commands. Example: `python scripts/command_recognition_benchmark.py --base-url http://127.0.0.1:8000 --dataset tests/data/command_benchmark.example.jsonl --output command-recognition-report.json`. Add the example commands in the desktop UI first, keeping their names identical to the expected labels. The desktop also exposes user-confirmed memory management, private document add/import/search/delete, workspace browsing/editing with diff preview and confirmation, and a model-assisted coding panel with plan/propose/review/apply stages. The current coding model is deliberately bounded: at most three files per plan, existing source files up to about 1.2 KiB each, and 512 generated tokens per stage. It rejects malformed JSON, validates workspace paths, checks Python syntax, and requires a separate user confirmation to apply. Static review is not behavioral verification, and the coding workflow is not yet a multi-file repair loop or IDE-grade system. The fixed pytest profile executes project code with the current user's permissions and must not be used on untrusted projects.


## Android workspace and API connection

The Android app's Workspace activity uses the same server routes as the Windows desktop:

- Capabilities: `POST /api/v1/capabilities/list`.
- Memory: `POST /api/v1/memory/list`, `/recall`, `/remember`, and `/forget`.
- Private documents: `POST /api/v1/library/list`, `/search`, `/add`, and `/delete`.
- Project inspection and file reading: `POST /api/v1/workspace/inspect`, `/list`, and `/read`.
- Coding agent: `POST /api/v1/coding/plan`, `/propose`, `/review`, and `/apply`.

The UI confirms memory writes, memory deletion, document addition/retrieval approval, document deletion, and patch application. A coding patch cannot be applied until the server reports a successful review. Android's project inspection and file-reading actions are read-only; the current Android workspace does not expose the Windows fixed Python test runner.

Android chat also supports tap-to-dictate and manual speech playback. The microphone permission is requested only after the user taps the mic; recognition inserts editable text and never submits automatically. Recording is cancelled when the chat loses focus. The app requests offline recognition, but the installed system speech service may still require network access. Text-to-speech uses the system TTS engine and reads the last Jarvis answer only after the user taps the speaker control.

To use the Android app against a Jarvis server running on a Windows PC, keep the Jarvis HTTP API bound to loopback and put a trusted HTTPS reverse proxy in front of it. Set `JARVIS_API_KEY` to a random secret of at least 24 characters before starting the API. Example PowerShell:

```powershell
$env:JARVIS_API_KEY = "REPLACE_WITH_A_RANDOM_SECRET_OF_AT_LEAST_24_CHARACTERS"
python -m brain.server --checkpoint PATH --tokenizer PATH --host 127.0.0.1 --port 8765
```

A reverse proxy such as Caddy can terminate TLS and forward to `127.0.0.1:8765`. Configure the Android app with the HTTPS chat-completions endpoint `https://your-host.example/v1/chat/completions`, the Jarvis model ID reported by `GET /api/v1/health`, and the same API key. The app derives the common API origin from this endpoint and uses it for browser, memory, library, workspace and coding routes. Do not expose the plain HTTP inference server directly to the internet, and do not weaken Android's TLS checks to work around an untrusted certificate.

## Live web research (opt-in)

Jarvis can search public sources while keeping text generation on the local model.
Install/run the local API with the extra switch:

    python -m brain.server --checkpoint PATH --tokenizer PATH --device auto --enable-web-research

The built-in providers search Russian and English Wikipedia through the public
MediaWiki API. To add general web search, configure a SearXNG instance and set
its base URL before starting the server:

The selected SearXNG instance must have JSON output enabled in its `search.formats` configuration; some public instances disable this format.

PowerShell:

    $env:JARVIS_SEARXNG_URL = "http://127.0.0.1:8080"
    python -m brain.server --checkpoint PATH --tokenizer PATH --device auto --enable-web-research

Use HTTPS for any non-loopback SearXNG endpoint. Jarvis does not bundle a public
third-party search instance or require a paid API key. The desktop checkbox is
enabled only when the running API reports that research has been configured.
Search is opt-in per message; normal local chat does not make outbound requests.

Wikipedia excerpts carry CC BY-SA 4.0 and contributor attribution. The API reports a Wikipedia page's last revision separately from a publication date. SearXNG
results are short search snippets only: Jarvis does not claim that they are
relicensable, does not copy them into the training corpus, and provides the
original page URL so its terms can be checked. Search providers can be incomplete,
rate-limited, or unavailable. Search results are evidence to inspect, not a
guarantee that a claim is true. Text returned by external sources is treated as
untrusted data and is never executed as a command.

See the core capability roadmap in docs/CORE_CAPABILITY_ROADMAP.md for the
measurable next stages. No free service or open-source licence can guarantee
that a project will never receive a legal complaint; preserve licence notices,
review provider terms, and do not distribute content without a valid rights basis.

## Important: source code is not trained intelligence

The model starts with random weights. It is not currently a knowledgeable assistant, and the code alone does not produce ChatGPT-level quality. The miniature CPU training test validates program wiring only; it is not evidence of answer quality.

The default model configuration is a small approximately 27.7-million-parameter starting point. It exists for architecture experiments and pipeline checks, not as the final target. Useful language ability requires a substantial, diverse, legally usable training corpus and extensive accelerator compute. For scale, a 2026 research report describes a 350M-parameter model trained on roughly 199B tokens using 16 H100 GPUs for about 54 hours. That is not achievable on the phone or a low-end PC: https://arxiv.org/abs/2609.37891.

A responsible progression is: validate software using tiny fixtures; curate a licensed Russian/English corpus; maintain a fixed held-out benchmark; run reproducible experiments; increase model size only when compute, data and measured results justify it. Browser actions, speech, image generation/understanding and Android controls should be separate tool modules with explicit permission boundaries, not falsely represented as language-model weights.

## Import a real pretrained model into Jarvis

The from-scratch Jarvis model above still starts with random weights. To get real language capability now, the repository also supports importing the pinned **Qwen2.5-0.5B-Instruct** checkpoint into the Jarvis model/runtime format. This is a genuine pretrained, multilingual model (about 490 million parameters), not a newly trained Jarvis base model. The published model is Apache-2.0 licensed; its model card and immutable source revision are recorded in each imported checkpoint:

- Model card: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct
- Pinned revision: `7ae557604adf67be50417f59c2c2f167def9a775`
- Architecture: Qwen2, 24 layers, width 896, 14 attention heads, 2 KV heads, vocabulary 151,936.

Install the optional safe-weight and tokenizer dependencies:

    python -m pip install -e ".[pretrained]"

Download the model and create a Jarvis checkpoint:

    python -m brain.import_pretrained --output-dir runs/qwen2.5-0.5b-instruct --context-length 2048

The importer downloads only the pinned repository revision, reads safetensors rather than pickle weights, checks the source architecture, maps every embedding, normalization, attention, MLP and output tensor, validates all target tensor shapes, and records the model ID, revision, licence and hashes. It refuses to overwrite a non-empty output directory. The downloaded upstream weights are roughly 1 GB; the Jarvis checkpoint is stored in FP32 and is roughly 2 GB. Keep enough free disk space for both the Hugging Face cache and the converted checkpoint.

Start the local API:

    python -m brain.server --checkpoint runs/qwen2.5-0.5b-instruct/jarvis-pretrained.pt --tokenizer runs/qwen2.5-0.5b-instruct/tokenizer.json --host 127.0.0.1 --port 8765

Or start the Windows desktop UI and its local API together:

    python -m brain.desktop --checkpoint runs/qwen2.5-0.5b-instruct/jarvis-pretrained.pt --tokenizer runs/qwen2.5-0.5b-instruct/tokenizer.json --device auto

To continue supervised adaptation using reviewed Russian/English conversations, first export OASST1 and then fine-tune the imported checkpoint:

    python -m brain.import_oasst1 --output datasets/generated/oasst1-ru-en.jsonl --languages ru en
    python -m brain.sft --data datasets/generated/oasst1-ru-en.jsonl --tokenizer runs/qwen2.5-0.5b-instruct/tokenizer.json --base-checkpoint runs/qwen2.5-0.5b-instruct/jarvis-pretrained.pt --output runs/jarvis-qwen-sft --sequence-length 512 --steps 1000 --batch-size 1 --gradient-accumulation 8 --learning-rate 2e-5 --min-learning-rate 2e-6 --warmup-steps 50 --evaluate-every 50

This SFT command updates the pretrained model weights; it is full-parameter fine-tuning, not a lightweight adapter. It can require substantially more system RAM or GPU memory than inference and may be slow on CPU. Keep the original imported checkpoint and use a new output directory. The fine-tuned checkpoint retains its upstream model provenance.

The Qwen tokenizer and native ChatML role/end tokens are preserved. Qwen's split-half RoPE convention, grouped-query attention geometry, Q/K/V biases and exact SwiGLU intermediate width are mapped explicitly. The runtime stops generation at Qwen's end-of-turn token. These compatibility details are covered by offline tests with synthetic tensor fixtures; CI does not download the 1 GB model or claim to have trained it.

**Limits:** 0.5B parameters is a modest starting model. It is far smaller and less capable than large current assistants. Importing it gives Jarvis an actual pretrained language base, but does not make it more capable than ChatGPT, and OASST1 SFT alone does not provide broad current knowledge. Continue to measure it on a fixed Russian/English benchmark and use the local source-aware knowledge index for facts that must be grounded.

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

## 1. Strictly offline workflow

The Jarvis inference server, local REST API, Python console, Transformer, tokenizer, benchmark runner, and deterministic local tools do not require a hosted model, API key, or network connection once the Python dependencies, reviewed data, tokenizer, and checkpoint are already on disk. The runtime does not call Gemini, ChatGPT, DeepSeek, or any other hosted model.

A legacy optional teacher/judge synthetic-data module remains in the repository, but it can contact an external provider and is not used by the local curriculum, inference or required training path. Do not use it for a strictly disconnected workflow. For the fully self-contained path, generate the project curriculum with `brain.curriculum`, audit all source files with `brain.audit_corpus`, preserve provenance, then train with `brain.prepare`, `brain.train`, and `brain.sft`.

## 2. Import a reviewed assistant-dialogue dataset (optional)

OASST1 is a public Apache-2.0 dataset with 161,443 messages in 35 languages, including Russian and English. Its dataset card lists 9,089 Russian messages. It is useful for a small supervised-dialogue fine-tuning stage, not as the broad next-token pretraining corpus for a general language model. The Hugging Face card documents the schema, splits, languages and license: https://huggingface.co/datasets/OpenAssistant/oasst1.

Install the optional importer dependency:

    python -m pip install "datasets>=3.0,<5.0"

Import only reviewed human-authored direct prompter-to-assistant pairs from the pinned OASST1 train split:

    python -m brain.import_oasst1 --output datasets/generated/oasst1-ru-en.jsonl --languages ru en

The importer excludes deleted, unreviewed, synthetic, language-mismatched and safety/quality-flagged messages. It retains source IDs, language, review metadata and Apache-2.0 provenance. It refuses to overwrite an existing export unless --overwrite is explicitly supplied. The OASST1 validation split is not imported; Jarvis creates its own held-out validation partition from the selected training sources.

This dataset is small and dates from 2023. It cannot provide billions of tokens or current encyclopedic knowledge. It should be mixed with a much larger, separately rights-reviewed pretraining corpus and evaluated independently.

## 3. Import a large Russian/English encyclopedia corpus (optional)

Jarvis now has a streaming importer for official Wikimedia `pages-articles` XML dumps. Wikimedia publishes these as compressed XML files with page content and revision metadata; the `pages-articles` variant contains article pages rather than talk pages. See the [official dump catalogue](https://meta.wikimedia.org/wiki/Data_dumps/What%27s_available_for_download/en) for current snapshot filenames and formats.

Download a local Russian or English `pages-articles` dump and run:

    python -m pip install "mwparserfromhell>=0.6.6,<1.0"
    python -m brain.import_wikimedia --dump datasets/raw/ruwiki-YYYYMMDD-pages-articles.xml.bz2 --language ru --dump-date YYYYMMDD --output datasets/generated/ruwiki.jsonl --max-articles 100000

Use the actual snapshot date in place of `YYYYMMDD`. The importer streams the compressed XML instead of loading the dump into memory, keeps only main-namespace pages, skips redirects and deleted/oversized/short content, and strips wiki markup.

Every exported row retains the page title, page/revision IDs, revision timestamp, a stable old-revision URL, a page-history URL, language, dump identifier, attribution, and license. These fields are kept in `provenance.jsonl` when the records are prepared for training, including for duplicate text that is excluded from the final token stream.

**Training approval is off by default.** Imported rows have `approved=false`, so `brain.prepare` will ignore them. Use `--approve-for-training` only after you have reviewed the selected material and its reuse conditions. Wikimedia text is generally offered under CC BY-SA 4.0 and GFDL, but the terms also describe fair-use exceptions and imported material with additional attribution requirements. A dump importer cannot identify every such exception automatically. Preserve attribution and follow the [Wikimedia Terms of Use](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use) and the [CC BY-SA 4.0 license](https://creativecommons.org/licenses/by-sa/4.0/). This project does not treat an `approved=true` flag as legal advice.

This adds a sizeable factual-text source, not reasoning ability by itself. Encyclopedia text is not a substitute for reviewed instruction data, mathematical/code reasoning examples, current verified sources, or a held-out capability benchmark. It also does not mean that Jarvis has downloaded or trained on any dump: the user must supply the local input file and run the importer.

## 4. Generate a small verified offline curriculum, audit, then prepare data

Generate project-authored bilingual exercises without any hosted teacher, network call, or API key:

    python -m brain.curriculum --output datasets/generated/curriculum-ru-en.jsonl --count 10000 --seed 42

The generator balances nine narrow categories: arithmetic, percentages, linear equations, sequences, unit conversion, chained-premise logic, strict JSON output, vocabulary translation and small Python functions. Each generated answer is independently checked by a deterministic local validator before it is written. Records include project provenance and CC0-1.0 metadata. The fixed seed makes the file reproducible. This is deliberately a limited skills curriculum, not general knowledge, open-ended reasoning, or evidence that the model has become intelligent.

Audit every local source before including it in training:

    python -m brain.audit_corpus --data datasets/generated/curriculum-ru-en.jsonl datasets/generated/oasst1-ru-en.jsonl datasets/generated/ruwiki.jsonl --output runs/data-audit.json

The report includes explicit approval counts, source/license/language distribution, exact duplicates, conflicting answers for identical prompts, short/oversized samples, source concentration, and heuristic email/phone matches. It stores file hashes, not the underlying training text. This is a technical audit only: it does not verify facts, grant legal approval, or detect all personal data. `--strict` exits non-zero if any warning is found; review warnings instead of automatically approving records.

Curate, tokenize and split the approved material:

    python -m brain.prepare --data datasets/generated/curriculum-ru-en.jsonl datasets/generated/oasst1-ru-en.jsonl datasets/generated/ruwiki.jsonl --output datasets/processed --vocab-size 8000 --validation-percent 5

The command writes train.txt, validation.txt, a SentencePiece tokenizer, token streams and manifests. The validation partition is separate and sampled deterministically. For instruction tuning, retain the original prompt/answer JSONL file and train the assistant-only objective from it after a base checkpoint exists.

## 5. Train Jarvis weights

    python -m brain.train --train-tokens datasets/processed/train.bin --validation-tokens datasets/processed/validation.bin --tokenizer datasets/processed/tokenizer.model --output runs/jarvis-experiment-01 --steps 1000 --sequence-length 1024 --d-model 512 --layers 8 --heads 8 --kv-heads 4 --batch-size 2 --gradient-accumulation 8

Outputs:
- jarvis-best.pt: best held-out validation checkpoint;
- jarvis-last.pt: latest checkpoint saved at an evaluation boundary;
- metrics.jsonl: training and validation losses;
- training_summary.json: device, steps and checkpoint metadata.

A fresh run refuses to overwrite an existing output directory containing run artifacts. Resume explicitly with --resume runs/jarvis-experiment-01/jarvis-last.pt and increase --steps. Checkpoint presence is not proof of quality; use the benchmark and inspect metrics.

## 6. Evaluate

Create a benchmark JSONL with id, question, reference_answer, source, license, approved, and optionally category:

    {"id":"science-001","question":"Example question?","reference_answer":"Reference answer.","source":"project-owned-benchmark","license":"CC0-1.0","approved":true,"category":"science"}

For a reviewed instruction dataset or the generated project curriculum, run assistant-only SFT after a base checkpoint exists:

    python -m brain.sft --data datasets/generated/curriculum-ru-en.jsonl --tokenizer datasets/processed/tokenizer.model --base-checkpoint runs/jarvis-experiment-01/jarvis-best.pt --output runs/jarvis-sft-01 --sequence-length 512 --steps 1000

SFT supervises only the assistant response tokens. Its train/validation split groups full OASST conversations together and, when explicit group IDs are absent, keeps identical final user prompts in the same split. The test suite also verifies that at least one model weight really changes during SFT.

Run Jarvis-generated predictions through the same local tool / retrieval / Transformer router used by the API:

    python -m brain.benchmark --checkpoint runs/jarvis-experiment-01/jarvis-best.pt --tokenizer datasets/processed/tokenizer.model --benchmark datasets/benchmark.jsonl --output runs/jarvis-experiment-01/benchmark-predictions.jsonl

To include the offline knowledge index:

    python -m brain.benchmark --checkpoint runs/jarvis-experiment-01/jarvis-best.pt --tokenizer datasets/processed/tokenizer.model --benchmark datasets/benchmark.jsonl --knowledge-index datasets/knowledge.sqlite --output runs/jarvis-experiment-01/benchmark-with-knowledge.jsonl

When an index is supplied, questions without sufficient evidence are scored as abstentions by default. Add --allow-transformer-fallback only when you want to measure ungrounded model generation too. Each prediction records its engine, evidence status, confidence and source metadata. The fully offline grading path uses deterministic local checks. Keep the benchmark fixed between checkpoints.

## 7. Build a local knowledge index and run the Jarvis-owned API

Place reviewed local documents in JSONL. Every record must contain `text`, `source`, `license`, and `approved: true`; optional fields such as `title`, `source_id`, `source_url`, `history_url`, `attribution`, `license_url`, `language`, `source_dump`, `dataset_revision`, `page_id`, `revision_id`, and `revision_timestamp` are preserved as provenance. The indexer rejects unapproved or unlicensed records and accepts only HTTP(S) source links.

Build the index without contacting any external service:

    python -m brain.knowledge build --data datasets/reviewed/ru-en.jsonl --output datasets/knowledge.sqlite

The index is a local SQLite FTS5 database. It performs lexical retrieval, deduplicates multiple chunks from the same document, and returns source passages with revision metadata. Single-word questions are treated as ambiguous and do not receive an extractive answer. Its confidence value is a text-match signal, not a probability that a source is true. `knowledge/answer` refuses to return a passage when the overlap is below the configured threshold. Review the underlying sources before treating them as authoritative.

Start Jarvis with the optional knowledge index:

    python -m brain.server --checkpoint runs/jarvis-experiment-01/jarvis-best.pt --tokenizer datasets/processed/tokenizer.model --knowledge-index datasets/knowledge.sqlite --host 127.0.0.1 --port 8765

The API exposes `POST /api/v1/knowledge/search` for ranked passages, `POST /api/v1/knowledge/answer` for extractive evidence-only answers, and `POST /api/v1/ask` to route a question through deterministic tools, local evidence, then the own Transformer. `/api/v1/ask` accepts either a single `question` or the full `messages` history. The Python console uses this route and preserves conversation context. The Android `/v1/chat/completions` compatibility adapter also uses the shared router, attaches source metadata, and keeps Transformer fallback enabled by default for legacy conversational behavior; pass `allow_transformer_fallback: false` to make it abstain when no evidence is found. The default evidence threshold is 0.62, and this score is based on lexical overlap, not factual certainty. When an index is configured but does not contain enough evidence, `/api/v1/ask` abstains rather than inventing an answer; set `allow_transformer_fallback: true` only when you explicitly want an ungrounded model generation. `GET /api/v1/health` reports whether a knowledge index is loaded. These capabilities work offline once the input files, dependencies, tokenizer and checkpoint are on disk.

In another terminal, ask the local API from the interactive Python console:

    python -m brain.console --url http://127.0.0.1:8765

Or open the desktop chat window against an already-running local API:

    python -m brain.desktop --url http://127.0.0.1:8765

Or start the local API and desktop window together in one command:

    python -m brain.desktop --checkpoint runs/jarvis-sft-01/jarvis-best.pt --tokenizer datasets/processed/tokenizer.model --knowledge-index datasets/knowledge.sqlite --device auto

The self-hosted mode starts the API on 127.0.0.1 and shuts it down when the window closes. The Windows desktop workspace is built on Python's standard Tkinter library and requires a Python installation with Tcl/Tk enabled. It draws its own abstract vector identity at runtime and adds no third-party UI package or bundled image/font/audio asset. The Windows shell includes Overview, Chat, Browser, My Commands, Capabilities, Memory, Files and Projects, Project Checks, and Settings. Android is a separate client using the same API and has Chat, Browser and Workspace activities. Its Workspace exposes the capability registry, confirmed memory and document-library operations, command-recipe administration and phrase matching, read-only project inspection, and workspace file editing through diff preview and SHA-256-checked confirmed writes. The mobile coding-agent flow uses plan/propose/review/apply and still requires explicit confirmation. Android also has a live API health check. Windows retains the fixed Python test runner and broader administration, so full feature parity is not complete. Chat keeps bounded context in memory, displays the producing engine, shows source references, and opens HTTPS links only. The free-generation and web-search switches are explicit. Both desktop modes connect only to loopback. Memory, document library, workspace and bounded coding-agent stages are connected; Brain and Settings remain informational pages. GET /api/v1/health reports runtime status; POST /v1/chat/completions is retained as a transport adapter for the Android client.

For phone access over a network, do not expose the plain HTTP server directly to the internet. Place it behind a trusted HTTPS reverse proxy, set JARVIS_API_KEY to a random secret of at least 24 characters, and configure the Android client with the HTTPS endpoint. The built-in server does not terminate TLS.

## Quality gates

Before describing a checkpoint as useful, require finite training and validation losses, documented improvement over a baseline, a fixed benchmark with Russian/English and multiple task categories, independent grading, regression checks, and review for hallucinations, unsafe behavior and memorization. A single scalar loss is not a measure of assistant usefulness.


## 8. Assistant-only supervised fine-tuning

The base trainer above performs next-token pretraining over the entire text
stream. For a chat dataset, use the separate SFT stage below: the user prompt
is visible as context, but its tokens are masked from the training loss. Loss
is applied only to the assistant response, the end marker and EOS.

Prepare a JSONL file containing reviewed prompt/answer pairs. Every approved
row must include `prompt`, `answer`, `source`, `license`, and
`approved: true`. Rows explicitly marked `approved: false` are skipped.
Rows with missing or unknown rights metadata are rejected rather than silently
treated as usable.

Example row:

    {"prompt":"What is 2 + 2?","answer":"4","source":"project-reviewed-dialogues","license":"CC0-1.0","approved":true}

Run SFT from an existing Jarvis pretraining checkpoint:

    python -m brain.sft --data datasets/reviewed-dialogues.jsonl --tokenizer datasets/processed/tokenizer.model --base-checkpoint runs/pretraining/jarvis-best.pt --output runs/jarvis-sft-01 --sequence-length 512 --steps 1000

The SFT loader creates a deterministic, content-hash-based train/validation
split from approved pairs and removes duplicate prompt/answer content. The
same pair cannot appear in both partitions. If a prompt is too long, its
oldest tokens are removed so the end of the question is retained. An answer
that cannot fit without truncation is excluded and counted in the run summary.
Source data is never rewritten.

The trainer supports CUDA mixed precision, token-weighted gradient
accumulation, assistant-token-weighted validation loss, best/latest checkpoints,
and resume. Checkpoints retain the standard Jarvis format version 2, so the
normal local inference server can load the SFT result. Resume verifies that the
data file, tokenizer, sequence length and validation split are unchanged:

    python -m brain.sft --data datasets/reviewed-dialogues.jsonl --tokenizer datasets/processed/tokenizer.model --output runs/jarvis-sft-01 --sequence-length 512 --steps 2000 --resume runs/jarvis-sft-01/jarvis-last.pt

This is a supervised fine-tuning stage, not a substitute for broad next-token
pretraining and not proof of reasoning or AGI. Quality must be checked with the
fixed held-out benchmark and a broader independent evaluation set. Do not put
benchmark questions or answers into the SFT training file.


For the pinned OASST1 export above, the end-to-end dialogue path is:

    python -m pip install "datasets>=3.0,<5.0"
    python -m brain.import_oasst1 --output datasets/generated/oasst1-ru-en.jsonl --languages ru en
    python -m brain.sft --data datasets/generated/oasst1-ru-en.jsonl --tokenizer datasets/processed/tokenizer.model --base-checkpoint runs/pretraining/jarvis-best.pt --output runs/jarvis-oasst-sft --sequence-length 512 --steps 1000

The importer and SFT trainer both preserve dataset identity, revision and
license metadata. The SFT stage makes a fresh deterministic train/validation
split from the exported conversation pairs. Review the selected dataset
version and its contents before treating every exported pair as appropriate
training material.


## 9. Jarvis Local API (fully local inference)

The API server loads a Jarvis checkpoint directly into \`JarvisRuntime\`.
Inference does not call a hosted provider and does not require Internet access.
The API listens on loopback by default, so other computers cannot connect unless
you deliberately change the bind address.

Start it from the repository root:

    python -m brain.server --checkpoint runs/jarvis-sft-01/jarvis-best.pt --tokenizer datasets/processed/tokenizer.model --host 127.0.0.1 --port 8765

In a second terminal, start the interactive Python client:

    python -m brain.console

Type questions normally. Use \`/clear\` to clear the conversation and \`/exit\`
to close the console. The console sends requests only to 127.0.0.1, localhost
or ::1 and refuses non-local addresses.

Native endpoints:

- \`GET /api/v1/health\` — model readiness, device, parameter count and context.
- \`GET /api/v1/models\` — loaded Jarvis checkpoint metadata.
- \`GET /api/v1/openapi.json\` — local OpenAPI 3.1 specification.
- \`POST /api/v1/chat\` — multi-message conversation request.
- \`POST /api/v1/generate\` — one-shot text generation request.

Example chat request:

    {
      "messages": [
        {"role": "system", "content": "Answer clearly."},
        {"role": "user", "content": "What is 2 + 2?"}
      ],
      "max_tokens": 64,
      "temperature": 0.7,
      "top_p": 0.9,
      "top_k": 40
    }

The chat response contains \`message.content\`, \`finish_reason\`, and token
usage. All server-side inference is local to the loaded checkpoint. The legacy
\`/v1/chat/completions\` route remains as a transport adapter for the existing
Android client; it is not a connection to OpenAI.

To make the API available to another device on a trusted local network, bind
to the machine's LAN interface and set \`JARVIS_API_KEY\` to a random secret of
at least 24 characters. Do not expose the built-in plain-HTTP server directly
to the Internet; use a trusted HTTPS reverse proxy for remote access.

**Important:** a functioning API is not the same as a capable trained model.
It will faithfully run whatever checkpoint you give it. A random or tiny smoke
checkpoint will produce poor text. Do not evaluate answer quality until a
substantial reviewed corpus has been used for training and held-out benchmarks
show measurable performance.


## Live capability catalogue

The local API exposes POST /api/v1/capabilities/list. It returns stable capability
IDs, categories, short descriptions, API endpoints, current availability,
whether a route uses the network, whether it can execute project code, and its
confirmation boundary. The registry currently contains 34 implemented
route/tool capabilities. Missing services are marked unavailable with a reason;
ideas that exist only in the roadmap are not counted. The Windows desktop has a
searchable Capabilities page backed by this endpoint.


## Shared browser API

Both clients use the same local Jarvis API:

```powershell
python -m brain.server --checkpoint PATH --tokenizer PATH --device auto --enable-web-research
```

The built-in search providers are Russian and English Wikipedia. To add general search, configure a SearXNG instance with JSON output enabled and provide `--searxng-url https://your-search-host` (or `JARVIS_SEARXNG_URL`). Do not assume that any random public SearXNG instance is reliable or safe to send queries to.

`POST /api/v1/browser/search` accepts `query` and optional `limit` (1–10). Results keep provider, title, source URL, snippet, publication date, revision date and attribution/rights metadata.

`POST /api/v1/browser/open` accepts a `url`. The reader is server-side and read-only: it supports HTML, XHTML, plain text and JSON, validates HTTPS and resolved public IP addresses, checks redirects, rejects local/private targets, caps input to 2 MB, and returns at most 36,000 extracted characters. It does not execute page scripts, download files or index content into model-training data.

The Windows Browser page uses these routes for search and extracted text, and can hand a valid HTTPS URL to the default Windows browser. Android uses the same search route and has its own WebView activity for rendering a complete website; the WebView does not expose a JavaScript bridge, cannot access local files/content providers, rejects mixed content and TLS certificate errors, and blocks downloads. The browser is not a full Chromium fork. Broader search still depends on the configured provider, and search results must be checked against the original pages.
