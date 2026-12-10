# Jarvis Brain

This folder contains Jarvis's own trainable language-model stack. At inference time, the local server loads Jarvis checkpoint weights and generates tokens with them. The OpenAI-shaped HTTP payload is only a transport contract for the Android app; it does not call ChatGPT, Gemini, or another hosted chat model.

## Implemented components

- Decoder-only Transformer with RMSNorm, RoPE, grouped-query attention, tied embeddings and causal attention.
- Optional top-k sparse Mixture-of-Experts layers with router load balancing; dense SwiGLU remains the default for old checkpoints.
- Gradient/activation checkpointing for lower activation memory during large training runs, plus an architecture report with total and estimated active parameters.
- SentencePiece BPE tokenizer with byte fallback, chat markers and explicit RU/EN/FR/TR language markers.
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

For one reproducible run that prepares the corpus, trains from random
initialization, and evaluates a separate approved benchmark:

    python -m brain.pipeline --data datasets/reviewed-ru-en.jsonl --benchmark datasets/benchmark.jsonl --output runs/jarvis-ru-en-01 --steps 1000

The pipeline writes a run manifest, input SHA-256 fingerprints, data/tokenizer
manifests, training logs, best/latest checkpoints, metrics, and benchmark
predictions. It refuses to overwrite a non-empty experiment folder and never
calls a hosted chat model. Small datasets are explicitly flagged as pipeline
experiments, not capable assistant training.

For a dialogue-heavy corpus, add `--assistant-only-loss` to supervise only the
assistant answer spans and each `<|end|>` marker. User/system prompts remain
available as context but do not contribute to the loss. Plain-text documents
remain fully supervised, so a mixed corpus can still teach factual prose and
code. Validation uses the same objective, and checkpoints record it so a run
cannot silently resume with a different target policy. The default remains
ordinary next-token training for broad text pretraining.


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

## Quality gates

Before describing a checkpoint as useful, require finite training and validation losses, documented improvement over a baseline, a fixed benchmark with Russian/English and multiple task categories, independent grading, regression checks, and review for hallucinations, unsafe behavior and memorization. A single scalar loss is not a measure of assistant usefulness.

## Core integration

The web gateway accepts only a Jarvis-owned inference server. The server
identifies itself with engine `jarvis-transformer` and model
`jarvis-own-checkpoint`; generic third-party chat endpoints are rejected.
For a local gateway process, install Python dependencies, point
`JARVIS_CHECKPOINT_PATH` at `jarvis-best.pt`, and `JARVIS_TOKENIZER_PATH` at
`tokenizer.model`. The gateway starts `python -m brain.server` on loopback and
stops it when the gateway exits. For a separate private host, configure
`JARVIS_OWN_BRAIN_URL` to the HTTPS `/v1/chat/completions` endpoint and keep
`JARVIS_BRAIN_API_KEY` server-side.

## Scaling beyond the dense baseline

The model can be configured as a sparse Mixture-of-Experts Transformer. For
example, `--experts 8 --experts-per-token 2 --moe-every-n-layers 2` builds
eight routed FFN experts and activates two per token on every second layer.
Router load balancing is included in the training loss. This increases total
capacity without executing every expert for every token.

Activation checkpointing can be enabled with `--activation-checkpointing`.
It trades additional compute for lower activation memory. It does not shard
parameters or optimizer state across GPUs. The current trainer is a single
process/single device trainer; multi-node tensor/pipeline parallel or FSDP
training still requires dedicated engineering and suitable accelerator hardware.

Use `python -m brain.train --help` or `python -m brain.pipeline --help` to
inspect all scale controls. Increase width, depth, context length and expert
count only after measuring memory, token throughput, validation loss and fixed
benchmark results. Parameter count is not an intelligence score.

## Resource planning

Before a large experiment, estimate its first-order parameter and memory
requirements without allocating the model:

    python -m brain.scale --vocab-size 32000 --context-length 8192 --width 2048 --layers 24 --heads 16 --kv-heads 8 --experts 16 --experts-per-token 2

The report includes total parameters, estimated parameters active per token,
bf16/fp32 weight storage, KV-cache storage and a lower bound for fp32
parameters + gradients + AdamW moments. It intentionally excludes activations,
CUDA workspaces and memory fragmentation. The exact resource estimate is also
written into each training pipeline manifest.

The current training runtime is still single-process/single-device and does
not shard parameters or optimizer state across GPUs. Very large configurations
need FSDP/tensor or pipeline parallelism before training across several devices.
A 10B+ configuration cannot be treated as trainable on one ordinary GPU.

## Jarvis.pro v65 target and release discipline

The website and client branding use the development target name **Jarvis.pro
v65**. This name is not a pretrained model release, a quality score, or proof
of superiority. Until a trained checkpoint and tokenizer are actually supplied,
the live web status must remain "checkpoint not connected". The browser
laboratory runs small functional smoke tests against the live own-model
endpoint; those tests are not a substitute for held-out coding, reasoning,
knowledge and tool-use benchmarks.

Research-source ingestion must preserve article-level rights metadata, including
title, authors, DOI, publication date, source URL and exact licence. CyberLeninka's
current user terms prohibit automated collection of the site's content and
metadata without prior written permission. Therefore no crawler or hidden
scraper is implemented. Import only documents where the licence or separate
written permission allows the intended storage, retrieval and training use.


## Multilingual corpus preparation

Training records may include a `language` field with `ru`, `en`, `fr` or `tr`. The corpus formatter prefixes accepted examples with `<|lang_ru|>`, `<|lang_en|>`, `<|lang_fr|>` or `<|lang_tr|>`; these markers are part of the SentencePiece tokenizer vocabulary. The OASST1 importer defaults to these four language codes and retains the actual language field and source revision.

Example:

    python -m brain.import_oasst1 --output datasets/generated/oasst1.jsonl --languages en ru fr tr

OASST1 is only one supervised conversation source. Its Turkish subset is small relative to English and Russian; it is not sufficient to claim strong Turkish performance. Curate additional Turkish/French material only where the actual license permits training, and maintain per-language held-out evaluations. These language markers and client preferences are preparation work, not evidence that the current random or untrained checkpoint understands those languages.
