# Jarvis deployment

## Architecture

The chat brain is Jarvis's own decoder-only Transformer in brain/. The gateway
does not proxy generic hosted chat providers. It accepts an inference server
only when the server identifies itself as:

- engine: jarvis-transformer
- model: jarvis-own-checkpoint

The inference server loads Jarvis checkpoint weights and its matching
SentencePiece tokenizer. Without both files, chat stays unavailable rather than
returning a fabricated response.

## Prepare a real model checkpoint

Install Python 3.11, the PyTorch build suitable for the machine (CPU or matching
CUDA), and the package dependencies:

    python -m pip install -r requirements.txt
    python -m pip install pytest

Prepare a reviewed JSONL training corpus and a separate approved benchmark.
Every training and benchmark record must have source, license and approved=true.
The output directory must be new or empty.

Run the full pipeline:

    python -m brain.pipeline --data datasets/reviewed-ru-en.jsonl --benchmark datasets/benchmark.jsonl --output runs/jarvis-experiment-01 --steps 1000

The pipeline creates:

- runs/jarvis-experiment-01/run/jarvis-best.pt
- runs/jarvis-experiment-01/data/tokenizer.model
- runs/jarvis-experiment-01/run/metrics.jsonl
- runs/jarvis-experiment-01/benchmark-predictions.jsonl
- runs/jarvis-experiment-01/run_manifest.json
- runs/jarvis-experiment-01/pipeline.log

The generated checkpoint and tokenizer form one matched pair. Do not mix files
from different training runs. A completed tiny/CPU test is only proof that the
software path works; it is not evidence that the model is a capable assistant.
Review the benchmark predictions, validation loss and failure cases.

## Run the own-model inference service

Local model server:

    python -m brain.server --checkpoint runs/jarvis-experiment-01/run/jarvis-best.pt --tokenizer runs/jarvis-experiment-01/data/tokenizer.model --host 127.0.0.1 --port 8765

For use behind an HTTPS reverse proxy, set JARVIS_API_KEY to a random secret
with at least 24 characters. The Python server itself speaks HTTP and must not
be exposed directly to the public internet.

## Gateway settings

The Node gateway serves the website, validates the user's separate
JARVIS_WEB_ACCESS_KEY, and forwards chat only to the Jarvis-owned engine.

| Variable | Purpose |
| --- | --- |
| JARVIS_WEB_ACCESS_KEY | Required website/client access code, at least 32 characters |
| JARVIS_CHECKPOINT_PATH | Local path to jarvis-best.pt; when paired with tokenizer path, Node starts the Python inference process |
| JARVIS_TOKENIZER_PATH | Local path to the matching tokenizer.model |
| JARVIS_PYTHON_EXECUTABLE | Optional Python executable path; defaults to python on Windows or python3 elsewhere |
| JARVIS_BRAIN_PORT | Optional local inference port; defaults to 8765 |
| JARVIS_BRAIN_AUTOSTART | Set false only when managing the local Python process separately |
| JARVIS_OWN_BRAIN_URL | Optional HTTPS URL ending in /v1/chat/completions for a separately hosted Jarvis-owned inference server |
| JARVIS_BRAIN_API_KEY | Server-side key for the separately hosted own-brain server |

Do not configure the obsolete generic JARVIS_INFERENCE_URL as a substitute.
The gateway deliberately ignores it and rejects model responses that do not
carry the Jarvis engine identity.

## Website hosting

Create a Node web service from branch feature/render-web-deploy, with:

- Build command: npm install
- Start command: npm start

The site can be hosted without the model. In that state, health and static
assets work, while chat correctly reports that no own-model checkpoint is
connected.

A separate hosted own-brain inference service must have enough RAM and compute
to load the chosen checkpoint and run PyTorch. A low-memory free web tier is not
a sensible place to pretrain or serve a Transformer. Attach the exact checkpoint
and tokenizer to persistent storage or deploy them with the inference service;
do not commit model weights, user conversations, private data or API secrets to
Git.

## Checks

    npm test
    python -m compileall -q brain
    pytest -q
