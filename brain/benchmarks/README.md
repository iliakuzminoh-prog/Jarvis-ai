# Offline capability benchmark

This suite is authored for Jarvis and released as CC0-1.0. It contains a fixed
set of 29 Russian and English tasks covering arithmetic, simple reasoning,
language, instruction following, context extraction, science, structured
output, and a basic code-generation shape check.

## Run

From the repository root, after installing the project's Python dependencies:

    python -m brain.benchmark --checkpoint runs/experiment/jarvis-best.pt --tokenizer datasets/processed/tokenizer.model --benchmark brain/benchmarks/core_v1.jsonl --output runs/experiment/core-v1.jsonl

The runner uses Jarvis's own checkpoint and tokenizer. It makes no network
requests, needs no API key, and does not call any hosted model or external judge.
Generation uses a fixed low-temperature, top-1 configuration. The runner stores
per-item pass/fail records and a JSON summary with overall accuracy,
per-category accuracy, and SHA-256 hashes of the checkpoint and benchmark file.

An existing output is never silently appended to or mixed with another model.
Use a new output path for each run. Pass --overwrite only when intentionally
replacing both output files.

## Scoring and limits

Checks are deliberately transparent:

- exact: Unicode-normalized, case-insensitive text with whitespace collapsed.
- contains_all / contains_any: literal normalized phrases must be present.
- json_exact: the answer must be a complete JSON value equal to the expected
  value; a Markdown JSON code fence is accepted.

This is a regression smoke benchmark, not an exhaustive language or reasoning
evaluation. Its 29 cases cannot establish general intelligence, broad factual
reliability, safety, tool competence, or AGI. Keyword checks can miss correct
paraphrases, and exact checks intentionally reject many valid alternate
wordings. Use a larger independently authored held-out suite and human review
before making quality claims. Never train on this benchmark: keep it held out
to avoid contaminating evaluation.
