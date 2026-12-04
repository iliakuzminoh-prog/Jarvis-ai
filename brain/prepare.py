"""CLI for preparing reviewed JSONL data and token streams for Jarvis."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import prepare_corpus, tokenize_text_file
from .tokenizer import JarvisTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare a curated Jarvis language-model training corpus"
    )
    parser.add_argument("--data", nargs="+", required=True, help="Approved JSONL dataset files")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--vocab-size", type=int, default=8_000)
    parser.add_argument("--validation-percent", type=int, default=5)
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    corpus_manifest = prepare_corpus(
        args.data,
        output,
        validation_percent=args.validation_percent,
    )
    print(json.dumps(corpus_manifest, ensure_ascii=False, indent=2))

    tokenizer = JarvisTokenizer.train(
        output / "train.txt",
        output / "tokenizer",
        vocab_size=args.vocab_size,
    )
    train_stats = tokenize_text_file(
        tokenizer, output / "train.txt", output / "train.bin"
    )
    validation_stats = tokenize_text_file(
        tokenizer, output / "validation.txt", output / "validation.bin"
    )

    summary = {
        "vocab_size": tokenizer.vocab_size,
        "bos_id": tokenizer.bos_id,
        "eos_id": tokenizer.eos_id,
        "train": train_stats,
        "validation": validation_stats,
    }
    (output / "tokenization_manifest.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
