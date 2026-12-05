"""SentencePiece BPE tokenizer training and runtime wrapper."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import sentencepiece as spm


SPECIAL_SYMBOLS = ["<|system|>", "<|user|>", "<|assistant|>", "<|end|>"]


class JarvisTokenizer:
    def __init__(self, model_path: str | Path) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Tokenizer model not found: {self.model_path}")
        self.processor = spm.SentencePieceProcessor(model_file=str(self.model_path))
        self.eos_id = int(self.processor.eos_id())
        self.bos_id = int(self.processor.bos_id())
        if self.eos_id < 0 or self.bos_id < 0:
            raise ValueError("Tokenizer must define BOS and EOS tokens")

    @classmethod
    def train(
        cls,
        corpus_path: str | Path,
        model_prefix: str | Path,
        *,
        vocab_size: int = 8_000,
        character_coverage: float = 0.9995,
    ) -> "JarvisTokenizer":
        corpus = Path(corpus_path)
        prefix = Path(model_prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        if not corpus.is_file() or corpus.stat().st_size == 0:
            raise ValueError("Tokenizer training corpus is missing or empty")
        if vocab_size < 512:
            raise ValueError("vocab_size must be >= 512 when byte fallback is enabled")
        if not 0.98 <= character_coverage <= 1.0:
            raise ValueError("character_coverage must be in [0.98, 1.0]")

        spm.SentencePieceTrainer.train(
            input=str(corpus),
            model_prefix=str(prefix),
            vocab_size=vocab_size,
            model_type="bpe",
            character_coverage=character_coverage,
            byte_fallback=True,
            unk_id=0,
            bos_id=1,
            eos_id=2,
            pad_id=3,
            user_defined_symbols=SPECIAL_SYMBOLS,
            hard_vocab_limit=False,
            shuffle_input_sentence=True,
            input_sentence_size=5_000_000,
            num_threads=4,
            max_sentence_length=16_384,
        )
        return cls(prefix.with_suffix(".model"))

    @property
    def vocab_size(self) -> int:
        return int(self.processor.get_piece_size())

    @property
    def pad_id(self) -> int:
        token_id = int(self.processor.pad_id())
        if token_id < 0:
            raise ValueError("Tokenizer must define a PAD token")
        return token_id

    def encode(
        self,
        text: str,
        *,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        return list(
            self.processor.encode(
                text,
                out_type=int,
                add_bos=add_bos,
                add_eos=add_eos,
            )
        )

    def decode(self, token_ids: Iterable[int]) -> str:
        return self.processor.decode(list(token_ids))

    def id_for(self, symbol: str) -> int:
        token_id = int(self.processor.piece_to_id(symbol))
        if token_id < 0 or self.processor.id_to_piece(token_id) != symbol:
            raise KeyError(f"Unknown special token: {symbol}")
        return token_id
