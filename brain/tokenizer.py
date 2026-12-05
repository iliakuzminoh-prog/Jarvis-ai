"""SentencePiece and Hugging Face fast-tokenizer adapters for Jarvis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import sentencepiece as spm


SPECIAL_SYMBOLS = ["<|system|>", "<|user|>", "<|assistant|>", "<|end|>"]


def _token_content(value: object) -> str | None:
    if isinstance(value, str):
        return value
    if isinstance(value, dict) and isinstance(value.get("content"), str):
        return value["content"]
    return None


class JarvisTokenizer:
    """Small adapter exposing one stable API for Jarvis and imported HF tokenizers.

    A .model file uses the original Jarvis SentencePiece format. A tokenizer.json
    file uses Hugging Face's Rust tokenizers backend and its adjacent
    tokenizer_config.json metadata.
    """

    def __init__(self, model_path: str | Path) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Tokenizer model not found: {self.model_path}")

        self.backend = "sentencepiece"
        self.chat_style = "jarvis"
        self.add_bos_to_chat = True
        self.processor = None
        self._bos_id = -1
        self._eos_id = -1
        self._pad_id = -1
        self._vocab_size = 0

        if self.model_path.suffix.casefold() == ".json":
            self._load_huggingface_tokenizer()
        else:
            self.processor = spm.SentencePieceProcessor(model_file=str(self.model_path))
            self._bos_id = int(self.processor.bos_id())
            self._eos_id = int(self.processor.eos_id())
            self._pad_id = int(self.processor.pad_id())
            self._vocab_size = int(self.processor.get_piece_size())

        if self._eos_id < 0:
            raise ValueError("Tokenizer must define an EOS token")
        if self._bos_id < 0:
            raise ValueError("Tokenizer must define a BOS token")
        if self._vocab_size < 16:
            raise ValueError("Tokenizer vocabulary is unexpectedly small")

    def _load_huggingface_tokenizer(self) -> None:
        try:
            from tokenizers import Tokenizer
        except ImportError as error:
            raise RuntimeError(
                "Loading tokenizer.json requires the optional 'tokenizers' package. "
                "Install the project with: pip install -e '.[pretrained]' "
            ) from error

        config_path = self.model_path.with_name("tokenizer_config.json")
        if not config_path.is_file():
            raise FileNotFoundError(
                f"HF tokenizer metadata is missing next to {self.model_path}: {config_path}"
            )
        try:
            metadata = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"Invalid tokenizer metadata: {config_path}") from error
        if not isinstance(metadata, dict):
            raise ValueError("tokenizer_config.json must contain a JSON object")

        self.processor = Tokenizer.from_file(str(self.model_path))
        self.backend = "tokenizers"
        bos_token = _token_content(metadata.get("bos_token")) or "<|endoftext|>"
        eos_token = _token_content(metadata.get("eos_token"))
        pad_token = _token_content(metadata.get("pad_token"))
        if eos_token is None:
            raise ValueError("HF tokenizer metadata must define eos_token")

        self._bos_id = self._required_hf_token_id(bos_token)
        self._eos_id = self._required_hf_token_id(eos_token)
        if pad_token:
            pad_id = self.processor.token_to_id(pad_token)
            if pad_id is None:
                raise ValueError(f"HF tokenizer metadata references an unknown pad token: {pad_token!r}")
            self._pad_id = int(pad_id)
        vocabulary = self.processor.get_vocab(with_added_tokens=True)
        self._vocab_size = max(vocabulary.values(), default=-1) + 1
        self.add_bos_to_chat = bool(metadata.get("add_bos_token", False))

        if (
            self.processor.token_to_id("<|im_start|>") is not None
            and self.processor.token_to_id("<|im_end|>") is not None
        ):
            self.chat_style = "qwen2"

    def _required_hf_token_id(self, token: str) -> int:
        token_id = self.processor.token_to_id(token)
        if token_id is None:
            raise ValueError(f"HF tokenizer does not contain required token {token!r}")
        return int(token_id)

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
        return self._vocab_size

    @property
    def bos_id(self) -> int:
        return self._bos_id

    @property
    def eos_id(self) -> int:
        return self._eos_id

    @property
    def pad_id(self) -> int:
        if self._pad_id >= 0:
            return self._pad_id
        # EOS is a safe right-padding value because SFT masks every padded label.
        return self.eos_id

    @property
    def eos_piece(self) -> str:
        if self.backend == "tokenizers":
            token = self.processor.id_to_token(self.eos_id)
        else:
            token = self.processor.id_to_piece(self.eos_id)
        if not token:
            raise ValueError("Tokenizer EOS token has no printable spelling")
        return token

    def encode(
        self,
        text: str,
        *,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("Tokenizer input must be text")
        if self.backend == "tokenizers":
            encoded = self.processor.encode(text, add_special_tokens=False).ids
            result = [int(token) for token in encoded]
        else:
            result = list(
                self.processor.encode(
                    text,
                    out_type=int,
                    add_bos=False,
                    add_eos=False,
                )
            )
        if add_bos:
            result.insert(0, self.bos_id)
        if add_eos:
            result.append(self.eos_id)
        return result

    def decode(self, token_ids: Iterable[int]) -> str:
        ids = [int(token_id) for token_id in token_ids]
        if self.backend == "tokenizers":
            return self.processor.decode(ids, skip_special_tokens=False)
        return self.processor.decode(ids)

    def id_for(self, symbol: str) -> int:
        if self.backend == "tokenizers":
            token_id = self.processor.token_to_id(symbol)
            if token_id is None:
                raise KeyError(f"Unknown special token: {symbol}")
            return int(token_id)
        token_id = int(self.processor.piece_to_id(symbol))
        if token_id < 0 or self.processor.id_to_piece(token_id) != symbol:
            raise KeyError(f"Unknown special token: {symbol}")
        return token_id

    def has_token(self, symbol: str) -> bool:
        try:
            self.id_for(symbol)
        except KeyError:
            return False
        return True

    def role_prefix_ids(self, role: str) -> list[int]:
        if role not in {"system", "user", "assistant"}:
            raise ValueError(f"Unsupported chat role: {role!r}")
        if self.chat_style == "qwen2":
            return self.encode(f"<|im_start|>{role}\n")
        return [self.id_for(f"<|{role}|>")]

    @property
    def message_end_ids(self) -> list[int]:
        if self.chat_style == "qwen2":
            return [self.id_for("<|im_end|>")]
        return [self.id_for("<|end|>")]

    @property
    def user_message_end_ids(self) -> list[int]:
        return list(self.message_end_ids) if self.chat_style == "qwen2" else []

    @property
    def chat_prefix_ids(self) -> list[int]:
        return [] if not self.add_bos_to_chat else [self.bos_id]

    @property
    def supervised_suffix_ids(self) -> list[int]:
        if self.chat_style == "qwen2":
            return list(self.message_end_ids)
        return [*self.message_end_ids, self.eos_id]
