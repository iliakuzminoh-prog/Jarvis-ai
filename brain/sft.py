"""Assistant-only supervised fine-tuning for Jarvis checkpoints."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
import unicodedata
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset

from .model import JarvisLanguageModel, ModelConfig
from .tokenizer import JarvisTokenizer
from .train import atomic_save, learning_rate, set_seed

IGNORE_INDEX = -100
REJECTED_LICENSES = {"unknown", "none", "unlicensed", "all rights reserved"}
RESERVED_MARKERS = (
    "<|system|>", "<|user|>", "<|assistant|>", "<|end|>",
    "<|im_start|>", "<|im_end|>", "<|endoftext|>",
)


def escape_reserved_markers(text: str) -> str:
    for marker in RESERVED_MARKERS:
        text = text.replace(marker, marker.replace("<", "‹").replace(">", "›"))
    return text


@dataclass(frozen=True)
class SFTEntry:
    offset: int
    digest: str
    group_digest: str
    split: str


@dataclass(frozen=True)
class SFTIndex:
    path: Path
    entries: tuple[SFTEntry, ...]
    counts: dict[str, int]


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validated_history(record: dict[str, Any]) -> list[dict[str, str]]:
    """Return alternating user/assistant context ending with a user message."""
    raw_messages = record.get("messages")
    if raw_messages is None:
        prompt = record.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("SFT row must contain a non-empty prompt or messages array")
        return [{"role": "user", "content": prompt.strip()}]

    if not isinstance(raw_messages, list) or not raw_messages:
        raise ValueError("SFT messages must be a non-empty array")
    history: list[dict[str, str]] = []
    for index, message in enumerate(raw_messages):
        if not isinstance(message, dict):
            raise ValueError(f"SFT message {index} must be an object")
        role = message.get("role")
        content = message.get("content")
        expected_role = "user" if index % 2 == 0 else "assistant"
        if role != expected_role:
            raise ValueError("SFT history must alternate user and assistant, starting with user")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"SFT message {index} must contain non-empty text")
        history.append({"role": role, "content": content.strip()})
    if history[-1]["role"] != "user":
        raise ValueError("SFT history must end with a user message before the target answer")
    return history


def build_sft_index(
    data_path: str | Path,
    *,
    validation_percent: int = 5,
) -> SFTIndex:
    """Index reviewed JSONL conversations and split them deterministically by content."""
    path = Path(data_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    if not 1 <= validation_percent <= 20:
        raise ValueError("validation_percent must be between 1 and 20")

    counts: Counter[str] = Counter()
    seen: set[str] = set()
    accepted: list[tuple[int, str, str]] = []
    with path.open("rb") as source:
        while True:
            offset = source.tell()
            line = source.readline()
            if not line:
                break
            if not line.strip():
                continue
            counts["rows_seen"] += 1
            try:
                record = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise ValueError(f"Invalid JSONL row {counts['rows_seen']}: {error}") from error
            if not isinstance(record, dict):
                raise ValueError(f"JSONL row {counts['rows_seen']} must be an object")
            if record.get("approved") is False:
                counts["rows_unapproved"] += 1
                continue
            if record.get("approved") is not True:
                raise ValueError(
                    f"JSONL row {counts['rows_seen']} must explicitly set approved=true or false"
                )
            required = ("answer", "source", "license")
            missing = [
                key for key in required
                if not isinstance(record.get(key), str) or not record[key].strip()
            ]
            if missing:
                raise ValueError(
                    f"Approved SFT row {counts['rows_seen']} is missing: {', '.join(missing)}"
                )
            if record["license"].strip().casefold() in REJECTED_LICENSES:
                raise ValueError(f"Approved SFT row {counts['rows_seen']} has unknown licensing")

            history = _validated_history(record)
            normalized_history = [
                {
                    "role": message["role"],
                    "content": " ".join(
                        unicodedata.normalize("NFKC", message["content"]).casefold().split()
                    ),
                }
                for message in history
            ]
            answer = " ".join(
                unicodedata.normalize("NFKC", record["answer"]).casefold().split()
            )
            identity = json.dumps(
                {"messages": normalized_history, "answer": answer},
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()
            if digest in seen:
                counts["rows_duplicate"] += 1
                continue
            seen.add(digest)

            raw_group_id = record.get("group_id")
            if raw_group_id is None:
                # Without an explicit conversation ID, keep every variant of the
                # same final user prompt in one split, even when answers differ.
                final_user_prompt = normalized_history[-1]["content"]
                prompt_digest = hashlib.sha256(
                    final_user_prompt.encode("utf-8")
                ).hexdigest()
                group_identity = "prompt:" + prompt_digest
            elif isinstance(raw_group_id, str) and raw_group_id.strip():
                group_identity = (
                    str(record["source"]).strip()
                    + "\0"
                    + unicodedata.normalize("NFKC", raw_group_id).strip()
                )
            else:
                raise ValueError(
                    f"Approved SFT row {counts['rows_seen']} has an invalid group_id"
                )
            group_digest = hashlib.sha256(group_identity.encode("utf-8")).hexdigest()
            accepted.append((offset, digest, group_digest))

    if len(accepted) < 2:
        raise ValueError("At least two approved, licensed, unique prompt/answer pairs are required")

    distinct_groups = sorted({group_digest for _, _, group_digest in accepted})
    if len(distinct_groups) < 2:
        raise ValueError(
            "At least two distinct conversation groups are required to create "
            "leakage-safe train and validation splits"
        )

    split_by_group = {
        group_digest: (
            "validation"
            if int(group_digest[:8], 16) % 100 < validation_percent
            else "train"
        )
        for group_digest in distinct_groups
    }
    if not any(split == "validation" for split in split_by_group.values()):
        split_by_group[distinct_groups[0]] = "validation"
    if not any(split == "train" for split in split_by_group.values()):
        split_by_group[distinct_groups[-1]] = "train"

    entries = [
        SFTEntry(offset, digest, group_digest, split_by_group[group_digest])
        for offset, digest, group_digest in accepted
    ]
    counts["rows_approved_unique"] = len(entries)
    counts["conversation_groups"] = len(distinct_groups)
    counts["train_examples"] = sum(x.split == "train" for x in entries)
    counts["validation_examples"] = sum(x.split == "validation" for x in entries)
    counts["train_groups"] = sum(
        split == "train" for split in split_by_group.values()
    )
    counts["validation_groups"] = sum(
        split == "validation" for split in split_by_group.values()
    )


    return SFTIndex(path, tuple(entries), dict(counts))

def _role_prefix_ids(tokenizer: JarvisTokenizer, role: str) -> list[int]:
    method = getattr(tokenizer, "role_prefix_ids", None)
    if callable(method):
        return list(method(role))
    return [tokenizer.id_for(f"<|{role}|>")]


def _chat_prefix_ids(tokenizer: JarvisTokenizer) -> list[int]:
    value = getattr(tokenizer, "chat_prefix_ids", None)
    if value is not None:
        return list(value)
    return [tokenizer.bos_id]


def _message_end_ids(tokenizer: JarvisTokenizer) -> list[int]:
    value = getattr(tokenizer, "message_end_ids", None)
    if value is not None:
        return list(value)
    return [tokenizer.id_for("<|end|>")]


def _supervised_suffix_ids(tokenizer: JarvisTokenizer) -> list[int]:
    value = getattr(tokenizer, "supervised_suffix_ids", None)
    if value is not None:
        return list(value)
    return [tokenizer.id_for("<|end|>"), tokenizer.eos_id]


def encode_sft_record(
    record: dict[str, Any],
    tokenizer: JarvisTokenizer,
    *,
    sequence_length: int,
) -> dict[str, Any]:
    """Encode chat history and supervise only the final assistant reply.

    The native Jarvis SentencePiece format is kept byte-for-byte compatible.
    Imported Qwen tokenizers use their native ChatML role and end-of-turn IDs.
    """
    if sequence_length < 8:
        raise ValueError("sequence_length must be at least 8")
    answer = record.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("SFT answer must be non-empty text")
    history = _validated_history(record)
    qwen_chat = getattr(tokenizer, "chat_style", "jarvis") == "qwen2"
    message_end_ids = _message_end_ids(tokenizer)
    user_end_ids = (
        list(getattr(tokenizer, "user_message_end_ids", message_end_ids))
        if qwen_chat
        else []
    )
    prefix_ids = _chat_prefix_ids(tokenizer)
    context_ids = list(prefix_ids)
    final_user_start = 0
    final_user_ids: list[int] = []
    final_user_prefix_ids: list[int] = []

    for index, message in enumerate(history):
        role = message["role"]
        role_ids = _role_prefix_ids(tokenizer, role)
        safe_content = escape_reserved_markers(message["content"])
        if qwen_chat:
            message_ids = tokenizer.encode(safe_content)
            turn_ids = [*role_ids, *message_ids]
            turn_ids.extend(user_end_ids if role == "user" else message_end_ids)
            turn_ids.extend(tokenizer.encode("\n"))
        else:
            message_ids = tokenizer.encode("\n" + safe_content + "\n")
            turn_ids = [*role_ids, *message_ids]
            if role == "assistant":
                turn_ids.extend(message_end_ids)

        if index == len(history) - 1:
            final_user_start = len(context_ids)
            final_user_prefix_ids = role_ids
            final_user_ids = turn_ids
        context_ids.extend(turn_ids)

    safe_answer = escape_reserved_markers(answer.strip())
    answer_ids = (
        tokenizer.encode(safe_answer)
        if qwen_chat
        else tokenizer.encode("\n" + safe_answer + "\n")
    )
    if not answer_ids:
        raise ValueError("SFT answer produced no tokens")

    assistant_prefix_ids = _role_prefix_ids(tokenizer, "assistant")
    suffix_ids = _supervised_suffix_ids(tokenizer)
    prompt_capacity = sequence_length + 1 - len(assistant_prefix_ids) - len(answer_ids) - len(suffix_ids)
    minimum_prompt_capacity = max(
        2, len(_role_prefix_ids(tokenizer, "user")) + 1
    )
    if prompt_capacity < minimum_prompt_capacity:
        raise ValueError(
            "Assistant answer is too long for this context; increase --sequence-length "
            "or remove this example"
        )

    truncated = len(context_ids) > prompt_capacity
    if truncated:
        if len(final_user_ids) >= prompt_capacity:
            # Keep the complete role prefix and the newest portion of the final user turn.
            prefix_budget = min(len(final_user_prefix_ids), prompt_capacity)
            body_budget = prompt_capacity - prefix_budget
            context_ids = (
                final_user_prefix_ids[:prefix_budget]
                + (final_user_ids[len(final_user_prefix_ids):][-body_budget:] if body_budget else [])
            )
        else:
            older_context = context_ids[:final_user_start]
            older_budget = prompt_capacity - len(final_user_ids)
            if older_budget <= 0:
                retained_older: list[int] = []
            elif (
                prefix_ids
                and older_context[:len(prefix_ids)] == prefix_ids
                and older_budget >= len(prefix_ids)
            ):
                retained_older = prefix_ids + older_context[-(older_budget - len(prefix_ids)):] if older_budget > len(prefix_ids) else list(prefix_ids)
            elif older_context and older_context[0] == tokenizer.bos_id and not qwen_chat:
                retained_older = [tokenizer.bos_id] + older_context[-(older_budget - 1):] if older_budget > 1 else [tokenizer.bos_id]
            else:
                retained_older = older_context[-older_budget:]
            context_ids = retained_older + final_user_ids

    all_ids = context_ids + assistant_prefix_ids + answer_ids + suffix_ids
    input_ids = all_ids[:-1]
    labels = all_ids[1:]
    labels[:len(context_ids)] = [IGNORE_INDEX] * len(context_ids)
    if len(input_ids) > sequence_length:
        raise RuntimeError("Internal SFT truncation error")
    if not any(value != IGNORE_INDEX for value in labels):
        raise RuntimeError("SFT sample has no supervised assistant targets")
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "prompt_truncated": truncated,
        "assistant_tokens": sum(value != IGNORE_INDEX for value in labels),
    }

class SFTConversationDataset(Dataset):
    def __init__(
        self,
        index: SFTIndex,
        tokenizer: JarvisTokenizer,
        *,
        sequence_length: int,
        split: str,
    ) -> None:
        if split not in {"train", "validation"}:
            raise ValueError("split must be train or validation")
        self.path = index.path
        self.tokenizer = tokenizer
        self.sequence_length = sequence_length
        self.entries: list[SFTEntry] = []
        self.dropped_long_answers = 0
        self.prompts_truncated = 0
        for entry in index.entries:
            if entry.split != split:
                continue
            record = self._read(entry.offset)
            try:
                encoded = encode_sft_record(record, tokenizer, sequence_length=sequence_length)
            except ValueError as error:
                if "Assistant answer is too long" not in str(error):
                    raise
                self.dropped_long_answers += 1
                continue
            self.entries.append(entry)
            self.prompts_truncated += int(encoded["prompt_truncated"])
        if not self.entries:
            raise ValueError(
                f"No usable {split} examples remain after length checks; increase context length"
            )

    def _read(self, offset: int) -> dict[str, Any]:
        with self.path.open("rb") as source:
            source.seek(offset)
            line = source.readline()
        try:
            record = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError(f"Unable to read SFT row at byte offset {offset}") from error
        if not isinstance(record, dict):
            raise ValueError(f"SFT row at byte offset {offset} is not an object")
        return record

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> dict[str, Any]:
        if not 0 <= index < len(self.entries):
            raise IndexError(index)
        record = self._read(self.entries[index].offset)
        return encode_sft_record(record, self.tokenizer, sequence_length=self.sequence_length)


def collate_sft_batch(
    examples: list[dict[str, Any]],
    *,
    pad_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not examples:
        raise ValueError("Cannot collate an empty SFT batch")
    maximum = max(len(item["input_ids"]) for item in examples)
    if maximum < 1:
        raise ValueError("SFT batch has empty inputs")
    inputs = torch.full((len(examples), maximum), pad_id, dtype=torch.long)
    labels = torch.full((len(examples), maximum), IGNORE_INDEX, dtype=torch.long)
    for row, item in enumerate(examples):
        if item["input_ids"].shape != item["labels"].shape:
            raise ValueError("SFT input and label shapes must match")
        length = len(item["input_ids"])
        inputs[row, :length] = item["input_ids"]
        labels[row, :length] = item["labels"]
    if not torch.any(labels != IGNORE_INDEX):
        raise ValueError("SFT batch contains no assistant targets")
    return inputs, labels


def evaluate_sft(
    model: JarvisLanguageModel,
    loader: DataLoader,
    *,
    device: torch.device,
    batches: int,
) -> tuple[float, int]:
    model.eval()
    weighted_loss = 0.0
    tokens_seen = 0
    with torch.inference_mode():
        for batch_index, (inputs, labels) in enumerate(loader):
            if batch_index >= batches:
                break
            labels = labels.to(device)
            count = int((labels != IGNORE_INDEX).sum().item())
            if not count:
                continue
            _, loss = model(inputs.to(device), labels)
            if loss is None or not math.isfinite(float(loss.item())):
                raise RuntimeError("SFT validation loss is not finite")
            weighted_loss += float(loss.item()) * count
            tokens_seen += count
    if not tokens_seen:
        raise RuntimeError("SFT validation has no assistant target tokens")
    return weighted_loss / tokens_seen, tokens_seen


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def train(args: argparse.Namespace) -> Path:
    if args.resume and args.base_checkpoint:
        raise ValueError("Use either --resume or --base-checkpoint, not both")
    if args.steps < 1 or args.sequence_length < 8:
        raise ValueError("steps must be positive and sequence_length must be at least 8")
    if args.batch_size < 1 or args.gradient_accumulation < 1:
        raise ValueError("batch_size and gradient_accumulation must be positive")
    if args.warmup_steps < 0 or args.warmup_steps >= args.steps:
        raise ValueError("warmup_steps must be in [0, steps)")
    if args.evaluate_every < 1 or args.validation_batches < 1 or args.cpu_threads < 1:
        raise ValueError("evaluation, validation and CPU thread settings must be positive")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if not math.isfinite(args.min_learning_rate) or not 0 <= args.min_learning_rate <= args.learning_rate:
        raise ValueError("min_learning_rate must be between zero and learning_rate")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        raise ValueError("weight_decay must be finite and non-negative")
    if not math.isfinite(args.gradient_clip) or args.gradient_clip <= 0:
        raise ValueError("gradient_clip must be finite and positive")
    if not math.isfinite(args.dropout) or not 0 <= args.dropout < 1:
        raise ValueError("dropout must be in [0, 1)")
    if args.early_stop_patience < 0 or not math.isfinite(args.minimum_improvement) or args.minimum_improvement < 0:
        raise ValueError("early_stop_patience and minimum_improvement must be non-negative")

    set_seed(args.seed)
    torch.set_num_threads(args.cpu_threads)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True

    data_path = Path(args.data)
    tokenizer_path = Path(args.tokenizer)
    data_hash_before = sha256_file(data_path)
    tokenizer = JarvisTokenizer(tokenizer_path)
    index = build_sft_index(data_path, validation_percent=args.validation_percent)
    train_data = SFTConversationDataset(
        index, tokenizer, sequence_length=args.sequence_length, split="train"
    )
    validation_data = SFTConversationDataset(
        index, tokenizer, sequence_length=args.sequence_length, split="validation"
    )
    collate = lambda batch: collate_sft_batch(batch, pad_id=tokenizer.pad_id)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True, num_workers=0,
        collate_fn=collate, generator=generator,
    )
    validation_loader = DataLoader(
        validation_data, batch_size=args.batch_size, shuffle=False, num_workers=0,
        collate_fn=collate,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_hash = sha256_file(data_path)
    if data_hash != data_hash_before:
        raise RuntimeError("SFT data changed while it was being indexed")
    tokenizer_hash = sha256_file(tokenizer_path)
    resume_payload: dict[str, Any] | None = None
    base_hash: str | None = None
    model_provenance: dict[str, Any] = {}

    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.is_file():
            raise FileNotFoundError(resume_path)
        resume_payload = torch.load(resume_path, map_location=device, weights_only=True)
        if resume_payload.get("format_version") != 2 or resume_payload.get("training_stage") != "assistant_sft":
            raise ValueError("Resume requires an assistant_sft checkpoint in format version 2")
        config = ModelConfig.from_dict(resume_payload["config"])
        checks = {
            "data_sha256": data_hash,
            "tokenizer_sha256": tokenizer_hash,
            "sequence_length": args.sequence_length,
            "validation_percent": args.validation_percent,
        }
        for key, expected in checks.items():
            if resume_payload.get(key) != expected:
                raise ValueError(f"Resume checkpoint {key} does not match current inputs")
        base_hash = resume_payload.get("base_checkpoint_sha256")
        saved_provenance = resume_payload.get("model_provenance", {})
        model_provenance = saved_provenance if isinstance(saved_provenance, dict) else {}
    elif args.base_checkpoint:
        base_path = Path(args.base_checkpoint)
        if not base_path.is_file():
            raise FileNotFoundError(base_path)
        base_payload = torch.load(base_path, map_location=device, weights_only=True)
        if base_payload.get("format_version") != 2:
            raise ValueError("Base checkpoint must use Jarvis format version 2")
        config = ModelConfig.from_dict(base_payload["config"])
        if base_payload.get("tokenizer_sha256") != tokenizer_hash:
            raise ValueError(
                "Base checkpoint must contain the matching tokenizer_sha256; "
                "rebuild the pretraining checkpoint with the current trainer"
            )
        base_hash = sha256_file(base_path)
        saved_provenance = base_payload.get("model_provenance", {})
        model_provenance = saved_provenance if isinstance(saved_provenance, dict) else {}
    else:
        config = ModelConfig(
            vocab_size=tokenizer.vocab_size,
            context_length=args.sequence_length,
            d_model=args.d_model,
            n_layers=args.layers,
            n_heads=args.heads,
            n_kv_heads=args.kv_heads,
            dropout=args.dropout,
        )
        config.validate()

    if config.vocab_size != tokenizer.vocab_size:
        raise ValueError("Tokenizer vocabulary does not match model checkpoint")
    if args.sequence_length > config.context_length:
        raise ValueError("sequence_length exceeds model context_length")

    model = JarvisLanguageModel(config).to(device)
    if resume_payload is not None:
        model.load_state_dict(resume_payload["model_state"])
    elif args.base_checkpoint:
        model.load_state_dict(base_payload["model_state"])

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )
    cuda_amp = device.type == "cuda"
    use_bfloat16 = cuda_amp and torch.cuda.is_bf16_supported()

    def autocast_context():
        if cuda_amp:
            return torch.autocast(
                "cuda", dtype=torch.bfloat16 if use_bfloat16 else torch.float16
            )
        return nullcontext()

    scaler = torch.amp.GradScaler("cuda", enabled=cuda_amp and not use_bfloat16)
    output = Path(args.output)
    best_path = output / "jarvis-best.pt"
    last_path = output / "jarvis-last.pt"
    metrics_path = output / "metrics.jsonl"
    summary_path = output / "training_summary.json"
    if resume_payload is None and any(
        p.exists() for p in (best_path, last_path, metrics_path, summary_path)
    ):
        raise FileExistsError(f"SFT output directory already contains artifacts: {output}")
    output.mkdir(parents=True, exist_ok=True)

    def make_checkpoint(step: int, best_step: int, best_loss: float) -> dict[str, Any]:
        return {
            "format_version": 2,
            "training_stage": "assistant_sft",
            "config": config.to_dict(),
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scaler_state": scaler.state_dict(),
            "step": step,
            "best_checkpoint_step": best_step,
            "best_validation": best_loss,
            "tokenizer_path": str(tokenizer_path.resolve()),
            "tokenizer_sha256": tokenizer_hash,
            "data_sha256": data_hash,
            "sequence_length": args.sequence_length,
            "validation_percent": args.validation_percent,
            "base_checkpoint_sha256": base_hash,
            "model_provenance": model_provenance,
        }

    if resume_payload is not None:
        optimizer.load_state_dict(resume_payload["optimizer_state"])
        if resume_payload.get("scaler_state"):
            scaler.load_state_dict(resume_payload["scaler_state"])
        start_step = int(resume_payload.get("step", 0))
        if start_step >= args.steps:
            raise ValueError(f"Checkpoint is at step {start_step}; increase --steps to resume")
        best_loss = float(resume_payload["best_validation"])
        best_step = int(resume_payload.get("best_checkpoint_step", start_step))
        if not best_path.exists():
            atomic_save(resume_payload, best_path)
        if not last_path.exists():
            atomic_save(resume_payload, last_path)
        metrics_mode = "a"
    else:
        start_step = 0
        best_loss, baseline_tokens = evaluate_sft(
            model, validation_loader, device=device, batches=args.validation_batches
        )
        best_step = 0
        baseline = make_checkpoint(0, 0, best_loss)
        atomic_save(baseline, best_path)
        atomic_save(baseline, last_path)
        metrics_mode = "w"

    print(
        f"stage=assistant_sft device={device} parameters={model.parameter_count():,} "
        f"train_examples={len(train_data)} validation_examples={len(validation_data)} "
        "loss_targets=assistant_only"
    )

    iterator = iter(train_loader)
    stale = 0
    started = time.monotonic()
    steps_completed = start_step
    with metrics_path.open(metrics_mode, encoding="utf-8") as metrics:
        if resume_payload is None:
            metrics.write(json.dumps({
                "event": "baseline", "step": 0, "validation_loss": best_loss,
                "validation_assistant_tokens": baseline_tokens,
            }) + "\n")
            metrics.flush()

        for step in range(start_step, args.steps):
            model.train()
            lr = learning_rate(
                step, args.steps, args.warmup_steps,
                args.learning_rate, args.min_learning_rate,
            )
            for group in optimizer.param_groups:
                group["lr"] = lr

            micro_batches: list[tuple[torch.Tensor, torch.Tensor]] = []
            token_total = 0
            for _ in range(args.gradient_accumulation):
                try:
                    batch = next(iterator)
                except StopIteration:
                    iterator = iter(train_loader)
                    batch = next(iterator)
                micro_batches.append(batch)
                token_total += int((batch[1] != IGNORE_INDEX).sum().item())
            if token_total < 1:
                raise RuntimeError("SFT training batch has no assistant target tokens")

            optimizer.zero_grad(set_to_none=True)
            loss_total = 0.0
            tokens_seen = 0
            for inputs, labels in micro_batches:
                inputs = inputs.to(device)
                labels = labels.to(device)
                target_count = int((labels != IGNORE_INDEX).sum().item())
                with autocast_context():
                    _, loss = model(inputs, labels)
                    if loss is None or not math.isfinite(float(loss.item())):
                        raise RuntimeError("SFT training loss is not finite")
                    scaled = loss * (target_count / token_total)
                if scaler.is_enabled():
                    scaler.scale(scaled).backward()
                else:
                    scaled.backward()
                loss_total += float(loss.detach().item()) * target_count
                tokens_seen += target_count

            if scaler.is_enabled():
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)
            if scaler.is_enabled():
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            steps_completed = step + 1

            if (step + 1) % args.evaluate_every == 0 or step == args.steps - 1:
                valid_loss, valid_tokens = evaluate_sft(
                    model, validation_loader, device=device,
                    batches=args.validation_batches,
                )
                train_loss = loss_total / tokens_seen
                elapsed = time.monotonic() - started
                print(
                    f"step={step + 1}/{args.steps} train_loss={train_loss:.4f} "
                    f"validation_loss={valid_loss:.4f} assistant_tokens={tokens_seen} "
                    f"lr={lr:.2e} elapsed={elapsed:.1f}s"
                )
                metrics.write(json.dumps({
                    "event": "train", "step": step + 1, "train_loss": train_loss,
                    "validation_loss": valid_loss, "learning_rate": lr,
                    "assistant_tokens": tokens_seen,
                    "validation_assistant_tokens": valid_tokens,
                    "elapsed_seconds": elapsed,
                }, ensure_ascii=False) + "\n")
                metrics.flush()

                improved = valid_loss < best_loss - args.minimum_improvement
                if improved:
                    best_loss = valid_loss
                    best_step = step + 1
                    stale = 0
                else:
                    stale += 1
                payload = make_checkpoint(step + 1, best_step, best_loss)
                atomic_save(payload, last_path)
                if improved:
                    atomic_save(payload, best_path)
                if args.early_stop_patience and stale >= args.early_stop_patience:
                    print("Early stopping: assistant-only validation loss did not improve.")
                    break

    if not best_path.is_file() or not last_path.is_file():
        raise RuntimeError("SFT ended without best and latest checkpoints")
    summary = {
        "training_stage": "assistant_sft",
        "checkpoint": str(best_path),
        "latest_checkpoint": str(last_path),
        "best_validation_loss": best_loss,
        "best_checkpoint_step": best_step,
        "steps_requested": args.steps,
        "steps_completed": steps_completed,
        "parameters": model.parameter_count(),
        "device": str(device),
        "data_sha256": data_hash,
        "tokenizer_sha256": tokenizer_hash,
        "base_checkpoint_sha256": base_hash,
        "model_provenance": model_provenance,
        "sequence_length": args.sequence_length,
        "validation_percent": args.validation_percent,
        "index_counts": index.counts,
        "train_examples": len(train_data),
        "validation_examples": len(validation_data),
        "train_dropped_long_answers": train_data.dropped_long_answers,
        "validation_dropped_long_answers": validation_data.dropped_long_answers,
        "train_prompts_truncated": train_data.prompts_truncated,
        "validation_prompts_truncated": validation_data.prompts_truncated,
        "metrics_file": str(metrics_path),
    }
    _atomic_json(output / "training_summary.json", summary)
    return best_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Assistant-only supervised fine-tuning for Jarvis")
    parser.add_argument("--data", required=True, help="Reviewed prompt/answer JSONL")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--base-checkpoint", default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--sequence-length", type=int, default=512)
    parser.add_argument("--validation-percent", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation", type=int, default=4)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--kv-heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--min-learning-rate", type=float, default=5e-6)
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--evaluate-every", type=int, default=50)
    parser.add_argument("--validation-batches", type=int, default=16)
    parser.add_argument("--early-stop-patience", type=int, default=5)
    parser.add_argument("--minimum-improvement", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--cpu-threads", type=int, default=4)
    return parser


def main() -> None:
    train(build_parser().parse_args())


if __name__ == "__main__":
    main()
