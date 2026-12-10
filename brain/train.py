"""Deterministic, resumable next-token pretraining for JarvisLanguageModel."""
from __future__ import annotations

import argparse
import bisect
import json
import math
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .model import JarvisLanguageModel, ModelConfig
from .tokenizer import JarvisTokenizer


class TokenBlockDataset(Dataset):
    """Memory-mapped next-token windows with optional assistant-only loss masking."""

    def __init__(
        self,
        path: str | Path,
        sequence_length: int,
        samples_per_epoch: int | None = None,
        *,
        random_sampling: bool = True,
        assistant_only_loss: bool = False,
        tokenizer: JarvisTokenizer | None = None,
    ) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"Token file not found: {self.path}")
        if sequence_length < 2:
            raise ValueError("sequence_length must be >= 2")
        file_size = self.path.stat().st_size
        if file_size == 0 or file_size % np.dtype(np.uint32).itemsize:
            raise ValueError(f"Token file {self.path} must contain a non-empty uint32 stream")
        self.tokens = np.memmap(self.path, mode="r", dtype=np.uint32)
        if len(self.tokens) <= sequence_length:
            raise ValueError(
                f"Token file {self.path} contains {len(self.tokens)} tokens; "
                f"at least {sequence_length + 1} are required"
            )
        if samples_per_epoch is not None and samples_per_epoch < 1:
            raise ValueError("samples_per_epoch must be positive")

        self.sequence_length = sequence_length
        self.random_sampling = random_sampling
        self.assistant_only_loss = assistant_only_loss
        natural_length = max(1, (len(self.tokens) - 1) // sequence_length)
        self.samples_per_epoch = (
            samples_per_epoch if samples_per_epoch is not None else natural_length
        )

        self._supervised_spans: list[tuple[int, int]] = []
        self._span_ends: list[int] = []
        self._span_prefix_ends: list[int] = []
        self._supervised_token_count = 0
        if assistant_only_loss:
            if tokenizer is None:
                raise ValueError("assistant_only_loss requires the matching tokenizer")
            self._index_supervised_spans(tokenizer)

    def _index_supervised_spans(self, tokenizer: JarvisTokenizer) -> None:
        """Index answer-token ranges without allocating a mask for the whole corpus.

        Plain-text documents remain fully supervised. Chat documents supervise only
        assistant content and its <|end|> marker; system/user prompts are context only.
        The input token file is scanned in bounded NumPy chunks, so memory use does not
        grow with the corpus size.
        """
        marker_map = {
            int(tokenizer.bos_id): "bos",
            int(tokenizer.eos_id): "eos",
            tokenizer.id_for("<|system|>"): "system",
            tokenizer.id_for("<|user|>"): "user",
            tokenizer.id_for("<|assistant|>"): "assistant",
            tokenizer.id_for("<|end|>"): "end",
        }
        if len(marker_map) != 6:
            raise ValueError("Tokenizer control-token IDs must be distinct")
        marker_values = np.asarray(list(marker_map), dtype=np.uint32)

        document_start = 0
        document_open = False
        document_has_chat_roles = False
        document_answer_spans: list[tuple[int, int]] = []
        assistant_start: int | None = None

        def finish_document(end_exclusive: int) -> None:
            nonlocal assistant_start
            if assistant_start is not None:
                if assistant_start < end_exclusive:
                    document_answer_spans.append((assistant_start, end_exclusive))
                assistant_start = None

            if document_has_chat_roles:
                spans = document_answer_spans
            else:
                # The BOS token is context, while the EOS token is a valid target.
                plain_start = min(document_start + 1, end_exclusive)
                spans = [(plain_start, end_exclusive)]

            self._supervised_spans.extend(
                (start, end) for start, end in spans if start < end
            )

        chunk_size = 1_000_000
        for offset in range(0, len(self.tokens), chunk_size):
            chunk = np.asarray(
                self.tokens[offset : offset + chunk_size],
                dtype=np.uint32,
            )
            marker_positions = np.flatnonzero(np.isin(chunk, marker_values))
            for relative_position in marker_positions:
                position = offset + int(relative_position)
                marker = marker_map[int(chunk[relative_position])]

                if marker == "bos":
                    if document_open:
                        finish_document(position)
                    document_start = position
                    document_open = True
                    document_has_chat_roles = False
                    document_answer_spans = []
                    assistant_start = None
                elif marker in {"system", "user"}:
                    document_has_chat_roles = True
                    if assistant_start is not None:
                        if assistant_start < position:
                            document_answer_spans.append((assistant_start, position))
                        assistant_start = None
                elif marker == "assistant":
                    document_has_chat_roles = True
                    if assistant_start is not None and assistant_start < position:
                        document_answer_spans.append((assistant_start, position))
                    assistant_start = position + 1
                elif marker == "end":
                    if assistant_start is not None:
                        if assistant_start < position + 1:
                            document_answer_spans.append((assistant_start, position + 1))
                        assistant_start = None
                elif marker == "eos":
                    if not document_open:
                        document_start = 0
                        document_open = True
                    finish_document(position + 1)
                    document_open = False
                    document_has_chat_roles = False
                    document_answer_spans = []
                    assistant_start = None

        if document_open:
            finish_document(len(self.tokens))

        if not self._supervised_spans:
            raise ValueError(
                "assistant_only_loss found no supervised assistant or plain-text tokens"
            )

        cumulative = 0
        for start, end in self._supervised_spans:
            cumulative += end - start
            self._span_ends.append(end)
            self._span_prefix_ends.append(cumulative)
        self._supervised_token_count = cumulative

    def _choose_window_start(self, index: int, last_start: int) -> int:
        if self.random_sampling:
            target_ordinal = random.randrange(self._supervised_token_count)
        else:
            target_ordinal = (index * self.sequence_length) % self._supervised_token_count

        span_index = bisect.bisect_right(self._span_prefix_ends, target_ordinal)
        previous_total = (
            self._span_prefix_ends[span_index - 1] if span_index > 0 else 0
        )
        span_start, _ = self._supervised_spans[span_index]
        target_position = span_start + target_ordinal - previous_total

        lowest_start = max(0, target_position - self.sequence_length)
        highest_start = min(target_position - 1, last_start)
        if lowest_start > highest_start:
            raise RuntimeError("Could not place a supervised target inside the training window")

        if self.random_sampling:
            return random.randint(lowest_start, highest_start)

        centered_start = target_position - self.sequence_length // 2
        return min(max(centered_start, lowest_start), highest_start)

    def _mask_non_assistant_targets(self, targets: np.ndarray, start: int) -> None:
        target_begin = start + 1
        target_end = start + self.sequence_length + 1
        target_mask = np.zeros(self.sequence_length, dtype=np.bool_)

        first_span = bisect.bisect_right(self._span_ends, target_begin)
        for span_index in range(first_span, len(self._supervised_spans)):
            span_start, span_end = self._supervised_spans[span_index]
            if span_start >= target_end:
                break
            overlap_start = max(span_start, target_begin)
            overlap_end = min(span_end, target_end)
            if overlap_start < overlap_end:
                target_mask[
                    overlap_start - target_begin : overlap_end - target_begin
                ] = True

        if not target_mask.any():
            raise RuntimeError("A sampled training window contains no supervised targets")
        targets[~target_mask] = -100

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if not 0 <= index < len(self):
            raise IndexError(index)
        last_start = len(self.tokens) - self.sequence_length - 1
        if self.assistant_only_loss:
            start = self._choose_window_start(index, last_start)
        elif self.random_sampling:
            start = random.randint(0, last_start)
        else:
            start = min(index * self.sequence_length, last_start)

        x = np.asarray(
            self.tokens[start : start + self.sequence_length], dtype=np.int64
        ).copy()
        y = np.asarray(
            self.tokens[start + 1 : start + self.sequence_length + 1],
            dtype=np.int64,
        ).copy()
        if self.assistant_only_loss:
            self._mask_non_assistant_targets(y, start)
        return torch.from_numpy(x), torch.from_numpy(y)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(
    model: JarvisLanguageModel,
    loader: DataLoader,
    *,
    device: torch.device,
    batches: int,
) -> float:
    model.eval()
    losses: list[float] = []
    with torch.inference_mode():
        for batch_index, (x, y) in enumerate(loader):
            if batch_index >= batches:
                break
            _, loss = model(x.to(device), y.to(device))
            if loss is not None:
                losses.append(float(loss.item()))
    if not losses:
        raise RuntimeError("Validation produced no loss values")
    result = sum(losses) / len(losses)
    if not math.isfinite(result):
        raise RuntimeError("Validation loss is not finite")
    return result


def learning_rate(
    step: int,
    total_steps: int,
    warmup_steps: int,
    base_lr: float,
    min_lr: float,
) -> float:
    if total_steps < 1 or step < 0:
        raise ValueError("step must be non-negative and total_steps must be positive")
    if warmup_steps < 0 or warmup_steps >= total_steps:
        raise ValueError("warmup_steps must be in [0, total_steps)")
    if (
        not math.isfinite(base_lr)
        or not math.isfinite(min_lr)
        or base_lr <= 0
        or min_lr < 0
        or min_lr > base_lr
    ):
        raise ValueError("learning rates must satisfy 0 <= min_lr <= base_lr and base_lr > 0")
    if total_steps == 1:
        return base_lr
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    decay_steps = max(1, total_steps - warmup_steps)
    progress = 1.0 if decay_steps == 1 else (step - warmup_steps) / (decay_steps - 1)
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + cosine * (base_lr - min_lr)


def atomic_save(checkpoint: dict, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    try:
        torch.save(checkpoint, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def train(args: argparse.Namespace) -> Path:
    set_seed(args.seed)
    torch.set_num_threads(max(1, args.cpu_threads))
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    tokenizer = JarvisTokenizer(args.tokenizer)
    assistant_only_loss = bool(getattr(args, "assistant_only_loss", False))
    train_dataset = TokenBlockDataset(
        args.train_tokens,
        args.sequence_length,
        assistant_only_loss=assistant_only_loss,
        tokenizer=tokenizer if assistant_only_loss else None,
    )
    validation_dataset = TokenBlockDataset(
        args.validation_tokens,
        args.sequence_length,
        random_sampling=False,
        assistant_only_loss=assistant_only_loss,
        tokenizer=tokenizer if assistant_only_loss else None,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=True,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )
    if len(train_loader) == 0:
        raise ValueError("The training partition must contain at least one full batch")
    if len(validation_loader) == 0:
        raise ValueError("The validation partition must contain at least one evaluation window")

    config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        context_length=args.sequence_length,
        d_model=args.d_model,
        n_layers=args.layers,
        n_heads=args.heads,
        n_kv_heads=args.kv_heads,
        dropout=args.dropout,
        n_experts=getattr(args, "experts", 1),
        experts_per_token=getattr(args, "experts_per_token", 1),
        moe_every_n_layers=getattr(args, "moe_every_n_layers", 1),
        router_aux_loss_coef=getattr(args, "router_aux_loss_coef", 0.01),
    )
    config.validate()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = JarvisLanguageModel(config).to(device)
    model.gradient_checkpointing = bool(getattr(args, "activation_checkpointing", False))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        betas=(0.9, 0.95),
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

    best_path = output / "jarvis-best.pt"
    last_path = output / "jarvis-last.pt"
    metrics_path = output / "metrics.jsonl"
    if args.resume is None and any(
        path.exists() for path in (best_path, last_path, metrics_path)
    ):
        raise FileExistsError(
            f"Training output already contains artifacts: {output}. "
            "Choose a new directory or explicitly resume from a checkpoint."
        )

    start_step = 0
    best_validation = float("inf")
    best_checkpoint_step = 0
    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        checkpoint = torch.load(resume_path, map_location=device, weights_only=True)
        if checkpoint.get("format_version") != 2:
            raise ValueError("Unsupported checkpoint format")
        saved_config = ModelConfig.from_dict(checkpoint.get("config", {})).to_dict()
        if saved_config != config.to_dict():
            raise ValueError("Checkpoint architecture does not match the requested configuration")
        saved_assistant_only_loss = bool(checkpoint.get("assistant_only_loss", False))
        if saved_assistant_only_loss != assistant_only_loss:
            raise ValueError(
                "Checkpoint training objective does not match --assistant-only-loss"
            )
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        if checkpoint.get("scaler_state"):
            scaler.load_state_dict(checkpoint["scaler_state"])
        start_step = int(checkpoint.get("step", 0))
        if start_step >= args.steps:
            raise ValueError(
                f"Resume checkpoint is already at step {start_step}; requested total is {args.steps}. "
                "Increase --steps to continue."
            )
        best_validation = float(checkpoint.get("best_validation", float("inf")))
        best_checkpoint_step = int(checkpoint.get("best_checkpoint_step", start_step))

    if args.resume and not best_path.exists():
        resumed_validation = evaluate(
            model,
            validation_loader,
            device=device,
            batches=args.validation_batches,
        )
        best_validation = resumed_validation
        best_checkpoint_step = start_step
        initial_checkpoint = {
            "format_version": 2,
            "config": config.to_dict(),
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scaler_state": scaler.state_dict(),
            "step": start_step,
            "best_checkpoint_step": best_checkpoint_step,
            "best_validation": best_validation,
            "assistant_only_loss": assistant_only_loss,
            "tokenizer_path": str(Path(args.tokenizer).resolve()),
        }
        atomic_save(initial_checkpoint, best_path)
        atomic_save(initial_checkpoint, last_path)

    print(
        f"device={device} parameters={model.parameter_count():,} "
        f"vocab={config.vocab_size} context={config.context_length}"
    )
    iterator = iter(train_loader)
    stale_evaluations = 0
    started = time.monotonic()
    steps_completed = start_step

    with metrics_path.open("a", encoding="utf-8") as metrics_file:
        for step in range(start_step, args.steps):
            model.train()
            current_lr = learning_rate(
                step,
                args.steps,
                args.warmup_steps,
                args.learning_rate,
                args.min_learning_rate,
            )
            for group in optimizer.param_groups:
                group["lr"] = current_lr
            optimizer.zero_grad(set_to_none=True)
            accumulated_loss = 0.0

            for _ in range(args.gradient_accumulation):
                try:
                    x, y = next(iterator)
                except StopIteration:
                    iterator = iter(train_loader)
                    x, y = next(iterator)
                x = x.to(device)
                y = y.to(device)

                with autocast_context():
                    _, loss = model(x, y)
                    if loss is None:
                        raise RuntimeError("Training loss was not calculated")
                    scaled_loss = loss / args.gradient_accumulation

                if scaler.is_enabled():
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()
                accumulated_loss += float(loss.detach().item())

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
                validation_loss = evaluate(
                    model,
                    validation_loader,
                    device=device,
                    batches=args.validation_batches,
                )
                train_loss = accumulated_loss / args.gradient_accumulation
                elapsed = time.monotonic() - started
                print(
                    f"step={step + 1}/{args.steps} train_loss={train_loss:.4f} "
                    f"validation_loss={validation_loss:.4f} "
                    f"lr={current_lr:.2e} elapsed={elapsed:.1f}s"
                )
                metrics_file.write(
                    json.dumps(
                        {
                            "step": step + 1,
                            "train_loss": train_loss,
                            "validation_loss": validation_loss,
                            "learning_rate": current_lr,
                            "elapsed_seconds": elapsed,
                        }
                    )
                    + "\n"
                )
                metrics_file.flush()

                improved = validation_loss < best_validation - args.minimum_improvement
                if improved:
                    best_validation = validation_loss
                    best_checkpoint_step = step + 1
                    stale_evaluations = 0
                else:
                    stale_evaluations += 1

                payload = {
                    "format_version": 2,
                    "config": config.to_dict(),
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "scaler_state": scaler.state_dict(),
                    "step": step + 1,
                    "best_checkpoint_step": best_checkpoint_step,
                    "best_validation": best_validation,
                    "assistant_only_loss": assistant_only_loss,
                    "tokenizer_path": str(Path(args.tokenizer).resolve()),
                }
                atomic_save(payload, last_path)
                if improved:
                    atomic_save(payload, best_path)

                if (
                    args.early_stop_patience > 0
                    and stale_evaluations >= args.early_stop_patience
                ):
                    print("Early stopping: validation loss did not improve.")
                    break

    if not best_path.exists():
        raise RuntimeError("Training ended without producing a validated checkpoint")

    summary = {
        "checkpoint": str(best_path),
        "latest_checkpoint": str(last_path),
        "best_validation_loss": best_validation,
        "parameters": model.parameter_count(),
        "architecture": model.architecture_summary(),
        "activation_checkpointing": model.gradient_checkpointing,
        "assistant_only_loss": assistant_only_loss,
        "steps_requested": args.steps,
        "steps_completed": steps_completed,
        "best_checkpoint_step": best_checkpoint_step,
        "metrics_file": str(metrics_path),
        "device": str(device),
    }
    (output / "training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return best_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train Jarvis's independently implemented decoder-only model"
    )
    parser.add_argument("--train-tokens", required=True)
    parser.add_argument("--validation-tokens", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=1_000)
    parser.add_argument("--sequence-length", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation", type=int, default=8)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--kv-heads", type=int, default=4)
    parser.add_argument("--experts", type=int, default=1)
    parser.add_argument("--experts-per-token", type=int, default=1)
    parser.add_argument("--moe-every-n-layers", type=int, default=1)
    parser.add_argument("--router-aux-loss-coef", type=float, default=0.01)
    parser.add_argument("--activation-checkpointing", action="store_true")
    parser.add_argument(
        "--assistant-only-loss",
        action="store_true",
        help="For chat records, calculate loss only on assistant answers and end markers.",
    )
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--min-learning-rate", type=float, default=3e-5)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--evaluate-every", type=int, default=100)
    parser.add_argument("--validation-batches", type=int, default=16)
    parser.add_argument("--early-stop-patience", type=int, default=5)
    parser.add_argument("--minimum-improvement", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--resume", default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    positive_values = {
        "steps": args.steps,
        "sequence-length": args.sequence_length,
        "batch-size": args.batch_size,
        "gradient-accumulation": args.gradient_accumulation,
        "layers": args.layers,
        "heads": args.heads,
        "kv-heads": args.kv_heads,
        "experts": args.experts,
        "experts-per-token": args.experts_per_token,
        "moe-every-n-layers": args.moe_every_n_layers,
        "evaluate-every": args.evaluate_every,
        "validation-batches": args.validation_batches,
        "cpu-threads": args.cpu_threads,
    }
    invalid = [name for name, value in positive_values.items() if value < 1]
    if invalid:
        raise SystemExit("These arguments must be positive: " + ", ".join(invalid))
    if args.warmup_steps < 0 or args.warmup_steps >= args.steps or args.early_stop_patience < 0:
        raise SystemExit(
            "warmup-steps must be in [0, steps), and early-stop-patience cannot be negative"
        )
    if args.learning_rate <= 0 or not 0 <= args.min_learning_rate <= args.learning_rate:
        raise SystemExit("learning rates must satisfy 0 <= min <= base")
    if not 0 <= args.dropout < 1:
        raise SystemExit("dropout must be in [0, 1)")
    if args.experts_per_token > args.experts:
        raise SystemExit("--experts-per-token cannot exceed --experts")
    if args.router_aux_loss_coef < 0 or not math.isfinite(args.router_aux_loss_coef):
        raise SystemExit("--router-aux-loss-coef must be finite and non-negative")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        raise SystemExit("weight-decay must be finite and non-negative")
    if not math.isfinite(args.gradient_clip) or args.gradient_clip <= 0:
        raise SystemExit("gradient-clip must be finite and positive")
    if not math.isfinite(args.minimum_improvement) or args.minimum_improvement < 0:
        raise SystemExit("minimum-improvement must be finite and non-negative")
    train(args)


if __name__ == "__main__":
    main()
