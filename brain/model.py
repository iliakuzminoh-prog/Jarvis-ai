"""Jarvis decoder-only Transformer model.

This module defines an independently trainable language model. It does not
contain pretrained weights; all parameters are initialized locally.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    context_length: int = 1024
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    n_kv_heads: int = 4
    dropout: float = 0.0
    norm_eps: float = 1e-5
    rope_theta: float = 10_000.0

    def validate(self) -> None:
        if self.vocab_size < 16:
            raise ValueError("vocab_size must be at least 16")
        if self.context_length < 8:
            raise ValueError("context_length must be at least 8")
        if self.n_layers < 1 or self.n_heads < 1:
            raise ValueError("n_layers and n_heads must be positive")
        if self.d_model < 32 or self.d_model % self.n_heads:
            raise ValueError("d_model must be >= 32 and divisible by n_heads")
        head_dim = self.d_model // self.n_heads
        if head_dim % 2:
            raise ValueError("head dimension must be even for rotary embeddings")
        if not 1 <= self.n_kv_heads <= self.n_heads:
            raise ValueError("n_kv_heads must be between 1 and n_heads")
        if self.n_heads % self.n_kv_heads:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if not math.isfinite(self.norm_eps) or self.norm_eps <= 0:
            raise ValueError("norm_eps must be finite and positive")
        if not math.isfinite(self.rope_theta) or self.rope_theta <= 0:
            raise ValueError("rope_theta must be finite and positive")

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "ModelConfig":
        config = cls(**values)
        config.validate()
        return config

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        normalized = x * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normalized.to(dtype=x.dtype) * self.weight


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, theta: float) -> None:
        super().__init__()
        if head_dim % 2:
            raise ValueError("head_dim must be even")
        indices = torch.arange(0, head_dim, 2, dtype=torch.float32)
        inverse = 1.0 / (theta ** (indices / head_dim))
        self.register_buffer("inverse_frequencies", inverse, persistent=False)

    def forward(
        self,
        sequence_length: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
        start_position: int = 0,
    ) -> tuple[Tensor, Tensor]:
        if sequence_length < 1 or start_position < 0:
            raise ValueError("Rotary positions must be non-negative and sequence length positive")
        positions = torch.arange(
            start_position,
            start_position + sequence_length,
            device=device,
            dtype=torch.float32,
        )
        angles = torch.outer(positions, self.inverse_frequencies.to(device=device))
        return (
            angles.cos()[None, None, :, :].to(dtype=dtype),
            angles.sin()[None, None, :, :].to(dtype=dtype),
        )


def apply_rotary(x: Tensor, cosine: Tensor, sine: Tensor) -> Tensor:
    even = x[..., 0::2]
    odd = x[..., 1::2]
    rotated = torch.stack(
        (even * cosine - odd * sine, even * sine + odd * cosine), dim=-1
    )
    return rotated.flatten(-2)


class GroupedQueryAttention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.d_model // config.n_heads
        self.dropout = config.dropout
        self.query = nn.Linear(config.d_model, config.n_heads * self.head_dim, bias=False)
        self.key = nn.Linear(config.d_model, config.n_kv_heads * self.head_dim, bias=False)
        self.value = nn.Linear(config.d_model, config.n_kv_heads * self.head_dim, bias=False)
        self.output = nn.Linear(config.d_model, config.d_model, bias=False)
        self.residual_dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: Tensor,
        cosine: Tensor,
        sine: Tensor,
        *,
        past_key_value: tuple[Tensor, Tensor] | None = None,
        use_cache: bool = False,
    ) -> Tensor | tuple[Tensor, tuple[Tensor, Tensor]]:
        batch, sequence, width = x.shape
        q = self.query(x).view(batch, sequence, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.key(x).view(batch, sequence, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.value(x).view(batch, sequence, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = apply_rotary(q, cosine, sine)
        k = apply_rotary(k, cosine, sine)

        if past_key_value is not None:
            if not use_cache:
                raise ValueError("past_key_value requires use_cache=True")
            if sequence != 1:
                raise ValueError("Cached decoding currently accepts exactly one new token")
            past_key, past_value = past_key_value
            expected = (batch, self.n_kv_heads, self.head_dim)
            if (
                past_key.ndim != 4
                or past_value.shape != past_key.shape
                or (past_key.shape[0], past_key.shape[1], past_key.shape[3]) != expected
            ):
                raise ValueError("Cached key/value tensors have an incompatible shape")
            if past_key.device != k.device or past_value.device != v.device:
                raise ValueError("Cached key/value tensors must be on the model device")
            if past_key.dtype != k.dtype or past_value.dtype != v.dtype:
                raise ValueError("Cached key/value tensors must match the model dtype")
            key_cache = torch.cat((past_key, k), dim=-2)
            value_cache = torch.cat((past_value, v), dim=-2)
        else:
            key_cache = k
            value_cache = v

        attention_key = key_cache
        attention_value = value_cache
        if self.n_kv_heads != self.n_heads:
            repeats = self.n_heads // self.n_kv_heads
            attention_key = attention_key.repeat_interleave(repeats, dim=1)
            attention_value = attention_value.repeat_interleave(repeats, dim=1)

        attended = F.scaled_dot_product_attention(
            q,
            attention_key,
            attention_value,
            dropout_p=self.dropout if self.training else 0.0,
            # Cached decode has one query; every cached key is in its causal past.
            is_causal=past_key_value is None,
        )
        attended = attended.transpose(1, 2).contiguous().view(batch, sequence, width)
        output = self.residual_dropout(self.output(attended))
        if use_cache:
            return output, (key_cache, value_cache)
        return output


class SwiGLU(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        hidden = int((8 * config.d_model) / 3)
        hidden = ((hidden + 63) // 64) * 64
        self.gate_up = nn.Linear(config.d_model, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, config.d_model, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: Tensor) -> Tensor:
        gate, value = self.gate_up(x).chunk(2, dim=-1)
        return self.dropout(self.down(F.silu(gate) * value))


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attention_norm = RMSNorm(config.d_model, config.norm_eps)
        self.attention = GroupedQueryAttention(config)
        self.feed_forward_norm = RMSNorm(config.d_model, config.norm_eps)
        self.feed_forward = SwiGLU(config)

    def forward(self, x: Tensor, cosine: Tensor, sine: Tensor) -> Tensor:
        x = x + self.attention(self.attention_norm(x), cosine, sine)
        return x + self.feed_forward(self.feed_forward_norm(x))

    def forward_with_cache(
        self,
        x: Tensor,
        cosine: Tensor,
        sine: Tensor,
        past_key_value: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        attention_result = self.attention(
            self.attention_norm(x),
            cosine,
            sine,
            past_key_value=past_key_value,
            use_cache=True,
        )
        if not isinstance(attention_result, tuple):
            raise RuntimeError("Attention did not return its requested key/value cache")
        attention_output, present = attention_result
        x = x + attention_output
        x = x + self.feed_forward(self.feed_forward_norm(x))
        return x, present


class JarvisLanguageModel(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.rotary = RotaryEmbedding(config.d_model // config.n_heads, config.rope_theta)
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layers)]
        )
        self.final_norm = RMSNorm(config.d_model, config.norm_eps)
        self.language_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.language_head.weight = self.token_embedding.weight
        self.apply(self._initialize_weights)

    @staticmethod
    def _initialize_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self, token_ids: Tensor, targets: Tensor | None = None
    ) -> tuple[Tensor, Tensor | None]:
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape [batch, sequence]")
        _, sequence = token_ids.shape
        if sequence < 1 or sequence > self.config.context_length:
            raise ValueError("sequence length is outside the configured context window")

        x = self.embedding_dropout(self.token_embedding(token_ids))
        cosine, sine = self.rotary(sequence, device=x.device, dtype=x.dtype)
        for block in self.blocks:
            x = block(x, cosine, sine)
        logits = self.language_head(self.final_norm(x))

        loss = None
        if targets is not None:
            if targets.shape != token_ids.shape:
                raise ValueError("targets must have the same shape as token_ids")
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), targets.reshape(-1)
            )
        return logits, loss

    @torch.inference_mode()
    def forward_with_cache(
        self,
        token_ids: Tensor,
        past_key_values: tuple[tuple[Tensor, Tensor], ...] | None = None,
    ) -> tuple[Tensor, tuple[tuple[Tensor, Tensor], ...]]:
        """Run a prefill or one-token decode step and return per-layer KV caches."""
        if self.training:
            raise RuntimeError("forward_with_cache requires model.eval()")
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape [batch, sequence]")
        batch, sequence = token_ids.shape
        if sequence < 1:
            raise ValueError("token_ids cannot have an empty sequence")

        if past_key_values is None:
            past_length = 0
        else:
            if len(past_key_values) != len(self.blocks):
                raise ValueError("The number of cached layers does not match the model")
            if sequence != 1:
                raise ValueError("Cached decoding currently accepts exactly one new token")
            first_key, first_value = past_key_values[0]
            if first_key.ndim != 4 or first_value.shape != first_key.shape:
                raise ValueError("Cached key/value tensors have an incompatible shape")
            past_length = first_key.shape[-2]
            if past_length < 1:
                raise ValueError("Cached context cannot be empty")
            for key, value in past_key_values:
                if key.ndim != 4 or value.shape != key.shape or key.shape[-2] != past_length:
                    raise ValueError("All cached layers must have matching sequence lengths")
                if key.shape[0] != batch:
                    raise ValueError("Cached batch size does not match token_ids")
        if past_length + sequence > self.config.context_length:
            raise ValueError("Cached context exceeds the configured context window")

        x = self.embedding_dropout(self.token_embedding(token_ids))
        cosine, sine = self.rotary(
            sequence,
            device=x.device,
            dtype=x.dtype,
            start_position=past_length,
        )
        present_key_values: list[tuple[Tensor, Tensor]] = []
        for index, block in enumerate(self.blocks):
            past = None if past_key_values is None else past_key_values[index]
            x, present = block.forward_with_cache(x, cosine, sine, past)
            present_key_values.append(present)
        logits = self.language_head(self.final_norm(x))
        return logits, tuple(present_key_values)

    @torch.inference_mode()
    def generate(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int = 128,
        temperature: float = 0.8,
        top_k: int = 50,
        top_p: float = 0.92,
        eos_id: int | None = None,
    ) -> list[int]:
        if not prompt_ids:
            raise ValueError("prompt_ids cannot be empty")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens cannot be negative")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        if not math.isfinite(top_p) or not 0.0 < top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        if top_k < 0:
            raise ValueError("top_k cannot be negative")
        if any(token < 0 or token >= self.config.vocab_size for token in prompt_ids):
            raise ValueError("prompt contains a token outside the vocabulary")
        if eos_id is not None and not 0 <= eos_id < self.config.vocab_size:
            raise ValueError("eos_id is outside the vocabulary")
        if max_new_tokens == 0:
            return list(prompt_ids)

        was_training = self.training
        self.eval()
        try:
            device = next(self.parameters()).device
            generated = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0)
            context_ids = prompt_ids[-self.config.context_length:]
            context = torch.tensor(context_ids, dtype=torch.long, device=device).unsqueeze(0)
            logits, past_key_values = self.forward_with_cache(context)

            for step in range(max_new_tokens):
                next_logits = logits[:, -1, :] / temperature

                if 0 < top_k < next_logits.size(-1):
                    cutoff = torch.topk(next_logits, top_k, dim=-1).values[:, -1, None]
                    next_logits = next_logits.masked_fill(next_logits < cutoff, float("-inf"))

                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(
                        next_logits, descending=True, dim=-1
                    )
                    cumulative = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
                    remove = cumulative > top_p
                    remove[:, 1:] = remove[:, :-1].clone()
                    remove[:, 0] = False
                    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
                    filtered = torch.full_like(next_logits, float("-inf"))
                    filtered.scatter_(1, sorted_indices, sorted_logits)
                    next_logits = filtered

                probabilities = torch.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probabilities, num_samples=1)
                generated = torch.cat((generated, next_token), dim=1)
                if eos_id is not None and int(next_token.item()) == eos_id:
                    break
                if step + 1 == max_new_tokens:
                    break

                context_ids.append(int(next_token.item()))
                if len(context_ids) > self.config.context_length:
                    context_ids = context_ids[-self.config.context_length:]
                    context = torch.tensor(
                        context_ids, dtype=torch.long, device=device
                    ).unsqueeze(0)
                    logits, past_key_values = self.forward_with_cache(context)
                else:
                    logits, past_key_values = self.forward_with_cache(
                        next_token, past_key_values
                    )
            return generated[0].tolist()
        finally:
            if was_training:
                self.train()

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
