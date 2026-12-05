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
    intermediate_size: int | None = None
    qkv_bias: bool = False
    rope_interleaved: bool = True
    tie_word_embeddings: bool = True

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
        if self.intermediate_size is not None and self.intermediate_size < 32:
            raise ValueError("intermediate_size must be >= 32 when specified")
        if not isinstance(self.qkv_bias, bool):
            raise ValueError("qkv_bias must be a boolean")
        if not isinstance(self.rope_interleaved, bool):
            raise ValueError("rope_interleaved must be a boolean")
        if not isinstance(self.tie_word_embeddings, bool):
            raise ValueError("tie_word_embeddings must be a boolean")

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
        self, sequence_length: int, *, device: torch.device, dtype: torch.dtype
    ) -> tuple[Tensor, Tensor]:
        positions = torch.arange(sequence_length, device=device, dtype=torch.float32)
        angles = torch.outer(positions, self.inverse_frequencies.to(device=device))
        return (
            angles.cos()[None, None, :, :].to(dtype=dtype),
            angles.sin()[None, None, :, :].to(dtype=dtype),
        )


def apply_rotary(
    x: Tensor,
    cosine: Tensor,
    sine: Tensor,
    *,
    interleaved: bool = True,
) -> Tensor:
    """Apply RoPE using either adjacent-pair or split-half channel layout.

    Jarvis's original checkpoints use adjacent even/odd pairs. Llama/Qwen
    checkpoints use the split-half layout used by their reference models.
    """
    if interleaved:
        even = x[..., 0::2]
        odd = x[..., 1::2]
        rotated = torch.stack(
            (even * cosine - odd * sine, even * sine + odd * cosine), dim=-1
        )
        return rotated.flatten(-2)

    half = x.shape[-1] // 2
    cosine_full = torch.cat((cosine, cosine), dim=-1)
    sine_full = torch.cat((sine, sine), dim=-1)
    rotated_half = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cosine_full + rotated_half * sine_full


class GroupedQueryAttention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.d_model // config.n_heads
        self.dropout = config.dropout
        self.rope_interleaved = config.rope_interleaved
        self.query = nn.Linear(
            config.d_model, config.n_heads * self.head_dim, bias=config.qkv_bias
        )
        self.key = nn.Linear(
            config.d_model, config.n_kv_heads * self.head_dim, bias=config.qkv_bias
        )
        self.value = nn.Linear(
            config.d_model, config.n_kv_heads * self.head_dim, bias=config.qkv_bias
        )
        self.output = nn.Linear(config.d_model, config.d_model, bias=False)
        self.residual_dropout = nn.Dropout(config.dropout)

    def forward(self, x: Tensor, cosine: Tensor, sine: Tensor) -> Tensor:
        batch, sequence, width = x.shape
        q = self.query(x).view(batch, sequence, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.key(x).view(batch, sequence, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.value(x).view(batch, sequence, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = apply_rotary(q, cosine, sine, interleaved=self.rope_interleaved)
        k = apply_rotary(k, cosine, sine, interleaved=self.rope_interleaved)

        if self.n_kv_heads != self.n_heads:
            repeats = self.n_heads // self.n_kv_heads
            k = k.repeat_interleave(repeats, dim=1)
            v = v.repeat_interleave(repeats, dim=1)

        attended = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        attended = attended.transpose(1, 2).contiguous().view(batch, sequence, width)
        return self.residual_dropout(self.output(attended))


class SwiGLU(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if config.intermediate_size is None:
            hidden = int((8 * config.d_model) / 3)
            hidden = ((hidden + 63) // 64) * 64
        else:
            hidden = config.intermediate_size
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
        if config.tie_word_embeddings:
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
        self,
        token_ids: Tensor,
        targets: Tensor | None = None,
        *,
        logits_to_keep: int = 0,
    ) -> tuple[Tensor, Tensor | None]:
        if isinstance(logits_to_keep, bool) or not isinstance(logits_to_keep, int):
            raise ValueError("logits_to_keep must be an integer")
        if logits_to_keep < 0:
            raise ValueError("logits_to_keep cannot be negative")
        if targets is not None and logits_to_keep:
            raise ValueError("logits_to_keep cannot be used while calculating a training loss")
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape [batch, sequence]")
        _, sequence = token_ids.shape
        if sequence < 1 or sequence > self.config.context_length:
            raise ValueError("sequence length is outside the configured context window")

        x = self.embedding_dropout(self.token_embedding(token_ids))
        cosine, sine = self.rotary(sequence, device=x.device, dtype=x.dtype)
        for block in self.blocks:
            x = block(x, cosine, sine)
        x = self.final_norm(x)
        if logits_to_keep:
            x = x[:, -logits_to_keep:, :]
        logits = self.language_head(x)

        loss = None
        if targets is not None:
            if targets.shape != token_ids.shape:
                raise ValueError("targets must have the same shape as token_ids")
            if not torch.any(targets != -100):
                raise ValueError("targets must contain at least one non-ignored token")
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )
        return logits, loss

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
            for _ in range(max_new_tokens):
                context = generated[:, -self.config.context_length:]
                logits, _ = self(context, logits_to_keep=1)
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
            return generated[0].tolist()
        finally:
            if was_training:
                self.train()

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
