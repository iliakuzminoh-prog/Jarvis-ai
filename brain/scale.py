"""Parameter and memory planning for large Jarvis Transformer configurations."""
from __future__ import annotations

import argparse
import json
from typing import Any

from .model import ModelConfig


def estimate_model(
    config: ModelConfig,
    *,
    batch_size: int = 1,
    inference_dtype_bytes: int = 2,
) -> dict[str, Any]:
    """Estimate exact parameter count and first-order memory requirements.

    The parameter formula mirrors the current tied-embedding, bias-free
    Transformer implementation. Memory estimates exclude allocator overhead,
    fragmentation, CUDA workspaces, checkpoint buffers and optimizer sharding.
    """
    config.validate()
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if inference_dtype_bytes not in {2, 4}:
        raise ValueError("inference_dtype_bytes must be 2 (fp16/bf16) or 4 (fp32)")

    width = config.d_model
    head_dim = width // config.n_heads
    kv_width = config.n_kv_heads * head_dim
    hidden = int((8 * width) / 3)
    hidden = ((hidden + 63) // 64) * 64

    embedding_parameters = config.vocab_size * width
    attention_parameters_per_layer = 2 * width * width + 2 * width * kv_width
    dense_ffn_parameters = 3 * width * hidden
    norm_parameters_per_layer = 2 * width
    router_parameters_per_sparse_layer = width * config.n_experts

    sparse_layers = (
        (config.n_layers + config.moe_every_n_layers - 1) // config.moe_every_n_layers
        if config.n_experts > 1
        else 0
    )
    dense_layers = config.n_layers - sparse_layers
    routed_expert_parameters = sparse_layers * config.n_experts * dense_ffn_parameters
    dense_expert_parameters = dense_layers * dense_ffn_parameters
    router_parameters = sparse_layers * router_parameters_per_sparse_layer

    total_parameters = (
        embedding_parameters
        + config.n_layers * (attention_parameters_per_layer + norm_parameters_per_layer)
        + dense_expert_parameters
        + routed_expert_parameters
        + router_parameters
        + width
    )
    active_routed_parameters = sparse_layers * config.experts_per_token * dense_ffn_parameters
    active_parameters = total_parameters - routed_expert_parameters + active_routed_parameters

    # fp32 parameters + fp32 gradients + two fp32 AdamW moments.
    training_state_bytes = total_parameters * 16
    inference_weight_bytes = total_parameters * inference_dtype_bytes
    kv_cache_bytes = (
        batch_size * config.context_length * config.n_layers
        * 2 * kv_width * inference_dtype_bytes
    )

    return {
        "architecture": "jarvis-decoder-transformer-sparse-moe",
        "parameters_total": total_parameters,
        "parameters_active_estimate": active_parameters,
        "parameters_routed_experts": routed_expert_parameters,
        "layers": config.n_layers,
        "sparse_layers": sparse_layers,
        "experts": config.n_experts,
        "experts_per_token": config.experts_per_token,
        "context_length": config.context_length,
        "width": config.d_model,
        "vocab_size": config.vocab_size,
        "batch_size": batch_size,
        "inference_dtype_bytes": inference_dtype_bytes,
        "inference_weights_gib": inference_weight_bytes / (1024 ** 3),
        "kv_cache_gib": kv_cache_bytes / (1024 ** 3),
        "training_parameter_and_adamw_state_gib_lower_bound": training_state_bytes / (1024 ** 3),
        "training_memory_note": (
            "Lower bound only: fp32 parameters, gradients and AdamW moments. "
            "Activations, CUDA workspaces, fragmentation and sharding overhead are excluded."
        ),
        "activation_checkpointing_note": (
            "Activation checkpointing reduces saved activations, not parameter or AdamW state memory."
        ),
        "model_parallelism_required_for_multi_device_sharding": True,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Estimate Jarvis model parameters and first-order memory requirements."
    )
    parser.add_argument("--vocab-size", type=int, default=32_000)
    parser.add_argument("--context-length", type=int, default=8_192)
    parser.add_argument("--width", type=int, default=2_048)
    parser.add_argument("--layers", type=int, default=24)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--experts", type=int, default=16)
    parser.add_argument("--experts-per-token", type=int, default=2)
    parser.add_argument("--moe-every-n-layers", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = ModelConfig(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=args.width,
        n_layers=args.layers,
        n_heads=args.heads,
        n_kv_heads=args.kv_heads,
        n_experts=args.experts,
        experts_per_token=args.experts_per_token,
        moe_every_n_layers=args.moe_every_n_layers,
    )
    estimate = estimate_model(
        config,
        batch_size=args.batch_size,
        inference_dtype_bytes=2 if args.dtype == "bf16" else 4,
    )
    print(json.dumps(estimate, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
