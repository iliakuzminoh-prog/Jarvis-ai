"""Import a pinned Hugging Face Qwen2 checkpoint into Jarvis's native runtime.

The importer reads safe-tensors only, performs an explicit parameter mapping and
refuses unsupported Qwen architecture options instead of silently dropping them.
The resulting checkpoint is a real pretrained model, not randomly initialized
Jarvis weights. The original source identity and revision stay in metadata.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import torch

from .model import JarvisLanguageModel, ModelConfig
from .train import atomic_save, sha256_file

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
)


def config_to_model_config(
    source: dict[str, Any],
    *,
    context_length: int = 2048,
) -> ModelConfig:
    """Validate the supported Qwen2 architecture and map its geometry to Jarvis."""
    if not isinstance(source, dict) or source.get("model_type") != "qwen2":
        raise ValueError("Only the Qwen2 model architecture is supported by this importer")
    if context_length < 8:
        raise ValueError("context_length must be at least 8")

    max_positions = source.get("max_position_embeddings")
    if isinstance(max_positions, bool) or not isinstance(max_positions, int) or max_positions < 8:
        raise ValueError("Qwen config has an invalid max_position_embeddings")
    if context_length > max_positions:
        raise ValueError(
            f"context_length {context_length} exceeds source maximum {max_positions}"
        )

    unsupported: list[str] = []
    if source.get("rope_scaling") not in (None, {}):
        unsupported.append("rope_scaling")
    if source.get("use_sliding_window", False):
        unsupported.append("use_sliding_window")
    if float(source.get("partial_rotary_factor", 1.0)) != 1.0:
        unsupported.append("partial_rotary_factor")
    if source.get("hidden_act", "silu") != "silu":
        unsupported.append("hidden_act")
    if source.get("attention_bias", True) is not True:
        unsupported.append("attention_bias (Qwen2 source must enable Q/K/V biases)")
    if source.get("mlp_bias", False) is not False:
        unsupported.append("mlp_bias")
    if unsupported:
        raise ValueError(
            "Unsupported Qwen2 architecture options: " + ", ".join(unsupported)
        )

    try:
        hidden_size = int(source["hidden_size"])
        layers = int(source["num_hidden_layers"])
        heads = int(source["num_attention_heads"])
        kv_heads = int(source.get("num_key_value_heads", heads))
        vocab_size = int(source["vocab_size"])
        intermediate_size = int(source["intermediate_size"])
        norm_eps = float(source.get("rms_norm_eps", 1e-6))
        rope_theta = float(source.get("rope_theta", 1_000_000.0))
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Qwen config is missing a required architecture field: {error}") from error

    if heads < 1 or hidden_size % heads:
        raise ValueError("Qwen hidden_size must be divisible by num_attention_heads")
    head_dim = hidden_size // heads
    configured_head_dim = source.get("head_dim")
    if configured_head_dim is not None and int(configured_head_dim) != head_dim:
        raise ValueError("Qwen head_dim does not match hidden_size / num_attention_heads")
    if head_dim % 2:
        raise ValueError("Qwen attention head dimension must be even for RoPE")
    if not 1 <= kv_heads <= heads or heads % kv_heads:
        raise ValueError("Qwen num_key_value_heads is incompatible with query heads")
    tie_embeddings = bool(source.get("tie_word_embeddings", False))

    result = ModelConfig(
        vocab_size=vocab_size,
        context_length=context_length,
        d_model=hidden_size,
        n_layers=layers,
        n_heads=heads,
        n_kv_heads=kv_heads,
        dropout=0.0,
        norm_eps=norm_eps,
        rope_theta=rope_theta,
        intermediate_size=intermediate_size,
        qkv_bias=True,
        rope_interleaved=False,
        tie_word_embeddings=tie_embeddings,
    )
    result.validate()
    return result


def _tensor(
    state: dict[str, torch.Tensor],
    name: str,
    consumed: set[str],
) -> torch.Tensor:
    value = state.get(name)
    if not isinstance(value, torch.Tensor):
        raise ValueError(f"Pretrained checkpoint is missing tensor {name!r}")
    consumed.add(name)
    if value.is_floating_point() and not torch.isfinite(value).all().item():
        raise ValueError(f"Pretrained tensor {name!r} contains non-finite values")
    return value.detach().to(device="cpu", dtype=torch.float32).contiguous()


def convert_qwen2_state_dict(
    source_state: dict[str, torch.Tensor],
    config: ModelConfig,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Convert Qwen2 tensor names/layout into Jarvis tensors with strict coverage."""
    config.validate()
    consumed: set[str] = set()
    converted: dict[str, torch.Tensor] = {}

    embedding = _tensor(source_state, "model.embed_tokens.weight", consumed)
    converted["token_embedding.weight"] = embedding

    for layer in range(config.n_layers):
        source_prefix = f"model.layers.{layer}."
        target_prefix = f"blocks.{layer}."
        mappings = (
            ("input_layernorm.weight", "attention_norm.weight"),
            ("self_attn.q_proj.weight", "attention.query.weight"),
            ("self_attn.q_proj.bias", "attention.query.bias"),
            ("self_attn.k_proj.weight", "attention.key.weight"),
            ("self_attn.k_proj.bias", "attention.key.bias"),
            ("self_attn.v_proj.weight", "attention.value.weight"),
            ("self_attn.v_proj.bias", "attention.value.bias"),
            ("self_attn.o_proj.weight", "attention.output.weight"),
            ("post_attention_layernorm.weight", "feed_forward_norm.weight"),
            ("mlp.down_proj.weight", "feed_forward.down.weight"),
        )
        for source_suffix, target_suffix in mappings:
            converted[target_prefix + target_suffix] = _tensor(
                source_state, source_prefix + source_suffix, consumed
            )

        gate = _tensor(
            source_state, source_prefix + "mlp.gate_proj.weight", consumed
        )
        up = _tensor(
            source_state, source_prefix + "mlp.up_proj.weight", consumed
        )
        if gate.ndim != 2 or up.ndim != 2 or gate.shape != up.shape:
            raise ValueError(f"Qwen layer {layer} gate/up projection shapes do not match")
        converted[target_prefix + "feed_forward.gate_up.weight"] = torch.cat(
            (gate, up), dim=0
        )

    converted["final_norm.weight"] = _tensor(
        source_state, "model.norm.weight", consumed
    )

    lm_head_name = "lm_head.weight"
    if config.tie_word_embeddings:
        if lm_head_name in source_state:
            supplied_head = _tensor(source_state, lm_head_name, consumed)
            if supplied_head.shape != embedding.shape or not torch.equal(
                supplied_head, embedding
            ):
                raise ValueError(
                    "Source config ties word embeddings but lm_head.weight differs "
                    "from model.embed_tokens.weight"
                )
        converted["language_head.weight"] = embedding
    else:
        converted["language_head.weight"] = _tensor(
            source_state, lm_head_name, consumed
        )

    # Qwen releases may serialize the deterministic RoPE inverse-frequency
    # buffer even though Jarvis recomputes it from rope_theta. No other unknown
    # tensors are silently discarded.
    ignorable = {
        name for name in source_state
        if name.endswith(".rotary_emb.inv_freq") or name == "model.rotary_emb.inv_freq"
    }
    unexpected = sorted(set(source_state) - consumed - ignorable)
    if unexpected:
        sample = ", ".join(unexpected[:8])
        raise ValueError(
            f"Unsupported or unmapped source tensors ({len(unexpected)}): {sample}"
        )

    # Shape-check on the meta device; this constructs the exact target module
    # without allocating the roughly two-gigabyte FP32 parameter storage.
    with torch.device("meta"):
        expected_model = JarvisLanguageModel(config)
    expected = expected_model.state_dict()
    if set(converted) != set(expected):
        missing = sorted(set(expected) - set(converted))
        extra = sorted(set(converted) - set(expected))
        raise ValueError(
            f"Converted state keys do not match Jarvis model; missing={missing}, extra={extra}"
        )
    for name, target in expected.items():
        value = converted[name]
        if tuple(value.shape) != tuple(target.shape):
            raise ValueError(
                f"Tensor shape mismatch for {name}: source={tuple(value.shape)}, "
                f"expected={tuple(target.shape)}"
            )

    summary = {
        "source_tensor_count": len(source_state),
        "mapped_tensor_count": len(consumed),
        "ignored_rope_buffers": sorted(ignorable),
        "target_tensor_count": len(converted),
        "parameters": sum(
            value.numel()
            for value in {id(tensor): tensor for tensor in converted.values()}.values()
        ),
        "dtype": "float32",
    }
    return converted, summary


def _load_safe_weights(snapshot: Path) -> dict[str, torch.Tensor]:
    """Read safetensors shards only. Never unpickle arbitrary model files."""
    try:
        from safetensors.torch import load_file
    except ImportError as error:
        raise RuntimeError(
            "Importing pretrained weights requires safetensors. "
            'Install with: python -m pip install -e ".[pretrained]"'
        ) from error

    index_path = snapshot / "model.safetensors.index.json"
    if index_path.is_file():
        try:
            index = json.loads(index_path.read_text(encoding="utf-8"))
            weight_map = index["weight_map"]
            shard_names = sorted(set(weight_map.values()))
        except (OSError, KeyError, TypeError, json.JSONDecodeError) as error:
            raise ValueError("Invalid model.safetensors.index.json") from error
    else:
        shard_names = ["model.safetensors"] if (snapshot / "model.safetensors").is_file() else [
            item.name for item in sorted(snapshot.glob("*.safetensors"))
        ]

    if not shard_names:
        raise FileNotFoundError("No safetensors weight files were found in the model snapshot")

    state: dict[str, torch.Tensor] = {}
    for shard_name in shard_names:
        shard_path = (snapshot / shard_name).resolve()
        if snapshot.resolve() not in shard_path.parents:
            raise ValueError("Safetensors shard path escapes the downloaded model snapshot")
        if not shard_path.is_file():
            raise FileNotFoundError(f"Model shard is missing: {shard_name}")
        shard = load_file(str(shard_path), device="cpu")
        duplicate_keys = set(state).intersection(shard)
        if duplicate_keys:
            raise ValueError(
                "Duplicate parameter names across safetensors shards: "
                + ", ".join(sorted(duplicate_keys)[:5])
            )
        state.update(shard)

    if index_path.is_file():
        indexed = set(weight_map)
        if set(state) != indexed:
            missing = sorted(indexed - set(state))
            extra = sorted(set(state) - indexed)
            raise ValueError(
                f"Safetensors index does not match loaded shards; missing={missing[:5]}, "
                f"extra={extra[:5]}"
            )
    return state


def import_model(
    *,
    output_dir: str | Path,
    model_id: str = DEFAULT_MODEL_ID,
    revision: str = DEFAULT_REVISION,
    context_length: int = 2048,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
) -> Path:
    """Download a pinned model revision and create a Jarvis-native checkpoint."""
    if model_id != DEFAULT_MODEL_ID:
        raise ValueError(
            "This importer is intentionally pinned to the reviewed Qwen2.5-0.5B-Instruct model"
        )
    if revision != DEFAULT_REVISION:
        raise ValueError(
            "Use the reviewed, immutable model revision: " + DEFAULT_REVISION
        )

    try:
        from huggingface_hub import snapshot_download
    except ImportError as error:
        raise RuntimeError(
            "Downloading pretrained weights requires huggingface_hub. "
            'Install with: python -m pip install -e ".[pretrained]"'
        ) from error

    output = Path(output_dir).expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {output}. Choose a new directory; "
            "the importer will not overwrite existing model files."
        )
    if output.exists():
        output.rmdir()
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(output.name + ".tmp-import")
    if staging.exists():
        raise FileExistsError(
            f"Import staging directory already exists: {staging}. "
            "Inspect it before removing it manually."
        )

    snapshot_path = Path(
        snapshot_download(
            repo_id=model_id,
            revision=revision,
            cache_dir=str(cache_dir) if cache_dir else None,
            local_files_only=local_files_only,
            allow_patterns=[
                "config.json",
                "*.safetensors",
                "*.safetensors.index.json",
                *TOKENIZER_FILES,
                "generation_config.json",
                "LICENSE",
                "README.md",
            ],
        )
    )
    config_path = snapshot_path / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError("Downloaded model snapshot has no config.json")
    source_config = json.loads(config_path.read_text(encoding="utf-8"))
    model_config = config_to_model_config(
        source_config, context_length=context_length
    )

    source_state = _load_safe_weights(snapshot_path)
    model_state, tensor_summary = convert_qwen2_state_dict(source_state, model_config)
    del source_state

    staging.mkdir(parents=False, exist_ok=False)
    try:
        for filename in TOKENIZER_FILES[:2]:
            source_file = snapshot_path / filename
            if not source_file.is_file():
                raise FileNotFoundError(f"Downloaded model snapshot has no {filename}")
            shutil.copy2(source_file, staging / filename)

        from .tokenizer import JarvisTokenizer

        tokenizer = JarvisTokenizer(staging / "tokenizer.json")
        if tokenizer.chat_style != "qwen2":
            raise ValueError(
                "Downloaded tokenizer does not expose the expected Qwen2 ChatML markers"
            )
        if tokenizer.vocab_size != model_config.vocab_size:
            raise ValueError(
                f"Tokenizer vocabulary ({tokenizer.vocab_size}) does not match "
                f"model config ({model_config.vocab_size})"
            )

        for filename in TOKENIZER_FILES[2:]:
            source_file = snapshot_path / filename
            if source_file.is_file():
                shutil.copy2(source_file, staging / filename)
        license_source = snapshot_path / "LICENSE"
        if license_source.is_file():
            shutil.copy2(license_source, staging / "LICENSE")

        checkpoint_path = staging / "jarvis-pretrained.pt"
        provenance = {
            "source_model_id": model_id,
            "source_revision": revision,
            "license": "Apache-2.0",
            "license_url": "https://www.apache.org/licenses/LICENSE-2.0",
            "model_card_url": f"https://huggingface.co/{model_id}",
            "source_config_sha256": sha256_file(config_path),
            "importer": "brain.import_pretrained",
            "import_method": "explicit_qwen2_to_jarvis_tensor_mapping",
        }
        checkpoint = {
            "format_version": 2,
            "training_stage": "pretrained_import",
            "config": model_config.to_dict(),
            "model_state": model_state,
            "tokenizer_path": str((output / "tokenizer.json").resolve()),
            "tokenizer_sha256": sha256_file(staging / "tokenizer.json"),
            "model_provenance": provenance,
            "import_summary": tensor_summary,
        }
        atomic_save(checkpoint, checkpoint_path)

        summary = {
            "status": "imported",
            "checkpoint": str(output / checkpoint_path.name),
            "tokenizer": str(output / "tokenizer.json"),
            "model_id": model_id,
            "revision": revision,
            "license": "Apache-2.0",
            "parameters": tensor_summary["parameters"],
            "vocab_size": model_config.vocab_size,
            "context_length": model_config.context_length,
            "dtype": "float32",
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "tokenizer_sha256": sha256_file(staging / "tokenizer.json"),
            "source_config_sha256": provenance["source_config_sha256"],
            "tensor_mapping": tensor_summary,
            "note": (
                "This is a genuine pretrained Qwen checkpoint imported into Jarvis. "
                "It is not a Jarvis model pretrained from scratch."
            ),
        }
        temporary_summary = staging / "import_summary.json.tmp"
        try:
            temporary_summary.write_text(
                json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            temporary_summary.replace(staging / "import_summary.json")
        finally:
            temporary_summary.unlink(missing_ok=True)

        staging.replace(output)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    return output / "jarvis-pretrained.pt"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Import the pinned Qwen2.5-0.5B-Instruct pretrained weights into Jarvis"
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--context-length", type=int, default=2048)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Use an already cached Hugging Face model snapshot without network access",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    checkpoint = import_model(
        output_dir=args.output_dir,
        context_length=args.context_length,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
    )
    print(json.dumps(
        {"checkpoint": str(checkpoint), "status": "success"},
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":
    main()
