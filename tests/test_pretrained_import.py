from __future__ import annotations

import torch

from brain.import_pretrained import config_to_model_config, convert_qwen2_state_dict
from brain.model import JarvisLanguageModel


def _tiny_qwen_config() -> dict:
    return {
        "model_type": "qwen2",
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
        "attention_bias": True,
        "mlp_bias": False,
        "tie_word_embeddings": True,
        "hidden_act": "silu",
    }


def _source_state_from_jarvis(model: JarvisLanguageModel) -> dict[str, torch.Tensor]:
    local = model.state_dict()
    source: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": local["token_embedding.weight"].clone(),
        "model.norm.weight": local["final_norm.weight"].clone(),
    }
    for layer in range(model.config.n_layers):
        src = f"model.layers.{layer}."
        dst = f"blocks.{layer}."
        for source_suffix, target_suffix in (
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
        ):
            source[src + source_suffix] = local[dst + target_suffix].clone()
        gate_up = local[dst + "feed_forward.gate_up.weight"]
        hidden = gate_up.shape[0] // 2
        source[src + "mlp.gate_proj.weight"] = gate_up[:hidden].clone()
        source[src + "mlp.up_proj.weight"] = gate_up[hidden:].clone()
    return source


def test_qwen_config_maps_all_attention_and_rope_geometry() -> None:
    config = config_to_model_config(_tiny_qwen_config(), context_length=96)
    assert config.vocab_size == 64
    assert config.d_model == 32
    assert config.n_layers == 2
    assert config.n_heads == 4
    assert config.n_kv_heads == 2
    assert config.intermediate_size == 64
    assert config.qkv_bias is True
    assert config.rope_interleaved is False
    assert config.tie_word_embeddings is True
    assert config.rope_theta == 1_000_000.0


def test_qwen_weight_conversion_is_strict_and_loads_every_parameter() -> None:
    config = config_to_model_config(_tiny_qwen_config(), context_length=96)
    original = JarvisLanguageModel(config)
    source = _source_state_from_jarvis(original)

    converted, summary = convert_qwen2_state_dict(source, config)
    imported = JarvisLanguageModel(config)
    imported.load_state_dict(converted, strict=True)

    for name, value in original.state_dict().items():
        assert torch.equal(value, imported.state_dict()[name]), name
    assert summary["mapped_tensor_count"] == len(source)
    assert summary["target_tensor_count"] == len(imported.state_dict())
    assert imported.language_head.weight.data_ptr() == imported.token_embedding.weight.data_ptr()


def test_qwen_weight_conversion_rejects_missing_or_unexpected_tensors() -> None:
    config = config_to_model_config(_tiny_qwen_config(), context_length=96)
    source = _source_state_from_jarvis(JarvisLanguageModel(config))
    del source["model.layers.1.self_attn.q_proj.bias"]
    try:
        convert_qwen2_state_dict(source, config)
    except ValueError as error:
        assert "missing tensor" in str(error)
    else:
        raise AssertionError("A missing query bias must fail import")

    source = _source_state_from_jarvis(JarvisLanguageModel(config))
    source["unexpected.tensor"] = torch.zeros(1)
    try:
        convert_qwen2_state_dict(source, config)
    except ValueError as error:
        assert "unmapped source tensors" in str(error)
    else:
        raise AssertionError("An unknown source tensor must fail import")


def test_qwen_import_rejects_unsupported_architecture_options() -> None:
    source = _tiny_qwen_config()
    source["rope_scaling"] = {"type": "linear", "factor": 2.0}
    try:
        config_to_model_config(source, context_length=96)
    except ValueError as error:
        assert "rope_scaling" in str(error)
    else:
        raise AssertionError("Unsupported RoPE scaling must fail closed")
