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
    assert summary["parameters"] == sum(parameter.numel() for parameter in imported.parameters())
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


def test_huggingface_tokenizer_adapter_loads_qwen_chat_metadata(tmp_path) -> None:
    from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers

    from brain.tokenizer import JarvisTokenizer

    vocabulary = {
        "[UNK]": 0,
        "<|endoftext|>": 1,
        "<|im_start|>": 2,
        "<|im_end|>": 3,
        "system": 4,
        "user": 5,
        "assistant": 6,
        "hello": 7,
        "unused-a": 8,
        "unused-b": 9,
        "unused-c": 10,
        "unused-d": 11,
        "unused-e": 12,
        "unused-f": 13,
        "unused-g": 14,
        "unused-h": 15,
    }
    backend = Tokenizer(models.WordLevel(vocabulary, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    backend.add_special_tokens([
        AddedToken("<|im_start|>", special=True, normalized=False),
        AddedToken("<|im_end|>", special=True, normalized=False),
        AddedToken("<|endoftext|>", special=True, normalized=False),
    ])
    tokenizer_path = tmp_path / "tokenizer.json"
    backend.save(str(tokenizer_path))
    (tmp_path / "tokenizer_config.json").write_text(
        __import__("json").dumps({
            "bos_token": "<|endoftext|>",
            "eos_token": "<|im_end|>",
            "pad_token": "<|endoftext|>",
            "add_bos_token": False,
        }),
        encoding="utf-8",
    )

    tokenizer = JarvisTokenizer(tokenizer_path)
    assert tokenizer.backend == "tokenizers"
    assert tokenizer.chat_style == "qwen2"
    assert tokenizer.add_bos_to_chat is False
    assert tokenizer.bos_id == 1
    assert tokenizer.eos_id == 3
    assert tokenizer.pad_id == 1
    assert tokenizer.vocab_size == 16
    assert tokenizer.id_for("<|im_end|>") == 3
    assert tokenizer.role_prefix_ids("user")[0] == 2
    assert tokenizer.message_end_ids == [3]
    assert tokenizer.chat_prefix_ids == []


def test_pinned_qwen25_05b_architecture_has_expected_model_scale() -> None:
    source_config = {
        "model_type": "qwen2",
        "vocab_size": 151_936,
        "hidden_size": 896,
        "intermediate_size": 4_864,
        "num_hidden_layers": 24,
        "num_attention_heads": 14,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "max_position_embeddings": 32_768,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
        "attention_bias": True,
        "mlp_bias": False,
        "tie_word_embeddings": True,
        "hidden_act": "silu",
        "use_sliding_window": False,
    }
    config = config_to_model_config(source_config, context_length=2_048)
    assert config.n_layers == 24
    assert config.d_model == 896
    assert config.n_heads == 14
    assert config.n_kv_heads == 2
    assert config.intermediate_size == 4_864
    assert config.vocab_size == 151_936
    with torch.device("meta"):
        model = JarvisLanguageModel(config)
    assert model.parameter_count() == 494_032_768
