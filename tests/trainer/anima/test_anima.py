"""Anima config, key handling, LoRA targets/export, step loss and sampler guard."""

import re
from types import SimpleNamespace

import pytest
import torch
from accelerate import init_empty_weights
from safetensors.torch import save_file
from src.services.runnable.exceptions import RunnableValidationError
from src.services.sampling.lora_paths import validate_lora_paths
from src.trainer.anima.llm_adapter import AnimaLLMAdapter
from src.trainer.anima.loading import ANIMA_TRANSFORMER_CONFIG, split_anima_checkpoint
from src.trainer.anima.lora import ANIMA_TRANSFORMER_TARGETS, to_comfy_keys
from src.trainer.anima.text import AnimaTextEncoder
from src.trainer.anima.trainer import AnimaLoRATrainer
from src.trainer.base_trainer import TrainContext
from src.trainer.config import ModelType, TrainConfig, WeightDtype
from src.trainer.factory import trainer_class_for
from src.trainer.flux.lora import export_flux_lora_state_dict
from torch import nn

_COMFY_MODULES = [
    *(f"{attn}.{proj}_proj" for attn in ("self_attn", "cross_attn") for proj in ("q", "k", "v", "output")),
    "mlp.layer1",
    "mlp.layer2",
    *(f"adaln_modulation_{name}.{i}" for name in ("self_attn", "cross_attn", "mlp") for i in (1, 2)),
]


def test_config_defaults_and_round_trip() -> None:
    config = TrainConfig.model_validate({"model_type": "anima", "text_encoder_1": {"train": True}})
    assert config.anima is not None and config.flux1 is None and config.flux2_klein is None
    assert config.anima.flow.timestep_shift == 1.0
    assert config.mixed_precision == WeightDtype.BFLOAT_16
    assert config.unet.learning_rate == 3e-4
    assert not config.text_encoder_1.train and not config.text_encoder_2.train
    assert config.cache_text_encoder_outputs

    reloaded = TrainConfig.from_yaml(
        "model_type: anima\nanima:\n  transformer_path: a.safetensors\n  flow:\n    timestep_distribution: uniform\n"
    )
    assert reloaded.anima.flow.timestep_shift == 1.0
    assert reloaded.display_base_model_name() == "a.safetensors"


def test_switching_away_drops_anima_section() -> None:
    config = TrainConfig.model_validate({"model_type": "flux1", "anima": {}})
    assert config.anima is None and config.flux1 is not None


def test_factory_returns_anima_trainer() -> None:
    assert trainer_class_for(ModelType.ANIMA) is AnimaLoRATrainer


def test_split_checkpoint_strips_prefix_extras_and_adapter() -> None:
    patch = torch.zeros(8, 68)
    dit, adapter = split_anima_checkpoint(
        {
            "model.diffusion_model.x_embedder.proj.1.weight": patch,
            "model.diffusion_model.llm_adapter.blocks.0.cross_attn.q_proj.weight": torch.zeros(1),
            "model.diffusion_model.model_sampling.sigmas": torch.zeros(1),
            "first_stage_model.decoder.weight": torch.zeros(1),
        }
    )
    assert list(dit) == ["x_embedder.proj.1.weight"]
    assert list(adapter) == ["blocks.0.cross_attn.q_proj.weight"]


def test_split_checkpoint_rejects_other_and_quantized_models() -> None:
    with pytest.raises(ValueError, match="does not look like"):
        split_anima_checkpoint({"net.x_embedder.proj.1.weight": torch.zeros(8, 68)})
    with pytest.raises(ValueError, match="fp8"):
        split_anima_checkpoint({"net.llm_adapter.embed.weight": torch.zeros(1, dtype=torch.float8_e4m3fn)})


def test_adapter_parameter_names_and_shapes() -> None:
    with init_empty_weights():
        adapter = AnimaLLMAdapter()
    shapes = {name: tuple(t.shape) for name, t in adapter.state_dict().items()}
    assert shapes["embed.weight"] == (32128, 1024)
    assert shapes["blocks.5.cross_attn.k_proj.weight"] == (1024, 1024)
    assert shapes["blocks.0.self_attn.q_norm.weight"] == (64,)
    assert shapes["blocks.0.mlp.0.weight"] == (4096, 1024)
    assert shapes["blocks.0.mlp.2.bias"] == (1024,)
    assert shapes["out_proj.bias"] == (1024,)
    assert shapes["norm.weight"] == (1024,)
    assert len(shapes) == 1 + 6 * 19 + 3


def test_lora_targets_and_export_keys_match_civitai_layout() -> None:
    from diffusers import CosmosTransformer3DModel
    from peft import LoraConfig, get_peft_model

    with init_empty_weights():
        transformer = CosmosTransformer3DModel(**ANIMA_TRANSFORMER_CONFIG)
    matched = [n for n, _ in transformer.named_modules() if re.fullmatch(ANIMA_TRANSFORMER_TARGETS, n)]
    assert len(matched) == 28 * 16

    with init_empty_weights(include_buffers=False):
        small = CosmosTransformer3DModel(
            **{**ANIMA_TRANSFORMER_CONFIG, "num_layers": 2, "num_attention_heads": 2, "attention_head_dim": 16}
        )
    # Real (zero) tensors so the export can copy them.
    small = small.to_empty(device="cpu")
    peft = get_peft_model(small, LoraConfig(r=2, lora_alpha=2, target_modules=ANIMA_TRANSFORMER_TARGETS))
    state = to_comfy_keys(export_flux_lora_state_dict({"transformer": peft}, rank=2, alpha=2))

    expected = {
        f"diffusion_model.blocks.{block}.{module}.lora_{side}.weight"
        for block in range(2)
        for module in _COMFY_MODULES
        for side in "AB"
    }
    assert set(state) == expected
    assert all(t.dtype == torch.bfloat16 for t in state.values())


def test_tokenize_empty_and_long_captions() -> None:
    def qwen(text, add_special_tokens):
        return {"input_ids": [5] * len(text)}

    def t5(text, add_special_tokens, truncation, max_length):
        return {"input_ids": [*[7] * len(text), 1][-max_length:]}

    encoder = AnimaTextEncoder(nn.Identity(), nn.Identity(), qwen, t5)
    assert encoder.tokenize("") == ([151643], [1])
    qwen_ids, t5_ids = encoder.tokenize("x" * 600)
    assert len(qwen_ids) == 512 and len(t5_ids) == 512


def test_flow_loss_backward_on_cpu() -> None:
    from diffusers import CosmosTransformer3DModel

    transformer = CosmosTransformer3DModel(
        **{
            **ANIMA_TRANSFORMER_CONFIG,
            "num_layers": 1,
            "num_attention_heads": 2,
            "attention_head_dim": 16,
            "text_embed_dim": 8,
            "adaln_lora_dim": 8,
            "max_size": (4, 16, 16),
            "rope_scale": (1.0, 1.0, 1.0),
        }
    )
    trainer = AnimaLoRATrainer(TrainConfig.model_validate({"model_type": "anima"}))
    trainer._vae = SimpleNamespace(config=SimpleNamespace(latents_mean=[0.0] * 16, latents_std=[1.0] * 16))
    trainer._forward_transformer = transformer
    ctx = TrainContext(
        config=trainer._config,
        device=torch.device("cpu"),
        weight_dtype=torch.bfloat16,
        vae_dtype=None,
        attention_mechanism="default",
        resume_state=None,
        log=None,
    )

    loss = trainer._flow_loss(torch.randn(2, 16, 8, 8), (torch.randn(2, 4, 8, dtype=torch.bfloat16),), ctx)
    loss.backward()

    assert torch.isfinite(loss)


def test_latent_encoding_rejects_oversized_images() -> None:
    trainer = AnimaLoRATrainer(TrainConfig.model_validate({"model_type": "anima"}))
    with pytest.raises(ValueError, match="1920"):
        trainer._encode_latents(None, torch.empty(1, 3, 64, 2048, device="meta"))


def test_sampler_rejects_anima_lora(storage_roots) -> None:
    lora = storage_roots["lora"] / "anima.safetensors"
    save_file({"diffusion_model.blocks.0.mlp.layer1.lora_A.weight": torch.zeros(1)}, str(lora))
    with pytest.raises(RunnableValidationError, match="Anima"):
        validate_lora_paths([str(lora)])
