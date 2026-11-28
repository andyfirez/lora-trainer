"""Load Anima components from local ComfyUI single-file ``.safetensors`` checkpoints."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor, nn

from src.trainer.anima.llm_adapter import AnimaLLMAdapter
from src.trainer.config import FluxQuantization
from src.trainer.flux.loading import (
    _load_vae,
    build_module_from_state_dict,
    load_qwen3,
    load_safetensors,
    strip_known_prefix,
)

# ``net.`` is the original release layout; the others are ComfyUI re-saves and merges.
_DIT_PREFIXES = ("model.diffusion_model.", "diffusion_model.", "net.")
_ADAPTER_PREFIX = "llm_adapter."
_PATCH_EMBED_KEY = "x_embedder.proj.1.weight"
_PATCH_INPUTS = (16 + 1) * 2 * 2  # latent channels + padding mask, 2x2 patches

ANIMA_TRANSFORMER_CONFIG = {
    "in_channels": 16,
    "out_channels": 16,
    "num_attention_heads": 16,
    "attention_head_dim": 128,
    "num_layers": 28,
    "mlp_ratio": 4.0,
    "text_embed_dim": 1024,
    "adaln_lora_dim": 256,
    "max_size": (128, 240, 240),
    "patch_size": (1, 2, 2),
    "rope_scale": (1.0, 4.0, 4.0),
    "concat_padding_mask": True,
    "extra_pos_embed_type": None,
}


def split_anima_checkpoint(
    state_dict: dict[str, Tensor],
) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
    """Return ``(dit, llm_adapter)`` state dicts in their original key names.

    The adapter must be separated before the Cosmos converter runs: the converter's global
    renames (``blocks``, ``q_proj``, ...) would mangle its keys.
    """
    state_dict = strip_known_prefix(state_dict, _DIT_PREFIXES)
    if any(k.endswith((".comfy_quant", ".weight_scale", "scaled_fp8")) for k in state_dict) or any(
        v.dtype in (torch.float8_e4m3fn, torch.float8_e5m2) for v in state_dict.values()
    ):
        raise ValueError("Quantized (fp8) Anima checkpoints are not supported; use a bf16 or fp16 file")

    dit: dict[str, Tensor] = {}
    adapter: dict[str, Tensor] = {}
    for key, value in state_dict.items():
        if key.startswith(_ADAPTER_PREFIX):
            adapter[key[len(_ADAPTER_PREFIX):]] = value
        elif not key.startswith("model_sampling."):  # sampler bookkeeping saved by some merges
            dit[key] = value

    patch_embed = dit.get(_PATCH_EMBED_KEY)
    if not adapter or patch_embed is None or patch_embed.shape[1] != _PATCH_INPUTS:
        raise ValueError(
            "Weights file does not look like an Anima diffusion model "
            "(expected llm_adapter.* keys and a 16-channel patch embedding)"
        )
    return dit, adapter


def load_anima_dit(
    path: Path,
    *,
    compute_dtype: torch.dtype,
    device: torch.device | str,
) -> tuple[nn.Module, nn.Module]:
    """Return ``(transformer, llm_adapter)`` from one diffusion model file."""
    from diffusers import CosmosTransformer3DModel
    from diffusers.loaders.single_file_utils import (
        convert_cosmos_transformer_checkpoint_to_diffusers,
    )

    dit, adapter_state = split_anima_checkpoint(load_safetensors(path))
    converted = convert_cosmos_transformer_checkpoint_to_diffusers(
        {f"net.{key}": value for key, value in dit.items()}
    )
    transformer = build_module_from_state_dict(
        lambda: CosmosTransformer3DModel(**ANIMA_TRANSFORMER_CONFIG),
        converted,
        quantization=FluxQuantization.NONE,
        compute_dtype=compute_dtype,
        device=device,
    )
    adapter = build_module_from_state_dict(
        AnimaLLMAdapter,
        adapter_state,
        quantization=FluxQuantization.NONE,
        compute_dtype=compute_dtype,
        device="cpu",
    )
    return transformer, adapter.eval()


def load_anima_vae(path: Path, *, dtype: torch.dtype) -> nn.Module:
    """Load the Qwen-Image VAE (stored with Wan-style keys)."""
    from diffusers import AutoencoderKLQwenImage
    from diffusers.loaders.single_file_utils import convert_wan_vae_to_diffusers

    state_dict = load_safetensors(path)
    if not any(key.startswith("encoder.down_blocks.") for key in state_dict):
        state_dict = convert_wan_vae_to_diffusers(state_dict)
    return _load_vae(AutoencoderKLQwenImage(), state_dict, dtype)


def anima_qwen3_config():
    """Qwen3-0.6B base. ComfyUI ships no ``config.json``, so it is spelled out here."""
    from transformers import Qwen3Config

    return Qwen3Config(
        vocab_size=151936,
        hidden_size=1024,
        intermediate_size=3072,
        num_hidden_layers=28,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=128,
        max_position_embeddings=32768,
        rms_norm_eps=1e-6,
        # The library default (10000) loads cleanly but yields wrong embeddings.
        rope_theta=1_000_000.0,
    )


def load_anima_qwen3(path: Path, *, compute_dtype: torch.dtype) -> nn.Module:
    return load_qwen3(
        path,
        None,
        compute_dtype=compute_dtype,
        quantization=FluxQuantization.NONE,
        config=anima_qwen3_config(),
    )


def load_anima_tokenizers(qwen_dir: Path, t5_dir: Path):
    """Return ``(qwen_tokenizer, t5_tokenizer)``; classes are explicit as there is no config.json."""
    from transformers import Qwen2Tokenizer, T5TokenizerFast

    return (
        Qwen2Tokenizer.from_pretrained(str(qwen_dir), local_files_only=True),
        T5TokenizerFast.from_pretrained(str(t5_dir), local_files_only=True),
    )
