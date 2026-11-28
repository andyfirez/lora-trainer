"""Anima LoRA trainer (flow matching on a Cosmos-Predict2 DiT, transformer only)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Optional

import torch
from torch import Tensor, nn

from src.trainer.anima.loading import (
    load_anima_dit,
    load_anima_qwen3,
    load_anima_tokenizers,
    load_anima_vae,
)
from src.trainer.anima.lora import ANIMA_TRANSFORMER_TARGETS, to_comfy_keys
from src.trainer.anima.text import AnimaTextEncoder
from src.trainer.base_trainer import TrainContext
from src.trainer.config import FluxFlowConfig, FluxQuantization
from src.trainer.flux.base import FluxBaseTrainer
from src.trainer.flux.flow import add_flow_noise, sample_sigmas
from src.trainer.flux.lora import export_flux_lora_state_dict, write_flux_lora
from src.trainer.flux.model_files import (
    resolve_tokenizer_dir,
    resolve_weights_file,
)
from src.trainer.sdxl.model_loader import resolve_vae_dtype

# The DiT's positional embedding covers 120 patches (16 px each) per side.
MAX_SIDE_PIXELS = 1920


def _file_fingerprint(*paths: Path) -> str:
    digest = hashlib.sha1()
    for path in paths:
        stat = path.stat()
        digest.update(f"{path}|{stat.st_size}|{stat.st_mtime_ns};".encode())
    return digest.hexdigest()[:12]


class AnimaLoRATrainer(FluxBaseTrainer):
    _tag = "anima"
    _model_label = "Anima"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        assert self._config.anima is not None, "anima config section is required"
        self._anima = self._config.anima

    @property
    def _quantization(self) -> FluxQuantization:
        return FluxQuantization.NONE

    @property
    def _flow(self) -> FluxFlowConfig:
        return self._anima.flow

    @property
    def _transformer_targets(self) -> str:
        return ANIMA_TRANSFORMER_TARGETS

    @property
    def _text_encoder_targets(self) -> dict[str, list[str]]:
        return {}  # the text encoder is never trained (enforced by TrainConfig)

    @property
    def _text_cache_tag(self) -> str:
        # The adapter lives in the DiT file, so embeddings depend on both weight files.
        return "anima_" + _file_fingerprint(
            resolve_weights_file("Anima diffusion model", self._anima.transformer_path),
            resolve_weights_file("Qwen3 weights", self._anima.qwen3.weights_path),
        )

    def _load_components(
        self, ctx: TrainContext
    ) -> tuple[nn.Module, nn.Module, nn.Module, Optional[nn.Module]]:
        cfg = self._anima
        compute_dtype = torch.bfloat16
        qwen_tokenizer, t5_tokenizer = load_anima_tokenizers(
            resolve_tokenizer_dir("Qwen3", cfg.qwen3.tokenizer_dir, require_config=False),
            resolve_tokenizer_dir("T5", cfg.t5_tokenizer_dir, require_config=False),
        )
        qwen = load_anima_qwen3(
            resolve_weights_file("Qwen3 weights", cfg.qwen3.weights_path), compute_dtype=compute_dtype
        )
        vae_dtype = resolve_vae_dtype(ctx.vae_dtype)
        vae = load_anima_vae(
            resolve_weights_file("Qwen-Image VAE", cfg.vae_path),
            dtype=compute_dtype if vae_dtype == torch.float16 else vae_dtype,
        )
        transformer, adapter = load_anima_dit(
            resolve_weights_file("Anima diffusion model", cfg.transformer_path),
            compute_dtype=compute_dtype,
            device=ctx.device,
        )
        text_encoder = AnimaTextEncoder(qwen, adapter, qwen_tokenizer, t5_tokenizer)
        return transformer, vae, text_encoder, None

    # ------------------------------------------------------------ latents and text

    def _encode_latents(self, vae: nn.Module, pixels: Tensor) -> Tensor:
        """``[B, 3, H, W]`` -> ``[B, 16, H/8, W/8]`` (distribution mean, unnormalized)."""
        height, width = pixels.shape[-2:]
        if max(height, width) > MAX_SIDE_PIXELS:
            raise ValueError(
                f"Anima supports image sides up to {MAX_SIDE_PIXELS}px, got {width}x{height}. "
                "Lower the dataset resolution or max bucket size."
            )
        return vae.encode(pixels.unsqueeze(2)).latent_dist.mode().squeeze(2)

    def _encode_text(self, captions: list[str], ctx: TrainContext) -> tuple[Tensor]:
        assert self._text_encoder_1 is not None
        with torch.no_grad(), torch.autocast(device_type=ctx.device.type, dtype=ctx.weight_dtype):
            hidden = self._text_encoder_1(captions)
        return (hidden.to(dtype=ctx.weight_dtype),)

    # --------------------------------------------------------------------- the step

    @staticmethod
    def _scale_latents(vae: nn.Module, latents: Tensor) -> Tensor:
        shape = (1, -1, 1, 1)
        mean = torch.tensor(vae.config.latents_mean, device=latents.device, dtype=latents.dtype).view(shape)
        std = torch.tensor(vae.config.latents_std, device=latents.device, dtype=latents.dtype).view(shape)
        return (latents - mean) / std

    def _flow_loss(self, latents: Tensor, text: tuple[Tensor, ...], ctx: TrainContext) -> Tensor:
        assert self._vae is not None and self._forward_transformer is not None
        device = ctx.device
        dtype = ctx.weight_dtype
        (text_hidden,) = text
        flow = self._flow

        # [B, C, 1, h, w]: the DiT is a video model with a single frame.
        x = self._scale_latents(self._vae, latents.to(device, torch.float32)).unsqueeze(2).to(dtype)
        batch_size, _, _, height, width = x.shape

        with torch.no_grad():
            noise = torch.randn_like(x)
            sigmas = sample_sigmas(batch_size, flow.timestep_distribution, flow.timestep_shift, device)
            noisy = add_flow_noise(x, noise, sigmas)
        target = noise - x

        with torch.autocast(device_type=device.type, dtype=dtype):
            pred = self._forward_transformer(
                hidden_states=noisy,
                timestep=sigmas,
                encoder_hidden_states=text_hidden,
                padding_mask=torch.zeros(1, 1, height, width, device=device, dtype=dtype),
                return_dict=False,
            )[0]
        return torch.nn.functional.mse_loss(pred.float(), target.float())

    # ----------------------------------------------------------------------- export

    def _export_weights(self, path: Path) -> None:
        config = self._config
        state = export_flux_lora_state_dict(
            self._lora_parts(), rank=config.lora_rank, alpha=config.lora_alpha
        )
        write_flux_lora(to_comfy_keys(state), path, config.output_format.value)
