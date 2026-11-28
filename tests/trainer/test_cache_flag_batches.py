"""The training loop must give ``_compute_loss`` pixels whenever latents are not cached."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from diffusers import DDPMScheduler
from PIL import Image
from src.trainer.config import ConceptConfig, ModelPartConfig, ModelType, TrainConfig, WeightDtype
from src.trainer.flux1.trainer import Flux1LoRATrainer
from src.trainer.optimizer_config import Optimizer, OptimizerConfig
from src.trainer.sdxl.trainer import SDXLLoRATrainer

CAPTION = "trigger"


class _FakeVae(torch.nn.Module):
    dtype = torch.float32
    config = SimpleNamespace(scaling_factor=1.0)

    def __init__(self) -> None:
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1), requires_grad=False)

    def encode(self, pixels: torch.Tensor) -> SimpleNamespace:
        latents = torch.nn.functional.avg_pool2d(pixels, 8)
        return SimpleNamespace(latent_dist=SimpleNamespace(sample=lambda: latents))


class _CpuLoopMixin:
    """Run the real ``train()`` loop and ``_compute_loss`` on CPU without model files."""

    def _setup_model(self, ctx):
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.losses: list[float] = []
        self._vae = _FakeVae()
        return [{"params": [self.weight], "lr": 1e-3}]

    def _set_train_mode(self) -> None:
        pass

    @staticmethod
    def _validate_config(config) -> None:
        pass

    def _save_final(self, config) -> None:
        pass

    def _compute_loss(self, batch, ctx):
        cpu_ctx = replace(ctx, device=torch.device("cpu"), weight_dtype=torch.float32)
        loss = super()._compute_loss(batch, cpu_ctx)
        self.losses.append(loss.item())
        return loss


class _SdxlTrainer(_CpuLoopMixin, SDXLLoRATrainer):
    def _setup_model(self, ctx):
        groups = super()._setup_model(ctx)
        self._noise_scheduler = DDPMScheduler()
        self._unet = lambda latents, *args, **kwargs: SimpleNamespace(sample=latents * self.weight)
        return groups

    def _set_train_mode(self) -> None:
        pass

    def _build_caches(self, ctx, all_paths, all_pairs, on_progress) -> None:
        if ctx.config.cache_latents:
            self._latent_cache = {str(p): torch.zeros(3, 8, 8) for p in all_paths}
        if ctx.config.cache_text_encoder_outputs:
            self._te_cache = {CAPTION: (torch.zeros(1, 1, 4), torch.zeros(1, 4))}

    def _encode_prompt(self, captions, *args, **kwargs):
        return torch.zeros(len(captions), 1, 4), torch.zeros(len(captions), 4)


class _FluxTrainer(_CpuLoopMixin, Flux1LoRATrainer):
    def _build_caches(self, ctx, all_paths, all_pairs, on_progress) -> None:
        if ctx.config.cache_latents:
            self._latent_cache = {str(p): torch.zeros(3, 8, 8) for p in all_paths}
        if ctx.config.cache_text_encoder_outputs:
            self._text_cache = {CAPTION: (torch.zeros(1, 1, 4),)}

    def _encode_text(self, captions, ctx):
        return (torch.zeros(len(captions), 1, 4),)

    def _flow_loss(self, latents, text, ctx):
        return (latents * self.weight).pow(2).mean()


@pytest.mark.parametrize("cache_text", [False, True])
@pytest.mark.parametrize("cache_latents", [False, True])
@pytest.mark.parametrize(
    ("trainer_class", "model_type"),
    [(_SdxlTrainer, ModelType.SDXL), (_FluxTrainer, ModelType.FLUX1)],
)
def test_train_loop_with_each_cache_flag_combination(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    trainer_class: type,
    model_type: ModelType,
    cache_latents: bool,
    cache_text: bool,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    image_dir = tmp_path / "images"
    prepared_dir = tmp_path / "prepared"
    image_dir.mkdir()
    prepared_dir.mkdir()
    Image.new("RGB", (64, 64)).save(image_dir / "sample.png")
    Image.new("RGB", (64, 64)).save(prepared_dir / "sample.jpg")

    frozen = ModelPartConfig(train=False, weight_dtype=WeightDtype.FLOAT_32)
    config = TrainConfig(
        model_type=model_type,
        concepts=[
            ConceptConfig(
                dataset_id=1,
                image_dir=str(image_dir),
                prepared_dir=str(prepared_dir),
                trigger_words=[CAPTION],
                repeats=1,
            )
        ],
        resolution=64,
        optimizer=OptimizerConfig(type=Optimizer.ADAMW),
        enable_bucket=False,
        epochs=1,
        batch_size=1,
        num_dataloader_workers=0,
        checkpointing_enabled=False,
        text_encoder_1=frozen,
        text_encoder_2=frozen,
        cache_latents=cache_latents,
        cache_text_encoder_outputs=cache_text,
    )
    trainer = trainer_class(config, work_dir=tmp_path / "work")

    trainer.train()

    assert len(trainer.losses) == 1
