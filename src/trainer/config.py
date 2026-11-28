"""LoRA training configuration — Pydantic model, serialized as YAML.

Persisted YAML omits runtime-only fields:
- Concept ``image_dir`` / ``prepared_dir`` are populated by ``resolve_concepts`` and
  stripped by ``to_yaml`` (see ``ResolvedConceptPaths``).
- Sampling prompt/size fields on ``TrainConfig`` are a runtime overlay applied via
  ``resolve_sampling`` from a persisted ``SamplingConfig`` entity during sampling jobs.
"""

from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING, Any, Literal, Optional, Self, TypeAlias

import yaml
from pydantic import BaseModel, Field, model_validator

from src.trainer.optimizer_config import OptimizerConfig
from src.trainer.gpu_resolution import (
    FORBIDDEN_GLOBAL_GPU_KEYS,
    resolve_gpu_config,
    strip_global_gpu_keys,
    strip_gpu_overrides_matching_defaults,
)

if TYPE_CHECKING:
    from src.sampler.config import SamplingConfig
    from src.settings.models import GpuDefaultsSettings
    from src.trainer.concept_resolution import ResolvedConceptPaths
    from src.trainer.gpu_resolution import ResolvedGpuConfig


class ModelType(StrEnum):
    """Base model family a LoRA is trained on. Selects trainer and config sections."""

    SDXL = "sdxl"
    FLUX1 = "flux1"
    FLUX2_KLEIN = "flux2_klein"
    ANIMA = "anima"

    @property
    def is_flux(self) -> bool:
        return self in (ModelType.FLUX1, ModelType.FLUX2_KLEIN)

    @property
    def is_flow_dit(self) -> bool:
        """Flow-matching DiT families: local component files and bfloat16 training."""
        return self != ModelType.SDXL


class Flux1Variant(StrEnum):
    DEV = "dev"
    SCHNELL = "schnell"


class FluxQuantization(StrEnum):
    NONE = "none"
    FP8 = "fp8"
    NF4 = "nf4"


class FluxTimestepDistribution(StrEnum):
    UNIFORM = "uniform"
    LOGIT_NORMAL = "logit_normal"


class OutputFormat(StrEnum):
    SAFETENSORS = "safetensors"
    PT = "pt"


class LRScheduler(StrEnum):
    CONSTANT = "constant"
    CONSTANT_WITH_WARMUP = "constant_with_warmup"
    LINEAR = "linear"
    COSINE = "cosine"
    COSINE_WITH_RESTARTS = "cosine_with_restarts"
    POLYNOMIAL = "polynomial"


class WeightDtype(StrEnum):
    FLOAT_32 = "float32"
    FLOAT_16 = "float16"
    BFLOAT_16 = "bfloat16"


class VaeDtype(StrEnum):
    AUTO = "auto"
    FLOAT_32 = "float32"
    FLOAT_16 = "float16"
    BFLOAT_16 = "bfloat16"


class SampleScheduler(StrEnum):
    EULER = "euler"
    EULER_A = "euler_a"
    DDIM = "ddim"
    DPM_PP = "dpm++"


RUNTIME_SAMPLING_FIELDS: tuple[str, ...] = (
    "sample_prompts",
    "sample_negative_prompt",
    "sample_steps",
    "sample_cfg_scale",
    "sample_width",
    "sample_height",
    "sample_scheduler",
    "sample_vae_tiling",
    "sample_vae_fp32",
    "sample_offload_unet_before_decode",
)

FORBIDDEN_INLINE_SAMPLING_KEYS: frozenset[str] = frozenset(
    {
        *RUNTIME_SAMPLING_FIELDS,
        "post_training_sampling_config_id",
    }
)

FORBIDDEN_DEPRECATED_TRAIN_KEYS: frozenset[str] = frozenset({
    "sample_after_training",
    "learning_rate",
    "sampling_enabled",
    "sampling_config_id",
})

FORBIDDEN_DEPRECATED_CONCEPT_KEYS: frozenset[str] = frozenset({"image_dir", "prepared_dir"})

FORBIDDEN_ENTITY_GPU_KEYS: frozenset[str] = FORBIDDEN_GLOBAL_GPU_KEYS

TrainablePart: TypeAlias = Literal["unet", "text_encoder_1", "text_encoder_2"]


class ConceptConfig(BaseModel):
    """Dataset concept for training. ``image_dir``/``prepared_dir`` are runtime-resolved paths."""

    dataset_id: int
    image_dir: str | None = None  # runtime: set by resolve_concepts, not persisted
    prepared_dir: str | None = None  # runtime: set by resolve_concepts, not persisted
    caption_extension: str = ".txt"
    trigger_words: list[str] = Field(default_factory=list)
    caption_suffix: str = ""
    repeats: int = Field(default=3, ge=1)


class CaptionProcessingConfig(BaseModel):
    """Per-step caption augmentation. Tags are the comma-separated parts of a caption.

    ``keep_tokens`` counts from the start of the final caption, so prepended trigger words
    are included in it.
    """

    shuffle_tags: bool = False
    keep_tokens: int = Field(default=0, ge=0)
    dropout_rate: float = Field(default=0.0, ge=0.0, le=1.0)

    @property
    def enabled(self) -> bool:
        """Whether captions change between steps (``keep_tokens`` alone changes nothing)."""
        return self.shuffle_tags or self.dropout_rate > 0


class ModelPartConfig(BaseModel):
    train: bool = True
    weight_dtype: WeightDtype = WeightDtype.FLOAT_16
    learning_rate: float = Field(default=5e-5, gt=0.0)


class LoggingConfig(BaseModel):
    use_ui_logger: bool = True
    log_every: int = Field(default=1, ge=1)
    log_dir: Optional[str] = None


class TextEncoderFiles(BaseModel):
    """Local text encoder: a single weights file plus a directory with tokenizer + config.json."""

    weights_path: str = ""
    tokenizer_dir: str = ""


class FluxFlowConfig(BaseModel):
    """Flow-matching hyperparameters (OneTrainer defaults)."""

    timestep_distribution: FluxTimestepDistribution = FluxTimestepDistribution.LOGIT_NORMAL
    timestep_shift: float = Field(default=3.0, gt=0.0)
    guidance_scale: float = Field(default=1.0, gt=0.0)


class Flux1Config(BaseModel):
    """Flux.1 (dev / schnell) model files and flow settings.

    Part mapping onto ``TrainConfig``: ``unet`` = transformer, ``text_encoder_1`` = CLIP-L,
    ``text_encoder_2`` = T5-XXL.
    """

    variant: Flux1Variant = Flux1Variant.DEV
    transformer_path: str = ""
    vae_path: str = ""
    clip_l: TextEncoderFiles = Field(default_factory=TextEncoderFiles)
    t5: TextEncoderFiles = Field(default_factory=TextEncoderFiles)
    quantization: FluxQuantization = FluxQuantization.FP8
    t5_sequence_length: int = Field(default=512, ge=64, le=512)
    flow: FluxFlowConfig = Field(default_factory=FluxFlowConfig)


class Flux2KleinConfig(BaseModel):
    """FLUX.2 Klein model files and flow settings.

    Part mapping onto ``TrainConfig``: ``unet`` = transformer, ``text_encoder_1`` = Qwen3.
    """

    transformer_path: str = ""
    vae_path: str = ""
    qwen3: TextEncoderFiles = Field(default_factory=TextEncoderFiles)
    quantization: FluxQuantization = FluxQuantization.FP8
    text_sequence_length: int = Field(default=512, ge=64, le=1024)
    flow: FluxFlowConfig = Field(default_factory=FluxFlowConfig)


class AnimaFlowConfig(FluxFlowConfig):
    """Shift 1.0 with logit-normal timesteps is the "sigmoid" sampling of Anima trainers."""

    timestep_shift: float = Field(default=1.0, gt=0.0)


class AnimaConfig(BaseModel):
    """Anima model files (ComfyUI single files) and flow settings.

    Only the diffusion transformer (``unet``) is trained. Its file also holds the LLM
    adapter; the T5 tokenizer is needed without any T5 weights.
    """

    transformer_path: str = ""
    vae_path: str = ""
    qwen3: TextEncoderFiles = Field(default_factory=TextEncoderFiles)
    t5_tokenizer_dir: str = ""
    flow: AnimaFlowConfig = Field(default_factory=AnimaFlowConfig)


class TrainConfig(BaseModel):
    """SDXL LoRA training configuration. Serialized to/from YAML."""

    # Model
    model_type: ModelType = ModelType.SDXL
    base_model_name: str = ""  # SDXL checkpoint; other models use their own section
    flux1: Optional[Flux1Config] = None
    flux2_klein: Optional[Flux2KleinConfig] = None
    anima: Optional[AnimaConfig] = None
    output_dir: str = ""
    lora_name: str = "lora"
    output_format: OutputFormat = OutputFormat.SAFETENSORS

    # LoRA
    lora_rank: int = Field(default=32, ge=1, le=256)
    lora_alpha: float = Field(default=32.0, gt=0.0)
    lora_dropout: float = Field(default=0.0, ge=0.0, lt=1.0)

    # Training targets
    unet: ModelPartConfig = Field(
        default_factory=lambda: ModelPartConfig(train=True, weight_dtype=WeightDtype.FLOAT_16, learning_rate=5e-5)
    )
    text_encoder_1: ModelPartConfig = Field(
        default_factory=lambda: ModelPartConfig(train=False, weight_dtype=WeightDtype.FLOAT_16, learning_rate=5e-5)
    )
    text_encoder_2: ModelPartConfig = Field(
        default_factory=lambda: ModelPartConfig(train=False, weight_dtype=WeightDtype.FLOAT_16, learning_rate=5e-5)
    )

    caption_processing: CaptionProcessingConfig = Field(default_factory=CaptionProcessingConfig)

    # Training hyperparameters
    epochs: int = Field(default=30, ge=1)
    batch_size: int = Field(default=1, ge=1)
    gradient_accumulation_steps: int = Field(default=1, ge=1)
    lr_scheduler: LRScheduler = LRScheduler.CONSTANT
    lr_warmup_steps: int = Field(default=0, ge=0)
    optimizer: OptimizerConfig = Field(default_factory=OptimizerConfig.defaults)
    min_snr_gamma: float = Field(default=5.0, ge=0.0)
    noise_offset: float = Field(default=0.0357, ge=0.0)
    clip_skip: int = Field(default=2, ge=1)

    # Data
    resolution: int = Field(default=1024, ge=64, le=2048)
    enable_bucket: bool = False
    bucket_reso_steps: int = Field(default=64, ge=8, le=512)
    min_bucket_reso: int = Field(default=512, ge=64, le=2048)
    max_bucket_reso: int = Field(default=2048, ge=64, le=2048)
    bucket_no_upscale: bool = True
    concepts: list[ConceptConfig] = Field(default_factory=list)

    # Optimization
    gradient_checkpointing: bool = True
    mixed_precision: WeightDtype | None = None
    seed: Optional[int] = None

    # Caching (latents + text encoder outputs)
    cache_latents: bool = True
    cache_latents_to_disk: bool = False
    cache_text_encoder_outputs: bool = True
    cache_text_encoder_outputs_to_disk: bool = False

    # GPU overrides (sparse in entity YAML; resolved values in job snapshots)
    vae_dtype: VaeDtype | None = None

    # Snapshot/runtime GPU fields (explicit in job YAML; omitted from entity YAML)
    tf32: bool | None = None
    attention_mechanism: Literal["default", "sdpa", "xformers"] | None = None

    # DataLoader
    num_dataloader_workers: int = Field(default=0, ge=0)
    dataloader_pin_memory: bool = True

    # Compile
    torch_compile: bool = False

    # Checkpointing
    checkpointing_enabled: bool = True
    save_every_n_epochs: int = Field(default=1, ge=1)
    resume_from_checkpoint: Optional[str] = None

    # Runtime sampling overlay (populated from SamplingConfig during sampling jobs)
    sample_prompts: list[str] = Field(default_factory=list)
    sample_negative_prompt: str = ""
    sample_steps: int = Field(default=30, ge=1)
    sample_cfg_scale: float = Field(default=7.5, gt=0.0)
    sample_width: Optional[int] = Field(default=None, ge=64, le=2048)
    sample_height: Optional[int] = Field(default=None, ge=64, le=2048)
    sample_scheduler: SampleScheduler = SampleScheduler.EULER
    sample_vae_tiling: bool = True
    sample_vae_fp32: bool = False
    sample_offload_unet_before_decode: bool = True

    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    @classmethod
    def from_yaml(cls, yaml_str: str, *, snapshot: bool = False) -> "TrainConfig":
        data = yaml.safe_load(yaml_str) or {}
        if not isinstance(data, dict):
            data = {}
        if not snapshot:
            data = strip_global_gpu_keys(data)
        return cls.model_validate(data)

    @classmethod
    def from_snapshot_yaml(cls, yaml_str: str) -> "TrainConfig":
        return cls.from_yaml(yaml_str, snapshot=True)

    def resolve_gpu(self, defaults: "GpuDefaultsSettings") -> "ResolvedGpuConfig":
        from src.trainer.gpu_resolution import ResolvedGpuConfig

        if self.tf32 is not None and self.attention_mechanism is not None:
            return ResolvedGpuConfig(
                tf32=self.tf32,
                attention_mechanism=self.attention_mechanism,
                mixed_precision=self.mixed_precision or defaults.mixed_precision,
                vae_dtype=self.vae_dtype or defaults.vae_dtype,
                sample_vae_tiling=defaults.sample_vae_tiling,
            )
        return resolve_gpu_config(
            defaults=defaults,
            mixed_precision=self.mixed_precision,
            vae_dtype=self.vae_dtype,
        )

    def with_resolved_gpu(self, defaults: "GpuDefaultsSettings") -> "TrainConfig":
        resolved = self.resolve_gpu(defaults)
        return self.model_copy(update=resolved.as_train_fields())

    def _entity_yaml_data(self) -> dict[str, object]:
        from src.settings.app_settings import settings

        data = self.model_dump(mode="json", exclude_none=True)
        for concept in data.get("concepts", []):
            concept.pop("image_dir", None)
            concept.pop("prepared_dir", None)
        for field in RUNTIME_SAMPLING_FIELDS:
            data.pop(field, None)
        for field in FORBIDDEN_ENTITY_GPU_KEYS:
            data.pop(field, None)
        return strip_gpu_overrides_matching_defaults(data, settings.gpu_defaults)

    def resolve_concepts(self, paths: dict[int, ResolvedConceptPaths]) -> TrainConfig:
        from src.trainer.concept_resolution import ResolvedConceptPaths

        resolved: list[ConceptConfig] = []
        for concept in self.concepts:
            entry = paths.get(concept.dataset_id)
            if entry is None:
                raise ValueError(f"Dataset with id={concept.dataset_id} not found")
            if not isinstance(entry, ResolvedConceptPaths):
                raise TypeError("paths values must be ResolvedConceptPaths")
            resolved.append(
                concept.model_copy(
                    update={
                        "image_dir": entry.image_dir,
                        "prepared_dir": entry.prepared_dir,
                    }
                )
            )
        return self.model_copy(update={"concepts": resolved})

    def resolve_sampling(self, sampling: SamplingConfig) -> TrainConfig:
        from src.sampler.config import SamplingConfig
        from src.trainer.sdxl.caption import (
            apply_trigger_words_to_sample_prompts,
            collect_trigger_words,
        )

        if not isinstance(sampling, SamplingConfig):
            raise TypeError("sampling must be a SamplingConfig instance")
        merged = self.model_copy(update=sampling.build_sampling_field_updates())
        return merged.model_copy(
            update={
                "sample_prompts": apply_trigger_words_to_sample_prompts(
                    merged.sample_prompts,
                    collect_trigger_words(self.concepts),
                )
            }
        )

    def to_yaml(self) -> str:
        return yaml.dump(self._entity_yaml_data(), allow_unicode=True, sort_keys=False)

    def to_snapshot_yaml(self) -> str:
        data = self.model_dump(mode="json", exclude_none=True)
        for concept in data.get("concepts", []):
            concept.pop("image_dir", None)
            concept.pop("prepared_dir", None)
        for field in RUNTIME_SAMPLING_FIELDS:
            data.pop(field, None)
        return yaml.dump(data, allow_unicode=True, sort_keys=False)

    @classmethod
    def default_yaml(cls) -> str:
        return cls().to_yaml()

    @model_validator(mode="before")
    @classmethod
    def apply_flux_part_defaults(cls, data: Any) -> Any:
        """Flow DiT parts default to bfloat16 weights (fp16 overflows in these transformers)."""
        if not isinstance(data, dict):
            return data
        raw_type = data.get("model_type", ModelType.SDXL)
        try:
            model_type = ModelType(raw_type)
        except ValueError:
            return data
        if not model_type.is_flow_dit:
            return data
        patched = dict(data)
        if patched.get("mixed_precision") is None:
            patched["mixed_precision"] = WeightDtype.BFLOAT_16.value
        for part in ("unet", "text_encoder_1", "text_encoder_2"):
            part_data = patched.get(part)
            if part_data is None:
                patched[part] = {"weight_dtype": WeightDtype.BFLOAT_16.value}
            elif isinstance(part_data, dict) and "weight_dtype" not in part_data:
                patched[part] = {**part_data, "weight_dtype": WeightDtype.BFLOAT_16.value}
        for part in ("unet",):
            part_data = patched[part]
            if isinstance(part_data, dict) and "learning_rate" not in part_data:
                default_lr = 3e-4 if model_type == ModelType.ANIMA else 1e-4
                patched[part] = {**part_data, "learning_rate": default_lr}
        return patched

    @model_validator(mode="after")
    def normalize_model_sections(self) -> Self:
        """Keep only the config section matching ``model_type`` (creating defaults if missing)."""
        sections: dict[ModelType, tuple[str, type[BaseModel]]] = {
            ModelType.FLUX1: ("flux1", Flux1Config),
            ModelType.FLUX2_KLEIN: ("flux2_klein", Flux2KleinConfig),
            ModelType.ANIMA: ("anima", AnimaConfig),
        }
        for model_type, (name, factory) in sections.items():
            if model_type != self.model_type:
                setattr(self, name, None)
            elif getattr(self, name) is None:
                setattr(self, name, factory())
        if self.model_type == ModelType.FLUX2_KLEIN:
            # Klein has a single text encoder (Qwen3 = text_encoder_1).
            self.text_encoder_2 = self.text_encoder_2.model_copy(update={"train": False})
        if self.model_type == ModelType.ANIMA:
            self.unet = self.unet.model_copy(update={"train": True})
            self.text_encoder_1 = self.text_encoder_1.model_copy(update={"train": False})
            self.text_encoder_2 = self.text_encoder_2.model_copy(update={"train": False})
        return self

    @model_validator(mode="after")
    def sync_te_cache_with_training(self) -> Self:
        """Cached text embeddings are impossible when encoders or captions change per step."""
        if self.text_encoder_1.train or self.text_encoder_2.train or self.caption_processing.enabled:
            self.cache_text_encoder_outputs = False
            self.cache_text_encoder_outputs_to_disk = False
        return self

    def resolve_learning_rate(self, part: TrainablePart) -> float:
        return getattr(self, part).learning_rate

    def validate_gpu(self) -> None:
        from src.settings.app_settings import settings
        from src.trainer.gpu_config_validation import validate_gpu_config

        resolved = self.resolve_gpu(settings.gpu_defaults)
        validate_gpu_config(
            attention_mechanism=resolved.attention_mechanism,
            mixed_precision=resolved.mixed_precision,
            vae_dtype=resolved.vae_dtype,
            model_type=self.model_type,
        )

    def display_base_model_name(self) -> str:
        """Human-readable base model reference stored on the Lora row."""
        if self.model_type == ModelType.FLUX1 and self.flux1 is not None:
            return self.flux1.transformer_path or "unknown"
        if self.model_type == ModelType.FLUX2_KLEIN and self.flux2_klein is not None:
            return self.flux2_klein.transformer_path or "unknown"
        if self.model_type == ModelType.ANIMA and self.anima is not None:
            return self.anima.transformer_path or "unknown"
        return self.base_model_name or "unknown"

    def validate_model_files(self) -> None:
        """Raise ``ValueError`` when required local model files for ``model_type`` are missing."""
        if self.model_type == ModelType.SDXL:
            return
        from src.trainer.flux.model_files import validate_model_files

        validate_model_files(self)
