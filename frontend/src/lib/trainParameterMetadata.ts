import type { ParameterMeta } from "./parameterUtils";
import { buildParameterLookup } from "./parameterUtils";

export const TRAIN_PARAMETER_METADATA: ParameterMeta[] = [
  // Model
  {
    key: "base_model_name",
    label: "Base Model",
    section: "Model",
    shortHint: "Local path to an SDXL .safetensors or .ckpt checkpoint file.",
    description:
      "Absolute path or a path relative to Base Models root. Must point to a single checkpoint file (for example a ComfyUI SDXL .safetensors), not a folder or HuggingFace model ID.",
    defaultValue: "",
    showInlineHint: false,
    recommendedValue: "",
  },
  {
    key: "anima.transformer_path",
    label: "Anima Diffusion Model",
    section: "Model",
    shortHint: "Single .safetensors file with the Anima diffusion model.",
    description:
      "ComfyUI diffusion model file (base, turbo or a community merge) in bf16 or fp16. It also contains the LLM adapter. fp8 files are not supported.",
    defaultValue: '""',
    showInlineHint: false,
    recommendedValue: "",
  },
  {
    key: "anima.vae_path",
    label: "Anima VAE",
    section: "Model",
    shortHint: "Qwen-Image VAE file.",
    description:
      "qwen_image_vae.safetensors from the Anima release.",
    defaultValue: '""',
    showInlineHint: false,
    recommendedValue: "",
  },
  {
    key: "anima.qwen3.weights_path",
    label: "Anima Qwen3 Weights",
    section: "Model",
    shortHint: "Qwen3-0.6B base text encoder file.",
    description:
      "qwen_3_06b_base.safetensors from the Anima release.",
    defaultValue: '""',
    showInlineHint: false,
    recommendedValue: "",
  },
  {
    key: "anima.qwen3.tokenizer_dir",
    label: "Anima Qwen3 Tokenizer Folder",
    section: "Model",
    shortHint: "Folder with the Qwen tokenizer files.",
    description:
      "Directory with vocab.json and merges.txt (or tokenizer.json), for example ComfyUI comfy/text_encoders/qwen25_tokenizer. config.json is not needed.",
    defaultValue: '""',
    showInlineHint: false,
    recommendedValue: "",
  },
  {
    key: "anima.t5_tokenizer_dir",
    label: "Anima T5 Tokenizer Folder",
    section: "Model",
    shortHint: "Folder with the T5 tokenizer files.",
    description:
      "Directory with tokenizer.json or spiece.model, for example ComfyUI comfy/text_encoders/t5_tokenizer. No T5 weights are used.",
    defaultValue: '""',
    showInlineHint: false,
    recommendedValue: "",
  },
  {
    key: "anima.flow.timestep_distribution",
    label: "Anima Timestep Distribution",
    section: "Model",
    shortHint: "How noise levels are sampled during training.",
    description:
      "logit_normal with shift 1.0 is the sigmoid sampling used by Anima trainers. uniform samples every noise level equally.",
    defaultValue: "logit_normal",
    constraints: "logit_normal | uniform",
    showInlineHint: false,
    recommendedValue: "logit_normal",
    valueOptions: [
      { value: "logit_normal", description: "Concentrates on middle noise levels." },
      { value: "uniform", description: "All noise levels equally likely." },
    ],
  },
  {
    key: "anima.flow.timestep_shift",
    label: "Anima Timestep Shift",
    section: "Model",
    shortHint: "Shifts sampled noise levels toward higher noise.",
    description: "See flux1.flow.timestep_shift; same formula. Anima is usually trained without shift.",
    defaultValue: "1.0",
    constraints: "> 0",
    showInlineHint: false,
    recommendedValue: "1.0",
    rangeGuidance: [
      { range: "1.0", description: "No shift (default)." },
      { range: "3.0", description: "The shift ComfyUI samples with." },
    ],
  },
  {
    key: "caption_processing.shuffle_tags",
    label: "Shuffle Tags",
    section: "Data",
    shortHint: "Reorder comma-separated tags every step.",
    description:
      "Shuffles the comma-separated tags after the first Keep Tokens ones each time an image is used. For tag-style captions only. Disables the text encoder output cache.",
    defaultValue: "false",
    recommendedValue: "false",
  },
  {
    key: "caption_processing.keep_tokens",
    label: "Keep Tokens",
    section: "Data",
    shortHint: "Number of leading tags that are never shuffled.",
    description:
      "Counted from the start of the final caption, so trigger words are included. Only matters when Shuffle Tags is on.",
    defaultValue: "0",
    constraints: "≥ 0",
    recommendedValue: "1 with a trigger word",
    rangeGuidance: [
      { range: "0", description: "Every tag may move." },
      { range: "1–3", description: "Keeps the trigger words first." },
    ],
  },
  {
    key: "caption_processing.dropout_rate",
    label: "Caption Dropout",
    section: "Data",
    shortHint: "Probability of training a step with an empty caption.",
    description:
      "Replaces the whole caption, trigger words included, with an empty one at this probability. Disables the text encoder output cache.",
    defaultValue: "0",
    constraints: "0–1",
    recommendedValue: "0",
    rangeGuidance: [
      { range: "0", description: "Off." },
      { range: "0.05", description: "Common value for Anima LoRAs." },
    ],
  },
  {
    key: "model_type",
    label: "Base Model Type",
    section: "Model",
    shortHint: "Model family this LoRA is trained on; selects the trainer and the model-file fields.",
    description:
      "Chooses the base model family. sdxl uses a single SDXL checkpoint (base_model_name). flux1 (Flux.1 dev/schnell) and flux2_klein (FLUX.2 Klein) use the flux1 / flux2_klein sections with one local file per component; anima uses the anima section. Flux and Anima require bfloat16 mixed precision.",
    defaultValue: "sdxl",
    constraints: "sdxl | flux1 | flux2_klein | anima",
    showInlineHint: false,
    recommendedValue: "sdxl",
    valueOptions: [
      { value: "sdxl", description: "Stable Diffusion XL: UNet LoRA from a single checkpoint file." },
      { value: "flux1", description: "Flux.1 dev or schnell: transformer + VAE + CLIP-L + T5-XXL." },
      { value: "flux2_klein", description: "FLUX.2 Klein: transformer + VAE + Qwen3 text encoder." },
      { value: "anima", description: "Anima: diffusion model + Qwen-Image VAE + Qwen3-0.6B; transformer LoRA only." },
    ],
  },
  {
    key: "flux1.variant",
    label: "Flux.1 Variant",
    section: "Model",
    shortHint: "Flux.1 dev (guidance-distilled) or schnell (timestep-distilled).",
    description:
      "Informational check against the loaded transformer: dev has a guidance embedder, schnell does not. The trainer logs a warning when the variant does not match the weights.",
    defaultValue: "dev",
    constraints: "dev | schnell",
    showInlineHint: false,
    recommendedValue: "dev",
    valueOptions: [
      { value: "dev", description: "Flux.1 dev; trained with guidance_scale fed to the guidance embedder." },
      { value: "schnell", description: "Flux.1 schnell; no guidance embedder, Apache-2.0 license." },
    ],
  },
  {
    key: "flux1.quantization",
    label: "Flux.1 Quantization",
    section: "Model",
    shortHint: "Weight-only quantization of the transformer (and T5) to fit in VRAM.",
    description:
      "fp8 stores weights as float8_e4m3fn (about 12 GB for Flux.1 transformer) and dequantizes per layer. nf4 uses bitsandbytes 4-bit (about 7 GB) and needs CUDA. none keeps bf16 weights (about 24 GB). Text encoders use fp8 whenever quantization is not none.",
    defaultValue: "fp8",
    constraints: "none | fp8 | nf4",
    showInlineHint: false,
    recommendedValue: "fp8",
    valueOptions: [
      { value: "none", description: "bf16 weights; needs a 24 GB+ GPU for Flux.1." },
      { value: "fp8", description: "Default; fits Flux.1 LoRA training on 16 GB GPUs." },
      { value: "nf4", description: "Lowest VRAM; slightly lower fidelity than fp8." },
    ],
  },
  {
    key: "flux1.transformer_path",
    label: "Flux.1 Transformer",
    section: "Model",
    shortHint: "Single .safetensors file with the Flux.1 transformer weights.",
    description:
      "Absolute path (or path relative to Base Models root) to one .safetensors file containing the Flux.1 transformer (ComfyUI or diffusers key layout). Folders and Hugging Face ids are not supported; nothing is downloaded.",
    defaultValue: '""',
    showInlineHint: false,
    recommendedValue: "",
  },
  {
    key: "flux1.vae_path",
    label: "Flux.1 VAE",
    section: "Model",
    shortHint: "Single .safetensors file with the Flux.1 VAE (ae.safetensors).",
    description: "Path to the Flux.1 autoencoder weights (16 latent channels).",
    defaultValue: '""',
    showInlineHint: false,
    recommendedValue: "",
  },
  {
    key: "flux1.clip_l.weights_path",
    label: "CLIP-L Weights",
    section: "Model",
    shortHint: "Single .safetensors file with the CLIP-L text encoder.",
    description: "Path to the CLIP-L text encoder weights (for example clip_l.safetensors).",
    defaultValue: '""',
    showInlineHint: false,
    recommendedValue: "",
  },
  {
    key: "flux1.clip_l.tokenizer_dir",
    label: "CLIP-L Tokenizer Folder",
    section: "Model",
    shortHint: "Local folder with config.json and the CLIP tokenizer files.",
    description:
      "Directory containing config.json and tokenizer files (vocab.json/merges.txt or tokenizer.json) for CLIP-L. Used offline; nothing is downloaded.",
    defaultValue: '""',
    showInlineHint: false,
    recommendedValue: "",
  },
  {
    key: "flux1.t5.weights_path",
    label: "T5-XXL Weights",
    section: "Model",
    shortHint: "Single .safetensors file with the T5-XXL encoder.",
    description: "Path to the T5-XXL encoder weights (for example t5xxl_fp16.safetensors).",
    defaultValue: '""',
    showInlineHint: false,
    recommendedValue: "",
  },
  {
    key: "flux1.t5.tokenizer_dir",
    label: "T5-XXL Tokenizer Folder",
    section: "Model",
    shortHint: "Local folder with config.json and the T5 tokenizer files.",
    description:
      "Directory containing config.json and tokenizer files (tokenizer.json or spiece.model) for T5-XXL. Used offline.",
    defaultValue: '""',
    showInlineHint: false,
    recommendedValue: "",
  },
  {
    key: "flux1.t5_sequence_length",
    label: "T5 Sequence Length",
    section: "Model",
    shortHint: "Token length for T5 prompts (512 for dev, 256 for schnell).",
    description:
      "Captions are padded/truncated to this many T5 tokens. Cached embeddings are tagged with this value and re-encoded when it changes.",
    defaultValue: "512",
    constraints: "64–512",
    yamlOnly: true,
    showInlineHint: false,
    recommendedValue: "512",
    rangeGuidance: [
      { range: "256", description: "Flux.1 schnell default; less memory for cached embeddings." },
      { range: "512", description: "Flux.1 dev default." },
    ],
  },
  {
    key: "flux1.flow.timestep_distribution",
    label: "Flux.1 Timestep Distribution",
    section: "Model",
    shortHint: "How noise levels are sampled each step.",
    description:
      "logit_normal concentrates training on mid noise levels and is the usual choice for flow-matching models. uniform samples all levels equally.",
    defaultValue: "logit_normal",
    constraints: "logit_normal | uniform",
    showInlineHint: false,
    recommendedValue: "logit_normal",
    valueOptions: [
      { value: "logit_normal", description: "Default; emphasizes mid-range noise levels." },
      { value: "uniform", description: "Equal weight on all noise levels." },
    ],
  },
  {
    key: "flux1.flow.timestep_shift",
    label: "Flux.1 Timestep Shift",
    section: "Model",
    shortHint: "Shifts sampled noise levels toward higher noise.",
    description:
      "Applies sigma' = s*sigma / (1 + (s-1)*sigma). Values above 1 spend more training steps at high noise, which suits high resolutions. 1.0 disables shifting.",
    defaultValue: "3.0",
    constraints: "> 0",
    showInlineHint: false,
    recommendedValue: "3.0",
    rangeGuidance: [
      { range: "1.0", description: "No shift." },
      { range: "3.0", description: "Default; matches Flux inference shift at 1024px." },
    ],
  },
  {
    key: "flux1.flow.guidance_scale",
    label: "Flux.1 Guidance Scale",
    section: "Model",
    shortHint: "Value fed to the guidance embedder (Flux.1 dev only).",
    description:
      "Used only when the transformer has a guidance embedder (dev). Training with 1.0 is the common choice; ignored for schnell.",
    defaultValue: "1.0",
    constraints: "> 0",
    showInlineHint: false,
    recommendedValue: "1.0",
    rangeGuidance: [
      { range: "1.0", description: "Default for LoRA training." },
      { range: "3.5", description: "Matches typical dev inference guidance; rarely needed." },
    ],
  },
  {
    key: "flux2_klein.transformer_path",
    label: "Klein Transformer",
    section: "Model",
    shortHint: "Single .safetensors file with the FLUX.2 Klein transformer.",
    description:
      "Path to one .safetensors file with the Klein transformer. Model size (4B/9B) is detected from the weights.",
    defaultValue: '""',
    showInlineHint: false,
    recommendedValue: "",
  },
  {
    key: "flux2_klein.vae_path",
    label: "FLUX.2 VAE",
    section: "Model",
    shortHint: "Single .safetensors file with the FLUX.2 VAE.",
    description: "Path to the FLUX.2 autoencoder weights (32 latent channels with batch-norm statistics).",
    defaultValue: '""',
    showInlineHint: false,
    recommendedValue: "",
  },
  {
    key: "flux2_klein.qwen3.weights_path",
    label: "Qwen3 Weights",
    section: "Model",
    shortHint: "Single .safetensors file with the Qwen3 text encoder.",
    description: "Path to the Qwen3 text encoder weights used by FLUX.2 Klein.",
    defaultValue: '""',
    showInlineHint: false,
    recommendedValue: "",
  },
  {
    key: "flux2_klein.qwen3.tokenizer_dir",
    label: "Qwen3 Tokenizer Folder",
    section: "Model",
    shortHint: "Local folder with config.json and the Qwen3 tokenizer files.",
    description:
      "Directory containing config.json and tokenizer files (tokenizer.json, vocab.json, merges.txt, ideally tokenizer_config.json with the chat template). Used offline.",
    defaultValue: '""',
    showInlineHint: false,
    recommendedValue: "",
  },
  {
    key: "flux2_klein.quantization",
    label: "Klein Quantization",
    section: "Model",
    shortHint: "Weight-only quantization of the transformer (and Qwen3) to fit in VRAM.",
    description:
      "fp8 halves bf16 memory; nf4 uses bitsandbytes 4-bit and needs CUDA; none keeps bf16 weights. The Qwen3 encoder uses fp8 whenever quantization is not none.",
    defaultValue: "fp8",
    constraints: "none | fp8 | nf4",
    showInlineHint: false,
    recommendedValue: "fp8",
    valueOptions: [
      { value: "none", description: "bf16 weights; fine for Klein 4B on 16 GB." },
      { value: "fp8", description: "Default; use for Klein 9B on 16 GB." },
      { value: "nf4", description: "Lowest VRAM." },
    ],
  },
  {
    key: "flux2_klein.text_sequence_length",
    label: "Qwen3 Sequence Length",
    section: "Model",
    shortHint: "Token length for Qwen3 prompts.",
    description:
      "Captions are padded/truncated to this many tokens. Cached embeddings are tagged with this value and re-encoded when it changes.",
    defaultValue: "512",
    constraints: "64–1024",
    yamlOnly: true,
    showInlineHint: false,
    recommendedValue: "512",
    rangeGuidance: [
      { range: "256", description: "Shorter captions; less cache memory." },
      { range: "512", description: "Default; matches the Klein pipeline." },
    ],
  },
  {
    key: "flux2_klein.flow.timestep_distribution",
    label: "Klein Timestep Distribution",
    section: "Model",
    shortHint: "How noise levels are sampled each step.",
    description: "See flux1.flow.timestep_distribution; same options for FLUX.2 Klein.",
    defaultValue: "logit_normal",
    constraints: "logit_normal | uniform",
    showInlineHint: false,
    recommendedValue: "logit_normal",
    valueOptions: [
      { value: "logit_normal", description: "Default; emphasizes mid-range noise levels." },
      { value: "uniform", description: "Equal weight on all noise levels." },
    ],
  },
  {
    key: "flux2_klein.flow.timestep_shift",
    label: "Klein Timestep Shift",
    section: "Model",
    shortHint: "Shifts sampled noise levels toward higher noise.",
    description: "See flux1.flow.timestep_shift; same formula for FLUX.2 Klein.",
    defaultValue: "3.0",
    constraints: "> 0",
    showInlineHint: false,
    recommendedValue: "3.0",
    rangeGuidance: [
      { range: "1.0", description: "No shift." },
      { range: "3.0", description: "Default." },
    ],
  },
  {
    key: "flux2_klein.flow.guidance_scale",
    label: "Klein Guidance Scale",
    section: "Model",
    shortHint: "Used only if the transformer has a guidance embedder (Klein usually does not).",
    description: "Ignored for Klein checkpoints without guidance embeds.",
    defaultValue: "1.0",
    constraints: "> 0",
    showInlineHint: false,
    recommendedValue: "1.0",
    rangeGuidance: [
      { range: "1.0", description: "Default." },
      { range: "3.5", description: "Only relevant for guidance-distilled variants." },
    ],
  },
  {
    key: "output_dir",
    label: "Output Folder",
    section: "Model",
    shortHint: "Directory where checkpoints, logs, and the final LoRA file are written.",
    description:
      "Root folder for all training artifacts: intermediate checkpoints, TensorBoard logs, sample images, and the exported LoRA. Use a dedicated path with enough disk space — checkpoints and cached latents can consume several GB per run.",
    defaultValue: "output",
    showInlineHint: false,
    recommendedValue: "output",
  },
  {
    key: "lora_name",
    label: "LoRA Name",
    section: "Model",
    shortHint: "Base filename for the exported LoRA; a version suffix (_vN) is appended automatically.",
    description:
      "Human-readable name for the LoRA output file. At training start the app appends a version suffix (_v1, _v2, …) to avoid overwriting previous runs. This name appears in exported .safetensors filenames and job listings.",
    defaultValue: "lora",
    showInlineHint: false,
    recommendedValue: "lora",
  },
  {
    key: "output_format",
    label: "Output Format",
    section: "Model",
    shortHint: "File format for the exported adapter weights.",
    description:
      "Controls the serialization format of the trained LoRA. safetensors is recommended for Kohya/ComfyUI/A1111 compatibility and safe loading. pt (PyTorch) is mainly useful for debugging or custom tooling.",
    defaultValue: "safetensors",
    constraints: "safetensors | pt",
    showInlineHint: false,
    recommendedValue: "safetensors",
    valueOptions: [
      { value: "safetensors", description: "Recommended — safe tensor format compatible with Kohya, ComfyUI, and A1111." },
      { value: "pt", description: "PyTorch pickle format; mainly for debugging or custom tooling." },
    ],
  },

  // LoRA
  {
    key: "lora_rank",
    label: "Rank",
    section: "LoRA",
    shortHint: "Adapter capacity — higher rank learns more detail but uses more VRAM and risks overfitting.",
    description:
      "Rank (dimension) of the low-rank adaptation matrices. Higher values increase expressiveness and VRAM usage. Typical values: 8–32 for style/subject LoRAs, 64–128 for complex concepts. Pair with lora_alpha for effective learning strength.",
    defaultValue: "32",
    constraints: "1–256",
    recommendedValue: "32",
    rangeGuidance: [
      { range: "8–16", description: "Light style or simple subject LoRAs; fast training, low VRAM." },
      { range: "32", description: "General-purpose default for most SDXL character and style LoRAs." },
      { range: "64–128", description: "Complex concepts or fine details; higher VRAM and overfitting risk." },
    ],
  },
  {
    key: "lora_alpha",
    label: "Alpha",
    section: "LoRA",
    shortHint: "Scaling factor for LoRA weights; often set equal to rank for unit scaling.",
    description:
      "Alpha scales the LoRA contribution at inference time (effective scale ≈ alpha / rank). Setting alpha equal to rank is a common default. Lower alpha softens the effect; higher alpha amplifies learned features but can cause artifacts.",
    defaultValue: "32.0",
    constraints: "> 0",
    recommendedValue: "32.0",
    rangeGuidance: [
      { range: "= rank", description: "Unit scaling (alpha/rank = 1); most common community default." },
      { range: "rank × 0.5", description: "Softer LoRA effect at inference; reduces artifacts." },
      { range: "rank × 2", description: "Stronger effect; may cause oversaturation or artifacts." },
    ],
  },
  {
    key: "lora_dropout",
    label: "Dropout",
    section: "LoRA",
    shortHint: "Regularization on LoRA layers; 0 disables dropout.",
    description:
      "Dropout probability applied to LoRA adapter layers during training. Can reduce overfitting on small datasets. Most SDXL LoRA recipes use 0.0; try 0.05–0.1 only if you see memorization on tiny datasets.",
    defaultValue: "0.0",
    constraints: "0.0–0.999",
    recommendedValue: "0.0",
    rangeGuidance: [
      { range: "0.0", description: "No dropout; standard for most SDXL LoRA recipes." },
      { range: "0.05–0.1", description: "Mild regularization for very small datasets prone to memorization." },
    ],
  },

  // Training Targets
  {
    key: "unet.train",
    label: "UNet — Train",
    section: "Training Targets",
    shortHint: "Whether to train LoRA weights on the UNet (image denoiser). Usually enabled.",
    description:
      "When enabled, LoRA adapters are attached to UNet attention and feed-forward layers — this is the primary target for visual learning. Disabling UNet training while training text encoders is a niche setup for text-only fine-tuning.",
    defaultValue: "true",
    showInlineHint: false,
    recommendedValue: "true",
    valueOptions: [
      { value: "true", description: "Train LoRA on UNet layers — primary target for visual learning." },
      { value: "false", description: "Skip UNet training; niche text-only fine-tuning setup." },
    ],
  },
  {
    key: "unet.weight_dtype",
    label: "UNet — Weight Dtype",
    section: "Training Targets",
    shortHint: "Precision for UNet weights during training.",
    description:
      "Floating-point dtype for UNet parameters. float16 and bfloat16 reduce VRAM; bfloat16 is often more stable on Ampere+ GPUs. float32 uses the most memory but can help with numerical instability on older hardware.",
    defaultValue: "float16",
    constraints: "float32 | float16 | bfloat16",
    recommendedValue: "float16",
    valueOptions: [
      { value: "float32", description: "Full precision; highest VRAM use, best numerical stability on older GPUs." },
      { value: "float16", description: "Half precision; good balance of speed and memory on most GPUs." },
      { value: "bfloat16", description: "Brain float; wider dynamic range than float16, preferred on Ampere+ GPUs." },
    ],
  },
  {
    key: "unet.learning_rate",
    label: "UNet — Learning Rate",
    section: "Training Targets",
    shortHint: "Learning rate for UNet LoRA weights.",
    description:
      "Step size for UNet weight updates. Typical SDXL LoRA range: 1e-4 to 5e-4 for AdamW. Only applies when UNet training is enabled.",
    defaultValue: "5e-5",
    constraints: "> 0",
    recommendedValue: "5e-5",
    rangeGuidance: [
      { range: "1e-5", description: "Conservative; slower convergence." },
      { range: "5e-5", description: "Common default for SDXL LoRA UNet training." },
      { range: "1e-4 – 5e-4", description: "Aggressive; faster training, often used for UNet-only runs." },
    ],
  },
  {
    key: "text_encoder_1.train",
    label: "Text Encoder 1 — Train",
    section: "Training Targets",
    shortHint: "Train LoRA on CLIP-L text encoder. Increases VRAM and training time.",
    description:
      "Enables LoRA fine-tuning on the first SDXL text encoder (CLIP ViT-L). Useful when trigger words or captions need stronger semantic binding. Incompatible with caching text encoder outputs while training TEs.",
    defaultValue: "false",
    showInlineHint: false,
    recommendedValue: "false",
    valueOptions: [
      { value: "true", description: "Train CLIP-L; stronger trigger-word binding, more VRAM." },
      { value: "false", description: "Frozen text encoder 1; standard for most LoRAs." },
    ],
  },
  {
    key: "text_encoder_1.weight_dtype",
    label: "Text Encoder 1 — Weight Dtype",
    section: "Training Targets",
    shortHint: "Precision for text encoder 1 weights.",
    description:
      "Floating-point dtype for text encoder 1 parameters. Same trade-offs as UNet dtype — lower precision saves VRAM with minimal quality impact for most LoRA runs.",
    defaultValue: "float16",
    constraints: "float32 | float16 | bfloat16",
    recommendedValue: "float16",
    valueOptions: [
      { value: "float32", description: "Full precision for text encoder 1 weights." },
      { value: "float16", description: "Half precision; saves VRAM with minimal quality impact." },
      { value: "bfloat16", description: "Brain float; stable on Ampere+ GPUs." },
    ],
  },
  {
    key: "text_encoder_1.learning_rate",
    label: "Text Encoder 1 — Learning Rate",
    section: "Training Targets",
    shortHint: "Learning rate for CLIP-L LoRA weights.",
    description:
      "Step size for text encoder 1 weight updates. Typically lower than UNet (e.g. 5e-5). Only applies when text encoder 1 training is enabled.",
    defaultValue: "5e-5",
    constraints: "> 0",
    recommendedValue: "5e-5",
    rangeGuidance: [
      { range: "1e-5", description: "Conservative text encoder LR." },
      { range: "5e-5", description: "Typical text encoder LR for SDXL LoRA." },
    ],
  },
  {
    key: "text_encoder_2.train",
    label: "Text Encoder 2 — Train",
    section: "Training Targets",
    shortHint: "Train LoRA on OpenCLIP-G text encoder. Rarely needed for most LoRAs.",
    description:
      "Enables LoRA fine-tuning on SDXL's second text encoder (OpenCLIP-G). Typically left disabled unless you need fine-grained caption semantics. Significantly increases memory when combined with UNet training.",
    defaultValue: "false",
    showInlineHint: false,
    recommendedValue: "false",
    valueOptions: [
      { value: "true", description: "Train OpenCLIP-G; rare, increases memory significantly." },
      { value: "false", description: "Frozen text encoder 2; recommended default." },
    ],
  },
  {
    key: "text_encoder_2.weight_dtype",
    label: "Text Encoder 2 — Weight Dtype",
    section: "Training Targets",
    shortHint: "Precision for text encoder 2 weights.",
    description:
      "Floating-point dtype for text encoder 2 parameters.",
    defaultValue: "float16",
    constraints: "float32 | float16 | bfloat16",
    recommendedValue: "float16",
    valueOptions: [
      { value: "float32", description: "Full precision for text encoder 2 weights." },
      { value: "float16", description: "Half precision; saves VRAM with minimal quality impact." },
      { value: "bfloat16", description: "Brain float; stable on Ampere+ GPUs." },
    ],
  },
  {
    key: "text_encoder_2.learning_rate",
    label: "Text Encoder 2 — Learning Rate",
    section: "Training Targets",
    shortHint: "Learning rate for OpenCLIP-G LoRA weights.",
    description:
      "Step size for text encoder 2 weight updates. Only applies when text encoder 2 training is enabled.",
    defaultValue: "5e-5",
    constraints: "> 0",
    recommendedValue: "5e-5",
    rangeGuidance: [
      { range: "1e-5", description: "Conservative text encoder LR." },
      { range: "5e-5", description: "Typical text encoder LR for SDXL LoRA." },
    ],
  },
  {
    key: "clip_skip",
    label: "CLIP Skip",
    section: "Training Targets",
    shortHint: "Which CLIP hidden layer encodes text; 2 matches Kohya SDXL defaults.",
    description:
      "Number of layers to skip from the end of the CLIP text encoder when producing embeddings. Value 2 is the Kohya SDXL default and matches most community models. Changing this alters how captions influence generation — keep consistent between training and inference.",
    defaultValue: "2",
    constraints: "≥ 1",
    recommendedValue: "2",
    rangeGuidance: [
      { range: "2", description: "Kohya SDXL default; matches most community models and workflows." },
      { range: "1", description: "No skip; different text embedding distribution, rarely used for SDXL." },
      { range: "3+", description: "Deeper skip; alters caption influence significantly — keep consistent at inference." },
    ],
  },

  // Training
  {
    key: "epochs",
    label: "Epochs",
    section: "Training",
    shortHint: "Number of full passes over the training dataset.",
    description:
      "Total training epochs. More epochs improve learning on larger datasets but risk overfitting on small sets. Combine with repeats per concept and batch size to estimate total steps. Monitor loss and sample images to decide when to stop early.",
    defaultValue: "30",
    constraints: "≥ 1",
    showInlineHint: false,
    recommendedValue: "30",
    rangeGuidance: [
      { range: "10–20", description: "Small datasets (10–30 images); watch for overfitting." },
      { range: "30–50", description: "Medium datasets; common range for character LoRAs." },
      { range: "50+", description: "Large datasets; combine with lower learning rate and monitor samples." },
    ],
  },
  {
    key: "batch_size",
    label: "Batch Size",
    section: "Training",
    shortHint: "Images processed per optimizer step. Higher values need more VRAM.",
    description:
      "Number of training samples per forward/backward pass. SDXL LoRA training typically uses 1–4 depending on GPU VRAM. Effective batch size = batch_size × gradient_accumulation_steps.",
    defaultValue: "1",
    constraints: "≥ 1",
    showInlineHint: false,
    recommendedValue: "1",
    rangeGuidance: [
      { range: "1", description: "Minimum VRAM; standard for 12–16 GB consumer GPUs." },
      { range: "2–4", description: "Faster training on 24 GB+ GPUs; smoother gradient estimates." },
    ],
  },
  {
    key: "gradient_accumulation_steps",
    label: "Gradient Accumulation Steps",
    section: "Training",
    shortHint: "Accumulate gradients over N steps before updating weights — simulates larger batch size.",
    description:
      "Runs N forward/backward passes before each optimizer step, averaging gradients. Lets you simulate a larger batch size without proportional VRAM increase. Useful when batch_size must stay at 1 due to memory limits.",
    defaultValue: "1",
    constraints: "≥ 1",
    recommendedValue: "1",
    rangeGuidance: [
      { range: "1", description: "No accumulation; each step updates weights immediately." },
      { range: "2–8", description: "Simulates larger batch without extra VRAM; useful when batch_size must stay at 1." },
    ],
  },
  {
    key: "lr_scheduler",
    label: "LR Scheduler",
    section: "Training",
    shortHint: "How learning rate changes over training steps.",
    description:
      "Schedule controlling learning rate decay or warmup. constant is simplest; cosine and cosine_with_restarts are popular for LoRA. constant_with_warmup and polynomial offer fine-grained control for longer runs.",
    defaultValue: "constant",
    constraints: "constant | constant_with_warmup | linear | cosine | cosine_with_restarts | polynomial",
    recommendedValue: "constant",
    valueOptions: [
      { value: "constant", description: "Fixed learning rate throughout training; simplest and reliable for short LoRA runs." },
      { value: "constant_with_warmup", description: "Ramps LR up then holds constant; good when using warmup steps." },
      { value: "linear", description: "Linear decay to zero; useful for fixed-length training schedules." },
      { value: "cosine", description: "Smooth cosine decay; popular for LoRA and often improves late-stage quality." },
      { value: "cosine_with_restarts", description: "Cosine decay with periodic restarts; helps escape plateaus on long runs." },
      { value: "polynomial", description: "Polynomial decay curve; fine-grained control for custom schedules." },
    ],
  },
  {
    key: "lr_warmup_steps",
    label: "LR Warmup Steps",
    section: "Training",
    shortHint: "Gradually ramp learning rate from zero over this many steps.",
    description:
      "Number of steps to linearly warm up the learning rate from a small value to the target LR. Helps stabilize early training, especially with large learning rates or Prodigy. Set to 0 to disable warmup.",
    defaultValue: "0",
    constraints: "≥ 0",
    recommendedValue: "0",
    rangeGuidance: [
      { range: "0", description: "No warmup; fine for standard AdamW with moderate learning rates." },
      { range: "50–200", description: "Gentle ramp for large LRs or Prodigy optimizer." },
      { range: "5–10% of total steps", description: "Proportional warmup for long training runs." },
    ],
  },
  {
    key: "min_snr_gamma",
    label: "Min SNR Gamma",
    section: "Training",
    shortHint: "Loss reweighting for noisy timesteps; 5 is a common SDXL value, 0 disables.",
    description:
      "Minimum SNR gamma for loss reweighting (Min-SNR weighting strategy). Reduces loss contribution from very noisy timesteps, often improving convergence. Kohya default is 5. Set to 0 to use standard uniform weighting.",
    defaultValue: "5.0",
    constraints: "≥ 0",
    recommendedValue: "5.0",
    rangeGuidance: [
      { range: "0", description: "Disables Min-SNR weighting; uniform loss across timesteps." },
      { range: "5", description: "Kohya SDXL default; often improves convergence." },
      { range: "10+", description: "Stronger reweighting; experiment if loss plateaus early." },
    ],
  },
  {
    key: "noise_offset",
    label: "Noise Offset",
    section: "Training",
    shortHint: "Adds slight noise bias to improve very dark/bright image learning.",
    description:
      "Small constant offset added to training noise. Helps the model learn extreme brightness values (pure black/white regions). Kohya SDXL default is ~0.0357. Set to 0 to disable.",
    defaultValue: "0.0357",
    constraints: "≥ 0",
    recommendedValue: "0.0357",
    rangeGuidance: [
      { range: "0", description: "Disabled; standard uniform noise distribution." },
      { range: "0.0357", description: "Kohya SDXL default; helps learn extreme brightness values." },
      { range: "0.05–0.1", description: "Stronger offset for datasets with very dark or bright images." },
    ],
  },

  // Optimizer
  {
    key: "optimizer.type",
    label: "Optimizer Type",
    section: "Optimizer",
    shortHint: "Optimization algorithm; adamw_8bit is the default balance of speed and memory.",
    description:
      "Selects the optimizer implementation. adamw_8bit (bitsandbytes) is the default — good VRAM efficiency. adamw is full-precision AdamW. adafactor is memory-efficient for large models. prodigy adapts learning rate automatically but needs tuning.",
    defaultValue: "adamw_8bit",
    constraints: "adamw | adamw_8bit | adafactor | prodigy",
    recommendedValue: "adamw_8bit",
    valueOptions: [
      { value: "adamw", description: "Full-precision AdamW; stable but uses more VRAM for optimizer states." },
      { value: "adamw_8bit", description: "8-bit quantized AdamW via bitsandbytes; default balance of speed and memory." },
      { value: "adafactor", description: "Memory-efficient factored optimizer; good for very large models." },
      { value: "prodigy", description: "Adaptive LR optimizer; can eliminate manual LR tuning but needs careful monitoring." },
    ],
  },
  {
    key: "optimizer.weight_decay",
    label: "Weight Decay",
    section: "Optimizer",
    shortHint: "L2 regularization strength; reduces overfitting.",
    description:
      "Coefficient for weight decay (L2 penalty) applied by Adam-family and Prodigy optimizers. Typical range 0.01–0.1. Higher values increase regularization; 0 disables decay.",
    defaultValue: "0.01",
    constraints: "≥ 0",
    recommendedValue: "0.01",
    rangeGuidance: [
      { range: "0", description: "No L2 regularization." },
      { range: "0.01", description: "Light regularization; common default." },
      { range: "0.05–0.1", description: "Stronger regularization when overfitting on small datasets." },
    ],
  },
  {
    key: "optimizer.beta1",
    label: "Beta 1",
    section: "Optimizer",
    shortHint: "Adam first moment decay rate.",
    description:
      "Exponential decay rate for the first moment estimate in Adam/Prodigy optimizers. Standard default is 0.9. Rarely needs changing for LoRA training.",
    defaultValue: "0.9",
    constraints: "(0, 1)",
    recommendedValue: "0.9",
    rangeGuidance: [
      { range: "0.9", description: "Standard Adam default; rarely needs changing." },
      { range: "0.95", description: "Slower first-moment decay; smoother updates for noisy gradients." },
    ],
  },
  {
    key: "optimizer.beta2",
    label: "Beta 2",
    section: "Optimizer",
    shortHint: "Adam second moment decay rate.",
    description:
      "Exponential decay rate for the second moment estimate in Adam/Prodigy optimizers. Standard default is 0.999.",
    defaultValue: "0.999",
    constraints: "(0, 1)",
    recommendedValue: "0.999",
    rangeGuidance: [
      { range: "0.999", description: "Standard Adam default." },
      { range: "0.99", description: "Faster second-moment adaptation; can help with sparse gradients." },
    ],
  },
  {
    key: "optimizer.relative_step",
    label: "Relative Step",
    section: "Optimizer",
    shortHint: "Adafactor: scale step size relative to parameter scale.",
    description:
      "Adafactor-only flag. When true, Adafactor computes relative step sizes based on parameter magnitudes, often eliminating the need for a manual learning rate.",
    defaultValue: "false",
    recommendedValue: "false",
    valueOptions: [
      { value: "true", description: "Adafactor computes relative step sizes from parameter scale." },
      { value: "false", description: "Use fixed learning rate with Adafactor." },
    ],
  },
  {
    key: "optimizer.scale_parameter",
    label: "Scale Parameter",
    section: "Optimizer",
    shortHint: "Adafactor: apply per-parameter scaling.",
    description:
      "Adafactor-only flag. Enables factored second-moment scaling per parameter group. Usually left false unless using relative_step mode.",
    defaultValue: "false",
    recommendedValue: "false",
    valueOptions: [
      { value: "true", description: "Enable per-parameter factored scaling in Adafactor." },
      { value: "false", description: "Disable factored scaling." },
    ],
  },
  {
    key: "optimizer.warmup_init",
    label: "Warmup Init",
    section: "Optimizer",
    shortHint: "Adafactor: initialize with warmup schedule.",
    description:
      "Adafactor-only flag. When true, uses a warmup initialization scheme for the learning rate schedule inside Adafactor.",
    defaultValue: "false",
    recommendedValue: "false",
    valueOptions: [
      { value: "true", description: "Use warmup initialization in Adafactor schedule." },
      { value: "false", description: "No Adafactor warmup init." },
    ],
  },
  {
    key: "optimizer.decouple",
    label: "Decouple",
    section: "Optimizer",
    shortHint: "Prodigy: decouple weight decay from gradient update.",
    description:
      "Prodigy-only flag. Decoupled weight decay (AdamW-style) vs. L2 regularization coupled with gradients. True is recommended for Prodigy.",
    defaultValue: "true",
    recommendedValue: "true",
    valueOptions: [
      { value: "true", description: "AdamW-style decoupled weight decay for Prodigy." },
      { value: "false", description: "Coupled L2 regularization with gradients." },
    ],
  },
  {
    key: "optimizer.use_bias_correction",
    label: "Use Bias Correction",
    section: "Optimizer",
    shortHint: "Prodigy: apply bias correction to moment estimates.",
    description:
      "Prodigy-only flag. Enables bias correction for adaptive moment estimates, similar to standard Adam.",
    defaultValue: "true",
    recommendedValue: "true",
    valueOptions: [
      { value: "true", description: "Apply bias correction to Prodigy moment estimates." },
      { value: "false", description: "Skip bias correction." },
    ],
  },
  {
    key: "optimizer.safeguard_warmup",
    label: "Safeguard Warmup",
    section: "Optimizer",
    shortHint: "Prodigy: protect early steps from unstable adaptive LR.",
    description:
      "Prodigy-only flag. Adds safeguards during warmup to prevent excessively large adaptive learning rates at the start of training.",
    defaultValue: "true",
    recommendedValue: "true",
    valueOptions: [
      { value: "true", description: "Protect early Prodigy steps from unstable adaptive LR." },
      { value: "false", description: "No warmup safeguards." },
    ],
  },
  {
    key: "optimizer.d0",
    label: "d0",
    section: "Optimizer",
    shortHint: "Prodigy: initial estimate for D parameter.",
    description:
      "Prodigy-only hyperparameter controlling the initial value of the D estimate used for adaptive learning rate scaling. Default 1e-5 works for most LoRA runs.",
    defaultValue: "1e-5",
    constraints: "> 0",
    recommendedValue: "1e-5",
    rangeGuidance: [
      { range: "1e-6", description: "Smaller initial D; more conservative adaptive LR." },
      { range: "1e-5", description: "Prodigy default; works for most LoRA runs." },
      { range: "1e-4", description: "Larger initial D; faster early adaptation, monitor for instability." },
    ],
  },
  {
    key: "optimizer.d_coef",
    label: "d Coef",
    section: "Optimizer",
    shortHint: "Prodigy: coefficient for D estimate updates.",
    description:
      "Prodigy-only scaling coefficient for the D parameter update rule. Default 1.0; increase cautiously if training is too slow.",
    defaultValue: "1.0",
    constraints: "> 0",
    recommendedValue: "1.0",
    rangeGuidance: [
      { range: "0.5", description: "Slower D updates; more stable but slower convergence." },
      { range: "1.0", description: "Default coefficient." },
      { range: "2.0", description: "Faster D adaptation; use cautiously." },
    ],
  },

  // Data
  {
    key: "resolution",
    label: "Resolution",
    section: "Data",
    shortHint: "Training image resolution in pixels. SDXL default is 1024.",
    description:
      "Target resolution for training images. SDXL is trained at 1024×1024; datasets should be preprocessed to match. With bucketing enabled, images are grouped into aspect-ratio buckets near this resolution.",
    defaultValue: "1024",
    constraints: "64–2048",
    showInlineHint: false,
    recommendedValue: "1024",
    rangeGuidance: [
      { range: "512–768", description: "Lower resolution; faster training, less detail for SDXL." },
      { range: "1024", description: "SDXL native resolution; recommended default." },
      { range: "1280–1536", description: "Higher detail; significantly more VRAM per image." },
    ],
  },
  {
    key: "enable_bucket",
    label: "Enable Bucketing",
    section: "Data",
    shortHint: "Group images by aspect ratio instead of forcing square crops.",
    description:
      "When enabled, images are assigned to resolution buckets preserving aspect ratio, reducing distortion from squashing non-square images. Dataset preprocessing must match this setting.",
    defaultValue: "false",
    showInlineHint: false,
    recommendedValue: "false",
    valueOptions: [
      { value: "true", description: "Preserve aspect ratios via resolution buckets." },
      { value: "false", description: "Square crop/resize all images to resolution." },
    ],
  },
  {
    key: "bucket_reso_steps",
    label: "Bucket Resolution Steps",
    section: "Data",
    shortHint: "Step size between bucket resolutions.",
    description:
      "Granularity of bucket sizes when aspect-ratio bucketing is enabled. Smaller steps give finer aspect-ratio matching but more buckets and potential batch inefficiency.",
    defaultValue: "64",
    constraints: "8–512",
    yamlOnly: true,
    recommendedValue: "64",
    rangeGuidance: [
      { range: "32", description: "Fine-grained buckets; better aspect-ratio matching, more buckets." },
      { range: "64", description: "Standard step size; good balance." },
      { range: "128", description: "Coarser buckets; fewer buckets, less precise aspect matching." },
    ],
  },
  {
    key: "min_bucket_reso",
    label: "Min Bucket Resolution",
    section: "Data",
    shortHint: "Smallest bucket edge length.",
    description:
      "Minimum bucket resolution edge when bucketing is enabled. Images smaller than this may be upscaled or filtered depending on bucket_no_upscale.",
    defaultValue: "512",
    constraints: "64–2048",
    yamlOnly: true,
    recommendedValue: "512",
    rangeGuidance: [
      { range: "256–512", description: "Filters very small images; reduces upscaling artifacts." },
      { range: "768", description: "Higher minimum; excludes low-res training images." },
    ],
  },
  {
    key: "max_bucket_reso",
    label: "Max Bucket Resolution",
    section: "Data",
    shortHint: "Largest bucket edge length.",
    description:
      "Maximum bucket resolution edge when bucketing is enabled. Caps VRAM usage for very large aspect-ratio images.",
    defaultValue: "2048",
    constraints: "64–2048",
    yamlOnly: true,
    recommendedValue: "2048",
    rangeGuidance: [
      { range: "1024", description: "Caps VRAM for large aspect-ratio images." },
      { range: "1536–2048", description: "Allows high-res buckets; needs more VRAM." },
    ],
  },
  {
    key: "bucket_no_upscale",
    label: "Bucket No Upscale",
    section: "Data",
    shortHint: "Prevent upscaling images to fit larger buckets.",
    description:
      "When true, images are not upscaled to fit a larger bucket — they stay at native resolution within bucket constraints. Reduces artifacts from upscaling small source images.",
    defaultValue: "true",
    yamlOnly: true,
    recommendedValue: "true",
    valueOptions: [
      { value: "true", description: "Keep native resolution; no upscaling to fit buckets." },
      { value: "false", description: "Allow upscaling small images into larger buckets." },
    ],
  },
  {
    key: "concepts.dataset_id",
    label: "Dataset",
    section: "Data",
    shortHint: "Dataset providing images and captions for this concept.",
    description:
      "References a preprocessed dataset by ID. The dataset must match training resolution and bucketing settings. Images and captions are loaded from the dataset's prepared directory at training time.",
    recommendedValue: "your-dataset-id",
  },
  {
    key: "concepts.trigger_words",
    label: "Trigger Words",
    section: "Data",
    shortHint: "Tokens prepended to captions to activate the LoRA at inference.",
    description:
      "Comma-separated trigger words inserted into training captions and sample prompts. These tokens become associated with the learned concept — use unique, rare tokens (e.g. ohwx, sks) to avoid conflicts with base model vocabulary.",
    recommendedValue: "ohwx, unique token",
  },
  {
    key: "concepts.caption_extension",
    label: "Caption Extension",
    section: "Data",
    shortHint: "File extension for caption sidecar files.",
    description:
      "Extension of caption files alongside images (e.g. .txt for image.jpg → image.txt). Must match how captions were exported from your tagging workflow.",
    defaultValue: ".txt",
    recommendedValue: ".txt",
  },
  {
    key: "concepts.repeats",
    label: "Repeats",
    section: "Data",
    shortHint: "How many times each image in this concept is seen per epoch.",
    description:
      "Multiplies each image's contribution per epoch. Increase repeats for small datasets to give the model more exposure without adding epochs. Schema default is 3; the form defaults new concepts to 1.",
    defaultValue: "3",
    constraints: "≥ 1",
    recommendedValue: "3",
    rangeGuidance: [
      { range: "1", description: "Each image seen once per epoch; form default for new concepts." },
      { range: "3–5", description: "Common for small datasets (10–20 images)." },
      { range: "10+", description: "Heavy repetition for very small sets; watch for overfitting." },
    ],
  },
  {
    key: "concepts.caption_suffix",
    label: "Caption Suffix",
    section: "Data",
    shortHint: "Text appended to every caption in this concept.",
    description:
      "Optional suffix added to all captions for this concept after loading. Useful for adding consistent style tags or quality tokens across a dataset.",
    defaultValue: '""',
    yamlOnly: true,
    recommendedValue: '""',
  },
  {
    key: "concepts.image_dir",
    label: "Image Directory",
    section: "Data",
    shortHint: "Deprecated — resolved automatically from dataset_id at runtime.",
    description:
      "Legacy field for the raw image directory path. Modern configs use concepts.dataset_id instead; the trainer resolves image_dir from the dataset record when the job starts. Do not set manually in new configs.",
    yamlOnly: true,
    deprecated: true,
    recommendedValue: "do not set (use concepts.dataset_id)",
  },
  {
    key: "concepts.prepared_dir",
    label: "Prepared Directory",
    section: "Data",
    shortHint: "Deprecated — resolved automatically from dataset_id at runtime.",
    description:
      "Legacy field for the preprocessed dataset directory. Modern configs use concepts.dataset_id instead; the trainer resolves prepared_dir from the dataset record when the job starts. Do not set manually in new configs.",
    yamlOnly: true,
    deprecated: true,
    recommendedValue: "do not set (use concepts.dataset_id)",
  },

  // Optimization
  {
    key: "mixed_precision",
    label: "Mixed Precision",
    section: "Optimization",
    shortHint: "Training compute precision; float16/bfloat16 reduce VRAM.",
    description:
      "Global mixed precision mode for training computations. float16 is widely supported; bfloat16 offers better numerical range on Ampere+ GPUs. Affects speed and memory across UNet and optimizer states.",
    defaultValue: "float16",
    constraints: "float32 | float16 | bfloat16",
    recommendedValue: "float16",
    valueOptions: [
      { value: "float32", description: "No mixed precision; highest memory use, maximum numerical precision." },
      { value: "float16", description: "Standard half-precision training; widely supported and VRAM-efficient." },
      { value: "bfloat16", description: "Brain float mixed precision; better range than float16 on Ampere+ GPUs." },
    ],
  },
  {
    key: "seed",
    label: "Seed",
    section: "Optimization",
    shortHint: "Random seed for reproducibility; leave empty for random.",
    description:
      "Fixes random number generation for dataset shuffling, noise sampling, and weight initialization. Set a specific integer to reproduce a training run. Omit or leave empty for a random seed each run.",
    defaultValue: "random",
    showInlineHint: false,
    recommendedValue: "random",
  },
  {
    key: "gradient_checkpointing",
    label: "Gradient Checkpointing",
    section: "Optimization",
    shortHint: "Trade compute for VRAM by recomputing activations during backward pass.",
    description:
      "Recomputes intermediate activations during backprop instead of storing them, significantly reducing VRAM at the cost of ~20–30% slower training. Strongly recommended for SDXL LoRA on consumer GPUs.",
    defaultValue: "true",
    showInlineHint: false,
    recommendedValue: "true",
    valueOptions: [
      { value: "true", description: "Trade ~20–30% speed for significant VRAM savings." },
      { value: "false", description: "Store all activations; faster but uses more VRAM." },
    ],
  },

  // Performance
  {
    key: "cache_latents",
    label: "Cache Latents (RAM)",
    section: "Performance",
    shortHint: "Pre-encode images to VAE latents in RAM — major speedup, uses system memory.",
    description:
      "Encodes all training images to VAE latents once and keeps them in RAM, skipping VAE encoding each step. Dramatically speeds training but requires sufficient system RAM proportional to dataset size.",
    defaultValue: "true",
    recommendedValue: "true",
    valueOptions: [
      { value: "true", description: "Pre-encode to RAM; major speedup, needs system memory." },
      { value: "false", description: "Encode images each step; slower but lower RAM use." },
    ],
  },
  {
    key: "cache_latents_to_disk",
    label: "Cache Latents to Disk",
    section: "Performance",
    shortHint: "Persist VAE latents as .npz files; requires RAM caching enabled.",
    description:
      "Saves encoded latents to disk (.npz) so subsequent runs skip VAE encoding entirely. Requires cache_latents enabled. Useful for iterative hyperparameter tuning on the same dataset.",
    defaultValue: "false",
    recommendedValue: "false",
    valueOptions: [
      { value: "true", description: "Persist latents to disk for reuse across runs." },
      { value: "false", description: "RAM-only latent cache." },
    ],
  },
  {
    key: "cache_text_encoder_outputs",
    label: "Cache Text Encoder Outputs (RAM)",
    section: "Performance",
    shortHint: "Pre-compute text embeddings in RAM. Incompatible with training text encoders.",
    description:
      "Caches CLIP text encoder outputs for all captions in RAM, skipping text encoding each step. Cannot be used while training text encoders (text_encoder_1.train or text_encoder_2.train is true).",
    defaultValue: "true",
    recommendedValue: "true",
    valueOptions: [
      { value: "true", description: "Pre-compute text embeddings in RAM; incompatible with TE training." },
      { value: "false", description: "Encode captions each step." },
    ],
  },
  {
    key: "cache_text_encoder_outputs_to_disk",
    label: "Cache Text Encoder Outputs to Disk",
    section: "Performance",
    shortHint: "Persist text embeddings to disk; requires RAM TE caching.",
    description:
      "Saves text encoder outputs to disk for reuse across runs. Requires cache_text_encoder_outputs enabled.",
    defaultValue: "false",
    recommendedValue: "false",
    valueOptions: [
      { value: "true", description: "Persist text embeddings to disk." },
      { value: "false", description: "RAM-only TE output cache." },
    ],
  },
  {
    key: "attention_mechanism",
    label: "Attention Mechanism",
    section: "Performance",
    shortHint: "Attention kernel backend; sdpa is the PyTorch 2.x default.",
    description:
      "Selects the attention implementation. sdpa uses PyTorch scaled dot-product attention (fast, no extra deps). xformers can be faster on some GPUs but requires the xformers package. default uses diffusers' built-in attention.",
    defaultValue: "sdpa",
    constraints: "default | sdpa | xformers",
    recommendedValue: "sdpa",
    valueOptions: [
      { value: "default", description: "Diffusers built-in attention; no extra dependencies." },
      { value: "sdpa", description: "PyTorch scaled dot-product attention; fast default on PyTorch 2.x." },
      { value: "xformers", description: "xFormers memory-efficient attention; can be faster on some GPUs." },
    ],
  },
  {
    key: "vae_dtype",
    label: "VAE Dtype",
    section: "Performance",
    shortHint: "Precision for VAE encode/decode operations.",
    description:
      "Data type for VAE operations during training and sampling. auto selects based on GPU capability. Lower precision saves VRAM during latent caching and sampling decode.",
    defaultValue: "auto",
    constraints: "auto | float32 | float16 | bfloat16",
    recommendedValue: "auto",
    valueOptions: [
      { value: "auto", description: "Automatically select based on GPU capability." },
      { value: "float32", description: "Full precision VAE; highest fidelity, most VRAM." },
      { value: "float16", description: "Half precision VAE; saves VRAM during encode/decode." },
      { value: "bfloat16", description: "Brain float VAE; good range on Ampere+ GPUs." },
    ],
  },
  {
    key: "tf32",
    label: "TF32",
    section: "Performance",
    shortHint: "Use TensorFloat-32 on Ampere+ GPUs for faster matmuls.",
    description:
      "Enables TF32 mode for matrix multiplications on NVIDIA Ampere and newer GPUs. Provides a free speed boost with negligible quality impact for most LoRA training.",
    defaultValue: "true",
    recommendedValue: "true",
    valueOptions: [
      { value: "true", description: "Free speed boost on Ampere+ GPUs with negligible quality impact." },
      { value: "false", description: "Disable TF32 matmul acceleration." },
    ],
  },
  {
    key: "torch_compile",
    label: "torch.compile",
    section: "Performance",
    shortHint: "JIT-compile the model for faster training after a slow warmup.",
    description:
      "Applies PyTorch 2.x torch.compile to the training model. First epoch is significantly slower due to compilation; subsequent steps can be faster. Experimental — disable if you hit compatibility issues.",
    defaultValue: "false",
    recommendedValue: "false",
    valueOptions: [
      { value: "true", description: "JIT-compile model; slow first epoch, potentially faster after." },
      { value: "false", description: "Standard eager execution; more compatible." },
    ],
  },
  {
    key: "num_dataloader_workers",
    label: "DataLoader Workers",
    section: "Performance",
    shortHint: "Background threads for data loading; 0 uses the main thread.",
    description:
      "Number of worker processes for the PyTorch DataLoader. Values > 0 can overlap data loading with GPU compute. On Windows, keep at 0 unless you've verified multiprocessing stability.",
    defaultValue: "0",
    constraints: "≥ 0",
    recommendedValue: "0",
    rangeGuidance: [
      { range: "0", description: "Main-thread loading; safe default, especially on Windows." },
      { range: "2–4", description: "Background loading on Linux; overlaps I/O with GPU compute." },
    ],
  },
  {
    key: "dataloader_pin_memory",
    label: "Pin Memory",
    section: "Performance",
    shortHint: "Pin CPU memory for faster GPU transfers; requires workers > 0.",
    description:
      "Pins DataLoader memory in page-locked RAM for faster async CPU→GPU transfers. Only effective when num_dataloader_workers > 0.",
    defaultValue: "true",
    recommendedValue: "true",
    valueOptions: [
      { value: "true", description: "Faster CPU→GPU transfers when workers > 0." },
      { value: "false", description: "Standard pageable memory." },
    ],
  },

  // Checkpointing
  {
    key: "checkpointing_enabled",
    label: "Enable Checkpoints",
    section: "Checkpointing",
    shortHint: "Save intermediate LoRA weights during training.",
    description:
      "When enabled, saves LoRA checkpoints at regular epoch intervals. Required for post-train auto sampling and resume.",
    defaultValue: "true",
    showInlineHint: false,
    recommendedValue: "true",
    valueOptions: [
      { value: "true", description: "Save intermediate weights; required for post-train sampling and resume." },
      { value: "false", description: "Only save final LoRA; disables post-train auto sampling." },
    ],
  },
  {
    key: "save_every_n_epochs",
    label: "Save Every N Epochs",
    section: "Checkpointing",
    shortHint: "Checkpoint frequency in epochs.",
    description:
      "Interval between checkpoint saves. Set to 1 to save every epoch. Larger values reduce disk usage but give fewer restore points and sample images.",
    defaultValue: "1",
    constraints: "≥ 1",
    recommendedValue: "1",
    rangeGuidance: [
      { range: "1", description: "Save every epoch; most restore points and sample images." },
      { range: "5–10", description: "Less disk usage; fewer checkpoints to compare." },
    ],
  },
  {
    key: "resume_from_checkpoint",
    label: "Resume From Checkpoint",
    section: "Checkpointing",
    shortHint: "Path to a checkpoint folder to continue a previous run.",
    description:
      "Filesystem path to an existing checkpoint directory. Training resumes optimizer state, epoch counter, and LoRA weights from this checkpoint. Set via YAML for resume workflows.",
    yamlOnly: true,
    recommendedValue: "path/to/checkpoint",
  },

  // Runtime sampling overlay (yaml-only; populated during sampling jobs)
  {
    key: "sample_prompts",
    label: "Sample Prompts",
    section: "Sampling",
    shortHint: "Prompts used by standalone sampling jobs (resolved from sampling config).",
    description:
      "List of text prompts for sampling jobs. In the web UI these come from the linked sampling config via resolve_sampling(); inline YAML values are merged when creating sampling jobs.",
    defaultValue: "[]",
    yamlOnly: true,
    recommendedValue: "[]",
  },
  {
    key: "sample_negative_prompt",
    label: "Sample Negative Prompt",
    section: "Sampling",
    shortHint: "Negative prompt for post-train sampling jobs.",
    description:
      "Negative prompt text applied during post-train sampling. Typically resolved from the linked sampling config rather than set inline in training YAML.",
    defaultValue: '""',
    yamlOnly: true,
    recommendedValue: '""',
  },
  {
    key: "sample_steps",
    label: "Sample Steps",
    section: "Sampling",
    shortHint: "Number of denoising steps for preview images.",
    description:
      "Inference steps for post-train sampling jobs. Higher values improve output quality at the cost of slower generation. Resolved from the linked sampling config in normal workflows.",
    defaultValue: "30",
    constraints: "≥ 1",
    yamlOnly: true,
    recommendedValue: "30",
    rangeGuidance: [
      { range: "15–20", description: "Fast previews; lower quality but quick feedback." },
      { range: "30", description: "Balanced preview quality and speed." },
      { range: "40–50", description: "Higher quality previews; slower after each checkpoint." },
    ],
  },
  {
    key: "sample_cfg_scale",
    label: "Sample CFG Scale",
    section: "Sampling",
    shortHint: "Classifier-free guidance scale for preview images.",
    description:
      "CFG scale controlling prompt adherence during post-train sampling. SDXL commonly uses 5–8. Resolved from the linked sampling config in normal workflows.",
    defaultValue: "7.5",
    constraints: "> 0",
    yamlOnly: true,
    recommendedValue: "7.5",
    rangeGuidance: [
      { range: "5–6", description: "Softer prompt adherence; more natural previews." },
      { range: "7–8", description: "SDXL common range; good default for previews." },
      { range: "10+", description: "Strong guidance; may look oversaturated or artifact-heavy." },
    ],
  },
  {
    key: "sample_width",
    label: "Sample Width",
    section: "Sampling",
    shortHint: "Output width for preview images; null uses training resolution.",
    description:
      "Width in pixels for post-train sampling output. When null, the sampler uses the training resolution. Resolved from the linked sampling config in normal workflows.",
    defaultValue: "null (uses resolution)",
    constraints: "64–2048",
    yamlOnly: true,
    recommendedValue: "null (uses resolution)",
    rangeGuidance: [
      { range: "null", description: "Uses training resolution; simplest and consistent." },
      { range: "1024", description: "Standard SDXL preview width." },
      { range: "1280–1536", description: "Wider previews; more VRAM during sampling." },
    ],
  },
  {
    key: "sample_height",
    label: "Sample Height",
    section: "Sampling",
    shortHint: "Output height for preview images; null uses training resolution.",
    description:
      "Height in pixels for post-train sampling output. When null, the sampler uses the training resolution. Resolved from the linked sampling config in normal workflows.",
    defaultValue: "null (uses resolution)",
    constraints: "64–2048",
    yamlOnly: true,
    recommendedValue: "null (uses resolution)",
    rangeGuidance: [
      { range: "null", description: "Uses training resolution; simplest and consistent." },
      { range: "1024", description: "Standard SDXL preview height." },
      { range: "1280–1536", description: "Taller previews; more VRAM during sampling." },
    ],
  },
  {
    key: "sample_scheduler",
    label: "Sample Scheduler",
    section: "Sampling",
    shortHint: "Noise scheduler for preview image generation.",
    description:
      "Sampler algorithm for post-train sampling jobs. euler is the default and matches most SDXL workflows. Resolved from the linked sampling config in normal workflows.",
    defaultValue: "euler",
    constraints: "euler | euler_a | ddim | dpm++",
    yamlOnly: true,
    recommendedValue: "euler",
    valueOptions: [
      { value: "euler", description: "Euler sampler; fast and matches most SDXL workflows." },
      { value: "euler_a", description: "Euler ancestral; adds stochasticity for more varied previews." },
      { value: "ddim", description: "DDIM deterministic sampler; reproducible previews." },
      { value: "dpm++", description: "DPM++ solver; higher quality previews at the cost of slower sampling." },
    ],
  },
  {
    key: "sample_vae_tiling",
    label: "Sample VAE Tiling",
    section: "Sampling",
    shortHint: "Tile VAE decode to reduce VRAM during preview generation.",
    description:
      "Enables tiled VAE decoding during post-train sampling, trading a small speed penalty for lower peak VRAM usage when generating large images.",
    defaultValue: "true",
    recommendedValue: "true",
    valueOptions: [
      { value: "true", description: "Tile VAE decode to reduce peak VRAM." },
      { value: "false", description: "Full VAE decode; faster but more VRAM." },
    ],
  },
  {
    key: "sample_vae_fp32",
    label: "Sample VAE FP32",
    section: "Sampling",
    shortHint: "Run VAE decode in float32 for higher preview fidelity.",
    description:
      "Forces float32 precision during VAE decode in sampling. Can reduce color banding at the cost of extra VRAM and slower decode.",
    defaultValue: "false",
    yamlOnly: true,
    recommendedValue: "false",
    valueOptions: [
      { value: "true", description: "Higher fidelity decode; more VRAM and slower." },
      { value: "false", description: "Use configured VAE precision." },
    ],
  },
  {
    key: "sample_offload_unet_before_decode",
    label: "Sample Offload UNet Before Decode",
    section: "Sampling",
    shortHint: "Move UNet off GPU before VAE decode to free VRAM.",
    description:
      "Offloads the UNet from GPU memory before VAE decoding during post-train sampling. Helps avoid OOM on consumer GPUs when generating images at full resolution.",
    defaultValue: "true",
    yamlOnly: true,
    recommendedValue: "true",
    valueOptions: [
      { value: "true", description: "Free GPU memory before VAE decode; helps avoid OOM." },
      { value: "false", description: "Keep UNet on GPU during decode." },
    ],
  },
  {
    key: "post_training_sampling_config_id",
    label: "Post-Training Sampling Config",
    section: "Sampling",
    shortHint: "Deprecated — rejected by config validation.",
    description:
      "Legacy field for linking a sampling config after training completes. Rejected by config validation. Do not use in new configs.",
    yamlOnly: true,
    deprecated: true,
    showInlineHint: false,
    recommendedValue: "do not use",
  },
  {
    key: "sample_after_training",
    label: "Sample After Training",
    section: "Sampling",
    shortHint: "Deprecated — rejected by config validation.",
    description:
      "Deprecated boolean flag for post-training sampling. Config validation rejects this key.",
    yamlOnly: true,
    deprecated: true,
    recommendedValue: "do not use",
  },
  {
    key: "sampling_enabled",
    label: "Sampling Enabled",
    section: "Sampling",
    shortHint: "Deprecated — rejected by config validation.",
    description: "Legacy post-training auto-sampling flag. Rejected by config validation.",
    yamlOnly: true,
    deprecated: true,
    showInlineHint: false,
    recommendedValue: "do not use",
  },
  {
    key: "sampling_config_id",
    label: "Sampling Config ID",
    section: "Sampling",
    shortHint: "Deprecated — rejected by config validation.",
    description: "Legacy reference to a sampling config for post-training jobs. Rejected by config validation.",
    yamlOnly: true,
    deprecated: true,
    showInlineHint: false,
    recommendedValue: "do not use",
  },

  // Logging
  {
    key: "logging.use_ui_logger",
    label: "UI Logger",
    section: "Logging",
    shortHint: "Stream training metrics to the web UI.",
    description:
      "Enables the built-in UI logger that pushes loss and progress metrics to the job detail page in real time.",
    defaultValue: "true",
    yamlOnly: true,
    recommendedValue: "true",
    valueOptions: [
      { value: "true", description: "Stream metrics to the web UI job page." },
      { value: "false", description: "File-only logging." },
    ],
  },
  {
    key: "logging.log_every",
    label: "Log Every",
    section: "Logging",
    shortHint: "Log metrics every N steps.",
    description:
      "Step interval for writing training metrics to logs and the UI. Lower values give smoother charts but slightly more I/O overhead.",
    defaultValue: "1",
    constraints: "≥ 1",
    yamlOnly: true,
    recommendedValue: "1",
    rangeGuidance: [
      { range: "1", description: "Log every step; smoothest UI charts." },
      { range: "10–50", description: "Reduced I/O for long runs with many steps per epoch." },
    ],
  },
  {
    key: "logging.log_dir",
    label: "Log Directory",
    section: "Logging",
    shortHint: "Custom directory for TensorBoard and log files.",
    description:
      "Optional override for log output directory. When null, logs are written under output_dir.",
    yamlOnly: true,
    recommendedValue: "null (uses output_dir)",
  },
];

export const TRAIN_PARAMETER_LOOKUP = buildParameterLookup(TRAIN_PARAMETER_METADATA);

export function getTrainParameterMeta(key: string): ParameterMeta | undefined {
  return TRAIN_PARAMETER_LOOKUP.get(key);
}

export function trainHint(key: string): { hint?: string; hintAnchor?: string } {
  const meta = getTrainParameterMeta(key);
  if (!meta || meta.showInlineHint === false) return {};
  return { hint: meta.shortHint, hintAnchor: meta.key };
}
