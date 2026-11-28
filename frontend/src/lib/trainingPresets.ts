/**
 * Character / Style / Concept presets from the defaults of Civitai Training Studio
 * (AI Toolkit engine), apps/training-studio/src/lib/data/trainingModels.ts.
 *
 * Civitai gives every type the same parameters, except that an Anima character uses
 * dim/alpha 8; types otherwise differ only in the warning thresholds below. Civitai
 * counts steps, so epochs are derived from the dataset size.
 */

export type LoraKind = "character" | "style" | "concept";
export type PresetModelType = "sdxl" | "flux1" | "flux2_klein" | "anima";

type Config = Record<string, any>;

export const LORA_KINDS: { value: LoraKind; label: string }[] = [
  { value: "character", label: "Character" },
  { value: "style", label: "Style" },
  { value: "concept", label: "Concept" },
];

/** Times each image should be seen, and the smallest advisable dataset. */
export const KIND_TARGETS: Record<LoraKind, { seen: number; minImages: number }> = {
  character: { seen: 35, minImages: 10 },
  style: { seen: 50, minImages: 15 },
  concept: { seen: 50, minImages: 15 },
};

interface ModelPreset {
  steps: number;
  /** How many checkpoints to save over the run. */
  checkpoints: number;
  resolution: number;
  batchSize: number;
  unetLr: number;
  /** Zero keeps the text encoders frozen. */
  textEncoderLr: number;
  rank: number;
  alpha: number;
  optimizer: "adafactor" | "adamw_8bit";
  scheduler: "cosine" | "constant";
  weightDecay?: number;
  noiseOffset?: number;
  minSnrGamma?: number;
}

const MODEL_PRESETS: Record<PresetModelType, ModelPreset> = {
  sdxl: {
    steps: 2000,
    checkpoints: 10,
    resolution: 1024,
    batchSize: 4,
    unetLr: 5e-4,
    textEncoderLr: 5e-5,
    rank: 32,
    alpha: 32,
    optimizer: "adafactor",
    scheduler: "cosine",
    noiseOffset: 0.1,
    minSnrGamma: 5,
  },
  // Civitai also sets a noise offset for Flux.1; the Flux trainer here has none.
  flux1: {
    steps: 2000,
    checkpoints: 5,
    resolution: 512,
    batchSize: 1,
    unetLr: 5e-4,
    textEncoderLr: 0,
    rank: 32,
    alpha: 16,
    optimizer: "adamw_8bit",
    scheduler: "cosine",
  },
  flux2_klein: {
    steps: 2000,
    checkpoints: 10,
    resolution: 1024,
    batchSize: 2,
    unetLr: 1e-4,
    textEncoderLr: 0,
    rank: 32,
    alpha: 32,
    optimizer: "adamw_8bit",
    scheduler: "constant",
  },
  anima: {
    steps: 1500,
    checkpoints: 5,
    resolution: 1024,
    batchSize: 1,
    unetLr: 3e-4,
    textEncoderLr: 0,
    rank: 16,
    alpha: 16,
    optimizer: "adamw_8bit",
    scheduler: "constant",
    // From the metadata of a Civitai-trained Anima LoRA.
    weightDecay: 1e-4,
  },
};

/** Images of each concept's dataset (without repeats), in concept order. */
function imagesWithRepeats(config: Config, imageCounts: number[]): number {
  const concepts: Config[] = config.concepts ?? [];
  return concepts.reduce((sum, concept, i) => sum + (imageCounts[i] ?? 0) * (concept.repeats ?? 1), 0);
}

function stepsPerEpoch(config: Config, imageCounts: number[]): number {
  const batches = Math.ceil(imagesWithRepeats(config, imageCounts) / (config.batch_size ?? 1));
  return Math.ceil(batches / (config.gradient_accumulation_steps ?? 1));
}

/**
 * Fill the form for the config's model type. `applyOptimizer` resets the optimizer block;
 * learning rates and the scheduler are overridden afterwards.
 */
export function applyTrainingPreset(
  config: Config,
  kind: LoraKind,
  imageCounts: number[],
  applyOptimizer: (config: Config, type: ModelPreset["optimizer"]) => Config,
): Config {
  const modelType: PresetModelType = config.model_type ?? "sdxl";
  const preset = MODEL_PRESETS[modelType];
  const trainsTextEncoders = preset.textEncoderLr > 0;
  const smallNetwork = modelType === "anima" && kind === "character";

  const next: Config = { ...applyOptimizer(config, preset.optimizer) };
  next.lr_scheduler = preset.scheduler;
  next.lr_warmup_steps = 0;
  if (preset.weightDecay !== undefined) {
    next.optimizer = { ...next.optimizer, weight_decay: preset.weightDecay };
  }
  next.resolution = preset.resolution;
  next.batch_size = preset.batchSize;
  next.lora_rank = smallNetwork ? 8 : preset.rank;
  next.lora_alpha = smallNetwork ? 8 : preset.alpha;
  next.unet = { ...next.unet, train: true, learning_rate: preset.unetLr };
  for (const part of ["text_encoder_1", "text_encoder_2"] as const) {
    next[part] = {
      ...next[part],
      train: trainsTextEncoders,
      ...(trainsTextEncoders ? { learning_rate: preset.textEncoderLr } : {}),
    };
  }
  // Trained encoders cannot be cached; the form clears these flags in that case.
  next.cache_text_encoder_outputs = !trainsTextEncoders;
  if (preset.noiseOffset !== undefined) next.noise_offset = preset.noiseOffset;
  if (preset.minSnrGamma !== undefined) next.min_snr_gamma = preset.minSnrGamma;

  const perEpoch = stepsPerEpoch(next, imageCounts);
  if (perEpoch > 0) {
    next.epochs = Math.max(1, Math.round(preset.steps / perEpoch));
    next.save_every_n_epochs = Math.max(1, Math.round(next.epochs / preset.checkpoints));
    next.checkpointing_enabled = true;
  }
  return next;
}

/** Advice for the current settings; recomputed as the user edits them. */
export function presetWarnings(config: Config, kind: LoraKind, imageCounts: number[]): string[] {
  const images = imageCounts.reduce((sum, count) => sum + count, 0);
  if (images === 0) return [];
  const { seen, minImages } = KIND_TARGETS[kind];
  const warnings: string[] = [];
  if (images < minImages) {
    warnings.push(`Only ${images} images; at least ${minImages} are advisable for this type.`);
  }
  const steps = (config.epochs ?? 0) * stepsPerEpoch(config, imageCounts);
  const samples = steps * (config.batch_size ?? 1) * (config.gradient_accumulation_steps ?? 1);
  const timesSeen = Math.round(samples / images);
  if (timesSeen < 0.6 * seen) {
    warnings.push(`Each image is seen about ${timesSeen} times; this type usually needs about ${seen}.`);
  }
  return warnings;
}
