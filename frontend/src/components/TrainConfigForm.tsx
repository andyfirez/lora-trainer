"use client";

import { useEffect, useMemo } from "react";
import useSWR from "swr";
import Link from "next/link";
import { Plus, X } from "lucide-react";
import PathInput from "@/components/PathInput";
import FieldHint from "@/components/FieldHint";
import TrainingPresets from "@/components/TrainingPresets";
import { inputClassName, labelClassName } from "@/components/ui/Input";
import { selectClassName } from "@/components/ui/Select";
import { datasetsApi } from "@/lib/api/datasets";
import { trainHint } from "@/lib/trainParameterMetadata";
import {
  applyOptimizerPreset,
  optimizerOptions,
  type OptimizerType,
} from "@/lib/optimizerPresets";
import type { Dataset } from "@/types";
import type { GpuDefaultsInfo } from "@/lib/api/settings";
import { InheritedSelectField } from "@/components/ui/InheritedGpuField";
import { MIXED_PRECISION_OPTIONS, VAE_DTYPE_OPTIONS } from "@/lib/gpuConfigUtils";
import { getBaseModelPathFormatIssue } from "@/lib/validateBaseModelPath";

type Config = Record<string, any>;

function stripLoraVersionSuffix(name: string): string {
  return name.replace(/_v\d+$/, "");
}

interface TrainConfigFormProps {
  config: Config;
  onChange: (config: Config) => void;
  gpuDefaults?: GpuDefaultsInfo;
  /** Entity LoRA name (work dir subfolder); hides duplicate LoRA Name field when set. */
  loraName?: string;
  hideLoraName?: boolean;
}

const sectionClass = "bg-surface rounded-xl border border-border p-5 space-y-4";
const sectionTitleClass = "text-sm font-semibold text-text mb-3 font-display";

function Field({
  label,
  children,
  hint,
  hintAnchor,
}: {
  label: string;
  children: React.ReactNode;
  hint?: string;
  hintAnchor?: string;
}) {
  return (
    <div>
      <div className="flex items-center mb-1">
        <label className={`${labelClassName} mb-0`}>{label}</label>
        {hint && <FieldHint hint={hint} hintAnchor={hintAnchor} />}
      </div>
      {children}
    </div>
  );
}

function TextInput({
  label,
  value,
  onChange,
  placeholder,
  paramKey,
}: {
  label: string;
  value: string;
  onChange: (v: string) => void;
  placeholder?: string;
  paramKey?: string;
}) {
  const hints = paramKey ? trainHint(paramKey) : {};
  return (
    <Field label={label} hint={hints.hint} hintAnchor={hints.hintAnchor}>
      <input
        type="text"
        className={inputClassName}
        value={value ?? ""}
        onChange={(e) => onChange(e.target.value)}
        placeholder={placeholder}
      />
    </Field>
  );
}

function NumberInput({
  label,
  value,
  onChange,
  min,
  max,
  step,
  placeholder,
  disabled,
  paramKey,
}: {
  label: string;
  value: number | null | undefined;
  onChange: (v: number | null) => void;
  min?: number;
  max?: number;
  step?: number;
  placeholder?: string;
  disabled?: boolean;
  paramKey?: string;
}) {
  const hints = paramKey ? trainHint(paramKey) : {};
  return (
    <Field label={label} hint={hints.hint} hintAnchor={hints.hintAnchor}>
      <input
        type="number"
        className={inputClassName}
        value={value ?? ""}
        min={min}
        max={max}
        step={step}
        placeholder={placeholder}
        disabled={disabled}
        onChange={(e) => {
          const raw = e.target.value;
          onChange(raw === "" ? null : Number(raw));
        }}
      />
    </Field>
  );
}

function SelectInput({
  label,
  value,
  onChange,
  options,
  paramKey,
}: {
  label: string;
  value: string;
  onChange: (v: string) => void;
  options: { value: string; label: string; disabled?: boolean }[];
  paramKey?: string;
}) {
  const hints = paramKey ? trainHint(paramKey) : {};
  return (
    <Field label={label} hint={hints.hint} hintAnchor={hints.hintAnchor}>
      <select className={selectClassName} value={value ?? ""} onChange={(e) => onChange(e.target.value)}>
        {options.map((o) => (
          <option key={o.value} value={o.value} disabled={o.disabled}>
            {o.label}
          </option>
        ))}
      </select>
    </Field>
  );
}

function CheckboxInput({
  label,
  checked,
  onChange,
  disabled,
  paramKey,
}: {
  label: string;
  checked: boolean;
  onChange: (v: boolean) => void;
  disabled?: boolean;
  paramKey?: string;
}) {
  const hints = paramKey ? trainHint(paramKey) : {};
  return (
    <label className={`flex items-center gap-2 ${disabled ? "opacity-50 cursor-not-allowed" : "cursor-pointer"}`}>
      <input
        type="checkbox"
        className="w-4 h-4 rounded accent-accent"
        checked={!!checked}
        disabled={disabled}
        onChange={(e) => onChange(e.target.checked)}
      />
      <span className="text-sm text-text flex items-center">
        {label}
        {hints.hint && <FieldHint hint={hints.hint} hintAnchor={hints.hintAnchor} />}
      </span>
    </label>
  );
}

const weightDtypeOptions = [
  { value: "float16", label: "float16" },
  { value: "bfloat16", label: "bfloat16" },
  { value: "float32", label: "float32" },
];

const lrSchedulerOptions = [
  { value: "constant", label: "Constant" },
  { value: "constant_with_warmup", label: "Constant with Warmup" },
  { value: "linear", label: "Linear" },
  { value: "cosine", label: "Cosine" },
  { value: "cosine_with_restarts", label: "Cosine with Restarts" },
  { value: "polynomial", label: "Polynomial" },
];

const INLINE_SAMPLING_KEYS = [
  "sample_prompts",
  "sample_negative_prompt",
  "sample_steps",
  "sample_cfg_scale",
  "sample_width",
  "sample_height",
  "sample_scheduler",
  "post_training_sampling_config_id",
  "sample_after_training",
] as const;

const LEGACY_CONCEPT_KEYS = ["image_dir"] as const;

function normalizeConcept(concept: unknown, datasets?: Dataset[]): Config {
  if (!concept || typeof concept !== "object") return concept as Config;
  const raw = concept as Config;
  let datasetId = raw.dataset_id as number | null | undefined;
  const legacyDir = raw.image_dir as string | undefined;

  if (datasetId == null && legacyDir && datasets?.length) {
    datasetId = datasets.find((d) => d.relative_path === legacyDir || d.resolved_path === legacyDir)?.id;
  }
  if (datasetId == null && datasets?.length) {
    datasetId = datasets[0].id;
  }

  const item = { ...raw };
  if (datasetId != null) {
    item.dataset_id = datasetId;
  }
  if (item.dataset_id != null) {
    for (const key of LEGACY_CONCEPT_KEYS) {
      delete item[key];
    }
  }
  return item;
}

type ModelType = "sdxl" | "flux1" | "flux2_klein" | "anima";

const MODEL_TYPE_OPTIONS: { value: ModelType; label: string }[] = [
  { value: "sdxl", label: "SDXL" },
  { value: "flux1", label: "Flux.1 (dev / schnell)" },
  { value: "flux2_klein", label: "FLUX.2 Klein" },
  { value: "anima", label: "Anima" },
];

const QUANTIZATION_OPTIONS = [
  { value: "fp8", label: "fp8 (default)" },
  { value: "nf4", label: "nf4 (bitsandbytes 4-bit)" },
  { value: "none", label: "none (bf16)" },
];

const TIMESTEP_DISTRIBUTION_OPTIONS = [
  { value: "logit_normal", label: "logit-normal" },
  { value: "uniform", label: "uniform" },
];

const FLUX_FLOW_DEFAULTS = { timestep_distribution: "logit_normal", timestep_shift: 3.0, guidance_scale: 1.0 };
const ANIMA_FLOW_DEFAULTS = { ...FLUX_FLOW_DEFAULTS, timestep_shift: 1.0 };
const EMPTY_TEXT_ENCODER = { weights_path: "", tokenizer_dir: "" };
const DEFAULT_UNET_LR: Record<ModelType, number> = {
  sdxl: 0.00005,
  flux1: 0.0001,
  flux2_klein: 0.0001,
  anima: 0.0003,
};

function isFluxModelType(value: unknown): boolean {
  return value === "flux1" || value === "flux2_klein";
}

function defaultModelSection(type: ModelType): Config {
  if (type === "anima") {
    return {
      transformer_path: "",
      vae_path: "",
      qwen3: { ...EMPTY_TEXT_ENCODER },
      t5_tokenizer_dir: "",
      flow: { ...ANIMA_FLOW_DEFAULTS },
    };
  }
  if (type === "flux1") {
    return {
      variant: "dev",
      transformer_path: "",
      vae_path: "",
      clip_l: { ...EMPTY_TEXT_ENCODER },
      t5: { ...EMPTY_TEXT_ENCODER },
      quantization: "fp8",
      t5_sequence_length: 512,
      flow: { ...FLUX_FLOW_DEFAULTS },
    };
  }
  return {
    transformer_path: "",
    vae_path: "",
    qwen3: { ...EMPTY_TEXT_ENCODER },
    quantization: "fp8",
    text_sequence_length: 512,
    flow: { ...FLUX_FLOW_DEFAULTS },
  };
}

function isTextEncoderTrainingEnabled(config: Config): boolean {
  return Boolean(config.text_encoder_1?.train || config.text_encoder_2?.train);
}

function isCaptionProcessingEnabled(config: Config): boolean {
  const processing = config.caption_processing;
  return Boolean(processing?.shuffle_tags || (processing?.dropout_rate ?? 0) > 0);
}

/** Cached text embeddings are impossible when encoders or captions change per step. */
function isTextCacheUnavailable(config: Config): boolean {
  return isTextEncoderTrainingEnabled(config) || isCaptionProcessingEnabled(config);
}

function sanitizeTrainConfig(next: Config, datasets?: Dataset[]): Config {
  let cleaned = stripInlineSamplingFields(next);
  if (cleaned.clip_skip == null && (cleaned.model_type ?? "sdxl") === "sdxl") {
    cleaned = { ...cleaned, clip_skip: 2 };
  }
  if (isTextCacheUnavailable(cleaned)) {
    cleaned = {
      ...cleaned,
      cache_text_encoder_outputs: false,
      cache_text_encoder_outputs_to_disk: false,
    };
  }
  const concepts = cleaned.concepts;
  if (Array.isArray(concepts)) {
    cleaned = {
      ...cleaned,
      concepts: concepts.map((concept) => normalizeConcept(concept, datasets)),
    };
  }
  return cleaned;
}

function stripInlineSamplingFields(next: Config): Config {
  const cleaned = { ...next };
  for (const key of INLINE_SAMPLING_KEYS) {
    delete cleaned[key];
  }
  delete cleaned.sampling_enabled;
  delete cleaned.sampling_config_id;
  return cleaned;
}

function formatWorkDirPreview(outputDir: string | undefined, loraName: string): string {
  const base = (outputDir ?? "").trim();
  const name = loraName.trim() || "…";
  if (!base) {
    return `(lora root)/${name}`;
  }
  const sep = base.includes("\\") ? "\\" : "/";
  const trimmed = base.replace(/[/\\]+$/, "");
  return `${trimmed}${sep}${name}`;
}

export default function TrainConfigForm({
  config,
  onChange,
  gpuDefaults,
  loraName,
  hideLoraName = false,
}: TrainConfigFormProps) {
  const concepts: Config[] = config.concepts ?? [];
  const modelType: ModelType = (config.model_type as ModelType | undefined) ?? "sdxl";
  const isFlux = isFluxModelType(modelType);
  const isAnima = modelType === "anima";
  /** Flow-matching DiT families: local component files, bfloat16, no CLIP skip / SNR / noise offset. */
  const isDit = modelType !== "sdxl";
  const fluxKey = modelType === "flux1" ? "flux1" : "flux2_klein";
  const fluxConfig: Config = (isFlux ? config[fluxKey] : undefined) ?? {};
  const animaConfig: Config = (isAnima ? config.anima : undefined) ?? {};
  const targetParts = (
    isAnima
      ? ["unet"]
      : modelType === "flux2_klein"
        ? ["unet", "text_encoder_1"]
        : ["unet", "text_encoder_1", "text_encoder_2"]
  ) as readonly ("unet" | "text_encoder_1" | "text_encoder_2")[];
  const partLabels: Record<string, string> = isDit
    ? {
        unet: "unet (transformer)",
        text_encoder_1: modelType === "flux1" ? "text_encoder_1 (CLIP-L)" : "text_encoder_1 (Qwen3)",
        text_encoder_2: "text_encoder_2 (T5-XXL)",
      }
    : { unet: "unet", text_encoder_1: "text_encoder_1", text_encoder_2: "text_encoder_2" };
  const defaultPartDtype = isDit ? "bfloat16" : "float16";
  const { data: datasets, isLoading: datasetsLoading } = useSWR("/datasets", () => datasetsApi.list());
  const baseModelWarning = useMemo(
    () => getBaseModelPathFormatIssue(String(config.base_model_name ?? "")),
    [config.base_model_name],
  );

  function emit(next: Config) {
    onChange(sanitizeTrainConfig(next, datasets));
  }

  function set(key: string, value: unknown) {
    let next: Config = { ...config };
    if (value === undefined) {
      delete next[key];
    } else {
      next = { ...next, [key]: value };
    }
    if (key === "cache_latents" && value === false) {
      next = { ...next, cache_latents_to_disk: false };
    }
    if (key === "cache_text_encoder_outputs" && value === false) {
      next = { ...next, cache_text_encoder_outputs_to_disk: false };
    }
    emit(next);
  }

  function setNested(parent: string, key: string, value: unknown) {
    emit({
      ...config,
      [parent]: { ...(config[parent] ?? {}), [key]: value },
    });
  }

  function setModelType(next: ModelType) {
    if (next === modelType) return;
    const updated: Config = { ...config, model_type: next };
    const toDit = next !== "sdxl";
    const dtype = toDit ? "bfloat16" : "float16";
    updated.mixed_precision = dtype;
    for (const part of ["unet", "text_encoder_1", "text_encoder_2"] as const) {
      updated[part] = { ...(config[part] ?? {}), weight_dtype: dtype };
    }
    // Replace the learning rate only while it is still the previous family's default.
    if ((config.unet?.learning_rate ?? DEFAULT_UNET_LR[modelType]) === DEFAULT_UNET_LR[modelType]) {
      updated.unet = { ...updated.unet, learning_rate: DEFAULT_UNET_LR[next] };
    }
    if (toDit) {
      updated[next] = config[next] ?? defaultModelSection(next);
      delete updated.clip_skip;
    }
    if (next === "flux2_klein" || next === "anima") {
      updated.text_encoder_2 = { ...updated.text_encoder_2, train: false };
    }
    if (next === "anima") {
      updated.unet = { ...updated.unet, train: true };
      updated.text_encoder_1 = { ...updated.text_encoder_1, train: false };
    }
    emit(updated);
  }

  /** Set a value in the current model's own section (``flux1`` / ``flux2_klein`` / ``anima``). */
  function setSection(path: string[], value: unknown) {
    const section: Config = { ...(config[modelType] ?? defaultModelSection(modelType)) };
    if (path.length === 1) {
      section[path[0]] = value;
    } else {
      section[path[0]] = { ...(section[path[0]] ?? {}), [path[1]]: value };
    }
    emit({ ...config, [modelType]: section });
  }

  function setOptimizerType(type: OptimizerType) {
    emit(applyOptimizerPreset(config, type));
  }

  const optimizerType: OptimizerType = config.optimizer?.type ?? "adamw_8bit";
  const isAdamFamily = optimizerType === "adamw" || optimizerType === "adamw_8bit";
  const isAdafactor = optimizerType === "adafactor";
  const isProdigy = optimizerType === "prodigy";

  const trainResolution = Number(config.resolution ?? 1024);
  const trainEnableBucket = Boolean(config.enable_bucket);

  function isDatasetCompatible(dataset: Dataset): boolean {
    if (!dataset.preprocess_ready || dataset.target_resolution !== trainResolution) {
      return false;
    }
    return Boolean(dataset.enable_bucket) === trainEnableBucket;
  }

  function datasetOptionLabel(dataset: Dataset): string {
    if (dataset.target_resolution == null) {
      return `${dataset.name} (no target resolution)`;
    }
    if (dataset.target_resolution !== trainResolution) {
      return `${dataset.name} (${dataset.target_resolution}px ≠ ${trainResolution}px)`;
    }
    if (!dataset.preprocess_ready) {
      return `${dataset.name} (not prepared)`;
    }
    if (Boolean(dataset.enable_bucket) !== trainEnableBucket) {
      return `${dataset.name} (bucket ${dataset.enable_bucket ? "on" : "off"} ≠ train)`;
    }
    return dataset.name;
  }

  const datasetOptions = (datasets ?? []).map((d: Dataset) => ({
    value: String(d.id),
    label: datasetOptionLabel(d),
    disabled: !isDatasetCompatible(d),
  }));

  function datasetById(id: number | undefined): Dataset | undefined {
    if (id == null) return undefined;
    return datasets?.find((d) => d.id === id);
  }

  function updateConcept(i: number, key: string, value: unknown) {
    const next = concepts.map((c, idx) => (idx === i ? { ...c, [key]: value } : c));
    set("concepts", next);
  }

  function addConcept() {
    const compatible = datasets?.find((d) => isDatasetCompatible(d));
    const defaultDatasetId = compatible?.id ?? datasets?.[0]?.id;
    if (defaultDatasetId == null) return;
    set("concepts", [
      ...concepts,
      { dataset_id: defaultDatasetId, trigger_words: [], caption_extension: ".txt", repeats: 1 },
    ]);
  }

  function removeConcept(i: number) {
    set("concepts", concepts.filter((_, idx) => idx !== i));
  }

  const checkpointingEnabled = config.checkpointing_enabled ?? true;
  const cacheLatentsEnabled = config.cache_latents ?? true;
  const textEncoderTrainingEnabled = isTextEncoderTrainingEnabled(config);
  const captionProcessingEnabled = isCaptionProcessingEnabled(config);
  const textCacheUnavailable = textEncoderTrainingEnabled || captionProcessingEnabled;
  const cacheTextEncoderEnabled = textCacheUnavailable
    ? false
    : (config.cache_text_encoder_outputs ?? true);

  useEffect(() => {
    const normalized = sanitizeTrainConfig(config, datasetsLoading ? undefined : datasets);
    const before = JSON.stringify({
      concepts: config.concepts ?? [],
      clip_skip: config.clip_skip ?? null,
      cache_text_encoder_outputs: config.cache_text_encoder_outputs ?? null,
      cache_text_encoder_outputs_to_disk: config.cache_text_encoder_outputs_to_disk ?? null,
    });
    const after = JSON.stringify({
      concepts: normalized.concepts ?? [],
      clip_skip: normalized.clip_skip ?? null,
      cache_text_encoder_outputs: normalized.cache_text_encoder_outputs ?? null,
      cache_text_encoder_outputs_to_disk: normalized.cache_text_encoder_outputs_to_disk ?? null,
    });
    if (before !== after) {
      onChange(normalized);
    }
  }, [config, datasets, datasetsLoading, onChange]);

  return (
    <div className="space-y-5">
      {/* Model */}
      <section className={sectionClass}>
        <div className={sectionTitleClass}>Model</div>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <SelectInput
            label="Base Model Type"
            value={modelType}
            onChange={(v) => setModelType(v as ModelType)}
            options={MODEL_TYPE_OPTIONS}
            paramKey="model_type"
          />
          {!isDit && (
            <PathInput
              label="Base Model"
              value={config.base_model_name ?? ""}
              onChange={(v) => set("base_model_name", v)}
              placeholder="path/to/sdxl.safetensors"
              kind="model"
              pickerTitle="Select SDXL checkpoint file"
              warning={baseModelWarning}
              {...trainHint("base_model_name")}
            />
          )}
          <PathInput
            label="Output Folder"
            value={config.output_dir ?? ""}
            onChange={(v) => set("output_dir", v)}
            placeholder=""
            kind="directory"
            pickerTitle="Select output folder"
            {...trainHint("output_dir")}
          />
        </div>
        {isFlux && (
          <div className="space-y-4 rounded-lg border border-border p-4 bg-bg">
            <div className="text-xs font-medium text-muted">
              {modelType === "flux1" ? "Flux.1 model files" : "FLUX.2 Klein model files"} (local .safetensors files;
              nothing is downloaded)
            </div>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <PathInput
                label="Transformer"
                value={fluxConfig.transformer_path ?? ""}
                onChange={(v) => setSection(["transformer_path"], v)}
                kind="model"
                pickerTitle="Select transformer .safetensors"
                {...trainHint(`${fluxKey}.transformer_path`)}
              />
              <PathInput
                label="VAE"
                value={fluxConfig.vae_path ?? ""}
                onChange={(v) => setSection(["vae_path"], v)}
                kind="model"
                pickerTitle="Select VAE .safetensors"
                {...trainHint(`${fluxKey}.vae_path`)}
              />
              {(modelType === "flux1"
                ? ([
                    ["clip_l", "CLIP-L", "flux1.clip_l"],
                    ["t5", "T5-XXL", "flux1.t5"],
                  ] as const)
                : ([["qwen3", "Qwen3", "flux2_klein.qwen3"]] as const)
              ).map(([field, title, metaPrefix]) => (
                <div key={field} className="contents">
                  <PathInput
                    label={`${title} Weights`}
                    value={fluxConfig[field]?.weights_path ?? ""}
                    onChange={(v) => setSection([field, "weights_path"], v)}
                    kind="model"
                    pickerTitle={`Select ${title} .safetensors`}
                    {...trainHint(`${metaPrefix}.weights_path`)}
                  />
                  <PathInput
                    label={`${title} Tokenizer Folder`}
                    value={fluxConfig[field]?.tokenizer_dir ?? ""}
                    onChange={(v) => setSection([field, "tokenizer_dir"], v)}
                    kind="directory"
                    pickerTitle={`Select ${title} tokenizer folder (with config.json)`}
                    {...trainHint(`${metaPrefix}.tokenizer_dir`)}
                  />
                </div>
              ))}
            </div>
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              {modelType === "flux1" && (
                <SelectInput
                  label="Variant"
                  value={fluxConfig.variant ?? "dev"}
                  onChange={(v) => setSection(["variant"], v)}
                  options={[
                    { value: "dev", label: "dev" },
                    { value: "schnell", label: "schnell" },
                  ]}
                  paramKey="flux1.variant"
                />
              )}
              <SelectInput
                label="Quantization"
                value={fluxConfig.quantization ?? "fp8"}
                onChange={(v) => setSection(["quantization"], v)}
                options={QUANTIZATION_OPTIONS}
                paramKey={`${fluxKey}.quantization`}
              />
            </div>
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4 pt-2 border-t border-border">
              <SelectInput
                label="Timestep Distribution"
                value={fluxConfig.flow?.timestep_distribution ?? "logit_normal"}
                onChange={(v) => setSection(["flow", "timestep_distribution"], v)}
                options={TIMESTEP_DISTRIBUTION_OPTIONS}
                paramKey={`${fluxKey}.flow.timestep_distribution`}
              />
              <NumberInput
                label="Timestep Shift"
                value={fluxConfig.flow?.timestep_shift ?? 3.0}
                onChange={(v) => setSection(["flow", "timestep_shift"], v ?? 3.0)}
                min={0.1}
                step={0.1}
                placeholder="3.0"
                paramKey={`${fluxKey}.flow.timestep_shift`}
              />
              <NumberInput
                label="Guidance Scale"
                value={fluxConfig.flow?.guidance_scale ?? 1.0}
                onChange={(v) => setSection(["flow", "guidance_scale"], v ?? 1.0)}
                min={0.1}
                step={0.1}
                placeholder="1.0"
                paramKey={`${fluxKey}.flow.guidance_scale`}
              />
            </div>
            <p className="text-xs text-muted">
              Flux training requires bfloat16 mixed precision. Text encoders are quantized to fp8 whenever quantization
              is not &quot;none&quot;.
            </p>
          </div>
        )}
        {isAnima && (
          <div className="space-y-4 rounded-lg border border-border p-4 bg-bg">
            <div className="text-xs font-medium text-muted">
              Anima model files (ComfyUI single files; nothing is downloaded)
            </div>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <PathInput
                label="Diffusion Model"
                value={animaConfig.transformer_path ?? ""}
                onChange={(v) => setSection(["transformer_path"], v)}
                kind="model"
                pickerTitle="Select Anima diffusion model .safetensors"
                {...trainHint("anima.transformer_path")}
              />
              <PathInput
                label="VAE"
                value={animaConfig.vae_path ?? ""}
                onChange={(v) => setSection(["vae_path"], v)}
                kind="model"
                pickerTitle="Select qwen_image_vae.safetensors"
                {...trainHint("anima.vae_path")}
              />
              <PathInput
                label="Qwen3 Weights"
                value={animaConfig.qwen3?.weights_path ?? ""}
                onChange={(v) => setSection(["qwen3", "weights_path"], v)}
                kind="model"
                pickerTitle="Select qwen_3_06b_base.safetensors"
                {...trainHint("anima.qwen3.weights_path")}
              />
              <PathInput
                label="Qwen3 Tokenizer Folder"
                value={animaConfig.qwen3?.tokenizer_dir ?? ""}
                onChange={(v) => setSection(["qwen3", "tokenizer_dir"], v)}
                kind="directory"
                pickerTitle="Select Qwen tokenizer folder (e.g. ComfyUI qwen25_tokenizer)"
                {...trainHint("anima.qwen3.tokenizer_dir")}
              />
              <PathInput
                label="T5 Tokenizer Folder"
                value={animaConfig.t5_tokenizer_dir ?? ""}
                onChange={(v) => setSection(["t5_tokenizer_dir"], v)}
                kind="directory"
                pickerTitle="Select T5 tokenizer folder (e.g. ComfyUI t5_tokenizer)"
                {...trainHint("anima.t5_tokenizer_dir")}
              />
            </div>
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4 pt-2 border-t border-border">
              <SelectInput
                label="Timestep Distribution"
                value={animaConfig.flow?.timestep_distribution ?? "logit_normal"}
                onChange={(v) => setSection(["flow", "timestep_distribution"], v)}
                options={TIMESTEP_DISTRIBUTION_OPTIONS}
                paramKey="anima.flow.timestep_distribution"
              />
              <NumberInput
                label="Timestep Shift"
                value={animaConfig.flow?.timestep_shift ?? 1.0}
                onChange={(v) => setSection(["flow", "timestep_shift"], v ?? 1.0)}
                min={0.1}
                step={0.1}
                placeholder="1.0"
                paramKey="anima.flow.timestep_shift"
              />
            </div>
            <p className="text-xs text-muted">
              Only the diffusion transformer is trained, in bfloat16. Image sides must not exceed 1920px. Anima weights
              are under a non-commercial license that also covers LoRAs.
            </p>
          </div>
        )}
        {hideLoraName && loraName != null ? (
          <p className="text-xs text-muted">
            Artifacts folder:{" "}
            <span className="font-mono text-text">{formatWorkDirPreview(config.output_dir, loraName)}</span>
            <span className="block mt-1">
              Relative paths resolve under the configured LoRA root; browsing folders on the list page does not change
              this path.
            </span>
          </p>
        ) : (
          <>
            <TextInput
              label="LoRA Name"
              value={stripLoraVersionSuffix(config.lora_name ?? "")}
              onChange={(v) => set("lora_name", v)}
              placeholder="my_lora"
              paramKey="lora_name"
            />
            <p className="text-xs text-muted -mt-2">Training writes weights to the output folder above plus this name.</p>
          </>
        )}
        <SelectInput
          label="Output Format"
          value={config.output_format ?? "safetensors"}
          onChange={(v) => set("output_format", v)}
          paramKey="output_format"
          options={[
            { value: "safetensors", label: "safetensors" },
            { value: "pt", label: "pt" },
          ]}
        />
      </section>

      {/* Presets */}
      <section className={sectionClass}>
        <div className={sectionTitleClass}>Preset by LoRA Type</div>
        <TrainingPresets config={config} onApply={emit} />
      </section>

      {/* LoRA */}
      <section className={sectionClass}>
        <div className={sectionTitleClass}>LoRA</div>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <NumberInput
            label="Rank"
            value={config.lora_rank}
            onChange={(v) => set("lora_rank", v)}
            min={1}
            max={256}
            placeholder="32"
            paramKey="lora_rank"
          />
          <NumberInput
            label="Alpha"
            value={config.lora_alpha}
            onChange={(v) => set("lora_alpha", v)}
            min={0}
            step={0.1}
            placeholder="32.0"
            paramKey="lora_alpha"
          />
          <NumberInput
            label="Dropout"
            value={config.lora_dropout}
            onChange={(v) => set("lora_dropout", v)}
            min={0}
            max={0.999}
            step={0.01}
            placeholder="0.0"
            paramKey="lora_dropout"
          />
        </div>
      </section>

      {/* Training Targets */}
      <section className={sectionClass}>
        <div className={sectionTitleClass}>Training Targets</div>
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="text-left text-muted">
                <th className="pb-2 font-medium">Component</th>
                <th className="pb-2 font-medium">Train</th>
                <th className="pb-2 font-medium">Weight Dtype</th>
                <th className="pb-2 font-medium">Learning Rate</th>
              </tr>
            </thead>
            <tbody className="space-y-2">
              {targetParts.map((part) => {
                const trainHints = trainHint(`${part}.train`);
                const dtypeHints = trainHint(`${part}.weight_dtype`);
                const lrHints = trainHint(`${part}.learning_rate`);
                const isTraining = !!(config[part]?.train ?? (part === "unet"));
                return (
                <tr key={part} className="border-t border-border">
                  <td className="py-2 pr-4 text-text font-mono text-xs">{partLabels[part]}</td>
                  <td className="py-2 pr-4">
                    <div className="flex items-center gap-1">
                      <input
                        type="checkbox"
                        className="w-4 h-4 accent-accent"
                        checked={isTraining}
                        disabled={isAnima}
                        onChange={(e) => setNested(part, "train", e.target.checked)}
                      />
                      {trainHints.hint && (
                        <FieldHint hint={trainHints.hint} hintAnchor={trainHints.hintAnchor} />
                      )}
                    </div>
                  </td>
                  <td className="py-2">
                    <div className="flex items-center gap-1">
                      <select
                        className="rounded-lg bg-bg border border-border px-2 py-1 text-xs text-text focus:outline-none focus:border-accent"
                        value={config[part]?.weight_dtype ?? defaultPartDtype}
                        onChange={(e) => setNested(part, "weight_dtype", e.target.value)}
                      >
                        {weightDtypeOptions.map((o) => (
                          <option key={o.value} value={o.value}>
                            {o.label}
                          </option>
                        ))}
                      </select>
                      {dtypeHints.hint && (
                        <FieldHint hint={dtypeHints.hint} hintAnchor={dtypeHints.hintAnchor} />
                      )}
                    </div>
                  </td>
                  <td className="py-2">
                    {isTraining ? (
                      <div className="flex items-center gap-1">
                        <input
                          type="number"
                          className="rounded-lg bg-bg border border-border px-2 py-1 text-xs text-text focus:outline-none focus:border-accent w-28"
                          value={config[part]?.learning_rate ?? (part === "unet" ? DEFAULT_UNET_LR[modelType] : 0.00005)}
                          min={0}
                          step={0.00001}
                          placeholder="0.00005"
                          onChange={(e) => {
                            const raw = e.target.value;
                            setNested(part, "learning_rate", raw === "" ? 0.00005 : Number(raw));
                          }}
                        />
                        {lrHints.hint && (
                          <FieldHint hint={lrHints.hint} hintAnchor={lrHints.hintAnchor} />
                        )}
                      </div>
                    ) : (
                      <span className="text-xs text-muted">—</span>
                    )}
                  </td>
                </tr>
              );
              })}
            </tbody>
          </table>
        </div>
        {!isDit && (
          <>
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4 pt-2 border-t border-border">
          <NumberInput
            label="CLIP Skip"
            value={config.clip_skip ?? 2}
            onChange={(v) => set("clip_skip", v ?? 2)}
            min={1}
            step={1}
            placeholder="2"
            paramKey="clip_skip"
          />
        </div>
        <p className="text-xs text-muted">
          CLIP hidden layer used for text encoding during training and sampling. Default 2 matches Kohya.
        </p>
          </>
        )}
      </section>

      {/* Training Hyperparameters */}
      <section className={sectionClass}>
        <div className={sectionTitleClass}>Training</div>
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
          <NumberInput label="Epochs" value={config.epochs} onChange={(v) => set("epochs", v)} min={1} placeholder="30" paramKey="epochs" />
          <NumberInput label="Batch Size" value={config.batch_size} onChange={(v) => set("batch_size", v)} min={1} placeholder="1" paramKey="batch_size" />
          <NumberInput
            label="Grad Accumulation Steps"
            value={config.gradient_accumulation_steps}
            onChange={(v) => set("gradient_accumulation_steps", v)}
            min={1}
            placeholder="1"
            paramKey="gradient_accumulation_steps"
          />
          <SelectInput
            label="LR Scheduler"
            value={config.lr_scheduler ?? "constant"}
            onChange={(v) => set("lr_scheduler", v)}
            options={lrSchedulerOptions}
            paramKey="lr_scheduler"
          />
          <NumberInput
            label="LR Warmup Steps"
            value={config.lr_warmup_steps}
            onChange={(v) => set("lr_warmup_steps", v)}
            min={0}
            placeholder="0"
            paramKey="lr_warmup_steps"
          />
          {!isDit && (
            <NumberInput
              label="Min SNR Gamma"
              value={config.min_snr_gamma}
              onChange={(v) => set("min_snr_gamma", v)}
              min={0}
              step={0.5}
              placeholder="5"
              paramKey="min_snr_gamma"
            />
          )}
          {!isDit && (
            <NumberInput
              label="Noise Offset"
              value={config.noise_offset}
              onChange={(v) => set("noise_offset", v)}
              min={0}
              step={0.001}
              placeholder="0.0357"
              paramKey="noise_offset"
            />
          )}
        </div>
      </section>

      {/* Optimizer */}
      <section className={sectionClass}>
        <div className={sectionTitleClass}>Optimizer</div>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <SelectInput
            label="Type"
            value={optimizerType}
            onChange={(v) => setOptimizerType(v as OptimizerType)}
            options={[...optimizerOptions]}
            paramKey="optimizer.type"
          />
          {(isAdamFamily || isProdigy) && (
            <>
              <NumberInput
                label="Weight Decay"
                value={config.optimizer?.weight_decay}
                onChange={(v) => setNested("optimizer", "weight_decay", v)}
                min={0}
                step={0.01}
                placeholder="0.01"
                paramKey="optimizer.weight_decay"
              />
              <NumberInput
                label="Beta 1"
                value={config.optimizer?.beta1}
                onChange={(v) => setNested("optimizer", "beta1", v)}
                min={0}
                max={0.999}
                step={0.01}
                placeholder="0.9"
                paramKey="optimizer.beta1"
              />
              <NumberInput
                label="Beta 2"
                value={config.optimizer?.beta2}
                onChange={(v) => setNested("optimizer", "beta2", v)}
                min={0}
                max={0.999}
                step={0.001}
                placeholder="0.999"
                paramKey="optimizer.beta2"
              />
            </>
          )}
          {isAdafactor && (
            <>
              <CheckboxInput
                label="Relative Step"
                checked={config.optimizer?.relative_step ?? false}
                onChange={(v) => setNested("optimizer", "relative_step", v)}
                paramKey="optimizer.relative_step"
              />
              <CheckboxInput
                label="Scale Parameter"
                checked={config.optimizer?.scale_parameter ?? false}
                onChange={(v) => setNested("optimizer", "scale_parameter", v)}
                paramKey="optimizer.scale_parameter"
              />
              <CheckboxInput
                label="Warmup Init"
                checked={config.optimizer?.warmup_init ?? false}
                onChange={(v) => setNested("optimizer", "warmup_init", v)}
                paramKey="optimizer.warmup_init"
              />
            </>
          )}
          {isProdigy && (
            <>
              <CheckboxInput
                label="Decouple"
                checked={config.optimizer?.decouple ?? true}
                onChange={(v) => setNested("optimizer", "decouple", v)}
                paramKey="optimizer.decouple"
              />
              <CheckboxInput
                label="Use Bias Correction"
                checked={config.optimizer?.use_bias_correction ?? true}
                onChange={(v) => setNested("optimizer", "use_bias_correction", v)}
                paramKey="optimizer.use_bias_correction"
              />
              <CheckboxInput
                label="Safeguard Warmup"
                checked={config.optimizer?.safeguard_warmup ?? true}
                onChange={(v) => setNested("optimizer", "safeguard_warmup", v)}
                paramKey="optimizer.safeguard_warmup"
              />
              <NumberInput
                label="d0"
                value={config.optimizer?.d0}
                onChange={(v) => setNested("optimizer", "d0", v)}
                min={0}
                step={0.00001}
                placeholder="0.00001"
                paramKey="optimizer.d0"
              />
              <NumberInput
                label="d Coef"
                value={config.optimizer?.d_coef}
                onChange={(v) => setNested("optimizer", "d_coef", v)}
                min={0}
                step={0.1}
                placeholder="1.0"
                paramKey="optimizer.d_coef"
              />
            </>
          )}
        </div>
      </section>

      {/* Data / Concepts */}
      <section className={sectionClass}>
        <div className={sectionTitleClass}>Data</div>
        <NumberInput
          label="Resolution"
          value={config.resolution}
          onChange={(v) => set("resolution", v)}
          min={64}
          max={2048}
          step={64}
          placeholder="1024"
          paramKey="resolution"
        />
        <label className="flex items-center gap-2 text-sm text-text mt-2 cursor-pointer">
          <input
            type="checkbox"
            checked={trainEnableBucket}
            onChange={(e) => set("enable_bucket", e.target.checked)}
            className="rounded"
          />
          <span className="flex items-center">
            Enable aspect-ratio bucketing
            {trainHint("enable_bucket").hint && (
              <FieldHint hint={trainHint("enable_bucket").hint!} hintAnchor="enable_bucket" />
            )}
          </span>
        </label>
        <div className="space-y-3 mt-2">
          <div className="text-xs font-medium text-muted">Concepts</div>
          {datasetsLoading ? (
            <div className="text-sm text-muted">Loading datasets…</div>
          ) : !datasets?.length ? (
            <div className="rounded-lg border border-dashed border-border p-6 text-center space-y-3">
              <p className="text-sm text-muted">
                No datasets yet. Create a dataset to specify training data.
              </p>
              <Link
                href="/datasets"
                className="inline-flex items-center gap-1.5 bg-accent hover:bg-accent-hover text-white rounded-lg px-4 py-2 text-sm font-medium"
              >
                Create Dataset
              </Link>
            </div>
          ) : (
            <>
              {concepts.map((concept, i) => {
                const selectedDataset = datasetById(concept.dataset_id);
                return (
                  <div key={i} className="relative rounded-lg border border-border p-4 bg-bg">
                    <button
                      type="button"
                      onClick={() => removeConcept(i)}
                      className="absolute top-2 right-2 p-1 rounded hover:bg-white/10 text-muted hover:text-error"
                    >
                      <X size={13} />
                    </button>
                    <div className="text-xs text-muted mb-3">Concept {i + 1}</div>
                    <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                      <div className="md:col-span-1">
                        <SelectInput
                          label="Dataset"
                          value={concept.dataset_id != null ? String(concept.dataset_id) : ""}
                          onChange={(v) => updateConcept(i, "dataset_id", Number(v))}
                          options={[{ value: "", label: "Select dataset…" }, ...datasetOptions]}
                          paramKey="concepts.dataset_id"
                        />
                        {selectedDataset && (
                          <p className="text-xs text-muted mt-1 break-all">{selectedDataset.relative_path}</p>
                        )}
                        {selectedDataset && !isDatasetCompatible(selectedDataset) && (
                          <p className="text-xs text-warning mt-1">
                            Dataset must be prepared at {trainResolution}px. Open the dataset page to crop and bake
                            images.
                          </p>
                        )}
                        {concept.dataset_id == null && (
                          <p className="text-xs text-error mt-1">Select a dataset</p>
                        )}
                        {concept.dataset_id != null && !selectedDataset && (
                          <p className="text-xs text-error mt-1">Dataset not found</p>
                        )}
                      </div>
                      <Field label="Trigger Words" {...trainHint("concepts.trigger_words")}>
                        <input
                          type="text"
                          className={inputClassName}
                          value={(concept.trigger_words ?? []).join(", ")}
                          onChange={(e) =>
                            updateConcept(
                              i,
                              "trigger_words",
                              e.target.value
                                .split(",")
                                .map((word) => word.trim())
                                .filter(Boolean)
                            )
                          }
                          placeholder="ohwx, person"
                        />
                      </Field>
                      <Field label="Caption Extension" {...trainHint("concepts.caption_extension")}>
                        <input
                          type="text"
                          className={inputClassName}
                          value={concept.caption_extension ?? ".txt"}
                          onChange={(e) => updateConcept(i, "caption_extension", e.target.value)}
                          placeholder=".txt"
                        />
                      </Field>
                      <Field label="Repeats" {...trainHint("concepts.repeats")}>
                        <input
                          type="number"
                          className={inputClassName}
                          value={concept.repeats ?? 1}
                          min={1}
                          onChange={(e) => updateConcept(i, "repeats", Number(e.target.value))}
                        />
                      </Field>
                    </div>
                  </div>
                );
              })}
              <button
                type="button"
                onClick={addConcept}
                className="flex items-center gap-1.5 text-sm text-muted hover:text-text border border-dashed border-border hover:border-text/30 rounded-lg px-3 py-2 w-full justify-center transition-colors"
              >
                <Plus size={13} /> Add Concept
              </button>
            </>
          )}
        </div>
      </section>

      {/* Caption processing */}
      <section className={sectionClass}>
        <div className={sectionTitleClass}>Caption Processing</div>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 items-end">
          <div className="flex items-center pb-1">
            <CheckboxInput
              label="Shuffle Tags"
              checked={config.caption_processing?.shuffle_tags ?? false}
              onChange={(v) => setNested("caption_processing", "shuffle_tags", v)}
              paramKey="caption_processing.shuffle_tags"
            />
          </div>
          <NumberInput
            label="Keep Tokens"
            value={config.caption_processing?.keep_tokens ?? 0}
            onChange={(v) => setNested("caption_processing", "keep_tokens", v ?? 0)}
            min={0}
            step={1}
            placeholder="0"
            paramKey="caption_processing.keep_tokens"
          />
          <NumberInput
            label="Caption Dropout"
            value={config.caption_processing?.dropout_rate ?? 0}
            onChange={(v) => setNested("caption_processing", "dropout_rate", v ?? 0)}
            min={0}
            max={1}
            step={0.01}
            placeholder="0"
            paramKey="caption_processing.dropout_rate"
          />
        </div>
        <p className="text-xs text-muted">
          Tags are the comma-separated parts of a caption; trigger words come first and count toward Keep Tokens.
          Shuffling or dropout turns off the text encoder output cache.
        </p>
        {isFlux && captionProcessingEnabled && (
          <p className="text-xs text-warning">
            Without the cache the Flux text encoders stay on the GPU during training; this may not fit in VRAM (nf4
            quantization uses less).
          </p>
        )}
      </section>

      {/* Optimization */}
      <section className={sectionClass}>
        <div className={sectionTitleClass}>Optimization</div>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 items-end">
          {gpuDefaults ? (
            <>
              <InheritedSelectField
                label="Mixed Precision"
                value={config.mixed_precision}
                globalDefault={gpuDefaults.mixed_precision}
                options={MIXED_PRECISION_OPTIONS}
                onChange={(v) => set("mixed_precision", v)}
                paramKey="mixed_precision"
              />
              <InheritedSelectField
                label="VAE Dtype"
                value={config.vae_dtype}
                globalDefault={gpuDefaults.vae_dtype}
                options={VAE_DTYPE_OPTIONS}
                onChange={(v) => set("vae_dtype", v)}
                paramKey="vae_dtype"
              />
            </>
          ) : (
            <SelectInput
              label="Mixed Precision"
              value={config.mixed_precision ?? "float16"}
              onChange={(v) => set("mixed_precision", v)}
              options={weightDtypeOptions}
              paramKey="mixed_precision"
            />
          )}
          <NumberInput
            label="Seed (optional)"
            value={config.seed ?? null}
            onChange={(v) => set("seed", v)}
            min={0}
            placeholder="random"
            paramKey="seed"
          />
          <div className="flex items-center pb-1">
            <CheckboxInput
              label="Gradient Checkpointing"
              checked={config.gradient_checkpointing ?? true}
              onChange={(v) => set("gradient_checkpointing", v)}
              paramKey="gradient_checkpointing"
            />
          </div>
        </div>
      </section>

      {/* Performance */}
      <section className={sectionClass}>
        <div className={sectionTitleClass}>Performance</div>

        {/* Caching */}
        <div className="space-y-2">
          <div className="text-xs font-medium text-muted">Caching</div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-x-6 gap-y-2">
            <CheckboxInput
              label="Cache Latents (RAM)"
              checked={cacheLatentsEnabled}
              onChange={(v) => set("cache_latents", v)}
              paramKey="cache_latents"
            />
            <CheckboxInput
              label="Cache Text Encoder Outputs (RAM)"
              checked={cacheTextEncoderEnabled}
              onChange={(v) => set("cache_text_encoder_outputs", v)}
              disabled={textCacheUnavailable}
              paramKey="cache_text_encoder_outputs"
            />
            <div className="space-y-1">
              <CheckboxInput
                label="Cache Latents to Disk (.npz)"
                checked={config.cache_latents_to_disk ?? false}
                onChange={(v) => set("cache_latents_to_disk", v)}
                disabled={!cacheLatentsEnabled}
                paramKey="cache_latents_to_disk"
              />
              {!cacheLatentsEnabled && (
                <p className="text-xs text-muted">Requires RAM caching to be enabled.</p>
              )}
            </div>
            <div className="space-y-1">
              <CheckboxInput
                label="Cache Text Encoder Outputs to Disk"
                checked={config.cache_text_encoder_outputs_to_disk ?? false}
                onChange={(v) => set("cache_text_encoder_outputs_to_disk", v)}
                disabled={!cacheTextEncoderEnabled}
                paramKey="cache_text_encoder_outputs_to_disk"
              />
              {!cacheTextEncoderEnabled && !textCacheUnavailable && (
                <p className="text-xs text-muted">Requires RAM caching to be enabled.</p>
              )}
            </div>
          </div>
          {textCacheUnavailable && (
            <p className="text-xs text-muted mt-1">
              Text encoder output caching is disabled while{" "}
              {textEncoderTrainingEnabled ? "training text encoders" : "caption processing is enabled"}.
            </p>
          )}
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 items-end mt-4">
          <div className="flex items-end pb-1">
            <CheckboxInput
              label="torch.compile (slower start)"
              checked={config.torch_compile ?? false}
              onChange={(v) => set("torch_compile", v)}
              paramKey="torch_compile"
            />
          </div>
        </div>

        {/* DataLoader */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 mt-4">
          <NumberInput
            label="DataLoader Workers (0 = main thread)"
            value={config.num_dataloader_workers ?? 0}
            onChange={(v) => set("num_dataloader_workers", v ?? 0)}
            min={0}
            placeholder="0"
            paramKey="num_dataloader_workers"
          />
          <div className="flex items-end pb-1">
            <CheckboxInput
              label="Pin Memory (requires workers > 0)"
              checked={config.dataloader_pin_memory ?? true}
              onChange={(v) => set("dataloader_pin_memory", v)}
              paramKey="dataloader_pin_memory"
            />
          </div>
        </div>
      </section>

      {/* Checkpointing */}
      <section className={sectionClass}>
        <div className={sectionTitleClass}>Checkpointing</div>
        <div className="space-y-4">
          <CheckboxInput
            label="Enable intermediate checkpoints"
            checked={checkpointingEnabled}
            onChange={(v) => set("checkpointing_enabled", v)}
            paramKey="checkpointing_enabled"
          />
          <NumberInput
            label="Save Every N Epochs"
            value={config.save_every_n_epochs}
            onChange={(v) => set("save_every_n_epochs", v)}
            min={1}
            placeholder="1"
            disabled={!checkpointingEnabled}
            paramKey="save_every_n_epochs"
          />
        </div>
      </section>
    </div>
  );
}
