"use client";

import { useState } from "react";
import useSWR from "swr";
import { datasetsApi } from "@/lib/api/datasets";
import { applyOptimizerPreset } from "@/lib/optimizerPresets";
import { applyTrainingPreset, LORA_KINDS, presetWarnings, type LoraKind } from "@/lib/trainingPresets";

type Config = Record<string, any>;

export default function TrainingPresets({
  config,
  onApply,
}: {
  config: Config;
  onApply: (config: Config) => void;
}) {
  const [kind, setKind] = useState<LoraKind | null>(null);
  const datasetIds: (number | undefined)[] = (config.concepts ?? []).map((c: Config) => c.dataset_id);
  const ready = datasetIds.length > 0 && datasetIds.every((id) => id != null);
  const { data: imageCounts, error } = useSWR(
    ready ? ["preset-image-counts", ...(datasetIds as number[])] : null,
    () => Promise.all((datasetIds as number[]).map(async (id) => (await datasetsApi.listImages(id)).images.length)),
  );
  const warnings = kind && imageCounts ? presetWarnings(config, kind, imageCounts) : [];

  function apply(next: LoraKind) {
    if (!imageCounts) return;
    setKind(next);
    onApply(applyTrainingPreset(config, next, imageCounts, applyOptimizerPreset));
  }

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap gap-2">
        {LORA_KINDS.map(({ value, label }) => (
          <button
            key={value}
            type="button"
            onClick={() => apply(value)}
            disabled={!imageCounts}
            aria-pressed={kind === value}
            className={`rounded-lg border px-4 py-2 text-sm font-medium transition-colors disabled:opacity-50 disabled:cursor-not-allowed ${
              kind === value ? "border-accent text-accent" : "border-border text-text hover:border-text/30"
            }`}
          >
            {label}
          </button>
        ))}
      </div>
      <p className="text-xs text-muted">
        Fills the form with Civitai&apos;s defaults for the selected model type; every value stays editable. Epochs are
        computed from the current datasets and repeats, so apply again after changing them. Datasets must be prepared at
        the preset resolution.
      </p>
      {!ready && <p className="text-xs text-muted">Add a concept with a dataset first.</p>}
      {error && <p className="text-xs text-error">Could not read the dataset images.</p>}
      {warnings.map((warning) => (
        <p key={warning} className="text-xs text-warning">
          {warning}
        </p>
      ))}
    </div>
  );
}
