import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { applyTrainingPreset, presetWarnings } from "./trainingPresets.ts";

const applyOptimizer = (config: Record<string, any>, type: string) => ({
  ...config,
  optimizer: { type, weight_decay: 0.01 },
  lr_scheduler: "constant_with_warmup",
  lr_warmup_steps: 10,
});

const base = { concepts: [{ dataset_id: 1, repeats: 2 }] };

describe("applyTrainingPreset", () => {
  it("derives epochs from the step target and dataset size", () => {
    const next = applyTrainingPreset({ ...base, model_type: "anima" }, "style", [20], applyOptimizer);
    assert.equal(next.epochs, 38); // 1500 steps / (20 images x 2 repeats)
    assert.equal(next.save_every_n_epochs, 8);
    assert.equal(next.lora_rank, 16);
    assert.equal(next.unet.learning_rate, 3e-4);
    assert.equal(next.optimizer.weight_decay, 1e-4);
    assert.equal(next.lr_scheduler, "constant");
    assert.equal(next.lr_warmup_steps, 0);
    assert.equal(next.cache_text_encoder_outputs, true);
  });

  it("uses a smaller network only for Anima characters", () => {
    const anima = applyTrainingPreset({ ...base, model_type: "anima" }, "character", [20], applyOptimizer);
    const klein = applyTrainingPreset({ ...base, model_type: "flux2_klein" }, "character", [20], applyOptimizer);
    assert.equal(anima.lora_rank, 8);
    assert.equal(anima.lora_alpha, 8);
    assert.equal(klein.lora_rank, 32);
  });

  it("trains the SDXL text encoders and accounts for the batch size", () => {
    const next = applyTrainingPreset(base, "concept", [20], applyOptimizer);
    assert.equal(next.text_encoder_1.train, true);
    assert.equal(next.text_encoder_2.learning_rate, 5e-5);
    assert.equal(next.cache_text_encoder_outputs, false);
    assert.equal(next.epochs, 200); // 2000 steps / ceil(40 / 4)
    assert.equal(next.noise_offset, 0.1);
  });

  it("leaves epochs alone when there are no images", () => {
    const next = applyTrainingPreset({ model_type: "anima", epochs: 7 }, "style", [], applyOptimizer);
    assert.equal(next.epochs, 7);
  });
});

describe("presetWarnings", () => {
  it("is silent for a sufficient setup", () => {
    const config = applyTrainingPreset({ ...base, model_type: "anima" }, "character", [20], applyOptimizer);
    assert.deepEqual(presetWarnings(config, "character", [20]), []);
  });

  it("warns about small datasets and too few views", () => {
    const warnings = presetWarnings({ ...base, epochs: 2 }, "style", [5]);
    assert.equal(warnings.length, 2);
  });
});
