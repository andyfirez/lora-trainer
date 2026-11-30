import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { epochLabelStride, lossYRange, trendLine } from "./lossChart.ts";

describe("trendLine", () => {
  it("keeps a constant series constant", () => {
    for (const v of trendLine([0.5, 0.5, 0.5])) assert.ok(Math.abs((v as number) - 0.5) < 1e-9);
  });

  it("keeps gaps", () => {
    assert.equal(trendLine([0.5, null, 0.5])[1], null);
  });
});

describe("lossYRange", () => {
  it("cuts raw outliers", () => {
    const raw = Array.from({ length: 101 }, (_, i) => (i === 100 ? 50 : 0.1 + i / 1000));
    const [, max] = lossYRange(raw, [])!;
    assert.ok(max < 1);
  });

  it("always fits the average lines", () => {
    const [min, max] = lossYRange([0.2, 0.2, 0.2], [[0.05, null], [0.9]], [[0.9]])!;
    assert.ok(min <= 0.05 && max >= 0.9);
  });

  it("caps the top despite an initial spike of the average", () => {
    const [, max] = lossYRange([0.02, 0.2, 0.1], [[0.17, 0.09]], [[0.09, 0.09]])!;
    assert.equal(max, 0.15);
  });

  it("lifts the cap when the typical loss is above it", () => {
    const [, max] = lossYRange([0.3, 0.5], [[0.4]], [[0.4]])!;
    assert.ok(max > 0.4);
  });

  it("raises the bottom despite low raw values", () => {
    const [min] = lossYRange([0, 0.1, 0.2], [[0.09]], [[0.09]])!;
    assert.equal(min, 0.05);
  });

  it("lowers the floor when the typical loss is below it", () => {
    const [min] = lossYRange([0, 0.05], [[0.02]], [[0.02]])!;
    assert.ok(min < 0.02);
  });

  it("returns null without data", () => {
    assert.equal(lossYRange([null], []), null);
  });
});

describe("epochLabelStride", () => {
  it("labels every epoch when there is room", () => {
    assert.equal(epochLabelStride(100, 40), 1);
  });

  it("skips labels when epochs are narrow", () => {
    assert.equal(epochLabelStride(9, 40), 5);
  });
});
