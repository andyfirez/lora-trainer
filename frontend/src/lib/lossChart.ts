/** Pure helpers for the loss graph. */

type Values = (number | null)[];

const TREND_ALPHA = 0.005;
const Y_FLOOR = 0.05;
const Y_CEILING = 0.15;

function emaPass(ys: Values, alpha: number, reverse: boolean): { vals: Values; weights: number[] } {
  const vals: Values = new Array(ys.length).fill(null);
  const weights: number[] = new Array(ys.length).fill(0);
  let s = 0;
  let n = 0;
  const start = reverse ? ys.length - 1 : 0;
  const step = reverse ? -1 : 1;
  for (let i = start; i >= 0 && i < ys.length; i += step) {
    const v = ys[i];
    if (v === null || !Number.isFinite(v)) continue;
    s = alpha * v + (1 - alpha) * s;
    n += 1;
    const w = 1 - Math.pow(1 - alpha, n);
    vals[i] = s / w;
    weights[i] = w;
  }
  return { vals, weights };
}

/** Bias-corrected forward/backward EMA. */
export function trendLine(ys: Values, alpha: number = TREND_ALPHA): Values {
  const fwd = emaPass(ys, alpha, false);
  const bwd = emaPass(ys, alpha, true);
  return ys.map((_, i) => {
    const f = fwd.vals[i];
    const b = bwd.vals[i];
    if (f === null || b === null) return null;
    const wf = fwd.weights[i];
    const wb = bwd.weights[i];
    return (wf * f + wb * b) / (wf + wb);
  });
}

/**
 * Y range: the 2-98 percentiles of the raw loss, widened so that every value of
 * the average lines stays visible. The result is then clamped to
 * `Y_FLOOR`..`Y_CEILING`, unless one of the `levels` lines goes beyond a bound
 * (models whose typical loss is outside that window).
 */
export function lossYRange(raw: Values, mustFit: Values[], levels: Values[] = []): [number, number] | null {
  const finite = (v: number | null): v is number => v !== null && Number.isFinite(v);
  const sorted = raw.filter(finite).sort((a, b) => a - b);
  let min = Infinity;
  let max = -Infinity;
  if (sorted.length) {
    min = sorted[Math.floor((sorted.length - 1) * 0.02)];
    max = sorted[Math.ceil((sorted.length - 1) * 0.98)];
  }
  for (const line of mustFit) {
    for (const v of line) {
      if (!finite(v)) continue;
      if (v < min) min = v;
      if (v > max) max = v;
    }
  }
  if (min > max) return null;
  const pad = (max - min) * 0.05 || Math.abs(max) * 0.05 || 1;
  const level = levels.flat().filter(finite);
  const floor = Math.min(Y_FLOOR, ...level.map((v) => v * 0.9));
  const ceiling = Math.max(Y_CEILING, ...level.map((v) => v * 1.1));
  // Extra headroom keeps the epoch labels off the lines.
  return [Math.max(min - pad, floor), Math.min(max + pad * 2.5, ceiling)];
}

/** Label every n-th epoch so that labels do not overlap. */
export function epochLabelStride(epochWidthPx: number, minLabelPx: number): number {
  if (!(epochWidthPx > 0)) return 1;
  return Math.max(1, Math.ceil(minLabelPx / epochWidthPx));
}
