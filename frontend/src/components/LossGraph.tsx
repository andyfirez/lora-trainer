"use client";

import EpochRecommendation, { RECOMMENDATION_COLORS } from "@/components/lora/EpochRecommendation";
import useLossLog, { type LossPoint } from "@/hooks/useLossLog";
import { lorasApi, type LoraEpochsResponse } from "@/lib/api/loras";
import { epochLabelStride, lossYRange, trendLine } from "@/lib/lossChart";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import useSWR from "swr";
import uPlot from "uplot";
import "uplot/dist/uPlot.min.css";

interface Props {
  loraId: number;
  isActive: boolean;
  status: string;
  resetKey: string | null;
}

const LOSS_KEYS = ["loss/loss", "loss/avr_loss"];

const COLORS = {
  raw: "rgba(217, 119, 6, 0.28)",
  trend: "rgba(212, 165, 116, 0.55)",
  average: "rgba(251, 191, 36, 1)",
  epochMean: "rgba(255, 255, 255, 0.9)",
  epochLine: "rgba(255, 255, 255, 0.22)",
  epochLabel: "rgba(255, 255, 255, 0.55)",
};

const CHART_HEIGHT = 280;
const FALLBACK_CHART_WIDTH = 800;

function formatNum(v: number | null | undefined) {
  if (v == null || !Number.isFinite(v)) return "";
  if (v === 0) return "0";
  const abs = Math.abs(v);
  if (abs < 1e-3 || abs >= 1e6) return v.toExponential(2);
  if (abs >= 1000) return v.toFixed(0);
  if (abs >= 10) return v.toFixed(3);
  if (abs >= 1) return v.toFixed(4);
  return v.toPrecision(4);
}

/** Run `paint` clipped to the plotting area. */
function withPlotArea(u: uPlot, paint: (ctx: CanvasRenderingContext2D) => void) {
  const { ctx, bbox } = u;
  ctx.save();
  ctx.beginPath();
  ctx.rect(bbox.left, bbox.top, bbox.width, bbox.height);
  ctx.clip();
  paint(ctx);
  ctx.restore();
}

/** Canvas x of the boundary after `step` (between it and the next step). */
function boundaryX(u: uPlot, step: number) {
  return u.valToPos(step + 0.5, "x", true);
}

function drawRecommendedBands(u: uPlot, report: LoraEpochsResponse) {
  withPlotArea(u, (ctx) => {
    // Later entries override earlier ones, so an epoch gets one band only.
    const bands = new Map([
      [report.tolerant_epoch, RECOMMENDATION_COLORS.tolerant],
      [report.best_saved_epoch, RECOMMENDATION_COLORS.bestSaved],
      [report.best_epoch, RECOMMENDATION_COLORS.best],
    ]);
    for (const [epoch, color] of bands) {
      const item = report.epochs.find((e) => e.epoch === epoch);
      if (!item) continue;
      const left = boundaryX(u, item.start_step - 1);
      ctx.fillStyle = `rgba(${color}, 0.18)`;
      ctx.fillRect(left, u.bbox.top, boundaryX(u, item.end_step) - left, u.bbox.height);
    }
  });
}

function drawEpochs(u: uPlot, report: LoraEpochsResponse) {
  const stepsPerEpoch = report.steps_per_epoch;
  if (!stepsPerEpoch) return;
  const ratio = window.devicePixelRatio || 1;
  const lastStep = (u.data[0] as number[]).at(-1) ?? 0;

  withPlotArea(u, (ctx) => {
    const epochWidth = Math.abs(boundaryX(u, stepsPerEpoch) - boundaryX(u, 0));
    const stride = epochLabelStride(epochWidth, 44 * ratio);
    ctx.font = `${11 * ratio}px sans-serif`;
    // uPlot leaves the alignment of the last drawn axis on the context.
    ctx.textAlign = "left";
    ctx.textBaseline = "top";

    for (const item of report.epochs) {
      // Epochs that have not started yet are not drawn.
      if (item.start_step > lastStep) break;
      const left = boundaryX(u, item.start_step - 1);
      const right = boundaryX(u, item.end_step);

      // With very many epochs only the labelled boundaries get a line.
      const labelled = (item.epoch - 1) % stride === 0;
      if (labelled || epochWidth >= 6 * ratio) {
        ctx.strokeStyle = COLORS.epochLine;
        ctx.lineWidth = ratio;
        ctx.setLineDash([4 * ratio, 4 * ratio]);
        ctx.beginPath();
        ctx.moveTo(right, u.bbox.top);
        ctx.lineTo(right, u.bbox.top + u.bbox.height);
        ctx.stroke();
      }
      if (labelled) {
        const label = `ep ${item.epoch}`;
        const x = Math.max(left, u.bbox.left) + 3 * ratio;
        // Skips epochs scrolled out by zoom, whose labels would pile up at the left edge.
        if (x + ctx.measureText(label).width <= left + stride * epochWidth) {
          ctx.fillStyle = COLORS.epochLabel;
          ctx.fillText(label, x, u.bbox.top + 3 * ratio);
        }
      }
      if (item.mean_loss != null) {
        const y = u.valToPos(item.mean_loss, "y", true);
        ctx.strokeStyle = COLORS.epochMean;
        ctx.lineWidth = 2 * ratio;
        ctx.setLineDash([]);
        ctx.beginPath();
        ctx.moveTo(left, y);
        ctx.lineTo(right, y);
        ctx.stroke();
      }
    }
  });
}

function pointMap(points: LossPoint[] | undefined) {
  const map = new Map<number, number>();
  for (const p of points ?? []) {
    if (p.value !== null && Number.isFinite(p.value)) map.set(p.step, p.value);
  }
  return map;
}

function lineSeries(label: string, stroke: string, width: number): uPlot.Series {
  return {
    label,
    stroke,
    width,
    spanGaps: true,
    points: { show: false },
    value: (_u, value) => formatNum(value),
  };
}

export default function LossGraph({ loraId, isActive, status: runStatus, resetKey }: Props) {
  const [isZoomed, setIsZoomed] = useState(false);

  const { series, status, refreshLoss } = useLossLog(loraId, isActive ? 2000 : null, resetKey, LOSS_KEYS);

  // The run status is part of the key so that finishing a run refetches the report.
  const { data: report, mutate: refreshEpochs } = useSWR(
    [`/loras/${loraId}/epochs`, runStatus],
    () => lorasApi.getEpochs(loraId),
    { refreshInterval: isActive ? 5000 : 0, keepPreviousData: true },
  );

  const built = useMemo(() => {
    const rawMap = pointMap(series["loss/loss"]);
    const avrMap = pointMap(series["loss/avr_loss"]);
    const xs = Array.from(new Set([...rawMap.keys(), ...avrMap.keys()])).sort((a, b) => a - b);
    const raw = xs.map((s) => rawMap.get(s) ?? null);
    const average = xs.map((s) => avrMap.get(s) ?? null);
    const trend = trendLine(raw);

    const epochs = report?.epochs ?? [];
    const stepsPerEpoch = report?.steps_per_epoch ?? 0;
    const epochMean = xs.map((s) =>
      stepsPerEpoch ? (epochs[Math.floor((s - 1) / stepsPerEpoch)]?.mean_loss ?? null) : null,
    );

    return {
      data: [xs, raw, trend, average, epochMean] as uPlot.AlignedData,
      yRange: lossYRange(raw, [average, trend, epochMean], [trend, epochMean]),
    };
  }, [series, report]);

  const chartHostRef = useRef<HTMLDivElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  const uplotRef = useRef<uPlot | null>(null);
  const builtRef = useRef(built);
  builtRef.current = built;
  const reportRef = useRef(report);
  reportRef.current = report;
  const isZoomedRef = useRef(false);
  isZoomedRef.current = isZoomed;

  const pointCount = built.data[0].length;
  const hasChartData = pointCount > 1;
  const showChart = hasChartData || status === "success" || status === "refreshing";

  useEffect(() => {
    if (!containerRef.current || !chartHostRef.current || !hasChartData) return;

    const opts: uPlot.Options = {
      width: chartHostRef.current.clientWidth || FALLBACK_CHART_WIDTH,
      height: CHART_HEIGHT,
      padding: [12, 16, 0, 4],
      series: [
        { label: "step" },
        lineSeries("loss", COLORS.raw, 1),
        lineSeries("trend", COLORS.trend, 1.5),
        lineSeries("average loss", COLORS.average, 2),
        // Drawn by drawEpochs as one segment per epoch; the series only feeds the legend.
        { ...lineSeries("epoch mean", COLORS.epochMean, 2), paths: () => null },
      ],
      scales: {
        x: { time: false },
        y: { range: (_u, min, max) => builtRef.current.yRange ?? [min, max] },
      },
      axes: [
        {
          stroke: "rgba(255,255,255,0.55)",
          grid: { show: false },
          ticks: { stroke: "rgba(255,255,255,0.15)" },
        },
        {
          stroke: "rgba(255,255,255,0.55)",
          grid: { stroke: "rgba(255,255,255,0.06)" },
          ticks: { stroke: "rgba(255,255,255,0.15)" },
          size: 60,
          values: (_u, ticks) => ticks.map(formatNum),
        },
      ],
      cursor: { drag: { x: true, y: false, setScale: true }, points: { size: 6 } },
      legend: { show: true },
      hooks: {
        drawClear: [(u) => reportRef.current && drawRecommendedBands(u, reportRef.current)],
        draw: [(u) => reportRef.current && drawEpochs(u, reportRef.current)],
        setScale: [
          (u, key) => {
            if (key !== "x") return;
            const xs = u.data[0] as number[];
            if (!xs?.length) return;
            const sx = u.scales.x;
            setIsZoomed(sx.min !== xs[0] || sx.max !== xs[xs.length - 1]);
          },
        ],
      },
    };

    uplotRef.current = new uPlot(opts, builtRef.current.data, containerRef.current);
    setIsZoomed(false);

    return () => {
      uplotRef.current?.destroy();
      uplotRef.current = null;
    };
    // Created once per run; point and epoch updates go through setData below.
  }, [loraId, hasChartData]);

  useEffect(() => {
    const u = uplotRef.current;
    if (!u) return;
    if (isZoomedRef.current) {
      u.setData(built.data, false);
      u.redraw(true, true);
    } else {
      u.setData(built.data, true);
    }
  }, [built]);

  useEffect(() => {
    const el = chartHostRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => {
      if (el.clientWidth > 0) uplotRef.current?.setSize({ width: el.clientWidth, height: CHART_HEIGHT });
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [showChart, hasChartData]);

  const handleResetZoom = useCallback(() => {
    const u = uplotRef.current;
    if (!u) return;
    const xs = u.data[0] as number[];
    if (!xs?.length) return;
    u.setScale("x", { min: xs[0], max: xs[xs.length - 1] });
  }, []);

  const handleRefresh = () => {
    void refreshLoss();
    void refreshEpochs();
  };

  return (
    <div className="bg-surface rounded-xl border border-border overflow-hidden flex flex-col">
      <div className="px-4 py-3 flex items-center justify-between border-b border-border">
        <div className="flex items-center gap-2">
          <div className="h-2 w-2 rounded-full bg-accent" />
          <h2 className="text-sm font-medium text-text">Loss Graph</h2>
          <span className="text-xs text-muted">
            {status === "loading" && "Loading…"}
            {status === "refreshing" && "Refreshing…"}
            {status === "error" && "Error"}
            {status === "success" && hasChartData && `${pointCount.toLocaleString()} steps`}
            {status === "success" && !hasChartData && "No data yet"}
          </span>
        </div>
        <button
          type="button"
          onClick={handleRefresh}
          className="px-3 py-1 rounded-md text-xs bg-white/5 hover:bg-white/10 text-muted hover:text-text border border-border"
        >
          Refresh
        </button>
      </div>

      <div className="px-4 pt-4 pb-4 flex flex-col">
        <div
          className="bg-black/30 rounded-lg border border-border relative select-none"
          style={{ minHeight: 320 }}
        >
          {!showChart ? (
            <div className="absolute inset-0 flex items-center justify-center text-sm text-muted">
              {status === "error" ? "Failed to load loss logs." : "Waiting for loss points…"}
            </div>
          ) : !hasChartData ? (
            <div className="absolute inset-0 flex items-center justify-center text-sm text-muted">
              {status === "refreshing" ? "Updating…" : "Collecting points…"}
            </div>
          ) : (
            <>
              {isZoomed && (
                <button
                  type="button"
                  onClick={handleResetZoom}
                  className="absolute top-2 right-2 z-10 px-2 py-1 rounded text-xs bg-accent/80 hover:bg-accent text-white border border-accent/50"
                >
                  Reset zoom
                </button>
              )}
              {/* The legend flows below the canvas, so it may wrap without being cut off. */}
              <div ref={chartHostRef} className="w-full min-w-0 overflow-hidden pb-2">
                <div ref={containerRef} />
              </div>
            </>
          )}
        </div>
      </div>

      {report && (
        <div className="px-4 pb-4">
          <EpochRecommendation report={report} isActive={isActive} />
        </div>
      )}

      <style jsx global>{`
        .uplot,
        .uplot * {
          font-family: inherit;
        }
        .uplot .u-legend {
          color: rgba(255, 255, 255, 0.85);
          font-size: 12px;
          margin-top: 4px;
        }
        .uplot .u-legend th,
        .uplot .u-legend td {
          color: rgba(255, 255, 255, 0.85);
        }
        .uplot .u-select {
          background: rgba(217, 119, 6, 0.15);
          border: 1px solid rgba(217, 119, 6, 0.4);
        }
      `}</style>
    </div>
  );
}
