"use client";

import type { EpochLoss, LoraEpochsResponse } from "@/lib/api/loras";

export const RECOMMENDATION_COLORS = {
  best: "34, 197, 94",
  bestSaved: "192, 132, 252",
  tolerant: "56, 189, 248",
};

interface Props {
  report: LoraEpochsResponse;
  isActive: boolean;
}

function Row({ labels, color, item }: { labels: string[]; color: string; item: EpochLoss }) {
  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-sm">
      <span className="flex items-center gap-1.5">
        <span className="inline-block h-2.5 w-2.5 rounded-sm" style={{ background: `rgb(${color})` }} />
        <span className="text-muted">{labels.join(" · ")}</span>
      </span>
      <span className="text-text font-medium">epoch {item.epoch}</span>
      <span className="text-muted">
        mean loss <span className="text-text">{item.mean_loss?.toFixed(4)}</span>
      </span>
      {item.weights_file ? (
        <code className="text-success text-xs break-all">{item.weights_file}</code>
      ) : (
        <span className="text-warning text-xs">weights not saved</span>
      )}
    </div>
  );
}

export default function EpochRecommendation({ report, isActive }: Props) {
  if (report.best_epoch == null) {
    return (
      <div className="text-sm text-muted">
        No epoch recommendation yet: it needs a fully trained epoch with logged loss.
      </div>
    );
  }

  const bestIsSaved = report.best_epoch === report.best_saved_epoch;
  // Same precedence as the bands on the graph: the first matching color wins.
  const picks = [
    { epoch: report.best_epoch, label: "Minimum loss", color: RECOMMENDATION_COLORS.best },
    {
      epoch: bestIsSaved ? null : report.best_saved_epoch,
      label: "Best saved",
      color: RECOMMENDATION_COLORS.bestSaved,
    },
    {
      epoch: report.tolerant_epoch,
      label: `Within ${Math.round(report.tolerance * 100)}% of ${bestIsSaved ? "minimum" : "best saved"}`,
      color: RECOMMENDATION_COLORS.tolerant,
    },
  ];

  const rows = report.epochs
    .map((item) => ({ item, matches: picks.filter((pick) => pick.epoch === item.epoch) }))
    .filter((row) => row.matches.length > 0);

  return (
    <div className="bg-black/20 border border-border rounded-lg p-3 space-y-2">
      <div className="text-xs text-muted">Recommended epoch{isActive ? " (preliminary)" : ""}</div>
      {rows.map(({ item, matches }) => (
        <Row key={item.epoch} labels={matches.map((m) => m.label)} color={matches[0].color} item={item} />
      ))}
      <div className="text-xs text-muted">Based on loss only — check the samples before choosing.</div>
    </div>
  );
}
