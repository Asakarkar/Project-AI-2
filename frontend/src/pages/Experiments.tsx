import { useEffect, useState } from "react";
import {
  ArrowRight,
  Beaker,
  GitCompareArrows,
  Info,
  Layers3,
} from "lucide-react";
import { Link } from "react-router-dom";
import { MetricsBarChart } from "../components/Charts";
import {
  EmptyState,
  ErrorState,
  formatMetric,
  formatNumber,
  LoadingState,
  PageHeader,
  Panel,
  StatusBadge,
} from "../components/ui";
import { api, errorMessage } from "../lib/api";
import { useDemoMode } from "../lib/DemoMode";
import { demoExperimentComparison, demoExperiments } from "../lib/demo";
import type { ExperimentResult } from "../lib/types";
import { useApiResource } from "../lib/useApiResource";

type ExperimentList = { experiments: ExperimentResult[]; status?: string };
type Comparison = {
  comparisons_vs_real_only?: Record<
    string,
    {
      paired_on?: string;
      image_count?: number;
      metrics?: Record<
        string,
        {
          sample_count?: number;
          mean_difference?: number | null;
          confidence_interval?: { lower?: number | null; upper?: number | null } | null;
          effect?: string;
        }
      >;
      interpretation_note?: string;
    }
  >;
};

function metricValue(result: ExperimentResult, key: string): number | null {
  const metrics =
    result.night_time?.aggregate_metrics ??
    (result.detection_metrics as Record<string, unknown> | undefined);
  if (!metrics) return null;
  const aliases: Record<string, string[]> = {
    precision: ["precision", "mp"],
    recall: ["recall", "mr"],
    f1: ["f1", "mf1"],
    map50: ["map50", "mAP50"],
    map50_95: ["map50_95", "map"],
  };
  for (const alias of aliases[key] ?? [key]) {
    const value = metrics[alias];
    if (typeof value === "number" && Number.isFinite(value)) return value;
  }
  return null;
}

function useComparison(demoMode: boolean) {
  const [data, setData] = useState<Comparison | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let active = true;
    if (demoMode) {
      setData(demoExperimentComparison);
      setLoading(false);
      setError(null);
      return () => {
        active = false;
      };
    }
    api
      .get<Comparison>("/experiments/compare")
      .then(({ data: response }) => active && setData(response))
      .catch((requestError: unknown) => {
        if (!active) return;
        if ((requestError as { response?: { status?: number } })?.response?.status === 404) {
          setData(null);
          setError(null);
        } else {
          setError(errorMessage(requestError));
        }
      })
      .finally(() => active && setLoading(false));
    return () => {
      active = false;
    };
  }, [demoMode]);
  return { data, loading, error };
}

export default function Experiments() {
  const { demoMode } = useDemoMode();
  const resultsResource = useApiResource<ExperimentList>("/experiments", {
    experiments: demoExperiments,
    status: "available",
  });
  const comparison = useComparison(demoMode);
  const results = resultsResource.data?.experiments ?? [];
  const [speciesExperiment, setSpeciesExperiment] = useState("");

  useEffect(() => {
    if (results.length && !results.some((result) => result.experiment === speciesExperiment)) {
      setSpeciesExperiment(results[results.length - 1].experiment ?? "");
    }
  }, [results, speciesExperiment]);

  const selectedResult = results.find((result) => result.experiment === speciesExperiment);
  const speciesMetrics = selectedResult?.night_time?.species_wise_metrics ?? [];
  const chartData = results.map((result) => ({
    experiment: result.experiment ?? "Unnamed",
    precision: metricValue(result, "precision"),
    recall: metricValue(result, "recall"),
    f1: metricValue(result, "f1"),
    map50: metricValue(result, "map50"),
  }));
  const pairedComparisons = comparison.data?.comparisons_vs_real_only ?? {};

  return (
    <>
      <PageHeader
        eyebrow="Evaluation / controlled comparison"
        title="Research experiments"
        description="Compare real-only training with synthetic-enhanced trials on the same held-out real night-time test partition."
        action={
          <Link className="btn-primary" to="/training">
            <Beaker size={14} /> Configure experiment
          </Link>
        }
      />

      <div className="mb-5 flex items-start gap-2.5 rounded-xl border border-sky-100 bg-sky-50/60 p-3.5 text-[10px] leading-5 text-sky-900">
        <Info size={15} className="mt-0.5 shrink-0" />
        <p>
          Each trial must share the model configuration, real training split, validation split, resolution, and real night-time test set. Inference comparisons use paired image-level bootstrap intervals where those artifacts are available.
        </p>
      </div>

      <div className="grid gap-4 xl:grid-cols-[1.2fr_0.8fr]">
        <Panel
          title="Night-time detection performance"
          subtitle="Measured precision, recall, F1, and mAP@50 by configured synthetic ratio."
          action={demoMode ? <span className="demo-tag">Demo values</span> : undefined}
        >
          {resultsResource.loading ? (
            <LoadingState />
          ) : resultsResource.error && !demoMode ? (
            <ErrorState message={resultsResource.error} />
          ) : results.length ? (
            <MetricsBarChart
              data={chartData}
              xKey="experiment"
              demo={demoMode}
              keys={[
                { key: "precision", label: "Precision", color: "#426b3b" },
                { key: "recall", label: "Recall", color: "#82a276" },
                { key: "f1", label: "F1", color: "#d0a15b" },
                { key: "map50", label: "mAP@50", color: "#7094a1" },
              ]}
            />
          ) : (
            <EmptyState
              icon={<GitCompareArrows size={18} />}
              title="No completed experiments"
              description="Experiment results are published after measured evaluation on the real night-time test set."
              action={<Link className="btn-secondary" to="/training">Start a controlled run <ArrowRight size={13} /></Link>}
              compact
            />
          )}
        </Panel>

        <Panel title="Paired comparison" subtitle="Difference from the real-only control; based on shared test-image IDs.">
          {comparison.loading ? (
            <LoadingState />
          ) : comparison.error && !demoMode ? (
            <ErrorState message={comparison.error} />
          ) : Object.keys(pairedComparisons).length ? (
            <div className="space-y-3">
              {Object.entries(pairedComparisons).map(([name, report]) => (
                <div key={name} className="rounded-xl border border-slate-100 p-3.5">
                  <div className="flex items-start justify-between gap-2">
                    <div className="text-[10px] font-semibold text-slate-700">{name.replaceAll("_", " ")}</div>
                    <span className="rounded-full bg-[#f5f7f2] px-2 py-1 text-[8px] text-slate-500">
                      {report.image_count ?? "—"} paired images
                    </span>
                  </div>
                  <div className="mt-3 space-y-2">
                    {Object.entries(report.metrics ?? {}).map(([metric, value]) => (
                      <div key={metric} className="grid grid-cols-[1fr_auto_auto] items-center gap-2 text-[9px]">
                        <span className="capitalize text-slate-500">{metric.replaceAll("_", " ")}</span>
                        <span className="font-mono text-slate-700">
                          {formatMetric(value.mean_difference, 4) ?? "—"}
                        </span>
                        <StatusBadge status={value.effect} />
                        {value.confidence_interval && (
                          <span className="col-span-3 -mt-1 text-right font-mono text-[8px] text-slate-400">
                            95% CI [{formatMetric(value.confidence_interval.lower, 4) ?? "—"}, {formatMetric(value.confidence_interval.upper, 4) ?? "—"}]
                          </span>
                        )}
                      </div>
                    ))}
                  </div>
                  {report.interpretation_note && (
                    <p className="mt-3 border-t border-slate-100 pt-2.5 text-[8px] leading-4 text-slate-400">
                      {report.interpretation_note}
                    </p>
                  )}
                </div>
              ))}
            </div>
          ) : (
            <EmptyState
              title="Paired comparison not available"
              description="A real-only control and matching per-image night-test records are required to calculate paired intervals."
              compact
            />
          )}
        </Panel>
      </div>

      <Panel
        className="mt-4"
        title="Trial ledger"
        subtitle="Training ratios, held-out test counts, and measured aggregate metrics."
        action={<span className="inline-flex items-center gap-1.5 text-[9px] text-slate-400"><Layers3 size={12} /> Real night-time test</span>}
        bodyClassName="p-0"
      >
        {resultsResource.loading ? (
          <LoadingState />
        ) : results.length ? (
          <div className="overflow-x-auto">
            <table className="data-table min-w-[720px]">
              <thead>
                <tr>
                  <th>Experiment</th>
                  <th>Synthetic ratio</th>
                  <th>Training images</th>
                  <th>Precision</th>
                  <th>Recall</th>
                  <th>F1</th>
                  <th>mAP@50</th>
                  <th>mAP@50–95</th>
                </tr>
              </thead>
              <tbody>
                {results.map((result) => (
                  <tr key={result.experiment}>
                    <td className="font-semibold text-slate-700">{result.experiment ?? "—"}</td>
                    <td>{typeof result.synthetic_ratio_realized === "number" ? `${(result.synthetic_ratio_realized * 100).toFixed(0)}%` : typeof result.synthetic_ratio_target === "number" ? `${(result.synthetic_ratio_target * 100).toFixed(0)}% target` : "—"}</td>
                    <td>{formatNumber(result.real_training_count == null ? null : result.real_training_count + (result.synthetic_count ?? 0)) ?? "—"}</td>
                    <td>{formatMetric(metricValue(result, "precision"), 3) ?? "—"}</td>
                    <td>{formatMetric(metricValue(result, "recall"), 3) ?? "—"}</td>
                    <td>{formatMetric(metricValue(result, "f1"), 3) ?? "—"}</td>
                    <td>{formatMetric(metricValue(result, "map50"), 3) ?? "—"}</td>
                    <td>{formatMetric(metricValue(result, "map50_95"), 3) ?? "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <EmptyState title="Trial ledger is empty" description="No measured experiment artifact is available." compact />
        )}
      </Panel>

      <Panel
        className="mt-4"
        title="Species-wise detection"
        subtitle="Per-class metrics for the selected experiment result."
        action={
          results.length > 0 && (
            <select className="select !w-auto !py-2 !text-[10px]" value={speciesExperiment} onChange={(event) => setSpeciesExperiment(event.target.value)}>
              {results.map((result) => <option key={result.experiment} value={result.experiment}>{result.experiment}</option>)}
            </select>
          )
        }
        bodyClassName="p-0"
      >
        {speciesMetrics.length ? (
          <div className="overflow-x-auto">
            <table className="data-table min-w-[560px]">
              <thead><tr><th>Species</th><th>Precision</th><th>Recall</th><th>F1</th><th>mAP@50</th><th>mAP@50–95</th></tr></thead>
              <tbody>
                {speciesMetrics.map((row, index) => (
                  <tr key={`${String(row.class_name ?? row.class_id)}-${index}`}>
                    <td className="font-semibold text-slate-700">{String(row.class_name ?? `Class ${row.class_id ?? index}`)}</td>
                    {["precision", "recall", "f1", "map50", "map50_95"].map((key) => (
                      <td key={key}>{formatMetric(row[key], 3) ?? "—"}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <EmptyState
            title="Per-species metrics unavailable"
            description="This artifact does not contain class-wise evaluation results."
            compact
          />
        )}
      </Panel>
    </>
  );
}
