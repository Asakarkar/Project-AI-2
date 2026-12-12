import { useEffect, useMemo, useState } from "react";
import {
  Activity,
  BarChart3,
  CircleHelp,
  Gauge,
  Grid2X2,
  ScanSearch,
  Sparkles,
} from "lucide-react";
import { MetricsBarChart, TrainingCurveChart } from "../components/Charts";
import type { CurveSeries } from "../components/Charts";
import {
  EmptyState,
  ErrorState,
  formatMetric,
  LoadingState,
  MetricCard,
  PageHeader,
  Panel,
} from "../components/ui";
import { useDemoMode } from "../lib/DemoMode";
import { demoExperiments } from "../lib/demo";
import { useApiResource } from "../lib/useApiResource";
import type { ExperimentResult } from "../lib/types";

type Performance = {
  baseline?: Record<string, unknown> | null;
  experiments?: { results?: ExperimentResult[] } | null;
  synthetic_quality?: Record<string, unknown> | null;
  note?: string;
};
type CurvesResponse = {
  status: string;
  runs: CurveSeries[];
  errors?: string[];
};
type ConfusionReport = {
  matrix?: number[][];
  axis_class_names?: string[];
  orientation?: string;
};

const demoPerformance: Performance = {
  baseline: {
    precision: 0.71,
    recall: 0.63,
    f1: 0.67,
    map50: 0.68,
    map50_95: 0.42,
    confusion_matrix: {
      matrix: [
        [42, 4, 1],
        [3, 35, 2],
        [2, 3, 31],
      ],
      axis_class_names: ["Elephant", "Zebra", "background"],
      orientation: "rows=true, columns=predicted",
    },
  },
  experiments: { results: demoExperiments },
  synthetic_quality: { fid: 38.2, kid: 0.029 },
  note: "Illustrative demonstration values only.",
};

const demoCurves: CurvesResponse = {
  status: "available",
  runs: [
    { run: "illustrative-cycle", tag: "loss/generator", points: [{ step: 1, value: 1.8 }, { step: 2, value: 1.1 }, { step: 3, value: 0.8 }, { step: 4, value: 0.62 }] },
    { run: "illustrative-cycle", tag: "loss/discriminator", points: [{ step: 1, value: 0.92 }, { step: 2, value: 0.71 }, { step: 3, value: 0.57 }, { step: 4, value: 0.49 }] },
  ],
};

function findNumeric(value: unknown, aliases: string[]): number | null {
  const keys = new Set(aliases.map((key) => key.toLowerCase().replace(/[^a-z0-9]/g, "")));
  if (!value || typeof value !== "object") return null;
  const record = value as Record<string, unknown>;
  for (const [key, child] of Object.entries(record)) {
    const normalized = key.toLowerCase().replace(/[^a-z0-9]/g, "");
    if (keys.has(normalized) && typeof child === "number" && Number.isFinite(child)) {
      return child;
    }
  }
  for (const child of Object.values(record)) {
    const found = findNumeric(child, aliases);
    if (found != null) return found;
  }
  return null;
}

function getMetrics(value: Record<string, unknown> | undefined) {
  return {
    precision: findNumeric(value, ["precision"]),
    recall: findNumeric(value, ["recall"]),
    f1: findNumeric(value, ["f1"]),
    map50: findNumeric(value, ["map50"]),
    map50_95: findNumeric(value, ["map50_95", "map"]),
  };
}

function ConfusionMatrix({ report }: { report: ConfusionReport | null }) {
  const matrix = report?.matrix;
  if (!matrix?.length) {
    return (
      <EmptyState
        icon={<Grid2X2 size={17} />}
        title="No confusion matrix artifact"
        description="A confusion matrix is shown only when the evaluation report contains measured matrix counts."
        compact
      />
    );
  }
  const axis = report?.axis_class_names ?? [];
  const max = Math.max(...matrix.flat(), 1);
  return (
    <div className="overflow-auto">
      {report?.orientation && <p className="mb-3 text-[9px] text-slate-400">{report.orientation}</p>}
      <table className="matrix-table">
        <thead>
          <tr>
            <th>True / Pred.</th>
            {matrix[0].map((_, index) => <th key={index}>{axis[index] ?? `Class ${index}`}</th>)}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row, rowIndex) => (
            <tr key={rowIndex}>
              <th>{axis[rowIndex] ?? `Class ${rowIndex}`}</th>
              {row.map((value, colIndex) => (
                <td
                  key={colIndex}
                  style={{
                    backgroundColor: `rgba(66, 107, 59, ${0.06 + 0.55 * (value / max)})`,
                    color: value / max > 0.55 ? "#fff" : "#425547",
                  }}
                >
                  {Number.isFinite(value) ? value.toLocaleString() : "—"}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default function Analytics() {
  const { demoMode } = useDemoMode();
  const performance = useApiResource<Performance>("/analytics/performance", demoPerformance);
  const curves = useApiResource<CurvesResponse>("/analytics/curves", demoCurves);
  const baseline = performance.data?.baseline ?? undefined;
  const metrics = getMetrics(baseline);
  const experiments = performance.data?.experiments?.results ?? [];
  const quality = performance.data?.synthetic_quality;
  const fid = findNumeric(quality, ["fid"]);
  const kid = findNumeric(quality, ["kid"]);
  const confusion = (baseline?.confusion_matrix as ConfusionReport | null | undefined) ?? null;
  const tags = useMemo(
    () => Array.from(new Set((curves.data?.runs ?? []).map((run) => run.tag))),
    [curves.data],
  );
  const [selectedTag, setSelectedTag] = useState("");

  useEffect(() => {
    if (tags.length && !tags.includes(selectedTag)) setSelectedTag(tags[0]);
  }, [selectedTag, tags]);

  const experimentRows = experiments.map((result) => {
    const rowMetrics =
      result.night_time?.aggregate_metrics ??
      (result.detection_metrics as Record<string, unknown> | undefined);
    const values = getMetrics(rowMetrics);
    return {
      experiment: result.experiment ?? "Unnamed",
      ...values,
    };
  });

  return (
    <>
      <PageHeader
        eyebrow="Research / measured outcomes"
        title="Analytics"
        description="Model quality, experiment comparisons, synthetic-image quality, and logged training signals from available evaluation artifacts."
        action={
          <span className="flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3 py-2 text-[9px] font-medium text-slate-500">
            <CircleHelp size={13} /> Missing metrics remain blank
          </span>
        }
      />

      {performance.error && !demoMode && (
        <div className="mb-4"><ErrorState message={performance.error} /></div>
      )}

      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-5">
        <MetricCard label="Precision" value={formatMetric(metrics.precision, 3)} detail="Real test evaluation" icon={<Gauge size={15} />} />
        <MetricCard label="Recall" value={formatMetric(metrics.recall, 3)} detail="Real test evaluation" icon={<Activity size={15} />} tone="blue" />
        <MetricCard label="F1-score" value={formatMetric(metrics.f1, 3)} detail="Reported by detector evaluation" icon={<BarChart3 size={15} />} tone="amber" />
        <MetricCard label="mAP@50" value={formatMetric(metrics.map50, 3)} detail="Reported by detector evaluation" icon={<ScanSearch size={15} />} tone="violet" />
        <MetricCard label="mAP@50–95" value={formatMetric(metrics.map50_95, 3)} detail="Reported by detector evaluation" icon={<Grid2X2 size={15} />} />
      </div>

      <div className="mt-4 grid gap-4 xl:grid-cols-[1.15fr_0.85fr]">
        <Panel
          title="Detector comparison"
          subtitle="Baseline and synthetic-ratio trials · actual report values only"
          action={demoMode ? <span className="demo-tag">Demo values</span> : undefined}
        >
          {performance.loading ? (
            <LoadingState />
          ) : experimentRows.length ? (
            <MetricsBarChart
              data={experimentRows}
              xKey="experiment"
              demo={demoMode}
              keys={[
                { key: "f1", label: "F1", color: "#426b3b" },
                { key: "map50", label: "mAP@50", color: "#d0a15b" },
                { key: "map50_95", label: "mAP@50–95", color: "#7398a5" },
              ]}
            />
          ) : (
            <EmptyState
              title="No comparison metrics"
              description="Complete experiment evaluation to compare measured detector performance."
              compact
            />
          )}
        </Panel>

        <Panel
          title="Synthetic image quality"
          subtitle="Distribution metrics from the quality report"
          action={<span className="flex h-7 w-7 items-center justify-center rounded-lg bg-violet-50 text-violet-700"><Sparkles size={14} /></span>}
        >
          {performance.loading ? (
            <LoadingState />
          ) : (
            <>
              <div className="grid grid-cols-2 gap-3">
                <div className="rounded-xl border border-slate-100 p-4">
                  <div className="text-[9px] font-semibold uppercase tracking-[0.12em] text-slate-400">FID</div>
                  <div className="mt-2 text-[24px] font-semibold tracking-tight text-ink">
                    {fid == null ? "—" : formatMetric(fid, 3)}
                  </div>
                  <p className="mt-1 text-[9px] leading-4 text-slate-400">Lower is better · only meaningful for compatible image sets.</p>
                </div>
                <div className="rounded-xl border border-slate-100 p-4">
                  <div className="text-[9px] font-semibold uppercase tracking-[0.12em] text-slate-400">KID</div>
                  <div className="mt-2 text-[24px] font-semibold tracking-tight text-ink">
                    {kid == null ? "—" : formatMetric(kid, 4)}
                  </div>
                  <p className="mt-1 text-[9px] leading-4 text-slate-400">Lower is better · kernel and sample-size sensitive.</p>
                </div>
              </div>
              {!quality && (
                <p className="mt-3 rounded-xl bg-[#f7f9f5] p-3 text-[9px] leading-4 text-slate-400">
                  No synthetic quality report is available. FID and KID are not estimated.
                </p>
              )}
              {quality && (
                <p className="mt-3 text-[9px] leading-4 text-slate-400">
                  Values are read from the recorded synthetic quality artifact; metric settings and sample counts should be reviewed in the report.
                </p>
              )}
            </>
          )}
        </Panel>
      </div>

      <div className="mt-4 grid gap-4 xl:grid-cols-[1.1fr_0.9fr]">
        <Panel
          title="Training curves"
          subtitle="TensorBoard scalar events discovered under configured logs and model roots."
          action={
            tags.length > 0 ? (
              <select className="select !w-auto !py-2 !text-[9px]" value={selectedTag} onChange={(event) => setSelectedTag(event.target.value)}>
                {tags.map((tag) => <option key={tag} value={tag}>{tag}</option>)}
              </select>
            ) : undefined
          }
        >
          {curves.loading ? (
            <LoadingState label="Reading TensorBoard events…" />
          ) : curves.error && !demoMode ? (
            <ErrorState message={curves.error} />
          ) : curves.data?.runs.length ? (
            <TrainingCurveChart series={curves.data.runs} tag={selectedTag} />
          ) : (
            <EmptyState
              icon={<Activity size={17} />}
              title="No training curves available"
              description={curves.data?.errors?.join(" ") || "TensorBoard event files will appear after a run writes scalar summaries."}
              compact
            />
          )}
        </Panel>

        <Panel
          title="Confusion matrix"
          subtitle="Counts from the real evaluation report · rows are true classes"
          action={demoMode ? <span className="demo-tag">Demo values</span> : undefined}
        >
          {performance.loading ? <LoadingState /> : <ConfusionMatrix report={confusion} />}
        </Panel>
      </div>

      <p className="mt-4 text-[9px] leading-4 text-slate-400">
        {performance.data?.note ?? "Displayed values are taken from saved backend reports. A missing value means it was not available in the selected artifact."}
        {demoMode ? " Demo mode values are illustrative and are not project measurements." : ""}
      </p>
    </>
  );
}
