import {
  ArrowRight,
  Camera,
  Cpu,
  Image,
  Layers3,
  Moon,
  Sun,
  Telescope,
} from "lucide-react";
import { Link } from "react-router-dom";
import { DomainChart, SpeciesChart } from "../components/Charts";
import {
  EmptyState,
  ErrorState,
  formatMetric,
  formatNumber,
  LoadingState,
  MetricCard,
  PageHeader,
  Panel,
  StatusBadge,
} from "../components/ui";
import { useDemoMode } from "../lib/DemoMode";
import {
  demoExperiments,
  demoGeneratedImages,
  demoJobs,
  demoModels,
  demoSummary,
  demoSystem,
} from "../lib/demo";
import { useApiResource } from "../lib/useApiResource";
import type {
  DatasetSummary,
  ExperimentResult,
  JobRecord,
  ModelRecord,
  SystemInfo,
} from "../lib/types";

type TrainingList = { jobs: JobRecord[] };
type ModelList = { models: ModelRecord[] };
type ExperimentList = { experiments: ExperimentResult[]; status?: string };
type GenerationStats = { total_synthetic_images?: number };
type Performance = {
  baseline?: Record<string, unknown> | null;
  experiments?: { results?: ExperimentResult[] } | null;
  synthetic_quality?: Record<string, unknown> | null;
};

function firstNumber(
  source: Record<string, unknown> | null | undefined,
  names: string[],
) {
  if (!source) return null;
  for (const name of names) {
    const value = source[name];
    if (typeof value === "number" && Number.isFinite(value)) return value;
  }
  return null;
}

export default function Overview() {
  const { demoMode } = useDemoMode();
  const summary = useApiResource<DatasetSummary>("/dataset/statistics", demoSummary);
  const generation = useApiResource<GenerationStats>("/generation/statistics", {
    total_synthetic_images: demoGeneratedImages.length,
  });
  const training = useApiResource<TrainingList>("/training/status", { jobs: demoJobs });
  const models = useApiResource<ModelList>("/models", { models: demoModels });
  const experiments = useApiResource<ExperimentList>("/experiments", {
    experiments: demoExperiments,
    status: "available",
  });
  const performance = useApiResource<Performance>("/analytics/performance", {
    baseline: {
      precision: 0.71,
      recall: 0.63,
      f1: 0.67,
      map50: 0.68,
      map50_95: 0.42,
    },
  });
  const system = useApiResource<SystemInfo>("/system-info", demoSystem);

  const speciesDistribution = summary.data?.images_by_species;
  const domainDistribution = summary.data?.images_by_domain;
  const latestTraining = training.data?.jobs?.[0];
  const latestExperiment = experiments.data?.experiments?.[0];
  const latestMetrics =
    (latestExperiment?.night_time?.aggregate_metrics as Record<string, unknown> | undefined) ??
    (latestExperiment?.detection_metrics as Record<string, unknown> | undefined) ??
    performance.data?.baseline;
  const gpuLabel =
    system.data?.cuda_available && system.data.gpu_names?.length
      ? system.data.gpu_names.join(", ")
      : system.data?.torch_available
        ? "CUDA not available"
        : system.data?.torch_available === false
          ? "PyTorch not installed"
          : null;
  const hasAnyError = [
    summary.error,
    generation.error,
    training.error,
    experiments.error,
    performance.error,
  ].filter(Boolean) as string[];
  const metricCards: Array<{ label: string; keys: string[] }> = [
    { label: "Precision", keys: ["precision", "mp"] },
    { label: "Recall", keys: ["recall", "mr"] },
    { label: "F1", keys: ["f1"] },
    { label: "mAP@50", keys: ["map50", "mAP50"] },
    { label: "mAP@50–95", keys: ["map50_95", "map"] },
  ];

  return (
    <>
      <PageHeader
        eyebrow="Research workspace / field status"
        title="Research overview"
        description="A measured view of the wildlife dataset, generation pipeline, and detector experiments."
        action={
          <Link className="btn-secondary" to="/experiments">
            View experiments <ArrowRight size={14} />
          </Link>
        }
      />

      {hasAnyError.length > 0 && !demoMode && (
        <div className="mb-5">
          <ErrorState message={hasAnyError[0]} />
        </div>
      )}

      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <MetricCard
          label="Real dataset images"
          value={formatNumber(summary.data?.total_image_count)}
          detail={
            summary.loading
              ? "Reading dataset report…"
              : summary.data
                ? "From the latest dataset summary"
                : "Dataset analysis report not found"
          }
          icon={<Camera size={16} />}
          loading={summary.loading}
        />
        <MetricCard
          label="Synthetic images"
          value={formatNumber(generation.data?.total_synthetic_images)}
          detail={
            generation.data
              ? "Verified files referenced by generation manifests"
              : "No generation manifests found"
          }
          icon={<Image size={16} />}
          tone="blue"
          loading={generation.loading}
        />
        <MetricCard
          label="Species observed"
          value={
            speciesDistribution
              ? Object.keys(speciesDistribution).filter((name) => name !== "unknown").length
              : null
          }
          detail="Distinct labels in the dataset summary"
          icon={<Telescope size={16} />}
          tone="amber"
          loading={summary.loading}
        />
        <MetricCard
          label="Available models"
          value={models.data?.models?.length ?? null}
          detail={
            models.data?.models?.length
              ? "Local checkpoints discovered in configured model roots"
              : "No local checkpoints discovered"
          }
          icon={<Layers3 size={16} />}
          tone="violet"
          loading={models.loading}
        />
      </div>

      <div className="mt-4 grid gap-4 xl:grid-cols-[1.4fr_0.85fr_0.85fr]">
        <Panel
          title="Species distribution"
          subtitle="Image count by label · top seven shown"
          action={
            <Link className="text-link" to="/dataset">
              Explore data <ArrowRight size={12} />
            </Link>
          }
          bodyClassName="px-4 pb-4 pt-3 sm:px-5"
        >
          {summary.loading ? (
            <LoadingState />
          ) : summary.error ? (
            <EmptyState
              title="Dataset summary unavailable"
              description="Run dataset analysis or connect the API to a reports directory."
              compact
            />
          ) : (
            <SpeciesChart data={speciesDistribution} demo={demoMode} />
          )}
        </Panel>

        <Panel
          title="Illumination"
          subtitle="Day and night image coverage"
          bodyClassName="px-3 pb-3 pt-1"
        >
          {summary.loading ? (
            <LoadingState />
          ) : (
            <DomainChart data={domainDistribution} demo={demoMode} />
          )}
        </Panel>

        <Panel
          title="Compute environment"
          subtitle="Detected by the running API"
          bodyClassName="p-5 sm:p-6"
        >
          <div className="flex items-center gap-3">
            <span className="flex h-11 w-11 items-center justify-center rounded-2xl bg-forest-50 text-forest-700">
              <Cpu size={20} />
            </span>
            <div className="min-w-0">
              <div className="truncate text-[13px] font-semibold text-ink">
                {system.loading ? "Checking hardware…" : gpuLabel ?? "Status not reported"}
              </div>
              <div className="mt-1 text-[10px] text-slate-400">
                {system.data?.torch_version
                  ? `PyTorch ${system.data.torch_version}`
                  : system.data?.python
                    ? `Python ${system.data.python}`
                    : "Runtime diagnostics unavailable"}
              </div>
            </div>
          </div>
          <div className="mt-5 grid grid-cols-2 gap-2">
            <div className="rounded-xl bg-[#f7f9f5] p-3">
              <div className="flex items-center gap-1.5 text-[10px] font-medium text-slate-400">
                <Sun size={13} /> Day
              </div>
              <div className="mt-1.5 text-[17px] font-semibold tracking-tight text-ink">
                {formatNumber(domainDistribution?.day) ?? "—"}
              </div>
            </div>
            <div className="rounded-xl bg-[#f7f9f5] p-3">
              <div className="flex items-center gap-1.5 text-[10px] font-medium text-slate-400">
                <Moon size={13} /> Night
              </div>
              <div className="mt-1.5 text-[17px] font-semibold tracking-tight text-ink">
                {formatNumber(domainDistribution?.night) ?? "—"}
              </div>
            </div>
          </div>
          {system.error && !demoMode && (
            <p className="mt-3 text-[10px] leading-4 text-amber-700">{system.error}</p>
          )}
        </Panel>
      </div>

      <div className="mt-4 grid gap-4 xl:grid-cols-[0.88fr_1.12fr]">
        <Panel
          title="Pipeline status"
          subtitle="Most recent training job from the API job ledger"
          action={<Link className="text-link" to="/training">Open training <ArrowRight size={12} /></Link>}
        >
          {training.loading ? (
            <LoadingState />
          ) : latestTraining ? (
            <div className="rounded-xl border border-slate-100 bg-[#fbfcfa] p-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <div className="text-[12px] font-semibold text-ink">
                    {latestTraining.kind.replaceAll("_", " ")}
                  </div>
                  <div className="mt-1 font-mono text-[9px] text-slate-400">
                    {latestTraining.id}
                  </div>
                </div>
                <StatusBadge status={latestTraining.status} />
              </div>
              <div className="mt-4 flex items-center justify-between border-t border-slate-100 pt-3 text-[10px] text-slate-400">
                <span>Last updated</span>
                <span>{new Date(latestTraining.updated_at).toLocaleString()}</span>
              </div>
            </div>
          ) : (
            <EmptyState
              title="No training jobs yet"
              description="Training jobs appear here after they are submitted through the research workspace."
              compact
            />
          )}
        </Panel>

        <Panel
          title="Latest night-time evaluation"
          subtitle="Metrics from the latest completed experiment report"
          action={<Link className="text-link" to="/analytics">Open analytics <ArrowRight size={12} /></Link>}
        >
          {experiments.loading ? (
            <LoadingState />
          ) : latestExperiment || performance.data?.baseline ? (
            <>
              <div className="mb-4 flex items-center justify-between gap-3">
                <div className="text-[12px] font-semibold text-ink">
                  {latestExperiment?.experiment ?? "Real-only baseline"}
                </div>
                {demoMode && <span className="demo-tag">Demo values</span>}
              </div>
              <div className="grid grid-cols-2 gap-2 sm:grid-cols-5">
                {metricCards.map(({ label, keys }) => (
                  <div key={label} className="rounded-xl bg-[#f7f9f5] px-3 py-3">
                    <div className="text-[9px] font-medium text-slate-400">{label}</div>
                    <div className="mt-1.5 text-[15px] font-semibold text-ink">
                      {formatMetric(firstNumber(latestMetrics, keys), 3) ?? "—"}
                    </div>
                  </div>
                ))}
              </div>
              <p className="mt-3 text-[10px] text-slate-400">
                {latestMetrics
                  ? "Reported values are sourced from the experiment artifact."
                  : "This experiment report has no aggregate detection metrics."}
              </p>
            </>
          ) : (
            <EmptyState
              title="No experiment report available"
              description="Measured night-time metrics will appear after a run is completed."
              compact
            />
          )}
        </Panel>
      </div>
    </>
  );
}
