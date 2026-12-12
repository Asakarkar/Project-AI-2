import { useEffect, useState } from "react";
import {
  CircleHelp,
  Clock3,
  ImagePlus,
  LoaderCircle,
  MoonStar,
  RefreshCw,
  Sparkles,
} from "lucide-react";
import { api, apiAsset, errorMessage } from "../lib/api";
import { useDemoMode } from "../lib/DemoMode";
import { demoGeneratedImages, demoImages, demoJobs, demoModels } from "../lib/demo";
import type { DatasetImage, GenerationImage, JobRecord, ModelRecord } from "../lib/types";
import {
  EmptyState,
  ErrorState,
  ImagePlaceholder,
  PageHeader,
  Panel,
  StatusBadge,
} from "../components/ui";

type ModelList = { models: ModelRecord[] };
type GenerationJobList = { jobs: JobRecord[] };
type GenerationImagePage = { items: GenerationImage[]; total: number };
type GenerationJob = JobRecord & {
  result?: {
    generated_count?: number;
    skipped_count?: number;
    failed_count?: number;
    output_dir?: string;
    manifest?: string;
  } | null;
};

const conditions = [
  { id: "low_illumination", label: "Low illumination", note: "Simulated after translation" },
  { id: "infrared_grayscale", label: "Infrared-style grayscale", note: "Simulated after translation" },
  { id: "moonlight", label: "Moonlight", note: "Simulated after translation" },
  { id: "fog", label: "Fog", note: "Simulated after translation" },
  { id: "rain", label: "Rain", note: "Simulated after translation" },
];

function useImageRows(demoMode: boolean) {
  const [rows, setRows] = useState<DatasetImage[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  useEffect(() => {
    let active = true;
    if (demoMode) {
      setRows(demoImages.filter((item) => item.domain === "day" && item.dataset_split === "train"));
      setLoading(false);
      return () => {
        active = false;
      };
    }
    api
      .get<{ items: DatasetImage[] }>("/dataset/images", {
        params: { domain: "day", split: "train", page_size: 100 },
      })
      .then(({ data }) => active && setRows(data.items))
      .catch((requestError: unknown) => active && setError(errorMessage(requestError)))
      .finally(() => active && setLoading(false));
    return () => {
      active = false;
    };
  }, [demoMode]);
  return { rows, error, loading };
}

function useGenerationImages(demoMode: boolean, reloadKey: number) {
  const [images, setImages] = useState<GenerationImage[]>([]);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let active = true;
    if (demoMode) {
      setImages(demoGeneratedImages);
      setError(null);
      return () => {
        active = false;
      };
    }
    setError(null);
    api
      .get<GenerationImagePage>("/generation/images", { params: { page_size: 8 } })
      .then(({ data }) => active && setImages(data.items))
      .catch((requestError: unknown) => active && setError(errorMessage(requestError)))
    return () => {
      active = false;
    };
  }, [demoMode, reloadKey]);
  return { images, error };
}

export default function Generator() {
  const { demoMode } = useDemoMode();
  const [models, setModels] = useState<ModelRecord[]>([]);
  const [modelsError, setModelsError] = useState<string | null>(null);
  const [modelsLoading, setModelsLoading] = useState(true);
  const { rows, error: sourceError, loading: sourceLoading } = useImageRows(demoMode);
  const [selectedSource, setSelectedSource] = useState("");
  const [manualPath, setManualPath] = useState("");
  const [checkpointId, setCheckpointId] = useState("");
  const [outputDir, setOutputDir] = useState("");
  const [species, setSpecies] = useState("");
  const [device, setDevice] = useState("auto");
  const [conditionSelection, setConditionSelection] = useState<string[]>([]);
  const [intensity, setIntensity] = useState(0.5);
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [job, setJob] = useState<GenerationJob | null>(null);
  const [jobList, setJobList] = useState<JobRecord[]>([]);
  const [jobListError, setJobListError] = useState<string | null>(null);
  const [reloadKey, setReloadKey] = useState(0);
  const { images: generatedImages, error: generatedError } = useGenerationImages(demoMode, reloadKey);

  useEffect(() => {
    let active = true;
    if (demoMode) {
      setModels(demoModels.filter((model) => model.task === "cyclegan"));
      setModelsLoading(false);
      setModelsError(null);
      setCheckpointId("demo-cycle");
      return () => {
        active = false;
      };
    }
    setModelsLoading(true);
    api
      .get<ModelList>("/models")
      .then(({ data }) => {
        if (!active) return;
        const cycleModels = data.models.filter((model) => model.task === "cyclegan");
        setModels(cycleModels);
        setCheckpointId((current) =>
          cycleModels.some((model) => model.id === current) ? current : cycleModels[0]?.id ?? "",
        );
      })
      .catch((requestError: unknown) => active && setModelsError(errorMessage(requestError)))
      .finally(() => active && setModelsLoading(false));
    return () => {
      active = false;
    };
  }, [demoMode]);

  useEffect(() => {
    let active = true;
    if (demoMode) {
      setJobList(demoJobs.filter((record) => record.kind === "generation"));
      return () => {
        active = false;
      };
    }
    api
      .get<GenerationJobList>("/generation/jobs", { params: { limit: 8 } })
      .then(({ data }) => active && setJobList(data.jobs))
      .catch((requestError: unknown) => active && setJobListError(errorMessage(requestError)));
    return () => {
      active = false;
    };
  }, [demoMode, reloadKey, job]);

  useEffect(() => {
    if (!job || demoMode || !["queued", "running"].includes(job.status)) return;
    let active = true;
    const timer = window.setInterval(() => {
      api
        .get<GenerationJob>(`/generation/jobs/${job.id}`)
        .then(({ data }) => {
          if (!active) return;
          setJob(data);
          if (data.status === "completed") setReloadKey((value) => value + 1);
        })
        .catch((requestError: unknown) => {
          if (active) setSubmitError(errorMessage(requestError));
        });
    }, 2200);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [demoMode, job]);

  useEffect(() => {
    if (selectedSource) {
      const selectedRow = rows.find((row) => row.resolved_path === selectedSource);
      if (selectedRow?.species.length) setSpecies(selectedRow.species[0]);
    }
  }, [rows, selectedSource]);

  const speciesOptions = Array.from(new Set(rows.flatMap((row) => row.species))).sort();
  const sourcePath = manualPath.trim() || selectedSource;
  const isRunning = job ? ["queued", "running"].includes(job.status) : false;

  async function submitGeneration(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (demoMode || !sourcePath || !checkpointId) return;
    setSubmitting(true);
    setSubmitError(null);
    setJob(null);
    try {
      const response = await api.post<GenerationJob>("/generation/generate", {
        input_path: sourcePath,
        checkpoint_id: checkpointId,
        output_dir: outputDir.trim() || undefined,
        species: species || undefined,
        conditions: conditionSelection,
        condition_intensity: Object.fromEntries(
          conditionSelection.map((condition) => [condition, intensity]),
        ),
        device,
        resume: true,
      });
      setJob(response.data);
      setReloadKey((value) => value + 1);
    } catch (requestError) {
      setSubmitError(errorMessage(requestError));
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <>
      <PageHeader
        eyebrow="Synthesis / day-to-night"
        title="Synthetic image generator"
        description="Translate source imagery with a trained CycleGAN checkpoint and preserve provenance in the generation manifest."
        action={
          <div className="flex items-center gap-2 rounded-xl border border-forest-100 bg-forest-50/70 px-3 py-2 text-[10px] text-forest-800">
            <MoonStar size={14} /> Day → night
          </div>
        }
      />

      {demoMode && (
        <div className="mb-5 rounded-xl border border-amber-100 bg-amber-50/70 p-3.5 text-[11px] leading-5 text-amber-800">
          Demo mode does not load a model or create images. Turn off demo mode and connect a trained CycleGAN checkpoint to run generation.
        </div>
      )}

      <div className="grid gap-4 xl:grid-cols-[0.86fr_1.14fr]">
        <Panel title="Generation setup" subtitle="Select a daytime source and a local CycleGAN checkpoint.">
          <form onSubmit={submitGeneration} className="space-y-4">
            <div>
              <label className="label" htmlFor="source-image">Source image</label>
              <select
                className="select"
                id="source-image"
                value={selectedSource}
                onChange={(event) => {
                  setSelectedSource(event.target.value);
                  setManualPath("");
                }}
              >
                <option value="">Choose an indexed day / train image</option>
                {rows.map((row) => (
                  <option key={row.id} value={row.resolved_path ?? ""} disabled={!row.resolved_path}>
                    {row.image_filename ?? row.image_path} · {row.species.join(", ") || "unknown species"}
                  </option>
                ))}
              </select>
              {sourceLoading && <p className="mt-1.5 text-[9px] text-slate-400">Loading eligible source images…</p>}
              {sourceError && <p className="mt-1.5 text-[9px] text-amber-700">{sourceError}</p>}
              <div className="my-3 flex items-center gap-2 text-[9px] uppercase tracking-[0.14em] text-slate-300">
                <span className="h-px flex-1 bg-slate-100" /> or use a configured path <span className="h-px flex-1 bg-slate-100" />
              </div>
              <input
                className="input"
                value={manualPath}
                onChange={(event) => {
                  setManualPath(event.target.value);
                  if (event.target.value) setSelectedSource("");
                }}
                placeholder="Absolute image or directory path under configured data roots"
                aria-label="Manual source path"
              />
            </div>

            <div>
              <label className="label" htmlFor="cycle-model">Generation model</label>
              <select className="select" id="cycle-model" value={checkpointId} onChange={(event) => setCheckpointId(event.target.value)} disabled={modelsLoading || !models.length}>
                <option value="">{modelsLoading ? "Discovering checkpoints…" : "No CycleGAN checkpoints found"}</option>
                {models.map((model) => (
                  <option key={model.id} value={model.id}>{model.name} · {model.relative_path}</option>
                ))}
              </select>
              {modelsError && <p className="mt-1.5 text-[9px] text-rose-600">{modelsError}</p>}
            </div>

            <div className="grid gap-3 sm:grid-cols-2">
              <div>
                <label className="label" htmlFor="species-label">Species label</label>
                {speciesOptions.length ? (
                  <select className="select" id="species-label" value={species} onChange={(event) => setSpecies(event.target.value)}>
                    <option value="">Use source metadata</option>
                    {speciesOptions.map((option) => <option key={option} value={option}>{option}</option>)}
                  </select>
                ) : (
                  <input className="input" id="species-label" value={species} onChange={(event) => setSpecies(event.target.value)} placeholder="Species (optional)" />
                )}
              </div>
              <div>
                <label className="label" htmlFor="inference-device">Device</label>
                <select className="select" id="inference-device" value={device} onChange={(event) => setDevice(event.target.value)}>
                  <option value="auto">Automatic</option>
                  <option value="cpu">CPU</option>
                  <option value="cuda">CUDA</option>
                </select>
              </div>
            </div>

            <div>
              <label className="label" htmlFor="output-directory">Output folder <span className="font-normal normal-case tracking-normal text-slate-400">optional</span></label>
              <input className="input" id="output-directory" value={outputDir} onChange={(event) => setOutputDir(event.target.value)} placeholder="Defaults to configured synthetic directory" />
            </div>

            <div className="rounded-xl border border-[#e9eee5] bg-[#f9fbf7] p-3.5">
              <div className="flex items-start gap-2">
                <CircleHelp size={15} className="mt-0.5 shrink-0 text-forest-600" />
                <div>
                  <div className="text-[10px] font-semibold text-slate-700">Optional condition simulations</div>
                  <p className="mt-1 text-[9px] leading-4 text-slate-400">
                    These effects are simulated after translation; CycleGAN does not precisely condition on weather or lighting.
                  </p>
                </div>
              </div>
              <div className="mt-3 grid gap-2 sm:grid-cols-2">
                {conditions.map((condition) => {
                  const checked = conditionSelection.includes(condition.id);
                  return (
                    <label key={condition.id} className={`flex cursor-pointer items-start gap-2 rounded-lg border p-2.5 transition ${checked ? "border-forest-200 bg-white" : "border-transparent bg-white/70"}`}>
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={() => setConditionSelection((current) => checked ? current.filter((value) => value !== condition.id) : [...current, condition.id])}
                        className="mt-0.5 accent-[#365f31]"
                      />
                      <span>
                        <span className="block text-[9px] font-semibold text-slate-600">{condition.label}</span>
                        <span className="mt-0.5 block text-[8px] text-slate-400">{condition.note}</span>
                      </span>
                    </label>
                  );
                })}
              </div>
              {conditionSelection.length > 0 && (
                <label className="mt-3 flex items-center gap-3 text-[9px] text-slate-500">
                  Intensity
                  <input type="range" min="0" max="1" step="0.05" value={intensity} onChange={(event) => setIntensity(Number(event.target.value))} className="flex-1 accent-[#426b3b]" />
                  <span className="w-8 text-right font-mono">{intensity.toFixed(2)}</span>
                </label>
              )}
            </div>

            {submitError && <ErrorState message={submitError} />}
            <button type="submit" className="btn-primary w-full" disabled={demoMode || submitting || isRunning || !sourcePath || !checkpointId}>
              {submitting || isRunning ? <LoaderCircle size={14} className="animate-spin" /> : <Sparkles size={14} />}
              {isRunning ? "Generation running…" : submitting ? "Submitting job…" : "Generate synthetic night image"}
            </button>
          </form>
        </Panel>

        <div className="space-y-4">
          <Panel
            title="Generation result"
            subtitle="Original and generated images from saved provenance manifests."
            action={generatedImages.length > 0 ? <span className="status-badge status-good">{generatedImages.length} recent</span> : undefined}
          >
            {job && (
              <div className="mb-4 rounded-xl border border-slate-100 bg-[#f9fbf7] p-3.5">
                <div className="flex items-start justify-between gap-3">
                  <div>
                    <div className="text-[10px] font-semibold text-ink">Job {job.id.slice(0, 10)}</div>
                    <div className="mt-1 text-[9px] text-slate-400">
                      {job.result?.generated_count != null
                        ? `${job.result.generated_count} generated · ${job.result.skipped_count ?? 0} skipped · ${job.result.failed_count ?? 0} failed`
                        : "Waiting for a completed result artifact"}
                    </div>
                  </div>
                  <StatusBadge status={job.status} />
                </div>
                {job.error && <p className="mt-2 text-[9px] leading-4 text-rose-700">{job.error}</p>}
              </div>
            )}
            {generatedError && !demoMode ? (
              <ErrorState message={generatedError} />
            ) : generatedImages.length ? (
              <div className="space-y-4">
                {generatedImages.slice(0, 3).map((image) => (
                  <div key={image.generated_image_id} className="rounded-xl border border-slate-100 p-3">
                    <div className="mb-2 flex items-center justify-between gap-3">
                      <span className="truncate text-[10px] font-semibold text-slate-700">
                        {image.species.join(", ") || "Species not recorded"}
                      </span>
                      <StatusBadge status={image.validation_status || "manual_review_required"} />
                    </div>
                    <div className="grid grid-cols-2 gap-2">
                      <div>
                        <div className="mb-1 text-[8px] font-semibold uppercase tracking-wider text-slate-400">Source</div>
                        <div className="aspect-[1.5] overflow-hidden rounded-lg bg-slate-50">
                          {image.source_image_path ? <img src={apiAsset("/dataset/images/preview", { image_path: image.source_image_path })} alt="Original source" className="h-full w-full object-cover" /> : <ImagePlaceholder label="Source unavailable" />}
                        </div>
                      </div>
                      <div>
                        <div className="mb-1 text-[8px] font-semibold uppercase tracking-wider text-forest-700">Generated</div>
                        <div className="aspect-[1.5] overflow-hidden rounded-lg bg-slate-50">
                          <img src={apiAsset("/dataset/images/preview", { image_path: image.generated_image_path })} alt="Generated synthetic image" className="h-full w-full object-cover" />
                        </div>
                      </div>
                    </div>
                    <div className="mt-2 truncate text-[8px] text-slate-400">
                      {image.generation_timestamp ?? image.generated_image_id}
                    </div>
                  </div>
                ))}
              </div>
            ) : (
              <EmptyState
                icon={<ImagePlus size={18} />}
                title="No generated images yet"
                description="Completed image pairs will appear here when the generation manifest references accessible files."
                compact
              />
            )}
          </Panel>

          <Panel
            title="Recent jobs"
            subtitle="Generation history from the persistent API job ledger."
            action={
              <button className="icon-button" aria-label="Refresh generation history" onClick={() => setReloadKey((value) => value + 1)}>
                <RefreshCw size={13} />
              </button>
            }
          >
            {jobListError && !demoMode ? (
              <ErrorState message={jobListError} />
            ) : jobList.length ? (
              <div className="divide-y divide-slate-100">
                {jobList.slice(0, 5).map((record) => (
                  <div key={record.id} className="flex items-center justify-between gap-3 py-3 first:pt-0 last:pb-0">
                    <div className="flex min-w-0 items-center gap-2.5">
                      <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-xl bg-[#f4f7f1] text-forest-700">
                        <Clock3 size={14} />
                      </span>
                      <div className="min-w-0">
                        <div className="truncate text-[10px] font-semibold text-slate-700">Generation · {record.id.slice(0, 8)}</div>
                        <div className="mt-0.5 text-[8px] text-slate-400">{new Date(record.created_at).toLocaleString()}</div>
                      </div>
                    </div>
                    <StatusBadge status={record.status} />
                  </div>
                ))}
              </div>
            ) : (
              <EmptyState title="History is empty" description="Submitted generation jobs remain available here after completion." compact />
            )}
          </Panel>
        </div>
      </div>
    </>
  );
}
