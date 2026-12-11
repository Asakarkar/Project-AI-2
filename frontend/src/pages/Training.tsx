import { useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  Cpu,
  FileStack,
  HardDrive,
  LoaderCircle,
  Play,
  RefreshCw,
  ScrollText,
  Settings2,
} from "lucide-react";
import { api, errorMessage } from "../lib/api";
import { useDemoMode } from "../lib/DemoMode";
import { demoJobs, demoModels, demoSystem } from "../lib/demo";
import type { JobRecord, ModelRecord, SystemInfo } from "../lib/types";
import { useApiResource } from "../lib/useApiResource";
import {
  EmptyState,
  ErrorState,
  formatBytes,
  LoadingState,
  PageHeader,
  Panel,
  StatusBadge,
} from "../components/ui";

type TrainingStatus = { jobs: JobRecord[] };
type ModelList = { models: ModelRecord[] };
type TrainingJob = JobRecord & {
  result?: Record<string, unknown> | null;
};
type JobLog = { lines: string[]; truncated?: boolean };

export default function Training() {
  const { demoMode } = useDemoMode();
  const system = useApiResource<SystemInfo>("/system-info", demoSystem);
  const modelsResource = useApiResource<ModelList>("/models", { models: demoModels });
  const initialStatus = useApiResource<TrainingStatus>("/training/status", {
    jobs: demoJobs,
  });
  const models = modelsResource.data?.models ?? [];
  const [mode, setMode] = useState<"cyclegan" | "baseline" | "synthetic">("baseline");
  const [model, setModel] = useState("configured");
  const [dataDir, setDataDir] = useState("");
  const [dataYaml, setDataYaml] = useState("");
  const [ratios, setRatios] = useState("0, 0.25, 0.5, 1");
  const [epochs, setEpochs] = useState(3);
  const [batchSize, setBatchSize] = useState(1);
  const [workers, setWorkers] = useState(0);
  const [device, setDevice] = useState("auto");
  const [job, setJob] = useState<TrainingJob | null>(null);
  const [logs, setLogs] = useState<string[]>([]);
  const [logTruncated, setLogTruncated] = useState(false);
  const [logsError, setLogsError] = useState<string | null>(null);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [refreshKey, setRefreshKey] = useState(0);
  const [runtimeJobs, setRuntimeJobs] = useState<JobRecord[] | null>(null);

  const checkpointModels = useMemo(
    () => models.slice().sort((a, b) => b.modified_at - a.modified_at),
    [models],
  );
  const displayedJobs = runtimeJobs ?? initialStatus.data?.jobs ?? [];
  const running = Boolean(job && ["queued", "running"].includes(job.status));

  useEffect(() => {
    if (demoMode) {
      setRuntimeJobs(null);
      return;
    }
    let active = true;
    api
      .get<TrainingStatus>("/training/status", { params: { limit: 30 } })
      .then(({ data }) => active && setRuntimeJobs(data.jobs))
      .catch(() => active && setRuntimeJobs([]));
    return () => {
      active = false;
    };
  }, [demoMode, refreshKey, job]);

  useEffect(() => {
    if (!job || demoMode || !["queued", "running"].includes(job.status)) return;
    let active = true;
    const timer = window.setInterval(() => {
      api
        .get<TrainingJob>("/training/status", { params: { job_id: job.id } })
        .then(({ data }) => {
          if (!active) return;
          setJob(data);
          if (!["queued", "running"].includes(data.status)) {
            setRefreshKey((value) => value + 1);
          }
        })
        .catch((requestError: unknown) => active && setSubmitError(errorMessage(requestError)));
      api
        .get<JobLog>(`/training/jobs/${job.id}/logs`)
        .then(({ data }) => {
          if (active) {
            setLogs(data.lines);
            setLogTruncated(Boolean(data.truncated));
          }
        })
        .catch((requestError: unknown) => active && setLogsError(errorMessage(requestError)));
    }, 2500);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [demoMode, job]);

  async function startTraining(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (demoMode) return;
    let parsedRatios: number[] | undefined;
    if (mode === "synthetic") {
      const ratioParts = ratios.split(",").map((value) => value.trim());
      const values = ratioParts.map((value) => Number(value));
      if (
        ratioParts.some((value) => value.length === 0) ||
        values.some((value) => !Number.isFinite(value) || value < 0) ||
        new Set(values).size !== values.length ||
        !values.includes(0)
      ) {
        setSubmitError("Ratios must be unique, finite, non-negative numbers and include 0.");
        return;
      }
      parsedRatios = values;
    }
    const confirmed = window.confirm(
      `Submit ${mode} job to the ${system.data?.profile ?? "configured"} backend? This may use CPU/GPU resources.`,
    );
    if (!confirmed) return;
    setBusy(true);
    setSubmitError(null);
    setLogs([]);
    setLogsError(null);
    try {
      const request: Record<string, unknown> = {
        mode,
        epochs,
        batch_size: batchSize,
        workers,
        device,
        resume: true,
      };
      if (mode !== "cyclegan" && model !== "configured") request.model = model;
      if (mode === "cyclegan" && dataDir.trim()) request.data_dir = dataDir.trim();
      if (mode !== "cyclegan" && dataYaml.trim()) request.data_yaml = dataYaml.trim();
      if (mode === "synthetic") {
        request.ratios = parsedRatios;
      }
      const { data } = await api.post<TrainingJob>("/training/start", request);
      setJob(data);
      setRefreshKey((value) => value + 1);
    } catch (requestError) {
      setSubmitError(errorMessage(requestError));
    } finally {
      setBusy(false);
    }
  }

  const jobType = mode === "cyclegan" ? "CycleGAN translation" : mode === "baseline" ? "Real-only YOLO baseline" : "Real + synthetic experiments";

  return (
    <>
      <PageHeader
        eyebrow="Compute / controlled runs"
        title="Model training"
        description="Submit resumable training or experiment jobs to the API worker. Progress and metrics are shown only when reported by the running process."
        action={
          <div className="flex items-center gap-2 rounded-xl border border-slate-200 bg-white px-3 py-2 text-[10px] text-slate-500">
            <Cpu size={14} className="text-forest-700" />
            Backend profile <b className="text-ink">{system.data?.profile ?? "—"}</b>
          </div>
        }
      />

      {demoMode && (
        <div className="mb-5 rounded-xl border border-amber-100 bg-amber-50/70 p-3.5 text-[11px] leading-5 text-amber-800">
          Demonstration mode is read-only. Disable it to submit an actual job to the configured backend.
        </div>
      )}

      <div className="grid gap-4 xl:grid-cols-[0.86fr_1.14fr]">
        <Panel title="Run configuration" subtitle="Select an existing pipeline stage and its runtime overrides.">
          <form onSubmit={startTraining} className="space-y-4">
            <div>
              <label className="label" htmlFor="training-mode">Training target</label>
              <select id="training-mode" className="select" value={mode} onChange={(event) => setMode(event.target.value as typeof mode)}>
                <option value="cyclegan">CycleGAN · day-to-night</option>
                <option value="baseline">YOLO baseline · real images only</option>
                <option value="synthetic">Experiment suite · real + synthetic</option>
              </select>
            </div>

            {mode === "cyclegan" ? (
              <div>
                <label className="label" htmlFor="training-data-dir">Prepared CycleGAN directory</label>
                <input id="training-data-dir" className="input" value={dataDir} onChange={(event) => setDataDir(event.target.value)} placeholder="Defaults to configured processed dataset" />
                <p className="mt-1.5 text-[9px] text-slate-400">Must contain trainA, trainB, testA, testB, and the species manifest.</p>
              </div>
            ) : (
              <div>
                <label className="label" htmlFor="training-data-yaml">YOLO data.yaml</label>
                <input id="training-data-yaml" className="input" value={dataYaml} onChange={(event) => setDataYaml(event.target.value)} placeholder="Defaults to processed/detection/data.yaml" />
                <p className="mt-1.5 text-[9px] text-slate-400">Path must be inside the backend’s configured processed-data directory.</p>
              </div>
            )}

            {mode !== "cyclegan" && (
              <div>
                <label className="label" htmlFor="training-model">YOLO11 architecture</label>
                <select id="training-model" className="select" value={model} onChange={(event) => setModel(event.target.value)}>
                  <option value="configured">Use configured default</option>
                  <option value="yolo11n.yaml">YOLO11n · nano</option>
                  <option value="yolo11s.yaml">YOLO11s · small</option>
                  <option value="yolo11m.yaml">YOLO11m · medium</option>
                  <option value="yolo11l.yaml">YOLO11l · large</option>
                  <option value="yolo11x.yaml">YOLO11x · extra large</option>
                </select>
                <p className="mt-1.5 text-[9px] text-slate-400">Uses the selected architecture YAML from the installed Ultralytics package. No weights are downloaded.</p>
              </div>
            )}

            {mode === "synthetic" && (
              <div>
                <label className="label" htmlFor="experiment-ratios">Synthetic / real ratios</label>
                <input id="experiment-ratios" className="input" value={ratios} onChange={(event) => setRatios(event.target.value)} />
                <p className="mt-1.5 text-[9px] text-slate-400">Comma-separated unique ratios; include 0 for the real-only control.</p>
              </div>
            )}

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="label" htmlFor="epochs">Epochs</label>
                <input id="epochs" className="input" type="number" min={1} max={10000} value={epochs} onChange={(event) => setEpochs(Number(event.target.value))} />
              </div>
              <div>
                <label className="label" htmlFor="batch-size">Batch size</label>
                <input id="batch-size" className="input" type="number" min={1} max={1024} value={batchSize} onChange={(event) => setBatchSize(Number(event.target.value))} />
              </div>
              <div>
                <label className="label" htmlFor="workers">Data workers</label>
                <input id="workers" className="input" type="number" min={0} max={128} value={workers} onChange={(event) => setWorkers(Number(event.target.value))} />
              </div>
              <div>
                <label className="label" htmlFor="training-device">Device</label>
                <input id="training-device" className="input" value={device} onChange={(event) => setDevice(event.target.value)} placeholder="auto, cpu, cuda, or GPU indices (0,1)" />
              </div>
            </div>

            {submitError && <ErrorState message={submitError} />}
            <div className="rounded-xl border border-amber-100 bg-amber-50/55 p-3 text-[9px] leading-4 text-amber-800">
              <div className="flex items-center gap-1.5 font-semibold"><AlertTriangle size={13} /> Resource-aware submission</div>
              <p className="mt-1">Starting a job uses the configured local or DGX environment. Check the selected dataset and available compute before continuing.</p>
            </div>
            <button type="submit" className="btn-primary w-full" disabled={demoMode || busy || running}>
              {busy || running ? <LoaderCircle size={14} className="animate-spin" /> : <Play size={14} />}
              {running ? "Job in progress…" : busy ? "Submitting…" : `Start ${jobType}`}
            </button>
            <p className="text-center text-[9px] text-slate-400">Resume enabled · job state and logs persist across API restarts</p>
          </form>
        </Panel>

        <div className="space-y-4">
          <Panel
            title="Active job"
            subtitle="Live status and worker output. No estimated progress is shown."
            action={job && <StatusBadge status={job.status} />}
          >
            {job ? (
              <div>
                <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl bg-[#f7f9f5] p-3.5">
                  <div className="flex items-center gap-2.5">
                    <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-white text-forest-700">
                      <Settings2 size={16} />
                    </span>
                    <div>
                      <div className="text-[11px] font-semibold text-ink">{job.kind.replaceAll("_", " ")}</div>
                      <div className="mt-1 font-mono text-[8px] text-slate-400">{job.id}</div>
                    </div>
                  </div>
                  {job.result?.exit_code === 0 && <span className="text-[9px] font-medium text-forest-700">Process exited successfully</span>}
                </div>
                {job.error && (
                  <div className="mt-3 rounded-xl border border-rose-100 bg-rose-50 p-3 text-[10px] leading-5 text-rose-700">
                    {job.error}
                  </div>
                )}
                <div className="mt-3 grid grid-cols-2 gap-2">
                  <div className="rounded-xl border border-slate-100 p-3">
                    <div className="text-[8px] font-semibold uppercase tracking-wider text-slate-400">Queued at</div>
                    <div className="mt-1 text-[9px] font-medium text-slate-600">{new Date(job.created_at).toLocaleString()}</div>
                  </div>
                  <div className="rounded-xl border border-slate-100 p-3">
                    <div className="text-[8px] font-semibold uppercase tracking-wider text-slate-400">Started at</div>
                    <div className="mt-1 text-[9px] font-medium text-slate-600">{job.started_at ? new Date(job.started_at).toLocaleString() : "Waiting for worker"}</div>
                  </div>
                </div>
              </div>
            ) : initialStatus.loading ? (
              <LoadingState />
            ) : (
              <EmptyState title="No active job" description="Submitted training sessions will be tracked here." compact />
            )}
          </Panel>

          <Panel
            title="Worker output"
            subtitle="Recent lines from the actual subprocess log"
            action={
              job && !demoMode ? (
                <button className="icon-button" aria-label="Refresh worker log" onClick={() => setRefreshKey((value) => value + 1)}>
                  <RefreshCw size={13} />
                </button>
              ) : undefined
            }
            bodyClassName="p-0"
          >
            {logsError && <div className="p-4"><ErrorState message={logsError} /></div>}
            {logs.length ? (
              <div className="max-h-64 overflow-auto bg-[#17241c] p-4 font-mono text-[9px] leading-[1.8] text-[#c8d6c3]">
                {logTruncated && <div className="mb-2 text-amber-300">Earlier log lines omitted…</div>}
                {logs.map((line, index) => <div key={`${index}-${line.slice(0, 30)}`} className="break-all">{line}</div>)}
              </div>
            ) : (
              <EmptyState
                icon={<ScrollText size={17} />}
                title={job ? "No worker output yet" : "No logs to display"}
                description={job ? "Training libraries may buffer output until the next report interval." : "A log stream appears after a job is submitted."}
                compact
              />
            )}
          </Panel>
        </div>
      </div>

      <div className="mt-4 grid gap-4 xl:grid-cols-[1fr_1fr]">
        <Panel
          title="Checkpoint inventory"
          subtitle="Model files discovered in configured checkpoint roots."
          action={<span className="rounded-full bg-[#f5f7f2] px-2.5 py-1 text-[9px] text-slate-500">{checkpointModels.length} files</span>}
        >
          {modelsResource.loading ? (
            <LoadingState />
          ) : checkpointModels.length ? (
            <div className="space-y-2">
              {checkpointModels.slice(0, 6).map((model) => (
                <div key={model.id} className="flex items-center justify-between gap-3 rounded-xl border border-slate-100 px-3 py-2.5">
                  <div className="flex min-w-0 items-center gap-2.5">
                    <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-xl bg-[#f3f6f0] text-forest-700"><FileStack size={14} /></span>
                    <div className="min-w-0">
                      <div className="truncate text-[10px] font-semibold text-slate-700">{model.name}</div>
                      <div className="truncate text-[8px] text-slate-400">{model.relative_path}</div>
                    </div>
                  </div>
                  <div className="shrink-0 text-right">
                    <div className="flex items-center justify-end gap-1 text-[9px] text-slate-500"><HardDrive size={11} /> {formatBytes(model.size_bytes)}</div>
                    <div className="mt-1 text-[8px] text-slate-400">{new Date(model.modified_at * 1000).toLocaleDateString()}</div>
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <EmptyState title="No checkpoints discovered" description="Completed training checkpoints appear when saved under the configured model roots." compact />
          )}
        </Panel>

        <Panel
          title="Job history"
          subtitle="Persistent training job records"
          action={<button className="icon-button" aria-label="Refresh job history" onClick={() => setRefreshKey((value) => value + 1)}><RefreshCw size={13} /></button>}
        >
          {initialStatus.error && !demoMode ? (
            <ErrorState message={initialStatus.error} />
          ) : displayedJobs.length ? (
            <div className="divide-y divide-slate-100">
              {displayedJobs.slice(0, 6).map((record) => (
                <div key={record.id} className="flex items-center justify-between gap-3 py-3 first:pt-0 last:pb-0">
                  <div className="min-w-0">
                    <div className="truncate text-[10px] font-semibold text-slate-700">{record.kind.replaceAll("_", " ")}</div>
                    <div className="mt-1 font-mono text-[8px] text-slate-400">{record.id}</div>
                  </div>
                  <StatusBadge status={record.status} />
                </div>
              ))}
            </div>
          ) : (
            <EmptyState title="No job records" description="Training submissions will be persisted by the API worker." compact />
          )}
        </Panel>
      </div>
    </>
  );
}
