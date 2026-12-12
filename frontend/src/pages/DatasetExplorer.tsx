import { useEffect, useMemo, useState } from "react";
import type { ReactNode } from "react";
import {
  ArrowDown,
  ArrowLeft,
  ArrowRight,
  CalendarDays,
  Camera,
  FileText,
  Filter,
  Image as ImageIcon,
  MapPin,
  X,
} from "lucide-react";
import { API_BASE_URL, api, apiAsset, errorMessage } from "../lib/api";
import { useDemoMode } from "../lib/DemoMode";
import { demoImages, demoSummary } from "../lib/demo";
import type { DatasetImage, DatasetSummary } from "../lib/types";
import { useApiResource } from "../lib/useApiResource";
import {
  EmptyState,
  ErrorState,
  formatBytes,
  formatNumber,
  ImagePlaceholder,
  LoadingState,
  PageHeader,
  Panel,
  StatusBadge,
} from "../components/ui";

type SpeciesResponse = { species: Array<{ species: string; image_count: number }> };
type ImagePage = { items: DatasetImage[]; page: number; page_size: number; total: number };

function ImagePreview({
  path,
  filename,
  large = false,
}: {
  path: string | null;
  filename?: string | null;
  large?: boolean;
}) {
  const [failed, setFailed] = useState(false);
  useEffect(() => setFailed(false), [path]);
  if (!path || failed) {
    return <ImagePlaceholder label={filename ? "Preview not served" : "Illustrative demo"} />;
  }
  return (
    <img
      className={`h-full w-full object-cover ${large ? "max-h-[62vh]" : ""}`}
      src={apiAsset("/dataset/images/preview", { image_path: path })}
      alt={filename ?? "Wildlife dataset image"}
      loading="lazy"
      onError={() => setFailed(true)}
    />
  );
}

function DatasetDetail({
  item,
  onClose,
}: {
  item: DatasetImage;
  onClose: () => void;
}) {
  const { demoMode } = useDemoMode();
  const [annotation, setAnnotation] = useState<string | null>(null);
  const [annotationError, setAnnotationError] = useState<string | null>(null);
  const annotationPath = item.resolved_annotation_path;

  useEffect(() => {
    let active = true;
    setAnnotation(null);
    setAnnotationError(null);
    if (demoMode || !annotationPath) return;
    api
      .get<{ content: string }>("/dataset/annotations", {
        params: { annotation_path: annotationPath },
      })
      .then(({ data }) => active && setAnnotation(data.content))
      .catch((error: unknown) => active && setAnnotationError(errorMessage(error)));
    return () => {
      active = false;
    };
  }, [annotationPath, demoMode]);

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-[#17241c]/55 p-3 backdrop-blur-sm sm:p-6"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
      role="presentation"
    >
      <section
        className="grid max-h-[92vh] w-full max-w-5xl overflow-hidden rounded-2xl bg-white shadow-2xl md:grid-cols-[1.25fr_0.75fr]"
        role="dialog"
        aria-modal="true"
        aria-label="Dataset image details"
      >
        <div className="field-grid flex min-h-[260px] items-center justify-center bg-[#eef2eb]">
          <div className="max-h-[62vh] w-full">
            <ImagePreview path={item.resolved_path} filename={item.image_filename} large />
          </div>
        </div>
        <div className="flex min-h-0 flex-col">
          <div className="flex items-start justify-between border-b border-slate-100 px-5 py-4">
            <div className="min-w-0">
              <div className="eyebrow">Image record</div>
              <h2 className="mt-1 truncate text-[15px] font-semibold text-ink">
                {item.image_filename ?? "Untitled image"}
              </h2>
            </div>
            <button className="icon-button" onClick={onClose} aria-label="Close image details">
              <X size={16} />
            </button>
          </div>
          <div className="min-h-0 flex-1 space-y-5 overflow-y-auto p-5">
            <div className="flex flex-wrap gap-2">
              {item.species.map((species) => (
                <span key={species} className="rounded-full bg-forest-50 px-2.5 py-1 text-[10px] font-semibold text-forest-700">
                  {species}
                </span>
              ))}
              <StatusBadge status={item.domain} />
              <StatusBadge status={item.dataset_split} />
            </div>
            <div className="grid grid-cols-2 gap-3">
              <Metadata label="Resolution" value={
                item.image_width && item.image_height
                  ? `${item.image_width} × ${item.image_height}`
                  : null
              } />
              <Metadata label="File size" value={formatBytes(item.file_size)} />
              <Metadata label="Captured" value={item.capture_timestamp} icon={<CalendarDays size={13} />} />
              <Metadata label="Camera" value={item.camera_id} icon={<Camera size={13} />} />
              <Metadata label="Source" value={item.source_dataset} icon={<MapPin size={13} />} />
              <Metadata label="Annotation format" value={item.annotation_format} icon={<FileText size={13} />} />
            </div>
            <div>
              <div className="mb-2 flex items-center justify-between">
                <h3 className="text-[11px] font-semibold text-slate-700">Annotation record</h3>
                {item.annotation_format && <span className="text-[9px] uppercase tracking-wider text-slate-400">{item.annotation_format}</span>}
              </div>
              {demoMode ? (
                <div className="rounded-xl border border-amber-100 bg-amber-50/60 p-3 text-[10px] leading-5 text-amber-800">
                  Demonstration record only. No scientific annotation is attached.
                </div>
              ) : !item.annotation_path ? (
                <div className="rounded-xl bg-[#f7f9f5] p-3 text-[10px] leading-5 text-slate-400">
                  No annotation reference is present in this manifest row. Image-level species labels are not bounding boxes.
                </div>
              ) : annotationError ? (
                <div className="rounded-xl border border-rose-100 bg-rose-50 p-3 text-[10px] text-rose-700">
                  {annotationError}
                </div>
              ) : annotation === null ? (
                <div className="rounded-xl bg-[#f7f9f5] p-3 text-[10px] text-slate-400">
                  {annotationPath ? "Reading annotation…" : "Annotation file is not available under configured data roots."}
                </div>
              ) : (
                <pre className="max-h-44 overflow-auto rounded-xl bg-[#f7f9f5] p-3 font-mono text-[10px] leading-5 text-slate-600">
                  {annotation || "Annotation file is empty."}
                </pre>
              )}
            </div>
            {item.resolved_path && (
              <div className="break-all rounded-xl border border-slate-100 px-3 py-2 font-mono text-[9px] leading-4 text-slate-400">
                {item.resolved_path}
              </div>
            )}
          </div>
        </div>
      </section>
    </div>
  );
}

function Metadata({
  label,
  value,
  icon,
}: {
  label: string;
  value?: string | null;
  icon?: ReactNode;
}) {
  return (
    <div className="rounded-xl bg-[#f7f9f5] p-3">
      <div className="flex items-center gap-1.5 text-[9px] font-medium uppercase tracking-wide text-slate-400">
        {icon} {label}
      </div>
      <div className="mt-1.5 truncate text-[11px] font-semibold text-slate-700">
        {value || "Not recorded"}
      </div>
    </div>
  );
}

export default function DatasetExplorer() {
  const { demoMode } = useDemoMode();
  const summary = useApiResource<DatasetSummary>("/dataset/statistics", demoSummary);
  const speciesResource = useApiResource<SpeciesResponse>(
    "/dataset/species",
    {
      species: Object.entries(demoSummary.images_by_species ?? {}).map(
        ([species, image_count]) => ({ species, image_count }),
      ),
    },
  );
  const [domain, setDomain] = useState("all");
  const [split, setSplit] = useState("all");
  const [species, setSpecies] = useState("all");
  const [page, setPage] = useState(1);
  const [imagePage, setImagePage] = useState<ImagePage | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<DatasetImage | null>(null);
  const pageSize = 12;

  const demoFiltered = useMemo(
    () =>
      demoImages.filter(
        (item) =>
          (domain === "all" || item.domain === domain) &&
          (split === "all" || item.dataset_split === split) &&
          (species === "all" || item.species.includes(species)),
      ),
    [domain, species, split],
  );

  useEffect(() => setPage(1), [domain, species, split]);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError(null);
    if (demoMode) {
      const start = (page - 1) * pageSize;
      setImagePage({
        items: demoFiltered.slice(start, start + pageSize),
        page,
        page_size: pageSize,
        total: demoFiltered.length,
      });
      setLoading(false);
      return () => {
        active = false;
      };
    }
    api
      .get<ImagePage>("/dataset/images", {
        params: {
          ...(species !== "all" ? { species } : {}),
          ...(domain !== "all" ? { domain } : {}),
          ...(split !== "all" ? { split } : {}),
          page,
          page_size: pageSize,
        },
      })
      .then(({ data }) => active && setImagePage(data))
      .catch((requestError: unknown) => active && setError(errorMessage(requestError)))
      .finally(() => active && setLoading(false));
    return () => {
      active = false;
    };
  }, [demoFiltered, demoMode, domain, page, species, split]);

  const speciesOptions =
    speciesResource.data?.species?.map((row) => row.species).filter(Boolean) ?? [];
  const pageCount = Math.max(1, Math.ceil((imagePage?.total ?? 0) / pageSize));

  return (
    <>
      <PageHeader
        eyebrow="Data / source observations"
        title="Dataset explorer"
        description="Inspect manifest-backed wildlife images, source metadata, illumination domains, splits, and annotation references."
        action={
          <div className="rounded-xl border border-slate-200 bg-white px-3 py-2 text-[10px] text-slate-500">
            <span className="mr-1.5 text-forest-600">●</span>
            {formatNumber(summary.data?.total_image_count) ?? "—"} indexed images
          </div>
        }
      />

      <div className="mb-5 grid gap-3 sm:grid-cols-3">
        <div className="rounded-2xl border border-[#e8ede5] bg-white px-4 py-3.5 shadow-soft">
          <div className="text-[9px] font-semibold uppercase tracking-[0.12em] text-slate-400">Day domain</div>
          <div className="mt-1.5 text-[20px] font-semibold tracking-tight text-ink">
            {formatNumber(summary.data?.images_by_domain?.day) ?? "—"}
          </div>
        </div>
        <div className="rounded-2xl border border-[#e8ede5] bg-white px-4 py-3.5 shadow-soft">
          <div className="text-[9px] font-semibold uppercase tracking-[0.12em] text-slate-400">Night domain</div>
          <div className="mt-1.5 text-[20px] font-semibold tracking-tight text-ink">
            {formatNumber(summary.data?.images_by_domain?.night) ?? "—"}
          </div>
        </div>
        <div className="rounded-2xl border border-[#e8ede5] bg-white px-4 py-3.5 shadow-soft">
          <div className="text-[9px] font-semibold uppercase tracking-[0.12em] text-slate-400">Dataset splits</div>
          <div className="mt-1.5 flex flex-wrap gap-2">
            {Object.entries(summary.data?.images_by_split ?? {}).map(([name, count]) => (
              <span key={name} className="rounded-lg bg-[#f5f7f2] px-2 py-1 text-[9px] text-slate-600">
                {name} <b className="ml-1 text-ink">{count.toLocaleString()}</b>
              </span>
            ))}
            {!summary.data?.images_by_split && <span className="text-[12px] text-slate-300">—</span>}
          </div>
        </div>
      </div>

      <Panel
        title="Image records"
        subtitle="Browse source images without modifying or moving originals."
        action={
          <span className="hidden items-center gap-1.5 text-[9px] text-slate-400 sm:inline-flex">
            <Filter size={12} /> Filters apply to the canonical manifest
          </span>
        }
        bodyClassName="p-4 sm:p-5"
      >
        <div className="mb-5 grid gap-3 rounded-xl bg-[#f8faf6] p-3 sm:grid-cols-[1.2fr_1fr_1fr_auto] sm:items-end">
          <div>
            <label className="label" htmlFor="species-filter">Species</label>
            <select
              className="select"
              id="species-filter"
              value={species}
              onChange={(event) => setSpecies(event.target.value)}
            >
              <option value="all">All species</option>
              {speciesOptions.map((option) => <option key={option} value={option}>{option}</option>)}
            </select>
          </div>
          <div>
            <label className="label" htmlFor="domain-filter">Illumination</label>
            <select className="select" id="domain-filter" value={domain} onChange={(event) => setDomain(event.target.value)}>
              <option value="all">All domains</option>
              <option value="day">Day</option>
              <option value="night">Night</option>
              <option value="unknown">Unknown</option>
            </select>
          </div>
          <div>
            <label className="label" htmlFor="split-filter">Dataset split</label>
            <select className="select" id="split-filter" value={split} onChange={(event) => setSplit(event.target.value)}>
              <option value="all">All splits</option>
              <option value="train">Train</option>
              <option value="validation">Validation</option>
              <option value="test">Test</option>
              <option value="unknown">Unknown</option>
            </select>
          </div>
          <div className="flex h-[38px] items-center gap-1.5 px-1 text-[10px] text-slate-400">
            <ImageIcon size={13} />
            {loading ? "Updating…" : `${imagePage?.total ?? 0} records`}
          </div>
        </div>

        {error && !demoMode ? (
          <ErrorState message={error} />
        ) : loading ? (
          <LoadingState label="Reading image manifest…" />
        ) : imagePage?.items.length ? (
          <>
            <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
              {imagePage.items.map((item) => (
                <button
                  key={`${item.id}-${item.image_path}`}
                  className="group overflow-hidden rounded-xl border border-slate-100 bg-white text-left transition hover:-translate-y-0.5 hover:border-forest-200 hover:shadow-soft"
                  onClick={() => setSelected(item)}
                >
                  <div className="relative aspect-[1.65] overflow-hidden bg-[#eaf0e4]">
                    {item.resolved_path ? (
                      <ImagePreview path={item.resolved_path} filename={item.image_filename} />
                    ) : (
                      <ImagePlaceholder label={demoMode ? "Illustrative demo" : "Image unavailable"} />
                    )}
                    <span className="absolute left-2.5 top-2.5 rounded-full bg-white/90 px-2 py-1 text-[8px] font-semibold uppercase tracking-wider text-forest-700 shadow-sm">
                      {item.domain}
                    </span>
                    <span className="absolute right-2.5 top-2.5 rounded-full bg-ink/70 px-2 py-1 text-[8px] font-semibold uppercase tracking-wider text-white">
                      {item.dataset_split}
                    </span>
                  </div>
                  <div className="p-3.5">
                    <div className="flex items-start justify-between gap-2">
                      <div className="min-w-0">
                        <div className="truncate text-[11px] font-semibold text-ink">
                          {item.image_filename ?? item.image_path ?? "Unknown image"}
                        </div>
                        <div className="mt-1 text-[9px] text-slate-400">
                          {item.species.join(", ") || "Species not recorded"}
                        </div>
                      </div>
                      <ArrowRight size={14} className="mt-0.5 shrink-0 text-slate-300 transition group-hover:translate-x-0.5 group-hover:text-forest-600" />
                    </div>
                    <div className="mt-3 flex items-center justify-between border-t border-slate-100 pt-2.5 text-[9px] text-slate-400">
                      <span>{item.image_width && item.image_height ? `${item.image_width} × ${item.image_height}` : "Dimensions unknown"}</span>
                      <span>{formatBytes(item.file_size)}</span>
                    </div>
                  </div>
                </button>
              ))}
            </div>
            <div className="mt-5 flex items-center justify-between border-t border-slate-100 pt-4">
              <span className="text-[10px] text-slate-400">
                Page {page} of {pageCount}
              </span>
              <div className="flex gap-2">
                <button className="btn-secondary !px-3 !py-2" disabled={page <= 1} onClick={() => setPage((value) => value - 1)}>
                  <ArrowLeft size={13} /> Previous
                </button>
                <button className="btn-secondary !px-3 !py-2" disabled={page >= pageCount} onClick={() => setPage((value) => value + 1)}>
                  Next <ArrowRight size={13} />
                </button>
              </div>
            </div>
          </>
        ) : (
          <EmptyState
            icon={<ImageIcon size={18} />}
            title={demoMode ? "No records match these filters" : "No manifest-backed images found"}
            description={
              demoMode
                ? "Try another illumination or split filter."
                : "Configure WILDLIFE_MANIFEST_PATH and analyze a dataset to create the canonical manifest."
            }
            action={!demoMode ? (
              <a className="btn-secondary" href={`${API_BASE_URL}/docs`} target="_blank" rel="noreferrer">
                API documentation <ArrowDown size={13} />
              </a>
            ) : undefined}
          />
        )}
      </Panel>

      {selected && <DatasetDetail item={selected} onClose={() => setSelected(null)} />}
    </>
  );
}
