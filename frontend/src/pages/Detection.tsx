import { useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowDownToLine,
  Check,
  ImageUp,
  LoaderCircle,
  ScanSearch,
  ShieldCheck,
  Target,
  Upload,
} from "lucide-react";
import { api, errorMessage } from "../lib/api";
import { useDemoMode } from "../lib/DemoMode";
import { demoModels } from "../lib/demo";
import type { ModelRecord, Prediction } from "../lib/types";
import { useApiResource } from "../lib/useApiResource";
import {
  EmptyState,
  ErrorState,
  PageHeader,
  Panel,
  StatusBadge,
} from "../components/ui";

type ModelList = { models: ModelRecord[] };
type PredictResponse = {
  model_id: string;
  predictions: Array<{ image_path: string; detections: Prediction[] }>;
};

const boxColors = ["#d0e7a5", "#e7bd72", "#8ccfc2", "#e59d9d", "#a9a2df"];

export default function Detection() {
  const { demoMode } = useDemoMode();
  const modelsResource = useApiResource<ModelList>("/models", { models: demoModels });
  const models = modelsResource.data?.models.filter((model) => model.task === "detection") ?? [];
  const [modelId, setModelId] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [imageUrl, setImageUrl] = useState<string | null>(null);
  const [confidence, setConfidence] = useState(0.25);
  const [iou, setIou] = useState(0.6);
  const [imageSize, setImageSize] = useState(640);
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [naturalSize, setNaturalSize] = useState({ width: 1, height: 1 });
  const imageRef = useRef<HTMLImageElement>(null);

  useEffect(() => {
    if (models.length && !models.some((model) => model.id === modelId)) {
      setModelId(models[0].id);
    }
  }, [modelId, models]);

  useEffect(() => {
    if (!file) {
      setImageUrl(null);
      setResult(null);
      return;
    }
    const url = URL.createObjectURL(file);
    setImageUrl(url);
    setResult(null);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  const detections = useMemo(
    () => result?.predictions?.[0]?.detections ?? [],
    [result],
  );
  const currentModel = models.find((model) => model.id === modelId);

  function chooseFile(nextFile?: File) {
    if (!nextFile) return;
    if (!/^image\/(jpeg|png|webp)$/.test(nextFile.type) || nextFile.size > 25 * 1024 * 1024) {
      setError("Choose a JPG, PNG, or WebP image smaller than 25 MB.");
      return;
    }
    setError(null);
    setFile(nextFile);
  }

  async function runPrediction(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!file || !modelId || demoMode) return;
    setBusy(true);
    setError(null);
    setResult(null);
    const form = new FormData();
    form.append("file", file);
    form.append("model_id", modelId);
    form.append("confidence", String(confidence));
    form.append("iou", String(iou));
    form.append("image_size", String(imageSize));
    try {
      const { data } = await api.post<PredictResponse>("/detection/predict-upload", form);
      setResult(data);
    } catch (requestError) {
      setError(errorMessage(requestError));
    } finally {
      setBusy(false);
    }
  }

  async function downloadAnnotatedImage() {
    if (!imageUrl || !file || !detections.length) return;
    const image = new window.Image();
    image.src = imageUrl;
    await new Promise<void>((resolve, reject) => {
      image.onload = () => resolve();
      image.onerror = () => reject(new Error("Could not load the selected image."));
    });
    const canvas = document.createElement("canvas");
    canvas.width = image.naturalWidth;
    canvas.height = image.naturalHeight;
    const context = canvas.getContext("2d");
    if (!context) {
      setError("Your browser could not create an image canvas.");
      return;
    }
    context.drawImage(image, 0, 0);
    const scale = Math.max(1, canvas.width / 900);
    context.lineWidth = Math.max(2, 2 * scale);
    context.font = `600 ${Math.max(12, 13 * scale)}px system-ui`;
    detections.forEach((detection, index) => {
      const color = boxColors[index % boxColors.length];
      const width = detection.x2 - detection.x1;
      const height = detection.y2 - detection.y1;
      context.strokeStyle = color;
      context.strokeRect(detection.x1, detection.y1, width, height);
      const label = `${detection.class_name ?? `class ${detection.class_id}`} · ${(detection.confidence * 100).toFixed(1)}%`;
      const textWidth = context.measureText(label).width + 12 * scale;
      const labelY = Math.max(0, detection.y1 - 25 * scale);
      context.fillStyle = "rgba(28, 44, 32, 0.88)";
      context.fillRect(detection.x1, labelY, textWidth, 23 * scale);
      context.fillStyle = color;
      context.fillText(label, detection.x1 + 6 * scale, labelY + 16 * scale);
    });
    canvas.toBlob((blob) => {
      if (!blob) {
        setError("Could not export the annotated image.");
        return;
      }
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = `${file.name.replace(/\.[^.]+$/, "")}-predictions.png`;
      link.click();
      URL.revokeObjectURL(url);
    }, "image/png");
  }

  return (
    <>
      <PageHeader
        eyebrow="Inference / object detection"
        title="Wildlife detection"
        description="Run a local YOLO checkpoint against an uploaded image and inspect its measured bounding boxes and confidence scores."
        action={
          <div className="flex items-center gap-2 rounded-xl border border-forest-100 bg-forest-50/70 px-3 py-2 text-[10px] font-medium text-forest-800">
            <ShieldCheck size={14} /> Real model output only
          </div>
        }
      />

      {demoMode && (
        <div className="mb-5 rounded-xl border border-amber-100 bg-amber-50/70 p-3.5 text-[11px] leading-5 text-amber-800">
          Demo mode does not produce predictions. Disable it and select a locally available detector to run real inference.
        </div>
      )}

      <div className="grid gap-4 xl:grid-cols-[0.76fr_1.24fr]">
        <Panel title="Inference settings" subtitle="Upload an image and choose a discovered detection checkpoint.">
          <form onSubmit={runPrediction} className="space-y-4">
            <div>
              <label className="label" htmlFor="detection-model">YOLO checkpoint</label>
              <select
                id="detection-model"
                className="select"
                value={modelId}
                onChange={(event) => setModelId(event.target.value)}
                disabled={modelsResource.loading || !models.length || demoMode}
              >
                <option value="">
                  {modelsResource.loading ? "Discovering models…" : "No local detector found"}
                </option>
                {models.map((model) => (
                  <option key={model.id} value={model.id}>{model.name} · {model.relative_path}</option>
                ))}
              </select>
              {modelsResource.error && <p className="mt-1.5 text-[9px] text-rose-600">{modelsResource.error}</p>}
            </div>

            <label
              className={`upload-zone ${file ? "upload-zone-selected" : ""} ${demoMode ? "cursor-not-allowed opacity-60" : ""}`}
              onDragOver={(event) => event.preventDefault()}
              onDrop={(event) => {
                event.preventDefault();
                chooseFile(event.dataTransfer.files[0]);
              }}
            >
              <input
                type="file"
                accept="image/jpeg,image/png,image/webp"
                className="sr-only"
                disabled={demoMode}
                onChange={(event) => chooseFile(event.target.files?.[0])}
              />
              <span className="flex h-11 w-11 items-center justify-center rounded-2xl bg-white text-forest-700 shadow-sm">
                {file ? <Check size={20} /> : <ImageUp size={20} />}
              </span>
              <span className="mt-3 block text-[11px] font-semibold text-slate-700">
                {file ? file.name : "Drop an image or browse files"}
              </span>
              <span className="mt-1 block text-[9px] text-slate-400">
                JPG, PNG, WebP · maximum 25 MB
              </span>
              {file && <span className="mt-2 text-[8px] text-forest-700">Image selected · {Math.round(file.size / 1024)} KB</span>}
            </label>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="label" htmlFor="confidence-threshold">Confidence</label>
                <div className="flex items-center gap-2">
                  <input id="confidence-threshold" className="flex-1 accent-[#426b3b]" type="range" min="0.05" max="0.95" step="0.05" value={confidence} onChange={(event) => setConfidence(Number(event.target.value))} />
                  <span className="w-8 text-right font-mono text-[10px] text-slate-500">{confidence.toFixed(2)}</span>
                </div>
              </div>
              <div>
                <label className="label" htmlFor="iou-threshold">IoU threshold</label>
                <div className="flex items-center gap-2">
                  <input id="iou-threshold" className="flex-1 accent-[#426b3b]" type="range" min="0.1" max="0.9" step="0.05" value={iou} onChange={(event) => setIou(Number(event.target.value))} />
                  <span className="w-8 text-right font-mono text-[10px] text-slate-500">{iou.toFixed(2)}</span>
                </div>
              </div>
            </div>
            <div>
              <label className="label" htmlFor="image-size">Inference image size</label>
              <select className="select" id="image-size" value={imageSize} onChange={(event) => setImageSize(Number(event.target.value))}>
                {[320, 480, 640, 960, 1280].map((size) => <option key={size} value={size}>{size} px</option>)}
              </select>
            </div>

            {error && <ErrorState message={error} />}
            <button type="submit" className="btn-primary w-full" disabled={demoMode || busy || !file || !modelId}>
              {busy ? <LoaderCircle size={14} className="animate-spin" /> : <ScanSearch size={14} />}
              {busy ? "Running inference…" : "Run detection"}
            </button>
            {currentModel && (
              <p className="text-center text-[9px] leading-4 text-slate-400">
                Checkpoint: <span className="font-medium text-slate-600">{currentModel.relative_path}</span>
              </p>
            )}
          </form>
        </Panel>

        <Panel
          title="Prediction canvas"
          subtitle="Bounding boxes use the coordinates returned by the detector."
          action={
            result ? (
              <button className="btn-secondary !px-3 !py-2" onClick={downloadAnnotatedImage} disabled={!detections.length}>
                <ArrowDownToLine size={13} /> Export PNG
              </button>
            ) : undefined
          }
        >
          {!file || !imageUrl ? (
            <EmptyState
              icon={<Upload size={18} />}
              title="Ready for an image"
              description="Choose a local wildlife photograph to preview it here before inference."
              compact
            />
          ) : (
            <div className="space-y-4">
              <div className="relative mx-auto max-h-[440px] w-full overflow-hidden rounded-xl bg-[#17241c]">
                <img
                  ref={imageRef}
                  src={imageUrl}
                  alt="Selected for detection"
                  className="mx-auto max-h-[440px] w-full object-contain"
                  onLoad={(event) => setNaturalSize({
                    width: event.currentTarget.naturalWidth,
                    height: event.currentTarget.naturalHeight,
                  })}
                />
                {result && (
                  <svg
                    className="pointer-events-none absolute inset-0 h-full w-full"
                    viewBox={`0 0 ${naturalSize.width} ${naturalSize.height}`}
                    preserveAspectRatio="xMidYMid meet"
                    role="img"
                    aria-label={`${detections.length} detected objects`}
                  >
                    {detections.map((detection, index) => {
                      const color = boxColors[index % boxColors.length];
                      const label = `${detection.class_name ?? `class ${detection.class_id}`} · ${(detection.confidence * 100).toFixed(1)}%`;
                      return (
                        <g key={`${detection.class_id}-${detection.x1}-${index}`}>
                          <rect
                            x={detection.x1}
                            y={detection.y1}
                            width={detection.x2 - detection.x1}
                            height={detection.y2 - detection.y1}
                            fill="none"
                            stroke={color}
                            strokeWidth={Math.max(2, naturalSize.width / 400)}
                          />
                          <text
                            x={detection.x1 + 4}
                            y={Math.max(15, detection.y1 - 5)}
                            fill={color}
                            fontSize={Math.max(12, naturalSize.width / 70)}
                            fontWeight="600"
                            paintOrder="stroke"
                            stroke="#1b2b20"
                            strokeWidth="3"
                          >
                            {label}
                          </text>
                        </g>
                      );
                    })}
                  </svg>
                )}
              </div>
              {result ? (
                <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl bg-[#f7f9f5] px-3.5 py-3">
                  <div className="flex items-center gap-2 text-[10px] font-semibold text-slate-700">
                    <Target size={14} className="text-forest-700" />
                    {detections.length} detection{detections.length === 1 ? "" : "s"} returned
                  </div>
                  <StatusBadge status="completed" />
                </div>
              ) : (
                <div className="text-center text-[9px] text-slate-400">
                  Preview only · no model output yet
                </div>
              )}
              {result && detections.length > 0 && (
                <div className="overflow-hidden rounded-xl border border-slate-100">
                  <div className="grid grid-cols-[1fr_auto_auto] gap-3 bg-[#f7f9f5] px-3 py-2 text-[8px] font-semibold uppercase tracking-wider text-slate-400">
                    <span>Species / class</span><span>Confidence</span><span>Class ID</span>
                  </div>
                  {detections.map((detection, index) => (
                    <div key={`${detection.class_id}-${index}`} className="grid grid-cols-[1fr_auto_auto] items-center gap-3 border-t border-slate-100 px-3 py-2.5 text-[10px]">
                      <span className="flex items-center gap-2 font-semibold text-slate-700">
                        <span className="h-2 w-2 rounded-full" style={{ backgroundColor: boxColors[index % boxColors.length] }} />
                        {detection.class_name ?? `Class ${detection.class_id}`}
                      </span>
                      <span className="font-mono text-slate-600">{(detection.confidence * 100).toFixed(1)}%</span>
                      <span className="font-mono text-slate-400">{detection.class_id}</span>
                    </div>
                  ))}
                </div>
              )}
              {result && detections.length === 0 && (
                <div className="rounded-xl border border-slate-100 bg-[#f9fbf7] p-3 text-center text-[10px] text-slate-500">
                  No detections at confidence threshold {confidence.toFixed(2)}. This is a measured model response for this image.
                </div>
              )}
            </div>
          )}
        </Panel>
      </div>
    </>
  );
}
