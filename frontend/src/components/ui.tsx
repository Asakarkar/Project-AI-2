import type { PropsWithChildren, ReactNode } from "react";
import {
  AlertCircle,
  ArrowUpRight,
  CheckCircle2,
  CircleDashed,
  LoaderCircle,
  RefreshCw,
} from "lucide-react";

export function PageHeader({
  eyebrow,
  title,
  description,
  action,
}: {
  eyebrow: string;
  title: string;
  description: string;
  action?: ReactNode;
}) {
  return (
    <div className="mb-7 flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
      <div>
        <div className="eyebrow">{eyebrow}</div>
        <h1 className="page-title mt-2">{title}</h1>
        <p className="mt-2 max-w-2xl text-[13px] leading-6 text-slate-500">
          {description}
        </p>
      </div>
      {action && <div className="shrink-0">{action}</div>}
    </div>
  );
}

export function Panel({
  children,
  className = "",
  title,
  subtitle,
  action,
  bodyClassName = "",
}: PropsWithChildren<{
  className?: string;
  title?: string;
  subtitle?: string;
  action?: ReactNode;
  bodyClassName?: string;
}>) {
  return (
    <section className={`panel ${className}`}>
      {(title || action) && (
        <div className="flex items-start justify-between gap-4 border-b border-slate-100 px-5 py-4 sm:px-6">
          <div>
            {title && <h2 className="panel-title">{title}</h2>}
            {subtitle && <p className="mt-1 text-[11px] leading-5 text-slate-400">{subtitle}</p>}
          </div>
          {action && <div className="shrink-0">{action}</div>}
        </div>
      )}
      <div className={bodyClassName || "p-5 sm:p-6"}>{children}</div>
    </section>
  );
}

export function MetricCard({
  label,
  value,
  detail,
  icon,
  tone = "green",
  loading = false,
}: {
  label: string;
  value: string | number | null | undefined;
  detail?: string;
  icon: ReactNode;
  tone?: "green" | "blue" | "amber" | "violet";
  loading?: boolean;
}) {
  return (
    <div className="metric-card">
      <div className="flex items-start justify-between gap-2">
        <span className="metric-label">{label}</span>
        <span className={`metric-icon metric-icon-${tone}`}>{icon}</span>
      </div>
      {loading ? (
        <div className="mt-5 h-8 w-24 animate-pulse rounded-lg bg-slate-100" />
      ) : (
        <div className="mt-4 text-[27px] font-semibold tracking-[-0.055em] text-ink">
          {value ?? <span className="text-[18px] font-medium text-slate-300">—</span>}
        </div>
      )}
      <p className="mt-1 text-[11px] leading-4 text-slate-400">
        {detail ?? (value == null ? "Not available from the current reports" : "Recorded in project artifacts")}
      </p>
    </div>
  );
}

export function EmptyState({
  icon,
  title,
  description,
  action,
  compact = false,
}: {
  icon?: ReactNode;
  title: string;
  description: string;
  action?: ReactNode;
  compact?: boolean;
}) {
  return (
    <div className={`empty-state ${compact ? "py-8" : "py-14"}`}>
      <div className="empty-icon">{icon ?? <CircleDashed size={19} />}</div>
      <h3 className="mt-3 text-[13px] font-semibold text-slate-700">{title}</h3>
      <p className="mt-1 max-w-md text-[11px] leading-5 text-slate-400">{description}</p>
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
}

export function LoadingState({ label = "Loading project data" }: { label?: string }) {
  return (
    <div className="flex items-center justify-center gap-2 py-12 text-[12px] text-slate-400">
      <LoaderCircle size={16} className="animate-spin text-forest-500" />
      {label}
    </div>
  );
}

export function ErrorState({
  message,
  onRetry,
}: {
  message: string;
  onRetry?: () => void;
}) {
  return (
    <div className="flex items-start gap-3 rounded-xl border border-rose-100 bg-rose-50/70 p-4 text-[12px] text-rose-800">
      <AlertCircle size={16} className="mt-0.5 shrink-0" />
      <div className="min-w-0 flex-1">
        <p className="font-semibold">Could not load this data</p>
        <p className="mt-1 break-words leading-5 text-rose-700/80">{message}</p>
      </div>
      {onRetry && (
        <button className="icon-button" aria-label="Retry" onClick={onRetry}>
          <RefreshCw size={14} />
        </button>
      )}
    </div>
  );
}

export function StatusBadge({ status }: { status?: string | null }) {
  const value = (status || "unknown").toLowerCase();
  const style =
    value === "completed" || value === "accepted"
      ? "status-good"
      : value === "running" || value === "queued" || value === "manual_review_required"
        ? "status-wait"
        : value === "failed" || value === "rejected" || value === "interrupted"
          ? "status-bad"
          : "status-neutral";
  const Icon =
    style === "status-good" ? CheckCircle2 : style === "status-bad" ? AlertCircle : CircleDashed;
  return (
    <span className={`status-badge ${style}`}>
      <Icon size={12} />
      {value.replaceAll("_", " ")}
    </span>
  );
}

export function TextLink({
  children,
  href,
}: PropsWithChildren<{ href: string }>) {
  return (
    <a className="text-link" href={href}>
      {children}
      <ArrowUpRight size={13} />
    </a>
  );
}

export function formatNumber(value: unknown): string | null {
  if (typeof value !== "number" || !Number.isFinite(value)) return null;
  return new Intl.NumberFormat(undefined, { maximumFractionDigits: 0 }).format(value);
}

export function formatMetric(value: unknown, digits = 3): string | null {
  if (typeof value !== "number" || !Number.isFinite(value)) return null;
  return value.toFixed(digits);
}

export function formatBytes(value: number | null): string {
  if (value == null || !Number.isFinite(value)) return "—";
  if (value < 1024) return `${value} B`;
  if (value < 1024 * 1024) return `${(value / 1024).toFixed(1)} KB`;
  return `${(value / (1024 * 1024)).toFixed(1)} MB`;
}

export function ImagePlaceholder({ label = "Preview unavailable" }: { label?: string }) {
  return (
    <div className="image-placeholder">
      <div className="placeholder-sun" />
      <div className="placeholder-hill placeholder-hill-back" />
      <div className="placeholder-hill placeholder-hill-front" />
      <div className="placeholder-caption">{label}</div>
    </div>
  );
}

export function DemoTag() {
  return <span className="demo-tag">Illustrative demo</span>;
}
