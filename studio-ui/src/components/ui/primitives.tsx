import {
  AlertTriangle,
  CheckCircle2,
  Clock,
  Loader2,
  XCircle,
} from "lucide-react";
import { cn } from "../../lib/utils";

export interface SegmentedOption<T extends string> {
  value: T;
  label: string;
  count?: number;
}

export function SegmentedControl<T extends string>({
  value,
  onChange,
  options,
  ariaLabel,
  className,
}: {
  value: T;
  onChange: (next: T) => void;
  options: Array<SegmentedOption<T>>;
  ariaLabel: string;
  className?: string;
}) {
  return (
    <div
      role="tablist"
      aria-label={ariaLabel}
      className={cn(
        "inline-flex items-center gap-0.5 rounded-[10px] bg-[var(--surface-subtle)] p-1 border border-[var(--border)]",
        className
      )}
    >
      {options.map((opt) => {
        const active = opt.value === value;
        return (
          <button
            key={opt.value}
            type="button"
            role="tab"
            aria-selected={active}
            onClick={() => onChange(opt.value)}
            className={cn(
              "inline-flex items-center gap-1.5 rounded-[7px] px-3 py-1 text-xs font-medium whitespace-nowrap shrink-0 transition-all duration-150 cursor-pointer",
              active
                ? "bg-[var(--surface)] text-[var(--ink)] shadow-[var(--shadow-xs)]"
                : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
            )}
          >
            <span>{opt.label}</span>
            {opt.count !== undefined && (
              <span className="tabular-nums text-[11px] opacity-65">{opt.count}</span>
            )}
          </button>
        );
      })}
    </div>
  );
}

export type SemanticTone = "nominal" | "warning" | "danger" | "accent" | "neutral";

export function StatusLabel({
  tone,
  label,
  spinning = false,
  className,
}: {
  tone: SemanticTone;
  label: string;
  spinning?: boolean;
  className?: string;
}) {
  const Icon = spinning
    ? Loader2
    : tone === "nominal"
    ? CheckCircle2
    : tone === "warning"
    ? AlertTriangle
    : tone === "danger"
    ? XCircle
    : Clock;

  return (
    <span
      className={cn(
        "inline-flex items-center gap-1.5 text-xs font-medium whitespace-nowrap",
        tone === "nominal" && "text-[var(--nominal)]",
        tone === "warning" && "text-[var(--warning)]",
        tone === "danger" && "text-[var(--danger)]",
        tone === "accent" && "text-[var(--accent)]",
        tone === "neutral" && "text-[var(--ink-muted)]",
        className
      )}
    >
      <Icon
        className={cn("w-3.5 h-3.5 shrink-0", spinning && "animate-spin")}
        strokeWidth={1.85}
        aria-hidden="true"
      />
      <span>{label}</span>
    </span>
  );
}
