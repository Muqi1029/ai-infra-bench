import * as React from "react";
import { cn } from "../../lib/utils";

export interface BadgeProps extends React.HTMLAttributes<HTMLSpanElement> {
  tone?: "neutral" | "brand" | "success" | "warning" | "danger";
}

export function Badge({ tone = "neutral", className, children, ...props }: BadgeProps) {
  const tones: Record<NonNullable<BadgeProps["tone"]>, string> = {
    neutral: "bg-[var(--surface-subtle)] text-[var(--text-sec)]",
    brand: "bg-[var(--brand-soft)] text-[var(--brand)]",
    success: "bg-[var(--emerald-soft)] text-[var(--emerald)]",
    warning: "bg-[var(--amber-soft)] text-[var(--amber)]",
    danger: "bg-[var(--crimson-soft)] text-[var(--crimson)]",
  };
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-medium whitespace-nowrap",
        tones[tone],
        className
      )}
      {...props}
    >
      {children}
    </span>
  );
}
