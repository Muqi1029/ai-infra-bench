import * as React from "react";
import { cn } from "../../lib/utils";

export interface BadgeProps extends React.HTMLAttributes<HTMLSpanElement> {
  tone?: "neutral" | "brand" | "success" | "warning" | "danger";
}

export function Badge({ tone = "neutral", className, children, ...props }: BadgeProps) {
  const tones: Record<NonNullable<BadgeProps["tone"]>, string> = {
    neutral: "bg-[var(--surface-subtle)] text-[var(--ink-secondary)]",
    brand: "bg-[var(--accent-soft)] text-[var(--accent)]",
    success: "bg-[var(--nominal-soft)] text-[var(--nominal)]",
    warning: "bg-[var(--warning-soft)] text-[var(--warning)]",
    danger: "bg-[var(--danger-soft)] text-[var(--danger)]",
  };
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1 max-w-full rounded-md px-2 py-0.5 text-[11.5px] leading-[1.45] font-medium [overflow-wrap:anywhere]",
        tones[tone],
        className
      )}
      {...props}
    >
      {children}
    </span>
  );
}
