import * as React from "react";
import { cn } from "../../lib/utils";

interface PageHeaderProps {
  title: React.ReactNode;
  description?: React.ReactNode;
  titleId?: string;
  /** Right-aligned controls (tabs, primary buttons…). */
  children?: React.ReactNode;
  className?: string;
}

/** One-line view heading shared by every Studio workspace. */
export function PageHeader({ title, description, titleId, children, className }: PageHeaderProps) {
  return (
    <div className={cn("flex min-h-10 flex-wrap items-center justify-between gap-x-4 gap-y-3", className)}>
      <div className="min-w-0">
        <h1
          id={titleId}
          className="m-0 text-[22px] sm:text-[25px] leading-tight font-bold tracking-tight text-[var(--text)]"
        >
          {title}
        </h1>
        {description && (
          <p className="m-0 mt-1.5 text-[13px] leading-relaxed text-[var(--text-muted)]">{description}</p>
        )}
      </div>
      {children && (
        <div className="flex min-w-0 max-w-full flex-wrap items-center gap-2">{children}</div>
      )}
    </div>
  );
}
