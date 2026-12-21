import * as React from "react";
import { Slot } from "@radix-ui/react-slot";
import { Loader2 } from "lucide-react";
import { cn } from "../../lib/utils";

export interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: "primary" | "secondary" | "ghost" | "danger" | "danger-solid";
  size?: "sm" | "md" | "lg" | "icon";
  loading?: boolean;
  /** Render the child element (e.g. an `<a href>`) with button styling. */
  asChild?: boolean;
}

const VARIANTS: Record<NonNullable<ButtonProps["variant"]>, string> = {
  primary:
    "bg-[var(--cta)] text-[var(--cta-fg)] border border-transparent shadow-[var(--shadow-xs)] hover:bg-[var(--cta-hover)] active:scale-[0.99]",
  secondary:
    "bg-[var(--surface)] text-[var(--ink)] border border-[var(--border-strong)] shadow-[var(--shadow-xs)] hover:bg-[var(--surface-subtle)]",
  ghost:
    "bg-transparent text-[var(--ink-secondary)] border border-transparent hover:bg-[var(--surface-subtle)] hover:text-[var(--ink)]",
  danger:
    "bg-[var(--danger-soft)] text-[var(--danger)] border border-[var(--danger)]/25 hover:bg-[var(--danger)] hover:text-white",
  "danger-solid":
    "bg-[var(--danger)] text-white border border-transparent shadow-[var(--shadow-xs)] hover:opacity-92",
};

const SIZES: Record<NonNullable<ButtonProps["size"]>, string> = {
  sm: "min-h-[32px] px-3 py-1 text-xs rounded-[10px] gap-1.5",
  md: "min-h-[38px] px-4 py-1.5 text-[13px] rounded-[10px] gap-1.5",
  lg: "min-h-[42px] px-5 py-2 text-sm rounded-[10px] gap-2",
  icon: "min-h-[34px] min-w-[34px] p-1.5 rounded-[10px]",
};

export const Button = React.forwardRef<HTMLButtonElement, ButtonProps>(
  (
    {
      className,
      variant = "secondary",
      size = "md",
      loading = false,
      disabled,
      asChild = false,
      children,
      type = "button",
      ...props
    },
    ref
  ) => {
    const classes = cn(
      "ui-button inline-flex items-center justify-center font-medium whitespace-nowrap shrink-0 cursor-pointer select-none transition-all duration-150 disabled:opacity-45 disabled:cursor-not-allowed no-underline",
      VARIANTS[variant],
      SIZES[size],
      className
    );

    if (asChild) {
      return (
        <Slot ref={ref} className={classes} {...props}>
          {children}
        </Slot>
      );
    }

    return (
      <button
        ref={ref}
        type={type}
        disabled={disabled || loading}
        aria-busy={loading || undefined}
        className={classes}
        {...props}
      >
        {loading && (
          <Loader2 className="w-3.5 h-3.5 motion-safe:animate-spin shrink-0" strokeWidth={1.75} aria-hidden="true" />
        )}
        {children}
      </button>
    );
  }
);
Button.displayName = "Button";
