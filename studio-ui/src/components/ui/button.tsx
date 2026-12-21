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
    "bg-[var(--brand)] text-[var(--brand-fg)] border border-[var(--brand)] hover:bg-[color-mix(in_srgb,var(--brand),var(--text)_14%)] active:brightness-95",
  secondary:
    "bg-[var(--control-bg)] text-[var(--text-sec)] border border-[var(--border)] hover:border-[var(--control-border-hover)] hover:bg-[var(--surface-subtle)]",
  ghost:
    "bg-transparent text-[var(--text-sec)] border border-transparent hover:bg-[var(--surface-subtle)] hover:text-[var(--text)]",
  danger:
    "bg-[var(--control-bg)] text-[var(--crimson)] border border-[var(--border)] hover:border-[var(--crimson)] hover:bg-[var(--crimson-soft)]",
  "danger-solid":
    "bg-[#bb2936] text-white border border-[#bb2936] hover:opacity-92",
};

const SIZES: Record<NonNullable<ButtonProps["size"]>, string> = {
  sm: "min-h-[34px] px-2.5 py-1 text-[12.5px] rounded-[7px] gap-1.5",
  md: "min-h-[40px] px-3.5 py-1.5 text-[13px] rounded-[8px] gap-1.5",
  lg: "min-h-[42px] px-4.5 py-2 text-sm rounded-[8px] gap-2",
  icon: "min-h-[34px] min-w-[34px] p-1.5 rounded-[8px]",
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
      "ui-button inline-flex items-center justify-center font-semibold whitespace-nowrap cursor-pointer select-none transition-colors duration-150 disabled:opacity-50 disabled:cursor-not-allowed no-underline",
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
